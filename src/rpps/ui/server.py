"""The page and its websocket (rpps.ui, **The socket**): `rpps serve`"""
import asyncio
import ipaddress
import json
import re
import socket
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .. import _strings
from . import settings
from ._log import log, refused
from .views import App

_s = _strings.of(__name__)

STATIC = Path(__file__).parent/"static"
FILES = {"/": ("index.html", "text/html"), "/shell.js": ("shell.js", "text/javascript"), "/a11y.js": ("a11y.js", "text/javascript"), "/ask.js": ("ask.js", "text/javascript"), "/monitor.js": ("monitor.js", "text/javascript"),
         "/workbench.js": ("workbench.js", "text/javascript"), "/bursts.js": ("bursts.js", "text/javascript"), "/generator.js": ("generator.js", "text/javascript"),
         "/profiles.js": ("profiles.js", "text/javascript"), "/frame.js": ("frame.js", "text/javascript"), "/code.js": ("code.js", "text/javascript"), "/graph.js": ("graph.js", "text/javascript"), "/dock.js": ("dock.js", "text/javascript"), "/figure.js": ("figure.js", "text/javascript"), "/plotmenu.js": ("plotmenu.js", "text/javascript"), "/resize.js": ("resize.js", "text/javascript"), "/palette.js": ("palette.js", "text/javascript"),
         "/plots.js": ("plots.js", "text/javascript"), "/charts.js": ("charts.js", "text/javascript"), "/stepform.js": ("stepform.js", "text/javascript"), "/style.css": ("style.css", "text/css"), "/theme.css": ("theme.css", "text/css"),
         "/favicon.svg": ("favicon.svg", "image/svg+xml")}
# What is shown came off the air: the page runs nothing but its own script, and is not put in another's frame
BY_NAME = {Path(url).name: (name, kind) for url, (name, kind) in FILES.items() if Path(url).name}
HEADERS = {"Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'", "X-Content-Type-Options": "nosniff",
           "Referrer-Policy": "no-referrer", "Cache-Control": "no-cache"}

def _websockets():
    try:
        from websockets.asyncio import server
        from websockets.datastructures import Headers
        from websockets.exceptions import ConnectionClosed
        from websockets.http11 import Response
    except ImportError as e:
        raise ImportError(_s.the_ui_needs_websockets_pip_install()) from e
    return server, Headers, ConnectionClosed, Response

class Server:
    """Serve a monitor's folder, a file for the workbench, or the page to open one in

        async with Server("run") as s:   # s.url: the address to open
            await s.forever()

    There is no password. What keeps other web pages in the same browser out: the socket is only for the page this
    server gave (the request's Origin), and the server answers only to addresses that are its own (the Host: an IP
    address, "localhost" or this machine's name, so a name pointed here by someone else is refused)
    """
    def __init__(self, path=None, host="127.0.0.1", port=None, poll=None, format=None, dest=None, work="rpps_work",
                 allow_host=(), allow_all=False, **source):
        self.app = App(path, format, dest, work, **source) # (source: what the file holds, as rpps.ui.source.read takes)
        self.path, self.allow_tx = path, bool(source.get("allow_tx"))
        self.host = host
        # (behind a proxy: the names it is reached by, or no check of them at all)
        self.allow_host, self.allow_all = {str(h).lower() for h in allow_host or ()}, bool(allow_all)
        self.port = settings.server.PORT if port is None else port
        self.poll = settings.server.POLL if poll is None else poll
        self._sending = set() # (tasks of `push`)

    @property
    def url(self):
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        return f"http://{f'[{host}]' if ':' in host else host}:{self.port}/"

    async def __aenter__(self):
        server, self._headers, self._closed, self._response = _websockets()
        self._names = {"localhost", socket.gethostname().lower(), socket.getfqdn().lower(), self.host.lower(), *self.allow_host}
        await self.app.start()
        # (no compression: it took most of a plot's time, up to 40 ms, to save a tenth of its samples)
        self._server = await server.serve(self._browser, self.host, self.port, process_request=self._page,
                                          max_size=settings.server.UPLOAD, compression=None)
        self.port = self._server.sockets[0].getsockname()[1] # (port 0: the one given)
        self._follower = asyncio.create_task(self._follow())
        return self

    async def __aexit__(self, *a):
        self._follower.cancel()
        self._server.close()
        await self._server.wait_closed()
        self.app.close()

    def describe(self):
        """What is being served, in lines (printed when it starts)"""
        from .. import __version__
        from ..source import formats
        path = None if self.path is None else Path(self.path)
        shows = ("the workbench, with no file open" if path is None else
                 f"the monitor folder {path.resolve()}" if path.is_dir() else f"{path.resolve()} in the workbench")
        return [f"showing {shows}",
                f"recordings and runs in {self.app.work.path.resolve()}",
                f"rpps {__version__}, pysdrlib {formats.pysdrlib().__version__}",
                "transmit is " + ("ON (--allow-tx)" if self.allow_tx else "off"),
                "Ctrl-C stops it; what happens is logged here (--log LEVEL, --log-file FILE)"]

    async def forever(self):
        await self._follower

    def _ours(self, headers):
        """Whether a request is for this server by an address of its own, and (a socket's) from its own page. `allow_all`
        (--allow-all) takes any Host; the Origin of a page is still its own Host: another web page in the browser is kept
        out, which no proxy's login does (the browser sends its cookies to it)"""
        host = headers.get("Host", "")
        if not self.allow_all:
            try:
                name = (urlsplit(f"//{host}").hostname or "").lower()
            except ValueError:
                return False
            if name not in self._names:
                try:
                    ipaddress.ip_address(name)
                except ValueError:
                    return False
        origin = headers.get("Origin")
        if origin is None: # (a program that is no browser sends none)
            return True
        # (a proxy may send its own Host on: the page's origin is then one of the names it was told of)
        return urlsplit(origin).netloc.lower() == host.lower() or (urlsplit(origin).hostname or "") in self.allow_host

    def _answer(self, status, kind, body):
        headers = self._headers({**HEADERS, "Content-Type": f"{kind}; charset=utf-8", "Content-Length": str(len(body)),
                                 "Connection": "close"})
        return self._response(status.value, status.phrase, headers, body)

    async def _download(self, kind, query):
        try:
            name, content, data = await asyncio.to_thread(self.app.download, kind, {k: v[-1] for k, v in parse_qs(query).items()})
        except Exception as e: # (what is not there, or what the library refuses)
            refused(f"download {kind}", e)
            return self._answer(HTTPStatus.NOT_FOUND, "text/plain", f"{e}\n".encode())
        headers = self._headers({**HEADERS, "Content-Type": content, "Content-Length": str(len(data)),
                                 "Content-Disposition": f'attachment; filename="{name}"', "Connection": "close"})
        return self._response(200, "OK", headers, data)

    async def _page(self, connection, request):
        """A plain request is for a file of the page or one to download; /ws goes on to the websocket"""
        if not self._ours(request.headers):
            log.warn("refused a request for %s: Host %r, Origin %r is not this server's own address or page", request.path,
                     request.headers.get("Host"), request.headers.get("Origin"))
            return self._answer(HTTPStatus.FORBIDDEN, "text/plain", b"not this server's own address or page (behind a proxy: rpps serve --allow-host NAME, or --allow-all)\n")
        path, _, query = request.path.partition("?")
        # (by the end of the path, so that it works under whatever path a proxy gives the page, stripped or not)
        if path.endswith("/ws"):
            return None
        if "/download/" in path:
            return await self._download(path.rpartition("/download/")[2], query)
        last = path.rpartition("/")[2]
        if last in BY_NAME:
            name, kind = BY_NAME[last]
            return self._answer(HTTPStatus.OK, kind, (STATIC/name).read_bytes())
        if not last: # (the page)
            return self._answer(HTTPStatus.OK, *FILES["/"][1:], (STATIC/FILES["/"][0]).read_bytes())
        if "." not in last: # (the page, without its slash: its files are relative to it, so it is sent to where they are)
            headers = self._headers({**HEADERS, "Location": f"./{last}/" + (f"?{query}" if query else ""), "Content-Length": "0"})
            return self._response(302, "Found", headers, b"") # (./ keeps a name with a colon from reading as a scheme)
        log.warn("not found: %s", path)
        return self._answer(HTTPStatus.NOT_FOUND, "text/plain", b"not found\n")

    @staticmethod
    def _session(ws):
        """The id a page gave for its tab (/ws?session=), if it is one we could have made"""
        got = parse_qs(urlsplit(ws.request.path).query).get("session", [""])[-1] if ws.request is not None else ""
        return got if re.fullmatch(r"[A-Za-z0-9_-]{8,64}", got) else None

    async def _browser(self, ws):
        who = ws.remote_address[0] if ws.remote_address else "?"
        log.info(_s.browser_connected_from(who=who))
        try:
            await self.app.join(ws, self, self._session(ws))
            async for text in ws:
                try:
                    if isinstance(text, bytes):
                        await self.app.binary(ws, text, self)
                    elif isinstance(msg := json.loads(text), dict):
                        await self.app.message(ws, msg, self)
                except (ValueError, TypeError) as e:
                    log.warn("a message from %s could not be read: %s", who, e)
                    continue
        except self._closed:
            pass
        finally:
            log.info(_s.browser_left(who=who))
            self.app.leave(ws)

    async def send(self, ws, obj):
        await ws.send(json.dumps(obj, separators=(",", ":"), allow_nan=False))

    def push(self, ws, obj):
        """`send` without waiting: a browser that is behind holds up no other"""
        async def go():
            try:
                await self.send(ws, obj)
            except self._closed:
                pass
        task = asyncio.create_task(go())
        self._sending.add(task)
        task.add_done_callback(self._sending.discard)

    async def _follow(self):
        while True:
            await asyncio.sleep(self.poll)
            await self.app.follow(self)

class _Threads(ThreadPoolExecutor):
    """What `rpps serve` runs apart from the loop (asyncio.to_thread: a plot, a survey): in threads that don't hold the
    program up when it is stopped. A ThreadPoolExecutor's own are waited for, however long their work takes, and a
    Ctrl-C during that wait ends in a traceback"""
    def __init__(self):
        super().__init__(1) # (none of its own: the loop takes no other kind of executor)
        self._free = threading.Semaphore(settings.server.THREADS)
        self._going = set()

    def submit(self, fn, /, *args, **kwargs):
        future = Future()
        def run():
            with self._free:
                try:
                    if future.set_running_or_notify_cancel():
                        try:
                            future.set_result(fn(*args, **kwargs))
                        except BaseException as e:
                            future.set_exception(e)
                finally:
                    self._going.discard(threading.current_thread())
        thread = threading.Thread(target=run, name="rpps-serve", daemon=True)
        self._going.add(thread)
        thread.start()
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        until = time.monotonic() + settings.server.STOP # (a file half saved gets this long)
        for thread in list(self._going) if wait else ():
            thread.join(max(until - time.monotonic(), 0))

def serve(path=None, host="127.0.0.1", port=None, format=None, dest=None, work="rpps_work", allow_host=(), allow_all=False, **source):
    """Serve until interrupted, printing the address to open"""
    async def run():
        asyncio.get_running_loop().set_default_executor(_Threads())
        async with Server(path, host, port, format=format, dest=dest, work=work, allow_host=allow_host, allow_all=allow_all,
                          **source) as s:
            print(_s.rpps_serve(s_url=s.url), flush=True)
            for line in s.describe():
                print(f"  {line}", flush=True)
            if host not in ("127.0.0.1", "localhost", "::1"):
                print("reachable from other machines, with no password and not encrypted: for a network you trust"
                      + (", any of which can transmit (--allow-tx)" if source.get("allow_tx") else ""), flush=True)
            await s.forever()
    asyncio.run(run())
