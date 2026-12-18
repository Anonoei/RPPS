"""`rpps serve`: the page, the token, and what the socket gives (rpps.ui.server)"""
import asyncio
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import urllib.error
import urllib.request

import pytest

pytest.importorskip("websockets")
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from rpps.ui.server import FILES, STATIC, Server


def folder(path):
    (path/"1_a").mkdir()
    (path/"1_a"/"messages.jsonl").write_text('{"n": 0}\n')
    (path/"status.jsonl").write_text(json.dumps({"event": "receiving", "id": 1, "time": 1.0, "folder": "1_a"}) + "\n")
    return path

def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers, r.read()

async def read(ws):
    async with asyncio.timeout(10):
        return json.loads(await ws.recv())

def test_the_page_is_served_and_only_it(tmp_path):
    async def run():
        async with Server(folder(tmp_path), port=0) as s:
            base = f"http://127.0.0.1:{s.port}"
            for path in FILES:
                status, headers, body = await asyncio.to_thread(get, base + path)
                assert status == 200 and body and "default-src 'self'" in headers["Content-Security-Policy"]
            for path in ("/../server.py", "/status.jsonl", "/1_a/messages.jsonl"):
                with pytest.raises(urllib.error.HTTPError, match="404"):
                    await asyncio.to_thread(get, base + path)
    asyncio.run(run())
    assert {p.name for p in STATIC.iterdir()} == {name for name, _ in FILES.values()}

def test_only_its_own_address_and_page_are_answered(tmp_path):
    """No password: another web page in the same browser, or a name pointed at this machine, gets nothing"""
    async def run():
        async with Server(folder(tmp_path), port=0) as s:
            url = f"ws://127.0.0.1:{s.port}/ws"
            for origin in ("http://evil.example", f"http://127.0.0.1:{s.port + 1}", "null"):
                with pytest.raises(InvalidStatus):
                    async with connect(url, origin=origin):
                        pass
            async with connect(url, origin=f"http://127.0.0.1:{s.port}") as ws:
                assert (await read(ws))["type"] == "state"
            page = urllib.request.Request(f"http://127.0.0.1:{s.port}/", headers={"Host": f"evil.example:{s.port}"})
            with pytest.raises(urllib.error.HTTPError, match="403"):
                await asyncio.to_thread(get, page)
    asyncio.run(run())

def test_under_any_path_and_behind_a_proxy_by_a_name_told_of_or_any(tmp_path):
    """The page is served under whatever path a proxy gives it; its Host and Origin are let in when named (--allow-host)
    or whatever they are (--allow-all)"""
    async def run():
        async with Server(folder(tmp_path), port=0, allow_host=["example.com"]) as s:
            base = f"http://127.0.0.1:{s.port}"
            proxied = lambda path, host="example.com": urllib.request.Request(base + path, headers={"Host": host})
            for path in ("/long/url/rpps/shell.js", "/shell.js"):
                assert (await asyncio.to_thread(get, proxied(path)))[0] == 200
            assert b'href="theme.css"' in (await asyncio.to_thread(get, proxied("/long/url/rpps/")))[2]
            class NoFollow(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, *a, **k):
                    return None
            with pytest.raises(urllib.error.HTTPError) as moved:
                await asyncio.to_thread(urllib.request.build_opener(NoFollow).open, proxied("/long/url/rpps?view=workbench"))
            assert moved.value.code == 302 and moved.value.headers["Location"] == "./rpps/?view=workbench"
            with pytest.raises(urllib.error.HTTPError) as odd: # (a colon in a name must not read as a scheme: https:3232235777)
                await asyncio.to_thread(urllib.request.build_opener(NoFollow).open, proxied("/https:3232235777"))
            assert odd.value.headers["Location"] == "./https:3232235777/"
            with pytest.raises(urllib.error.HTTPError, match="404"):
                await asyncio.to_thread(get, proxied("/long/url/rpps/status.jsonl"))
            with pytest.raises(urllib.error.HTTPError, match="403"):
                await asyncio.to_thread(get, proxied("/", "evil.example"))
            url = f"ws://127.0.0.1:{s.port}/long/url/rpps/ws"
            async with connect(url, origin="https://example.com") as ws:
                assert (await read(ws))["type"] == "state"
            with pytest.raises(InvalidStatus):
                async with connect(url, origin="https://evil.example"):
                    pass
        (tmp_path/"all").mkdir()
        async with Server(folder(tmp_path/"all"), port=0, allow_all=True) as s:
            assert (await asyncio.to_thread(get, urllib.request.Request(f"http://127.0.0.1:{s.port}/", headers={"Host": "evil.example"})))[0] == 200
            url = f"ws://127.0.0.1:{s.port}/ws"
            async with connect(url, origin=f"http://127.0.0.1:{s.port}") as ws:
                assert (await read(ws))["type"] == "state"
            with pytest.raises(InvalidStatus): # (another web page in the browser: still refused)
                async with connect(url, origin="http://127.0.0.1:1"):
                    pass
    asyncio.run(run())

def test_state_messages_and_what_follows(tmp_path):
    async def run():
        async with Server(folder(tmp_path), port=0, poll=0.02) as s:
            assert s.url == f"http://127.0.0.1:{s.port}/"
            async with connect(f"ws://127.0.0.1:{s.port}/ws") as ws:
                state = await read(ws)
                assert (state["type"], state["view"], state["signals"][0]["id"]) == ("state", "monitor", 1)
                assert (await read(ws))["view"] == "workbench" # (there too, with no file yet)
                assert (await read(ws))["view"] == "bursts"
                assert (await read(ws))["view"] == "generator"
                assert (await read(ws))["view"] == "profiles"
                assert (await read(ws))["type"] == "work"
                await ws.send("not json") # (passed over)
                await ws.send(json.dumps({"type": "select", "id": 1}))
                assert await read(ws) == {"type": "messages", "view": "monitor", "id": 1, "items": [{"n": 0}], "reset": True}
                with open(tmp_path/"1_a"/"messages.jsonl", "a") as f:
                    f.write('{"n": 1}\n')
                while (msg := await read(ws))["type"] != "messages":
                    pass
                assert msg["items"] == [{"n": 1}] and not msg["reset"]
    asyncio.run(run())

@pytest.mark.skipif(sys.platform == "win32", reason="Ctrl-C is sent to the process as SIGINT")
def test_ctrl_c_does_not_wait_for_work_in_a_thread(tmp_path):
    """`rpps serve` stops while a plot or a survey is still being made, however many times Ctrl-C is pressed"""
    code = textwrap.dedent('''
        import asyncio, sys, time
        from rpps.ui import views
        once = []
        async def follow(self, server):
            if not once:
                once.append(1)
                busy = asyncio.create_task(asyncio.to_thread(time.sleep, 120))
                await asyncio.sleep(0.2)
                print("busy", flush=True)
                await busy
        views.App.follow = follow
        from rpps import cli
        sys.exit(cli.main(["serve", "--port", "0", "--work", sys.argv[1]]))
    ''')
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    p = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=env)
    watchdog = threading.Timer(90, p.kill)
    watchdog.start()
    try:
        assert any(line.startswith("busy") for line in p.stdout), "the server did not start"
        for _ in range(3):
            if p.poll() is not None:
                break
            p.send_signal(signal.SIGINT)
            try:
                p.wait(8)
            except subprocess.TimeoutExpired:
                pass
        out, _ = p.communicate(timeout=30)
        assert p.returncode == 0 and "Traceback" not in out, out
    finally:
        watchdog.cancel()
        if p.poll() is None:
            p.kill()
