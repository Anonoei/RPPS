"""What the page keeps and runs on the server: a work folder (`rpps serve --work`) of the recordings it makes and the
monitor runs it starts, each run `rpps monitor` in a process of its own

    w = Work("rpps_work")
    path = w.new_capture("hackrf")                       # captures/<when>-hackrf.sigmf, to record into
    name = w.start(["capture.sigmf"], "capture")         # runs/<when>-capture/, `rpps monitor --keep --spectrum` into it
    w.running, w.log()                                   # its name while it runs, and the last it said
    w.stop()

A browser picks recordings and runs by the names `captures` and `runs` give: no path of its own is taken."""
import contextlib
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from enum import StrEnum
from pathlib import Path

from . import settings
from ._log import log

class From(StrEnum):
    """What a run is made on"""
    STREAM = "stream"
    CAPTURE = "capture" # a recording of the work folder's
    FILE = "file"       # the workbench's

class Via(StrEnum):
    """How a stream comes"""
    RADIO = "radio" # a pysdrlib radio or stream: here ("hackrf", "shm@NAME") or on a server ("HOST/b210-0")
    TCP = "tcp"     # raw I/Q: a sender connected to, or listened for
    UDP = "udp"     # raw I/Q in datagrams

def number(v, what, above=None):
    """A browser's number. ValueError: it is none (or not above `above`)"""
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what}: a number") from None
    if v != v or v in (float("inf"), float("-inf")) or (above is not None and not v > above):
        raise ValueError(f"{what}: a number" + ("" if above is None else f" above {above:g}"))
    return v

def _units():
    from ..source import formats
    formats.pysdrlib()
    from pysdrlib import units
    return units

def _said(v, what, read):
    """What `read` (of pysdrlib.units) makes of a browser's text, None: nothing said. ValueError: it names the field"""
    if v is None or str(v).strip() == "":
        return None
    try:
        return read(v.strip() if isinstance(v, str) else v)
    except ValueError as e:
        raise ValueError(f"{what}: {e}") from None

def frequency(v):
    """A browser's centre frequency [Hz]: "433.92M", "1.09 GHz", 1e8; None: none said"""
    units = _units()
    hz = _said(v, "frequency", units.parse_hz)
    if hz is None:
        return None
    if hz < settings.work.LOWEST: # ("433.92" is hardly meant as that many hertz)
        raise ValueError(f"frequency: {str(v).strip()} is {units.format(hz, 'Hz')}; write it with its unit, as 433.92M")
    return hz

def rate(v):
    """A browser's sample rate [S/s]: "2.4M", "250 kS/s"; None: none said"""
    units = _units()
    fs = _said(v, "sample rate", units.Quantity("a sample rate such as 2.4M", unit="S/s", minimum=0))
    if fs == 0:
        raise ValueError("sample rate: above 0")
    return fs

def seconds(v, otherwise):
    """A browser's length of time [s]: "2", "500ms"; `otherwise`: none said"""
    t = _said(v, "seconds", _units().parse_time)
    if t == 0:
        raise ValueError("seconds: above 0")
    return otherwise if t is None else t

def _not_a_server(device):
    """ValueError where `device` is the address of a server (192.168.1.10:5555): pysdrlib takes that as a driver; a server goes
    in the form's Server field"""
    from ..source import formats
    formats.pysdrlib()
    from pysdrlib import targets
    if targets.is_server_address(device) and not targets.is_target(device): # (a `tcp://HOST` is a target: the server chooses)
        raise ValueError(f"{device} is a server, not a radio: enter it under Server, and leave Device empty to let it choose the radio "
                         "nearest the frequency and sample rate")

def _chosen_by(servers):
    """-> (device, servers) that let the form's Server choose the radio, nearest the frequency and rate (pysdrlib does:
    `open`'s `want`): `HOST/` for one, `*/` and their addresses for several. ValueError: none, or a bad address"""
    from ..source import formats
    formats.pysdrlib()
    from pysdrlib import targets
    named = targets.servers(str(servers))
    if not named:
        raise ValueError("server: host or host:port")
    return (targets.format_target(named[0], None), None) if len(named) == 1 else ("*/", named)

def _radio(m):
    device, servers = str(m.get("device") or "").strip(), None
    if not device and str(m.get("servers") or "").strip():
        device, servers = _chosen_by(m["servers"])
    if not device or device.startswith("-"):
        raise ValueError("a device: pick a radio below, or name a server to choose one")
    _not_a_server(device)
    gain = str(m.get("gain") or "").strip()
    _said(gain, "gain", _units().parse_gain) # (checked: the device and `rpps monitor` take the text)
    lo = str(m.get("lo") or "").strip()
    if lo not in ("", "auto"):
        raise ValueError("DC leakage: auto, or left where it is")
    return {"device": device, "servers": servers, "fs": rate(m.get("fs")), "cf": frequency(m.get("cf")),
            "gain": gain or None, "lo_offset": lo or None, "fmt": None}

def _raw(scheme):
    """What reads a browser's raw I/Q stream of `scheme`"""
    def of(m):
        from ..source import formats
        formats.pysdrlib()
        from pysdrlib import targets, tcpiq
        host = str(m.get("host") or "").strip()
        port = int(number(m.get("port"), "port", 0))
        device = f"{scheme}://{f'[{host}]' if ':' in host else host}:{port}"
        targets.parse_stream(device)
        fmt = str(m.get("fmt") or "cf32")
        if fmt not in tcpiq.FORMATS:
            raise ValueError(f"samples: one of {', '.join(tcpiq.FORMATS)}")
        if (fs := rate(m.get("fs"))) is None:
            raise ValueError("sample rate: the sender's, which raw I/Q does not say")
        return {"device": device, "servers": None, "fs": fs, "cf": frequency(m.get("cf")), "gain": None, "lo_offset": None, "fmt": fmt}
    return of

_STREAMS = {Via.RADIO: _radio, Via.TCP: _raw("tcpiq"), Via.UDP: _raw("udpiq")}

def stream(m):
    """A browser's stream (its frequency and rate as text with units): {"device" (a pysdrlib target), "servers" (those
    `*/` picks from, or None), "fs", "cf" [Hz]
    (None: as the stream has it), "gain" (0-1,
    "30dB", "auto" or None), "lo_offset" ("auto" or None; sent as "lo"), "fmt" (a raw stream's samples, else None)}"""
    return _STREAMS[Via(m.get("via") or Via.RADIO)](m)

def device(s):
    """The source of a `stream`"""
    from ..source import Device
    want = {k: v for k, v in (("freq", s["cf"]), ("rate", s["fs"])) if v is not None} # (where the target leaves the radio to pysdrlib)
    return Device(s["device"], cf=s["cf"], Fs=s["fs"], rx_gain=s["gain"], lo_offset=s["lo_offset"],
                  **({} if s["fmt"] is None else {"sample_format": s["fmt"]}), **({"want": want} if want else {}),
                  **({"servers": s["servers"]} if s["servers"] else {}))

class Finder:
    """The radios there are: pysdrlib's `RadioBrowser`, from the first look until `close`

        find = Finder(on_change)    # on_change(): a radio came, went or changed, or a server stopped or resumed answering
        find("host:5556")    # {"radios": [{"target", "label", "state", "fixed"}], "problems": [why one is missing]}
        find.found()         # the same as it is now, without looking
        find.idle()          # nobody is shown the radios: none are looked at until the next call
        find.close()

    radios: those attached here (streams published in shared memory among them), and those of the servers announcing
    themselves and of those last named (else $PYSDRLIB_SERVERS). fixed: its rate and frequency are not set here."""
    def __init__(self, on_change=None):
        self._browser = None
        self._lock = threading.Lock()
        self._on_change = on_change # called, on pysdrlib's thread

    def _changed(self, *what):
        if self._on_change is not None:
            self._on_change()

    def __call__(self, servers=""):
        from ..source import formats
        pysdrlib = formats.pysdrlib()
        from pysdrlib import targets
        asked = targets.servers(str(servers) if servers else None)
        if servers and any(not a.startswith("tcp://") for a in asked): # (an ipc one is a path of this machine's)
            raise ValueError("a server: host or host:port")
        with self._lock:
            if self._browser is None:
                self._browser = pysdrlib.RadioBrowser(on_change=self._changed, on_error=self._changed, servers=asked,
                                                      virtual=True, announced=True, block=False)
            else:
                self._browser.set_servers(asked)
                self._browser.resume()
            browser = self._browser
        browser.refresh()
        got = self.found()
        log.info("looked for radios (%s): %d found", ", ".join(targets.short(a) for a in browser.servers()) or "this machine",
                 len(got["radios"]))
        for problem in got["problems"]:
            log.warn("looking for radios: %s", problem)
        return got

    def found(self):
        """What the last look found (none before the first)"""
        browser = self._browser
        if browser is None:
            return {"radios": [], "problems": []}
        rows = [{"target": r.target, "label": r.label, "state": r.state, "fixed": r.fixed} for r in browser.list()]
        return {"radios": rows, "problems": [f"{server}: {e}" for server, e in browser.errors]}

    def idle(self):
        with self._lock:
            if self._browser is not None:
                self._browser.pause()

    def close(self):
        with self._lock:
            if self._browser is not None:
                self._browser.close()
                self._browser = None

class Work:
    def __init__(self, path):
        self.path = Path(path)
        self.running = None # the run's name while its process lives
        self.last = None    # and the newest run started here
        self.code = None    # what it ended with
        self._process = None
        self._killing = None # when a run asked to stop is killed

    def _new(self, folder, name, suffix=""):
        """A name not taken in `folder`: when it is, and what it is of"""
        folder = self.path/folder
        folder.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"^\d{8}-\d{6}-", "", name) # (of a recording made here: its own time says nothing of this)
        stem = f"{time.strftime('%Y%m%d-%H%M%S')}-{re.sub(r'[^A-Za-z0-9._]+', '_', name)[:40]}"
        k, path = 1, folder/(stem + suffix)
        while path.exists() or path.with_suffix(".sigmf-meta").exists() and suffix:
            k += 1
            path = folder/f"{stem}-{k}{suffix}"
        return path

    def new_capture(self, name):
        return self._new("captures", name, ".sigmf")

    def captures(self):
        """The recordings' names, the newest first"""
        return sorted((p.with_suffix(".sigmf").name for p in (self.path/"captures").glob("*.sigmf-meta")), reverse=True)

    def capture(self, name):
        if name not in self.captures():
            raise ValueError(f"no recording {name!r}")
        return self.path/"captures"/name

    def runs(self):
        """The runs with something to show, the newest first"""
        return sorted((p.name for p in (self.path/"runs").glob("*") if (p/"status.jsonl").exists()), reverse=True)

    def run(self, name):
        if name not in self.runs():
            raise ValueError(f"no run {name!r}")
        return self.path/"runs"/name

    def start(self, args, name):
        """`rpps monitor` of `args` (what to read, and any options) into a new run, keeping each signal's samples.
        -> the run's name. ValueError: one is running"""
        self.poll()
        if self._process is not None:
            raise ValueError(f"{self.running} is running: stop it first")
        out = self._new("runs", name)
        out.mkdir()
        with open(out/"monitor.log", "wb") as words:
            self._process = subprocess.Popen([sys.executable, "-m", "rpps", "monitor", *args, "--out", str(out), "--keep", "--spectrum"],
                                             stdin=subprocess.DEVNULL, stdout=words, stderr=words, start_new_session=True)
        self.running = self.last = out.name
        self.code = self._killing = None
        log.info("run %s started: rpps monitor %s (its words: %s)", out.name, " ".join(args), out/"monitor.log")
        return out.name

    def stop(self):
        """Ask the run to end (it writes what it has); `poll` kills it when it has not in settings.work.STOP seconds"""
        if self._process is not None and self._killing is None:
            log.info("run %s: asked to stop (killed after %g s if it has not)", self.running, settings.work.STOP)
            self._process.terminate()
            self._killing = time.monotonic() + settings.work.STOP

    def poll(self):
        """Take note of a run that has ended"""
        if self._process is None:
            return
        if self._process.poll() is None:
            if self._killing is not None and time.monotonic() > self._killing:
                self._kill()
            return
        name = self.running
        self.code, self._process, self.running = self._process.returncode, None, None
        if self.code in (0, 130, -2, -15):
            log.info("run %s ended (%s)", name, self.code)
        else:
            log.warn("run %s ended with code %s; its last words:\n%s", name, self.code, "\n".join(self.log()[-settings.work.LOG_LINES:]))

    def log(self):
        """The last lines the newest run said"""
        if self.last is None:
            return []
        try:
            with open(self.path/"runs"/self.last/"monitor.log", "rb") as f:
                f.seek(max(0, f.seek(0, 2) - settings.work.LOG_BYTES))
                text = f.read().decode("utf-8", "replace")
        except OSError:
            return []
        return list(deque(text.splitlines(), settings.work.LOG_LINES))

    def _kill(self):
        """A run that did not end when asked, and the processes it started (it has a session of its own)"""
        if hasattr(os, "killpg"):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._process.pid, signal.SIGKILL)
        else:
            self._process.kill()

    def close(self):
        """End the run there is, and wait for it"""
        if self._process is None:
            return
        self.stop()
        try:
            self._process.wait(settings.work.STOP)
        except subprocess.TimeoutExpired:
            self._kill()
            self._process.wait()
        self.poll()
