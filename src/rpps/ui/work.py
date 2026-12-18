"""What the page keeps and runs on the server: a work folder (`rpps serve --work`) of the recordings it makes and the
monitor runs it starts, each run `rpps monitor` in a process of its own

    w = Work("rpps_work")
    path = w.new_capture("hackrf")                       # captures/<when>-hackrf.sigmf, to record into
    name = w.start(["capture.sigmf"], "capture")         # runs/<when>-capture/, `rpps monitor --keep --spectrum` into it
    w.running, w.log()                                   # its name while it runs, and the last it said
    w.stop()

A browser picks recordings and runs by the names `captures` and `runs` give: no path of its own is taken."""
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from rpps._compat import StrEnum

from .. import _strings
from . import settings
from ._log import log

_s = _strings.of(__name__)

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
        raise ValueError(_s.a_number(what=what)) from None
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
    """A browser's center frequency [Hz]: "433.92M", "1.09 GHz", 1e8; None: none said"""
    units = _units()
    hz = _said(v, "frequency", units.parse_hz)
    if hz is None:
        return None
    if hz < settings.work.LOWEST: # ("433.92" is hardly meant as that many hertz)
        raise ValueError(_s.frequency_is_write_it_with_its(str_v_strip=str(v).strip(), units_format_hz=units.format(hz, 'Hz')))
    return hz

def rate(v):
    """A browser's sample rate [S/s]: "2.4M", "250 kS/s"; None: none said"""
    units = _units()
    fs = _said(v, "sample rate", units.Quantity("a sample rate such as 2.4M", unit="S/s", minimum=0))
    if fs == 0:
        raise ValueError(_s.sample_rate_above())
    return fs

def seconds(v, otherwise):
    """A browser's length of time [s]: "2", "500ms"; `otherwise`: none said"""
    t = _said(v, "seconds", _units().parse_time)
    if t == 0:
        raise ValueError(_s.seconds_above())
    return otherwise if t is None else t

def _not_a_server(device):
    """ValueError where `device` is the address of a server (192.168.1.10:5555): pysdrlib takes that as a driver; a server goes
    in the form's Server field"""
    from ..source import formats
    formats.pysdrlib()
    from pysdrlib import targets
    if targets.is_server_address(device) and not targets.is_target(device): # (a `tcp://HOST` is a target: the server chooses)
        raise ValueError(_s.is_a_server_not_a_radio(device=device))

def _chosen_by(servers):
    """The target that lets the servers of the form's Server choose the radio, nearest the frequency and rate (pysdrlib
    does: `open`'s `want`): `HOST/`, or `HOST,HOST/` for several. ValueError: none, or a bad address"""
    from ..source import formats
    formats.pysdrlib()
    from pysdrlib import targets
    named = targets.servers(str(servers))
    if not named:
        raise ValueError(_s.server_host_or_host_port())
    return ",".join(targets.short(a) for a in named) + "/"

def _radio(m):
    device = str(m.get("device") or "").strip()
    if not device and str(m.get("servers") or "").strip():
        device = _chosen_by(m["servers"])
    if not device or device.startswith("-"):
        raise ValueError(_s.a_device_pick_a_radio_below())
    _not_a_server(device)
    gain = str(m.get("gain") or "").strip()
    _said(gain, "gain", _units().parse_gain) # (checked: the device and `rpps monitor` take the text)
    lo = str(m.get("lo") or "").strip()
    if lo not in ("", "auto"):
        raise ValueError(_s.dc_leakage_auto_or_left_where())
    return {"device": device, "fs": rate(m.get("fs")), "cf": frequency(m.get("cf")),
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
            raise ValueError(_s.samples_one_of(join_tcpiq_formats=', '.join(tcpiq.FORMATS)))
        if (fs := rate(m.get("fs"))) is None:
            raise ValueError(_s.sample_rate_the_sender_s_which())
        return {"device": device, "fs": fs, "cf": frequency(m.get("cf")), "gain": None, "lo_offset": None, "fmt": fmt}
    return of

_STREAMS = {Via.RADIO: _radio, Via.TCP: _raw("tcpiq"), Via.UDP: _raw("udpiq")}

def stream(m):
    """A browser's stream (its frequency and rate as text with units): {"device" (a pysdrlib target), "fs", "cf" [Hz]
    (None: as the stream has it), "gain" (0-1,
    "30dB", "auto" or None), "lo_offset" ("auto" or None; sent as "lo"), "fmt" (a raw stream's samples, else None)}"""
    return _STREAMS[Via(m.get("via") or Via.RADIO)](m)

def _tail(path, size):
    """The lines of the last `size` bytes of a text file, []: it can't be read"""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - size))
            return f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []

def device(s):
    """The source of a `stream`"""
    from ..source import Device
    want = {k: v for k, v in (("freq", s["cf"]), ("rate", s["fs"])) if v is not None} # (where the target leaves the radio to pysdrlib)
    return Device(s["device"], cf=s["cf"], Fs=s["fs"], rx_gain=s["gain"], lo_offset=s["lo_offset"],
                  **({} if s["fmt"] is None else {"sample_format": s["fmt"]}), **({"want": want} if want else {}))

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
            raise ValueError(_s.a_server_host_or_host_port())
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
        log.info(_s.looked_for_radios(where=', '.join(targets.short(a) for a in browser.servers()) or _s.this_machine(), found=len(got['radios'])))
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
        self._about = {}     # run -> what its run.json says, once read
        self._summaries = {} # run -> (its files' times, what it came to)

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

    def record(self, radio, seconds):
        """Record a radio (`stream`'s) into a new capture -> (its path, what to say of it)"""
        path = self.new_capture(radio["device"])
        src = device(radio)
        try:
            got = src.record(path, seconds)
        finally:
            src.close()
        if not got:
            raise ValueError(_s.gave_no_samples_lost(device=radio['device'], lost=src.lost) if src.lost else _s.gave_no_samples(device=radio['device']))
        lost = src.stream.dropped
        return path, f"recorded {got/src.Fs:.3g} s of {radio['device']}" + (f", {lost:,} samples lost" if lost else "")

    def captures(self):
        """The recordings' names, the newest first"""
        return sorted((p.with_suffix(".sigmf").name for p in (self.path/"captures").glob("*.sigmf-meta")), reverse=True)

    def capture(self, name):
        if name not in self.captures():
            raise ValueError(_s.work_no_recording(name=name))
        return self.path/"captures"/name

    def runs(self):
        """The runs with something to show, the newest first"""
        return sorted((p.name for p in (self.path/"runs").glob("*") if (p/"status.jsonl").exists()), reverse=True)

    def unread(self):
        """The runs that wrote nothing (stopped, or failed, before their source gave a sample), the newest first: each
        start of a run is listed"""
        return sorted((p.name for p in (self.path/"runs").glob("*") if p.is_dir() and not (p/"status.jsonl").exists()
                       and p.name != self.running), reverse=True)

    def run(self, name):
        if name not in self.runs() and name not in self.unread():
            raise ValueError(_s.no_run(name=name))
        return self.path/"runs"/name

    def about(self, name):
        """What is kept of run `name` besides what the monitor writes (its run.json): {"settings" (what it was started
        with, as the page said it, and its gain since), "label" (the name it was given), "file" (the {"path", "fs", "fmt"}
        of one run on the file a workbench had open)}, {}: nothing"""
        if name not in self._about:
            try:
                said = json.loads((self.path/"runs"/name/"run.json").read_text(encoding="utf-8"))
                self._about[name] = said if isinstance(said, dict) else {}
            except (OSError, ValueError):
                self._about[name] = {}
        return self._about[name]

    def _keep(self, folder, said):
        (folder/"run.json").write_text(json.dumps(said), encoding="utf-8")
        self._about[folder.name] = said

    def summary(self, name):
        """What run `name` came to, for a list of them: {"cf" [Hz], "seconds" of the stream it read, "signals" it
        found, "bytes" its folder holds}, what is not known left out"""
        folder = self.path/"runs"/name
        files = folder/"signals.json", folder/"status.jsonl"
        stamp = tuple(p.stat().st_mtime_ns if p.exists() else None for p in files)
        if (was := self._summaries.get(name)) is not None and was[0] == stamp:
            return was[1]
        got = {}
        try:
            said = json.loads(files[0].read_text(encoding="utf-8"))
            got["signals"] = len(said["signals"])
            if cf := said["source"].get("cf"):
                got["cf"] = cf
        except (OSError, ValueError, KeyError, TypeError, AttributeError): # (none written yet, or it was stopped early)
            pass
        for line in reversed(_tail(files[1], settings.work.LOG_BYTES)):
            try:
                got["seconds"] = float(json.loads(line)["time"])
                break
            except (ValueError, KeyError, TypeError):
                continue
        if size := sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()):
            got["bytes"] = size
        self._summaries[name] = stamp, got
        return got

    def rename(self, name, label):
        """Give run `name` a name of its own ("": the one it had). Its folder keeps its own, which links and copies go by"""
        folder = self.run(name)
        label = " ".join(str(label or "").split())[:settings.work.LABEL]
        self._keep(folder, {**self.about(name), "label": label})

    def settings_are(self, name, said):
        """Keep `said` as what run `name` is set to"""
        if (self.path/"runs"/name).is_dir():
            self._keep(self.path/"runs"/name, {**self.about(name), "settings": said})

    def delete(self, name):
        """Take run `name` and all it holds away. ValueError: there is none, or it is going"""
        self.poll()
        if name == self.running:
            raise ValueError(_s.work_is_running_stop_it_first(name=name))
        shutil.rmtree(self.run(name))
        self._about.pop(name, None)
        self._summaries.pop(name, None)
        if name == self.last:
            self.last = self.code = None
        log.info(_s.run_deleted(name=name))

    def start(self, args, name, started=None, file=None):
        """`rpps monitor` of `args` (what to read, and any options) into a new run, keeping each signal's samples.
        started, file: kept with it (`about`). -> the run's name. ValueError: one is running"""
        self.poll()
        if self._process is not None:
            raise ValueError(_s.work_is_running_stop_it_first_2(running=self.running))
        out = self._new("runs", name)
        out.mkdir()
        self._keep(out, {"settings": started or {}, "label": "", **({"file": file} if file else {})})
        with open(out/"monitor.log", "wb") as words:
            self._process = subprocess.Popen([sys.executable, "-m", "rpps", "monitor", *args, "--out", str(out), "--keep", "--spectrum",
                                              "--control"], stdin=subprocess.PIPE, stdout=words, stderr=words, start_new_session=True)
        self.running = self.last = out.name
        self.code = self._killing = None
        log.info(_s.run_started(name=out.name, args=' '.join(args), log=out / 'monitor.log'))
        return out.name

    def tell(self, said):
        """A command to the run (`rpps monitor --control`). ValueError: none is running"""
        self.poll()
        if self._process is None:
            raise ValueError(_s.no_run_is_going())
        with contextlib.suppress(OSError): # (it is ending: `poll` says so)
            self._process.stdin.write((json.dumps(said) + "\n").encode())
            self._process.stdin.flush()

    def stop(self):
        """Ask the run to end (it writes what it has); `poll` kills it when it has not in settings.work.STOP seconds"""
        if self._process is not None and self._killing is None:
            log.info(_s.run_asked_to_stop(name=self.running, seconds=settings.work.STOP))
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
        with contextlib.suppress(OSError):
            self._process.stdin.close()
        self.code, self._process, self.running = self._process.returncode, None, None
        if self.code in (0, 130, -2, -15):
            log.info(_s.run_ended(name=name, code=self.code))
        else:
            log.warn("run %s ended with code %s; its last words:\n%s", name, self.code, "\n".join(self.log()[-settings.work.LOG_LINES:]))

    def log(self):
        """The last lines the newest run said"""
        if self.last is None:
            return []
        return list(deque(_tail(self.path/"runs"/self.last/"monitor.log", settings.work.LOG_BYTES), settings.work.LOG_LINES))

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
