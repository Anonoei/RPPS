"""The page's work folder over the socket: record a radio, try a step, start a monitor run, take a signal apart"""
import asyncio
import contextlib
import json
import socket
import sys
import threading

import numpy as np
import pytest

pytest.importorskip("websockets")
import pysdrlib
import pysdrlib.remote
from websockets.asyncio.client import connect

import rpps as rp
from rpps.ui.folder import Folder
from rpps.ui.server import Server
from rpps.ui.work import Finder, Work, stream

SIM = pysdrlib.Radio("Simulated", "sim", "attached", "sim")

async def until(ws, kind, view=None, check=lambda m: True, seconds=60):
    """The next message of `kind` that `check` takes; an error said on the way fails"""
    async with asyncio.timeout(seconds):
        while True:
            m = await ws.recv()
            if isinstance(m, bytes):
                continue
            m = json.loads(m)
            assert m["type"] != "error" or kind == "error", m["text"]
            if m["type"] == kind and view in (None, m["view"]) and check(m):
                return m

def say(ws, **m):
    return ws.send(json.dumps(m))

class Watch:
    """pysdrlib.RadioBrowser with no network: finds SIM, and no answer from a server "gone" """
    made = []
    def __init__(self, on_change=None, on_error=None, servers=None, **kw):
        self.on_change, self.on_error, self.kw = on_change, on_error, kw
        self.asked, self.looks, self.paused, self.closed, self.errors = list(servers), 0, False, False, []
        Watch.made.append(self)

    def set_servers(self, servers):
        self.asked = list(servers)

    def servers(self):
        return self.asked

    def resume(self):
        self.paused = False

    def pause(self):
        self.paused = True

    def refresh(self):
        self.looks += 1
        self.errors = [(s, TimeoutError("no answer")) for s in self.asked if s == "tcp://gone:5555"]

    def list(self):
        return [SIM]

    def close(self):
        self.closed = True

@pytest.fixture
def offline(monkeypatch):
    """What is found, without the network this runs on: -> the browsers made"""
    monkeypatch.setattr(Watch, "made", [])
    monkeypatch.setattr(pysdrlib, "RadioBrowser", Watch, raising=False)
    monkeypatch.delenv("PYSDRLIB_SERVERS", raising=False)
    return Watch.made

def test_the_radios_are_one_browser_of_pysdrlibs(offline):
    told = []
    find = Finder(lambda: told.append(1))
    assert find.found() == {"radios": [], "problems": []}
    find.idle()
    got = find("gone, other:7000")
    watch, = offline
    assert watch.asked == ["tcp://gone:5555", "tcp://other:7000"] and watch.kw == {"virtual": True, "announced": True, "block": False}
    assert got["radios"] == [{"target": "sim", "label": "Simulated", "state": "attached", "fixed": False}]
    assert got["problems"] == ["tcp://gone:5555: no answer"]
    watch.on_change([SIM], [("attached", SIM)]) # (pysdrlib's thread)
    watch.on_error([])
    assert told == [1, 1]
    find.idle()
    assert watch.paused
    assert find()["problems"] == [] and len(offline) == 1 and watch.asked == [] and not watch.paused and watch.looks == 2
    for bad in ("ipc:///tmp/x", "host/b210"):
        with pytest.raises(ValueError):
            find(bad)
    find.close()
    assert watch.closed

def test_a_server_named_with_no_device_chooses_the_radio():
    assert stream({"servers": "192.168.1.10", "fs": 1e6})["device"] == "192.168.1.10/"
    assert stream({"servers": "192.168.1.10:5556", "device": "sim", "fs": 1e6})["device"] == "sim"
    several = stream({"servers": "a, b:5556", "fs": 1e6})
    assert several["device"] == "a,b:5556/"
    with pytest.raises(ValueError, match="pick a radio"):
        stream({"fs": 1e6})

def test_a_servers_address_in_the_device_field_says_how_a_server_is_written():
    for bad in ("192.168.1.10:5555", "192.168.1.10", "radiohost.lan"):
        with pytest.raises(ValueError, match="under Server"): # (the default port is not written)
            stream({"device": bad, "fs": 1e6})
    for good in ("192.168.1.10:5555/", "192.168.1.10/b210", "tcp://192.168.1.10:5555", "hackrf", "sim", "uhd", "shm@rpps.x", "hackrf@123"):
        assert stream({"device": good, "fs": 1e6})["device"] == good

async def recorded(ws, **stream):
    """Record a stream (the Monitor's) and open the recording in the workbench -> the workbench's state"""
    await say(ws, type="record", **stream)
    name = (await until(ws, "recorded", "monitor"))["name"]
    await say(ws, type="take", recording=name)
    await until(ws, "show")
    return await until(ws, "state", "workbench", lambda m: m["file"] == name)

def test_a_stream_recorded_and_opened(tmp_path, offline):
    async def run():
        async with Server(port=0, poll=0.05, work=tmp_path/"work", dest=tmp_path/"cfg") as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                await say(ws, type="devices")
                assert "sim" in [r["target"] for r in (await until(ws, "devices"))["radios"]]
                state = await recorded(ws, device="sim", fs=1e6, cf=1e8, seconds=0.05)
                assert state["total"] == 50_000 and state["cf"] == 1e8
                await say(ws, type="preview", step={"signal": "resample", "up": 1, "down": 2})
                state = await until(ws, "state", "workbench", lambda m: len(m["layers"]) == 2)
                assert state["layers"][1]["preview"]["found"] is None and state["layers"][1]["count"] == 25_000
                await say(ws, type="view", pane=1, layer=1, plot="spectrum")
                assert (await until(ws, "data"))["Fs"] == 5e5
                await say(ws, type="discard")
                await until(ws, "state", "workbench", lambda m: len(m["layers"]) == 1)
                await say(ws, type="record", device="sim", fs=1e6, seconds=1e6)
                assert "at most" in (await until(ws, "error", "monitor"))["text"]
                await say(ws, type="open", name="../../etc/passwd")
                assert "no recording" in (await until(ws, "error", "workbench"))["text"]
    asyncio.run(run())

@pytest.mark.kernels
@pytest.mark.skipif(sys.platform == "win32", reason="a run is stopped by a signal")
def test_a_run_started_stopped_and_a_signal_taken(tmp_path):
    Fs = 1e6
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, 60_000)
    x = np.exp(2j*np.pi*np.cumsum(np.repeat(2.0*bits - 1, 50)*10e3)/Fs + 2j*np.pi*200e3*np.arange(3_000_000)/Fs)
    y = (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    work = Work(tmp_path/"work")
    path = work.new_capture("fsk")
    with rp.source.Sink("cf32", str(path), Fs=Fs, cf=1e8) as out:
        out.write(y)
    async def run():
        async with Server(port=0, poll=0.05, work=tmp_path/"work") as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                await say(ws, type="start", **{"from": "capture"}, name=path.name)
                state = await until(ws, "state", "monitor", lambda m: m["monitor"])
                assert state["monitor"]["folder"].endswith("-fsk")
                got = {s["id"]: s for s in state["signals"]}
                while not any(s["capture"] for s in got.values()):
                    for e in (await until(ws, "update", "monitor", seconds=120))["signals"]:
                        got[e["id"]] = e
                key = next(k for k, s in got.items() if s["capture"])
                await say(ws, type="take", id=key)
                await until(ws, "show", "workbench")
                taken = await until(ws, "state", "workbench", lambda m: m["file"])
                assert taken["file"] == f"{key}.sigmf" and taken["layers"][0]["count"] > 1000
                await say(ws, type="halt")
                done = await until(ws, "work", check=lambda m: m["running"] is None, seconds=120)
                assert done["code"] in (0, 130), done["log"]
                assert done["runs"] == [state["monitor"]["folder"]]
    asyncio.run(run())

def test_a_stream_is_read_and_checked():
    plain = {"device": "sim", "fs": None, "cf": None, "gain": None, "lo_offset": None, "fmt": None}
    assert stream({"device": "sim", "fs": "", "cf": "", "gain": ""}) == plain
    assert stream({"via": "radio", "device": "sim", "fs": "1e6"}) == {**plain, "fs": 1e6}
    # as written, with units (pysdrlib.units)
    said = stream({"device": "sim", "fs": "2.4 MS/s", "cf": "433.92M", "gain": "30dB"})
    assert said == {**plain, "fs": 2.4e6, "cf": 433.92e6, "gain": "30dB"}
    assert stream({"device": "sim", "fs": "250k", "cf": "1.09 GHz", "gain": "0.5"})["cf"] == 1.09e9
    for gain in ("auto", "auto-clip", "track", "track-clip", "agc"):
        assert stream({"device": "sim", "gain": gain})["gain"] == gain
    assert stream({"device": "sim", "lo": "auto"})["lo_offset"] == "auto"
    with pytest.raises(ValueError, match="433.92M"): # (the unit left off)
        stream({"device": "sim", "cf": "433.92"})
    assert stream({"via": "tcp", "port": "1234", "fs": 1e6}) == {**plain, "device": "tcpiq://:1234", "fs": 1e6, "fmt": "cf32"}
    assert stream({"via": "udp", "host": "::1", "port": 5, "fs": 1e6, "fmt": "ci16"})["device"] == "udpiq://[::1]:5"
    for bad in ({"device": "--out=/tmp"}, {"device": "sim", "fs": 0}, {"device": "sim", "fs": "nan"},
                {"device": "sim", "gain": "--keep"}, {"device": "sim", "gain": "loud"}, {"device": "sim", "cf": "-1M"}, {"via": "file", "device": "x"}, {"via": "tcp", "port": 1234},
                {"via": "tcp", "fs": 1e6}, {"via": "tcp", "port": 99999, "fs": 1e6},
                {"via": "tcp", "host": "a/b", "port": 1, "fs": 1e6}, {"via": "tcp", "port": 1, "fs": 1e6, "fmt": "wav"}):
        with pytest.raises(ValueError):
            stream(bad)

def test_a_tcp_stream_recorded(tmp_path):
    x = np.full(200_000, 0.5 + 0.25j, np.complex64)
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        def serve():
            with server.accept()[0] as c, contextlib.suppress(OSError):
                c.sendall(x.tobytes())
                c.recv(1) # (held open until the other end is done)
        threading.Thread(target=serve, daemon=True).start()
        async def run():
            async with Server(port=0, poll=0.05, work=tmp_path/"work") as s:
                async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                    state = await recorded(ws, via="tcp", host="127.0.0.1", port=server.getsockname()[1], fs=1e6, seconds=0.05)
                    assert state["total"] == 50_000 and "tcpiq" in state["file"]
        asyncio.run(run())

def test_a_udp_stream_recorded(tmp_path):
    x = np.full(1000, 0.5 + 0.25j, np.complex64).tobytes() # (cf32: a datagram of 1000 samples)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    done = threading.Event()
    def send():
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as out:
            while not done.is_set(): # (sent until the page has what it asked for: it listens from when it opens)
                out.sendto(x, ("127.0.0.1", port))
                done.wait(0.002)
    threading.Thread(target=send, daemon=True).start()
    async def run():
        async with Server(port=0, poll=0.05, work=tmp_path/"work") as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                state = await recorded(ws, via="udp", host="127.0.0.1", port=port, fs=1e6, seconds=0.05)
                assert state["total"] == 50_000 and "udpiq" in state["file"]
    try:
        asyncio.run(run())
    finally:
        done.set()

@pytest.mark.skipif(sys.platform == "win32", reason="shared memory streams of another process are found by a directory")
def test_a_shared_memory_stream_recorded(tmp_path, monkeypatch):
    pytest.importorskip("pysdrlib.shm")
    monkeypatch.setenv("PYSDRLIB_SHM_DIR", str(tmp_path/"shm"))
    from rpps.source import ShmSink
    done = threading.Event()
    def publish(sink, announce):
        sink = sink.__enter__()
        announce >> sink # (a stream is announced by its first block: receivers can open it)
        x = np.exp(2j*np.pi*0.01*np.arange(5000)).astype(np.complex64)
        while not done.is_set():
            rp.Data(x, Fs=1e6, cf=1e8, stream=announce.stream) >> sink
            done.wait(0.01)
        sink.__exit__(None, None, None)
    announce = rp.Data(np.zeros(0, np.complex64), Fs=1e6, cf=1e8)
    threading.Thread(target=publish, args=(ShmSink("page"), announce), daemon=True).start()
    async def run():
        async with Server(port=0, poll=0.05, work=tmp_path/"work") as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                await say(ws, type="devices", servers="")
                got = await until(ws, "devices")
                shm = [r for r in got["radios"] if r["target"] == "shm@rpps.page"]
                assert shm and shm[0]["fixed"] # (its rate and frequency are its publisher's: the page asks for none)
                state = await recorded(ws, via="radio", device="shm@rpps.page", seconds=0.05)
                assert state["total"] == 50_000 and state["cf"] == 1e8
    try:
        asyncio.run(run())
    finally:
        done.set()

@pytest.mark.skipif(sys.platform == "win32", reason="a run is stopped by a signal")
def test_a_run_on_a_stream(tmp_path):
    async def run():
        async with Server(port=0, poll=0.05, work=tmp_path/"work") as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                await until(ws, "work") # (the last of what a browser joining is told)
                await say(ws, type="start", **{"from": "stream"}, via="radio", device="sim", fs=1e6, cf=1e8)
                await until(ws, "state", "monitor", lambda m: m["monitor"] is None) # (at once: before the radio is open)
                state = await until(ws, "state", "monitor", lambda m: m["monitor"], seconds=120)
                assert state["monitor"]["folder"].endswith("-sim")
                await say(ws, type="tune", key="gain", value="0.2")
                came = await until(ws, "update", "monitor", lambda m: m["monitor"]["control"], seconds=120)
                assert came["monitor"]["control"]["ok"], came["monitor"]["control"]
                await say(ws, type="pause", on=True)
                await until(ws, "update", "monitor", lambda m: (m["monitor"]["health"] or {}).get("paused"), seconds=120)
                await say(ws, type="pause", on=False)
                await until(ws, "update", "monitor", lambda m: not (m["monitor"]["health"] or {}).get("paused"), seconds=120)
                await say(ws, type="halt")
                done = await until(ws, "work", check=lambda m: m["running"] is None, seconds=120)
                # (stopped while still starting it now and then ends by the interrupt itself, -2, having said "stopped")
                assert done["code"] in (0, 130, -2), done["log"]
    asyncio.run(run())

def test_a_run_renamed_and_deleted(tmp_path):
    name = "20260101-000000-sim"
    folder = tmp_path/"work"/"runs"/name
    folder.mkdir(parents=True)
    (folder/"status.jsonl").write_text("")
    async def run():
        async with Server(port=0, poll=0.05, work=tmp_path/"work") as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                await until(ws, "work")
                await say(ws, type="run", name=name)
                await until(ws, "state", "monitor", lambda m: m["monitor"])
                await say(ws, type="rename", name=name, label="  the  roof antenna ")
                await until(ws, "work", check=lambda m: m["labels"] == {name: "the roof antenna"})
                assert folder.is_dir() # (its folder keeps its name)
                await say(ws, type="delete", names=[name])
                await until(ws, "state", "monitor", lambda m: m["monitor"] is None)
                await until(ws, "work", check=lambda m: m["runs"] == [])
                assert not folder.exists()
    asyncio.run(run())

def test_a_runs_file_is_opened_again(tmp_path):
    path = tmp_path/"took.cf32"
    np.zeros(1 << 14, np.complex64).tofile(path)
    other = tmp_path/"other.cf32"
    np.zeros(1 << 14, np.complex64).tofile(other)
    name = "20260101-000000-took"
    folder = tmp_path/"work"/"runs"/name
    folder.mkdir(parents=True)
    (folder/"status.jsonl").write_text("")
    (folder/"run.json").write_text(json.dumps({"settings": {"from": "file", "file": path.name},
                                               "file": {"path": str(path), "fs": 2e6, "fmt": None}}))
    async def run():
        async with Server(other, port=0, poll=0.05, work=tmp_path/"work", fs=1e6) as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                await until(ws, "work", check=lambda m: m["started"][name]["file"] == "took.cf32")
                await say(ws, type="reopen", name=name)
                await until(ws, "state", "workbench", lambda m: m["file"] == "took.cf32")
                assert next(iter(s.app.sessions.values())).bench.bench.input.Fs == 2e6
                (folder/"run.json").write_text(json.dumps({"file": {"path": str(path) + ".gone", "fs": None, "fmt": None}}))
                s.app.monitor.work._about.clear()
                await say(ws, type="reopen", name=name)
                while True:
                    said = await asyncio.wait_for(ws.recv(), 30)
                    if isinstance(said, str) and json.loads(said)["type"] == "error":
                        assert "is gone" in said
                        break
    asyncio.run(run())

def test_a_run_not_there_is_not_deleted(tmp_path):
    work = Work(tmp_path/"work")
    (tmp_path/"work"/"keep").mkdir(parents=True)
    for bad in ("../keep", "..", "", None, "nothing"):
        with pytest.raises(ValueError):
            work.delete(bad)
    assert (tmp_path/"work"/"keep").is_dir()

def test_a_signals_samples_stay_inside_the_folder(tmp_path):
    (tmp_path/"captures").mkdir()
    (tmp_path/"signals.json").write_text(json.dumps({"source": {"Fs": 1e6}, "signals": [
        {"id": 1, "capture": {"file": "../elsewhere.sigmf"}}, {"id": 2, "capture": {"file": "captures/2.sigmf"}}]}))
    (tmp_path/"captures"/"2.sigmf-meta").write_text("{}")
    f = Folder(tmp_path)
    f.poll()
    assert f.capture(2) == tmp_path/"captures"/"2.sigmf"
    for key in (1, 3):
        with pytest.raises(ValueError):
            f.capture(key)

def test_what_a_run_came_to(tmp_path):
    work = Work(tmp_path)
    run = tmp_path/"runs"/"20260101-000000-sim"
    run.mkdir(parents=True)
    assert work.summary(run.name) == {}
    (run/"status.jsonl").write_text('{"event": "health", "time": 3.5}\n{"event": "gone", "id": 1, "time": 4.0}\n{"event": "he')
    (run/"signals.json").write_text('{"source": {"Fs": 1e6, "cf": 915e6}, "signals": [{"id": 1}, {"id": 2}]}')
    assert work.summary(run.name) == {"signals": 2, "cf": 915e6, "seconds": 4.0, "bytes": sum(p.stat().st_size for p in run.iterdir())}

def test_a_run_that_read_nothing_is_listed_and_can_be_deleted(tmp_path):
    work = Work(tmp_path)
    (tmp_path/"runs"/"20260101-000000-b210").mkdir(parents=True)
    assert work.runs() == [] and work.unread() == ["20260101-000000-b210"]
    work.delete("20260101-000000-b210")
    assert work.unread() == []

def test_several_runs_are_deleted_at_once(tmp_path):
    names = [f"2026010{i}-000000-sim" for i in range(1, 4)]
    for name in names:
        (tmp_path/"work"/"runs"/name).mkdir(parents=True)
        (tmp_path/"work"/"runs"/name/"status.jsonl").write_text("")
    async def run():
        async with Server(port=0, poll=0.05, work=tmp_path/"work") as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                await until(ws, "work")
                await say(ws, type="delete", names=names[:2] + ["20260109-000000-sim"]) # (one there is not: none go)
                await until(ws, "error")
                assert all((tmp_path/"work"/"runs"/n).exists() for n in names)
                await say(ws, type="delete", names=names[:2])
                await until(ws, "work", check=lambda m: m["runs"] == names[2:])
    asyncio.run(run())
