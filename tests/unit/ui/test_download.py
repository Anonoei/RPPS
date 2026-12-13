"""What the page is given to keep (rpps.ui.download) and asks of the server besides its plots: zoomed spectra, where a
span is in the other layers"""
import asyncio
import io
import json
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pytest

from rpps.profile.message import Message
from rpps.source import Pcap, Sink
from rpps.ui import download, plots
from rpps.ui.folder import Folder
from rpps.ui.workbench import Workbench

FS = 1e6

def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers, r.read()

async def read(ws):
    async with asyncio.timeout(10):
        return json.loads(await ws.recv())

def message(payload, time):
    return Message("zwave/r2", "frame", {"src": 1}, payload, 8*len(payload), True, 0, time, 868.4e6).to_dict()

@pytest.fixture
def run(tmp_path):
    """A monitor's folder: two signals with messages, the first with its samples kept"""
    path = tmp_path/"run"
    for key, n in ((1, 2), (2, 1)):
        d = path/f"{key}_+0.1000MHz_zwave-r2"
        d.mkdir(parents=True)
        (d/"messages.jsonl").write_text("".join(json.dumps(message(bytes([key, i]), key + 2*i)) + "\n" for i in range(n)))
    (path/"captures").mkdir()
    with Sink("cf32", str(path/"captures"/"s1.sigmf"), Fs=FS) as out:
        out.write(np.zeros(100, np.complex64))
    (path/"signals.json").write_text(json.dumps({"source": {"Fs": FS, "cf": 0}, "signals": [
        {"id": 1, "capture": {"file": "captures/s1.sigmf"}}, {"id": 2}]}))
    (path/"status.jsonl").write_text(json.dumps({"event": "end", "time": 3.0}) + "\n")
    folder = Folder(path)
    folder.poll()
    return folder

def packets(data):
    return list(Pcap(data))

def test_a_runs_packets_of_all_signals_and_of_one(run):
    name, _, data = download.of_run(run, download.Download.RUN_PCAP, {})
    assert name == "run.pcapng"
    got = packets(data)
    assert [p.time for p in got] == [1.0, 2.0, 3.0] # (by time, whichever signal)
    assert len({p.interface for p in got}) == 2
    name, _, data = download.of_run(run, download.Download.SIGNAL_PCAP, {"id": "2"})
    assert name == "run-signal2.pcapng" and len(packets(data)) == 1
    _, _, data = download.of_run(run, download.Download.RUN_MESSAGES, {})
    assert [json.loads(line)["signal"] for line in data.splitlines()] == [1, 1, 2]

def test_a_signals_samples_and_what_there_is_none_of(run):
    name, _, data = download.of_run(run, download.Download.SIGNAL_SAMPLES, {"id": "1"})
    assert sorted(zipfile.ZipFile(io.BytesIO(data)).namelist()) == ["s1.sigmf-data", "s1.sigmf-meta"]
    for kind, query in ((download.Download.SIGNAL_SAMPLES, {"id": "2"}), (download.Download.SIGNAL_PCAP, {"id": "7"})):
        with pytest.raises(ValueError):
            download.of_run(run, kind, query)

def test_the_workbenchs_bits_samples_and_profile(tmp_path):
    bits = np.random.default_rng(0).integers(0, 2, 800, np.uint8)
    np.packbits(bits).tofile(tmp_path/"b.bin")
    with Workbench(tmp_path/"b.bin") as w:
        name, _, data = download.of_workbench(w, download.Download.BITS, {"layer": "0"})
        assert name.endswith(".bits") and data == np.packbits(bits).tobytes()
        with pytest.raises(ValueError):
            download.of_workbench(w, download.Download.PCAP, {"layer": "0"}) # (bits are no messages)
        w.add({"code": "line", "name": "invert"})
        _, _, data = download.of_workbench(w, download.Download.PROFILE, {"name": "mine/inv"})
        assert "profile/mine/inv.json" in zipfile.ZipFile(io.BytesIO(data)).namelist()
        with pytest.raises(ValueError):
            download.of_workbench(w, download.Download.PROFILE, {"name": "../../x"})
    with Sink("cf32", str(tmp_path/"s.sigmf"), Fs=FS) as out:
        out.write(np.arange(1000, dtype=np.complex64))
    with Workbench(tmp_path/"s.sigmf-meta") as w:
        _, _, data = download.of_workbench(w, download.Download.SAMPLES, {"layer": "0", "first": "10", "stop": "30"})
        z = zipfile.ZipFile(io.BytesIO(data))
        got = np.frombuffer(z.read(next(n for n in z.namelist() if n.endswith("data"))), np.complex64)
        assert np.array_equal(got, np.arange(10, 30, dtype=np.complex64))

def test_a_zoomed_spectrum_has_finer_bins():
    n = np.arange(1 << 17)
    x = np.exp(2j*np.pi*0.2*n).astype(np.complex64)
    whole, data = plots.spectrum(x, FS)
    assert whole["band"] == [0.0, 1.0] and len(data) == 4*whole["count"] == 4*whole["nfft"]
    part, data = plots.spectrum(x, FS, band=[0.65, 0.75])
    db = np.frombuffer(data, np.float32)
    assert part["nfft"] > 4*whole["nfft"] and len(db) == part["count"]
    lo, hi = part["band"]
    assert abs(lo - 0.65) < 1e-3 and abs(hi - 0.75) < 1e-3
    assert abs(lo + (np.argmax(db) + 0.5)/len(db)*(hi - lo) - 0.7) < 1e-3
    head, cells = plots.waterfall(x, FS, band=[0.65, 0.75], count=1 << 15)
    assert head["span"] == 1 << 15 and len(cells) == head["rows"]*head["bins"]
    assert plots.spectrum(x, FS, band=[0.5, 0.5])[0]["count"] >= 1 # (no narrower than the zoom's limit)

def test_over_the_socket(run):
    pytest.importorskip("websockets")
    from websockets.asyncio.client import connect
    from rpps.ui.server import Server

    async def go():
        async with Server(run.path, port=0, poll=0.02) as s:
            base = f"http://127.0.0.1:{s.port}/download/"
            status, headers, data = await asyncio.to_thread(get, base + "signal-pcap?id=1")
            assert status == 200 and "attachment" in headers["Content-Disposition"] and len(packets(data)) == 2
            for path in ("signal-pcap?id=9", "nothing", "bits?layer=0", "capture?name=../../etc/passwd"):
                with pytest.raises(urllib.error.HTTPError, match="404"):
                    await asyncio.to_thread(get, base + path)
    asyncio.run(go())

def test_a_trace_is_answered(tmp_path):
    pytest.importorskip("websockets")
    from websockets.asyncio.client import connect
    from rpps.ui.server import Server
    np.packbits(np.random.default_rng(0).integers(0, 2, 800, np.uint8)).tofile(tmp_path/"b.bin")

    async def go():
        async with Server(tmp_path/"b.bin", port=0, work=tmp_path/"work") as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                await ws.send(json.dumps({"type": "add", "step": {"code": "line", "name": "invert"}}))
                while (msg := await read(ws))["type"] != "idle":
                    pass
                await ws.send(json.dumps({"type": "trace", "layer": 1, "first": 8, "stop": 24}))
                while (msg := await read(ws))["type"] != "traced":
                    pass
                assert msg["spans"] == {"0": [8, 24], "1": [8, 24]}
    asyncio.run(go())
