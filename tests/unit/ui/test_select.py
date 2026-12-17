"""Part of a capture picked: a time of the file, a band of its waterfall"""
import numpy as np
import pytest

from rpps.analysis import settings as analysis
from rpps.ui import settings
from rpps.ui.workbench import Workbench

FS, N = 1e6, 1 << 18

@pytest.fixture
def capture(tmp_path, rng, monkeypatch):
    """Noise, with a tone at +200 kHz in the third quarter alone; the workbench takes the first eighth of it"""
    monkeypatch.setattr(settings.workbench, "SAMPLES", N//8)
    x = (rng.standard_normal(N) + 1j*rng.standard_normal(N))*0.01
    t = np.arange(N//2, 3*N//4)
    x[t] += np.exp(2j*np.pi*200e3*t/FS)
    path = tmp_path/"c.cf32"
    x.astype(np.complex64).tofile(path)
    return path

def _power(x):
    return float(np.mean(np.abs(x)**2))

def _rows(w):
    head, data = w.view(0, "file")
    return head, np.frombuffer(data, np.uint8).reshape(head["rows"], head["bins"])

def test_the_whole_file_is_drawn_and_picked_from(capture):
    with Workbench(capture, fs=FS) as w:
        assert w.state()["total"] == N and len(w.layers[0]["data"]) == N//8
        head, rows = _rows(w)
        assert head["taken"] == (0.0, 0.125)
        tone = int((200e3/FS + 0.5)*head["bins"])
        lit = rows[:, tone] > 128
        assert lit[int(0.55*len(lit)):int(0.7*len(lit))].all() and not lit[:int(0.45*len(lit))].any()

        said = w.select(0, 170e3, 230e3, 0.55, 0.65, whole=True)
        assert said.startswith("cut out ") and w.state()["start"] == int(0.55*N)
        assert [s["signal"] for s in w.steps] == ["shift", "resample"]
        out = w.layers[-1]
        assert out["rep"] == "samples" and out["sps"] == pytest.approx(settings.workbench.SPS)
        assert out["Fs"] == pytest.approx(analysis.region.RATE*60e3) and _power(out["data"]) > 0.5
        spectrum = np.abs(np.fft.fftshift(np.fft.fft(out["data"])))
        assert abs(int(np.argmax(spectrum)) - len(spectrum)//2) <= 2 # (the tone, now at the center)
        assert _rows(w)[0]["taken"][0] == pytest.approx(0.55, abs=1e-3)

        assert w.undo() and not w.steps and w.state()["start"] == 0 and w.input.sps == settings.workbench.SPS and len(w.layers[0]["data"]) == N//8
        assert w.redo() and w.state()["start"] == int(0.55*N)

def test_a_time_of_a_layer_keeps_the_steps(capture):
    with Workbench(capture, fs=FS) as w:
        w.add({"signal": "shift", "freq": 1000.0})
        w.select(1, -FS, FS, 0.5, 1.0) # (all of the band: a time alone)
        assert w.state()["start"] == N//16 and len(w.layers[0]["data"]) == N//16
        assert w.steps == [{"signal": "shift", "freq": 1000.0}]
        assert w.select(0, -FS, FS, 0.0, 1.0) == "that is all of it"
        assert "left whole" in w.select(0, -200e3, 200e3, 0.0, 1.0) and len(w.steps) == 1

def test_a_part_given_in_seconds(capture):
    with Workbench(capture, fs=FS) as w:
        w.set_source(start=0.5*N/FS, seconds=0.1*N/FS)
        assert w.state()["start"] == N//2 and len(w.layers[0]["data"]) == int(round(0.1*N))
        assert _power(w.layers[0]["data"]) > 0.5
        w.set_source(start=0.0) # (as long as it was)
        assert w.state()["start"] == 0 and len(w.layers[0]["data"]) == int(round(0.1*N))
        with pytest.raises(ValueError, match="the file holds"):
            w.set_source(start=10.0)
        assert w.undo() and w.state()["start"] == N//2 and w.redo() and w.state()["start"] == 0
        w.set_source(fs=2*FS)
        assert w.undo() and w.state()["layers"][0]["Fs"] == FS

def test_what_cannot_be_picked(capture, tmp_path):
    with Workbench(capture, fs=FS) as w:
        with pytest.raises(ValueError, match="width"):
            w.select(0, 1e3, 1e3, 0.1, 0.2)
        with pytest.raises(ValueError, match="only samples"):
            w.select(3, -1e3, 1e3, 0.1, 0.2)
    (tmp_path/"b.bin").write_bytes(bytes(100))
    with Workbench(tmp_path/"b.bin") as w:
        with pytest.raises(ValueError, match="only samples"):
            w.select(0, -1e3, 1e3, 0.1, 0.2)
        with pytest.raises(ValueError, match="no sample rate"):
            w.set_source(start=1.0)

def test_a_box_from_the_page_is_not_the_monitors(capture):
    """The page's messages are read by their types: the monitor takes "select" (a signal chosen) to itself"""
    import asyncio

    from rpps.ui.views import App

    class Server:
        def __init__(self):
            self.said = []
        async def send(self, ws, obj):
            self.said.append(obj)
        def push(self, ws, obj):
            self.said.append(obj)

    async def run():
        app, server, ws = App(capture, fs=FS), Server(), object()
        await app.start()
        await app.join(ws, server)
        await app.message(ws, {"type": "cut", "layer": 0, "whole": True, "f_low": 170e3, "f_high": 230e3,
                               "t_low": 0.55, "t_high": 0.65}, server)
        await asyncio.gather(*app.bench_of(ws)._busy)
        app.close()
        return [m for m in server.said if m["type"] not in ("busy", "progress", "idle")]

    said = asyncio.run(run())
    assert said[-1]["text"].startswith("cut out "), said[-1]
    assert len(said[-2]["layers"]) == 3

def test_a_cut_signal_is_still_found(tmp_path, rng):
    """FSK in noise, beside a stronger signal: its box cut out, the search reads it"""
    n, sps = 1 << 18, 20
    bits = rng.integers(0, 2, n//sps)
    x = np.exp(2j*np.pi*np.cumsum(np.repeat(2.0*bits - 1, sps)*25e3 + 80e3)/FS)[:n]
    x = x + 3*np.exp(-2j*np.pi*350e3*np.arange(len(x))/FS)
    x = x + (rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))*0.04
    x.astype(np.complex64).tofile(tmp_path/"f.cf32")
    with Workbench(tmp_path/"f.cf32", fs=FS) as w:
        w.select(0, 30e3, 130e3, 0.0, 1.0)
        assert [s["signal"] for s in w.steps] == ["shift", "resample"]
        found = w.search()
        assert "FSK at 50 kBd" in found[0]["what"], [f["what"] for f in found]
