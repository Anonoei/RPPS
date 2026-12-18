"""The workbench on FSK and on-off keyed samples: from a capture to bits, burst by burst"""
import numpy as np
import pytest

from rpps.ui.workbench import Workbench

FS, SPS, WORD = 1e6, 20, 0x2DD4

def _frames(rng, n):
    """A preamble, a word, a type and a counter byte, then 12 random bytes"""
    head = np.concatenate((np.tile([1, 0], 16), (WORD >> np.arange(15, -1, -1)) & 1)).astype(np.uint8)
    return [np.concatenate((head, np.unpackbits(np.frombuffer(bytes([0xA5, i & 255]) + rng.bytes(12), np.uint8))))
            for i in range(n)]

def _fsk(bits):
    f = np.repeat(2.0*bits - 1, SPS)*25e3
    return np.exp(2j*np.pi*np.cumsum(f)/FS)

def _ook(bits):
    return np.repeat(bits, SPS).astype(np.complex128)

def _capture(path, rng, parts, quiet):
    out = [np.zeros(quiet)]
    for x in parts:
        out += [x, np.zeros(int(rng.integers(quiet, 2*quiet)) if quiet else 0)]
    x = np.concatenate(out)
    x = x*np.exp(2j*np.pi*80e3*np.arange(len(x))/FS)
    noise = (rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))*0.04
    (x + noise).astype(np.complex64).tofile(path)
    return path

def _bits(layer):
    return "".join(map(str, layer["data"]))

@pytest.mark.parametrize("modulate,what", [(_fsk, "FSK"), (_ook, "on-off keying")])
def test_bursts_come_out_one_message_each(tmp_path, rng, modulate, what):
    path = _capture(tmp_path/"b.cf32", rng, [modulate(b) for b in _frames(rng, 40)], 3000)
    with Workbench(path, fs=FS) as w:
        found = w.search()
        assert what in found[0]["what"] and "40 bursts" in found[0]["what"], found[0]["what"]
        w.apply(0)
        assert w.layers[-1]["bursts"] and len(w.layers[-1]["messages"]) >= 38
        found = w.search()
        assert found[0]["button"] == "Line up" and any(f["report"] for f in found)
        w.apply(0)
        layer = w.layers[-1]
        assert len(layer["messages"]) >= 38
        starts = {m["payload"][:14] for m in layer["messages"]} # (preamble end, sync word and the type byte)
        assert len(starts) <= 2, starts
        report = next(f["report"] for f in w.search() if f["report"])
        assert "bits 0.." in report and "constant" in report, report

def test_search_all_lines_the_bursts_up_and_stops(tmp_path, rng):
    path = _capture(tmp_path/"b.cf32", rng, [_ook(b) for b in _frames(rng, 40)], 3000)
    with Workbench(path, fs=FS) as w:
        assert "bursts" in w.build()
        assert w.steps[-1]["sync"] == "find_word"

def test_a_signal_that_stays_on(tmp_path, rng):
    path = _capture(tmp_path/"c.cf32", rng, [_fsk(np.concatenate(_frames(rng, 150)))], 0)
    with Workbench(path, fs=FS) as w:
        w.apply(0) if w.search() else None
        assert not any(s.get("sync") == "burst" for s in w.steps)
        assert _bits(w.layers[-1]).count(format(WORD, "016b")) >= 148
