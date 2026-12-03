"""A stream and its inverse (a half turn of QPSK): what is worked out once for both, and what is still looked for"""
import numpy as np

import rpps as rp
from rpps.analysis import settings
from rpps.analysis.code.block import linear
from rpps.analysis.code.conv.mother import scan_conv
from rpps.analysis.framing import frames
from rpps.analysis.identify import _blind
from rpps.analysis.identify._scans import detect_fec
from rpps.analysis.identify._window import forget
from rpps.code import Conv

K7 = np.array([[1, 0, 1, 1, 0, 1, 1], [1, 1, 1, 1, 0, 0, 1]], np.uint8)

def test_scan_of_an_inverted_stream_is_the_streams_own():
    rng = np.random.default_rng(1)
    bits = np.asarray(Conv(K7).encoder.encode(rng.integers(0, 2, 4000).astype(bool)), np.uint8)
    llr = (1.0 - 2.0*bits)*np.abs(rng.normal(2, 1, len(bits)))
    forget()
    got = detect_fec({"a": bits, "b": bits ^ 1}, blocks=False, llrs={"a": llr, "b": -llr})
    want = scan_conv(bits ^ 1, tag="b", llr=-llr)[0] # (scanned on its own)
    mine = [h for h in got.hyps if h.params["stream"] == "b"]
    key = lambda h: (h.kind, h.name, round(h.z, 4), repr(h.params["g"]), h.params["offset"])
    assert want and sorted(map(key, mine)) == sorted(map(key, want))

def _framed(payload, rng, F=40, n=1008, uw=32):
    word = rng.integers(0, 2, 2*uw).astype(np.uint8)
    rows = np.concatenate((np.tile(word, (F, 1)), payload.reshape(F, n)), axis=1)
    return rp.symbol.load("qpsk").modulate(rows.reshape(-1))

def test_half_turns_of_nothing_skip_the_code_searches(monkeypatch):
    rng = np.random.default_rng(2)
    y = _framed(rng.integers(0, 2, 40*1008).astype(np.uint8), rng)
    fr = frames.find(y)
    asked = []
    monkeypatch.setattr(_blind, "solve", lambda bits, frame=None, codes=True: asked.append(codes) or [])
    monkeypatch.setattr(_blind, "_solve_block", lambda *a, **k: [])
    _blind.solve_framed(y, fr, "qpsk")
    assert asked == [True, True, False, False]

def test_threaded_ranks_find_the_same_length(monkeypatch):
    rng = np.random.default_rng(3)
    G = np.concatenate((np.eye(12, dtype=np.uint8), rng.integers(0, 2, (12, 12), dtype=np.uint8)), axis=1)
    bits = (rng.integers(0, 2, (600, 12)) @ G % 2).astype(np.uint8).reshape(-1)[5:]
    monkeypatch.setattr(settings.linear, "THREADS", 1)
    serial = linear.find_length(bits)
    monkeypatch.setattr(settings.linear, "THREADS", 4)
    assert linear.find_length(bits) == serial
    assert serial[0] == 24
