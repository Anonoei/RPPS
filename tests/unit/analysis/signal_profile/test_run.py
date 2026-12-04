"""rp.analysis.profile: a run of rp.analysis.profile: progress, jobs, hints, what it returns"""
import json
import multiprocessing as mp

import numpy as np
import pytest

import rpps as rp
from rpps.analysis import signal_profile as SP
from rpps.analysis.signal_profile import _framed as F
from support.captures import SHORT, capture

@pytest.mark.kernels
def test_a_dvbs_capture_profiles_to_its_shipped_profile(dvbs_capture):
    profiles = rp.analysis.profile(dvbs_capture, blind=False)
    p = min(profiles, key=lambda p: abs(p.signal.mid - 1.7e6) - p.signal.width) # (the widest one there: the carrier)
    assert p.solved and p.profile_name == "dvbs/qpsk_3_4"
    kinds = [s.kind for s in p.steps]
    assert kinds[:5] == ["channel", "acquire", "level", "timing", "carrier"]
    assert kinds[5:] == ["spectrum", "map", "demap", "puncture", "fec", "align", "deinterleave", "fec", "align", "descramble"]
    assert p.steps[5].what == "normal" and p.steps[5].status == "found" # DVB-S's code on its profile's map says so
    text = str(p)
    assert "QPSK at" in text and abs(p.det.baud - 1e6) < 100 and "rs/204_188" in text and "UNSOLVED" not in text
    d = json.loads(json.dumps(p.to_dict(), default=str))
    assert d["solved"] and d["steps"][9]["kind"] == "fec" # (after the spectrum step)

@pytest.mark.kernels
def test_uncoded_symbols_end_in_an_unsolved_step(tmp_path):
    rng = np.random.default_rng(1)
    q = rp.symbol.load("qpsk")
    syms = q.points[rng.integers(0, 4, 160000)]
    x = np.zeros(8*len(syms), complex)
    x[::8] = syms
    taps = rp.signal.filters.rrc_pulse((np.arange(-64, 65))/8, 0.35)
    x = np.convolve(x, taps, mode="same").astype(np.complex64)
    p = max(rp.analysis.profile(capture(tmp_path/"qpsk.cs16", x/np.abs(x).max()*0.5, 8e6, -1.5e6, rng), blind=False),
            key=lambda p: p.signal.width)
    assert not p.solved and p.steps[-1].kind == "fec" and p.steps[-1].status == SP.UNSOLVED
    assert [s.kind for s in p.steps[:5]] == ["channel", "acquire", "level", "timing", "carrier"]
    assert "UNSOLVED" in str(p) and "!" in str(p).splitlines()[-1 - len(p.steps[-1].candidates) - bool(p.steps[-1].note)]

def short(dvbs_capture, **kw):
    return rp.analysis.profile(rp.source.File("ci16t", dvbs_capture.path, Fs=8e6), seconds=SHORT, blind=False, **kw)

@pytest.mark.kernels
def test_progress_tells_what_is_found_and_tried(dvbs_capture):
    seen = []
    ps = short(dvbs_capture, progress=seen.append)
    kinds = [e.kind for e in seen]
    assert kinds[:2] == ["trying", "survey"] or kinds[0] == "survey"
    survey = next(e for e in seen if e.kind == "survey")
    assert survey.signals and survey.signal is None
    reads = [e for e in seen if e.kind == "read" and e.what.startswith("the capture")]
    assert reads[0].done == 1 and reads[11].done == reads[11].total == 12
    done = [e for e in seen if e.kind == "done"]
    assert sorted(map(id, (e.profile for e in done))) == sorted(map(id, ps))
    assert {"acquired", "trying"} <= set(kinds)
    assert all(e.freq is not None for e in seen if e.kind in ("acquired", "found", "done"))
    assert all(a.elapsed <= b.elapsed and a.percent <= b.percent for a, b in zip(seen, seen[1:]))
    assert seen[-1].percent == 100 and any(e.remaining is not None for e in seen)
    assert all(line and len(line) < 80 for x in [*seen, *ps] for line in str(x).split("\n"))
    assert all(p.seconds > 0 for p in ps)

@pytest.mark.kernels
def test_a_profile_only_a_fixed_rate_one_names_is_returned_named(dvbs_capture, monkeypatch):
    """The naming at the end replaces the profile: the replacement is what is returned, and said to be done"""
    ev = {"at": 1.7e6, "width": 1.35e6, "checks": {"frame": (3, 0)}}
    monkeypatch.setattr(F, "shipped", lambda *a, **kw: [("adsb/mode_s", {}, ev)])
    monkeypatch.setattr("rpps.sync.AcquireFEC.step", lambda self, y, st, meta: y) # (no code: nothing else names it)
    seen = []
    ps = short(dvbs_capture, progress=seen.append)
    assert ps and all(p.profile_name == "adsb/mode_s" for p in ps)
    assert [e.profile for e in seen if e.kind == "done"] == ps

@pytest.mark.kernels
@pytest.mark.parametrize("held", [True, False])
def test_a_cleanly_held_signal_is_not_tried_as_a_far_wider_one(held, monkeypatch):
    """_Shipped bounds the channels tried by the signal's box once a linear chain says it holds it"""
    from types import SimpleNamespace
    from rpps.analysis.signal_profile._verify import _Shipped
    asked = []
    monkeypatch.setattr(F, "shipped", lambda *a, **kw: asked.append(kw["widest"]) or [])
    look = _Shipped(rp.source.Memory(np.zeros(4096, np.complex64), Fs=8e6))
    sig = SimpleNamespace(mid=1e6, width=600e3, holds=0)
    if held:
        look.clean(sig)
    look(sig)
    assert asked == [1.2e6 if held else None]

@pytest.mark.kernels
@pytest.mark.parametrize("jobs", [1, 2])
def test_a_progress_that_raises_ends_the_run(dvbs_capture, jobs):
    """Also from inside the handlers the analysis has of its own"""
    class Stop(Exception):
        pass
    seen = []
    def progress(ev):
        seen.append(ev.kind)
        if ev.kind == "trying" and ev.signal is not None:
            raise Stop
    with pytest.raises(Stop):
        short(dvbs_capture, progress=progress, jobs=jobs)
    assert "done" not in seen

@pytest.mark.kernels
def test_blocks_are_deprecated_and_still_read(dvbs_capture):
    seen = []
    with pytest.warns(DeprecationWarning, match="seconds"):
        rp.analysis.profile(rp.source.File("ci16t", dvbs_capture.path, Fs=8e6), blocks=5, max_blocks=5, blind=False,
                            progress=seen.append)
    assert max(e.done for e in seen if e.kind == "read") == 5
    with pytest.raises(ValueError):
        rp.analysis.profile(dvbs_capture, blocks=5, seconds=1.0)

@pytest.mark.kernels
@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_jobs_profile_the_signals_in_parallel_with_the_same_result(tmp_path, monkeypatch, method):
    """Two carriers in a File: jobs=2 starts two workers (forked, or spawned as on Windows), each seeking back to where
    the profile's reading starts"""
    if method not in mp.get_all_start_methods():
        pytest.skip(f"no {method} here")
    monkeypatch.setattr(mp, "get_all_start_methods", lambda: [method])
    rng = np.random.default_rng(9)
    def carrier(sps, f, n_pk):
        ts = rng.integers(0, 256, (n_pk, 188)).astype(np.uint8)
        ts[:, 0] = 0x47
        w = rp.profile.load("dvbs/qpsk_3_4", sps=sps).tx()(rp.Data(np.unpackbits(ts.reshape(-1)).astype(bool), Fs=1e6, sps=1, flush=True))
        x = np.asarray(w.data)
        return x*np.exp(2j*np.pi*f*np.arange(len(x)))
    a, b = carrier(8, 1.7e6/8e6, 250), carrier(16, -2.1e6/8e6, 125)
    n = min(len(a), len(b))
    path = tmp_path/"two.cs16"
    capture(path, a[:n] + b[:n], 8e6, 0.0, rng)
    one = rp.analysis.profile(rp.source.File("ci16t", str(path), Fs=8e6), blind=False, seconds=60*16384/8e6)
    seen = []
    two = rp.analysis.profile(rp.source.File("ci16t", str(path), Fs=8e6), blind=False, seconds=60*16384/8e6, jobs=2, progress=seen.append)
    assert sorted(e.signal for e in seen if e.kind == "done") == sorted({e.signal for e in seen if e.kind == "acquired"})
    assert all(e.signal is not None for e in seen if e.kind == "read") # (a worker's reading says whose it is)
    assert len([e for e in seen if e.kind == "done"]) == len(two) and sum(e.kind == "survey" for e in seen) == 1
    assert [str(p) for p in one] == [str(p) for p in two] and sum(p.solved for p in two) == 2

@pytest.mark.kernels
def test_a_hint_skips_what_an_earlier_look_found(dvbs_capture):
    """The rate and the code an earlier capture of the signal found: given, the profile comes out the same"""
    fresh = lambda: rp.source.File("ci16t", dvbs_capture.path, Fs=8e6)
    pick = lambda ps: min(ps, key=lambda p: abs(p.signal.mid - 1.7e6) - p.signal.width)
    near = lambda s: {"baud": 1e6, "codes": ["k7_171_133/3_4"], "blind": False} if abs(s.mid - 1.7e6) < 2e5 else None
    plain = pick(rp.analysis.profile(fresh(), blind=False))
    hinted = pick(rp.analysis.profile(fresh(), blind=False, hint=near))
    assert hinted.solved and hinted.profile_name == plain.profile_name == "dvbs/qpsk_3_4"
    assert [s.kind for s in hinted.steps] == [s.kind for s in plain.steps]

@pytest.mark.kernels
def test_a_capture_too_short_for_the_blind_tools_says_so():
    from support.signals import shaped
    rng = np.random.default_rng(2)
    x, _ = shaped(rng, rp.symbol.load("qpsk").points, 20000, 8, esn0_db=20.0)
    p = rp.analysis.profile(rp.source.Memory(x, Fs=2e6), seconds=len(x)/2e6)[0]
    note = p.unsolved.note
    assert "the blind tools did not run" in note and "65536 needed (about 0.26 s of capture)" in note
    assert "or blind" not in note
