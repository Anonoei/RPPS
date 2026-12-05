"""The fewest symbols a search decides on is one number: the first window AcquireFEC holds is it, the blind tools ask for it (a profile
that verifies on fewer does not), and the scans look no further than it"""
import numpy as np

import rpps as rp
from rpps.analysis import settings as A
from rpps.analysis.identify.capture import _framed
from rpps.sync import settings as S


def test_the_first_window_is_the_minimum():
    from types import SimpleNamespace
    assert S.acquire_fec.WINDOW == A.streams.MIN_SYMBOLS
    assert A.streams.CONV_SYMBOLS <= A.streams.MIN_SYMBOLS # (the first window holds all the scans look at: it can be conclusive)
    acq = rp.sync.AcquireFEC()
    det = SimpleNamespace(baud=1e6, mod="qpsk", cfo=0.0)
    first = acq._first_window(det)
    assert acq.window is None and first >= A.streams.MIN_SYMBOLS # (the shipped profiles ask DVB-S2's 66564: no cap of 65536 on it)
    assert first <= acq.max_wait - acq.skip # (one that asks more than the stage holds, DVB-SH's TDM, is not counted)
    assert rp.sync.AcquireFEC(window=1000).window == 1000 # (a caller's own is its own)


def test_the_blind_tools_do_not_run_on_fewer(monkeypatch):
    from rpps.analysis import identify
    from rpps.analysis.identify import _core
    called = []
    monkeypatch.setattr(_core, "_blind_tiers", lambda *a, **k: called.append(1) or a[0])
    rng = np.random.default_rng(0)
    def noise(n):
        return (rng.choice([-1.0, 1.0], n) + 1j*rng.choice([-1.0, 1.0], n)).astype(np.complex64)
    identify.symbols(noise(A.streams.MIN_SYMBOLS - 1), "qpsk", blind=True)
    assert not called
    identify.symbols(noise(A.streams.MIN_SYMBOLS), "qpsk", blind=True)
    assert called


def test_a_profile_that_verifies_on_fewer_is_not_held_to_the_minimum():
    det = type("D", (), {"cfo": 0.0, "baud": 1e6, "drift": None})()
    assert _framed._symbols(np.ones(6000 + 30000, np.complex64), det) is not None
    assert _framed._symbols(np.ones(6000 + 30000, np.complex64), det, least=A.streams.MIN_SYMBOLS) is None


def test_block_codes_longer_than_a_window_can_hold_are_not_built():
    from rpps.analysis.identify import _scans
    short = _scans.config_blocks(300)
    names = {c[2] for c in short}
    assert short and not any(n.startswith("ldpc/dvbs2") for n in names) # (16200 and 64800 bits: 50 words of them are not in a window)
    everything = _scans.config_blocks()
    assert len(everything) > len(short) and any(c[2].startswith("ldpc/dvbs2") for c in everything)
    assert max(n for _, _, _, n, _, _ in everything) >= 16200


def test_a_kept_demap_is_the_demap():
    from rpps.analysis.identify import _streams, _window
    rng = np.random.default_rng(3)
    y = (rng.choice([-1.0, 1.0], 20000) + 1j*rng.choice([-1.0, 1.0], 20000)).astype(np.complex64)
    _window.forget()
    first = _streams.bit_streams(y, "qpsk")
    again = _streams.bit_streams(y, "qpsk")
    one = _streams.bit_streams(y, "qpsk", keys=[("abs", 2)])
    assert first.keys() == again.keys() and all(np.array_equal(first[k], again[k]) for k in first)
    assert np.array_equal(one[("abs", 2)], first[("abs", 2)])
    other = _streams.bit_streams(y[::-1].copy(), "qpsk")
    assert not np.array_equal(other[("abs", 0)], first[("abs", 0)]) # (other symbols: not the kept ones)
