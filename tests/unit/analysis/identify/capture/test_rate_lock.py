"""rp.analysis.identify.signals: the rate and constellation lock, and the retries"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis.identify import capture as SP
from support.captures import SHORT


@pytest.mark.kernels
def test_a_signal_short_of_symbols_reads_on(dvbs_capture):
    """12 blocks hold ~25k of the carrier's symbols, too few to settle the chain and name its profile there. Allowed to
    read on, the chain keeps going until it is decided (and only it: the profile is the full one)"""
    pick = lambda ps: min(ps, key=lambda p: abs(p.signal.mid - 1.7e6) - p.signal.width)
    fresh = lambda: rp.source.File("ci16", dvbs_capture.path, Fs=8e6) # (a File reads on from where it stopped)
    short = pick(rp.analysis.identify.signals(fresh(), seconds=SHORT, max_seconds=SHORT, blind=False))
    assert not short.solved
    full = pick(rp.analysis.identify.signals(fresh(), seconds=SHORT, blind=False))
    assert full.solved and full.profile_name == "dvbs/qpsk_3_4" and "rs/204_188" in str(full)

def test_a_weak_code_does_not_confirm_a_doubtful_rate():
    from rpps.analysis.identify import CodeDetection
    weak = CodeDetection(found=True, kind="conv", name="k3_5_7/1_2", mismatch=0.041, baseline=0.139)
    strong = CodeDetection(found=True, kind="conv", name="k7_133_171/3_4", mismatch=0.0009, baseline=0.051)
    framed = CodeDetection(found=True, kind="conv", name="k7_133_171/3_4", mismatch=0.02, baseline=0.051)
    framed.profile_name = "dvbs/qpsk_3_4"
    assert not SP._strong(weak) and SP._strong(strong) and SP._strong(framed)

def test_symbols_far_noisier_than_the_band_make_the_fit_doubtful():
    from rpps.sync import Detection
    sig = rp.analysis.Signal(0.0, 1.2e6, 0.0, 1.0, snr=20.0)
    locked = Detection(baud=1e6, esn0=20.5)
    lost = Detection(baud=1e6, esn0=2.0) # A 20 dB band whose symbols measure 2 dB: not on this constellation
    want, gap = SP.esn0_gap(sig, locked)
    assert abs(want - (20 + 10*np.log10(1.2))) < 1e-9 # The band's SNR at this rate
    assert abs(gap - (want - 20.5)) < 1e-9 and gap < rp.analysis.settings.measures.ESN0_GAP
    assert SP.esn0_gap(sig, lost)[1] > rp.analysis.settings.measures.ESN0_GAP
    assert SP.esn0_gap(rp.analysis.Signal(0.0, 1.2e6, 0.0, 1.0), lost) == (None, None) # No band SNR: nothing to compare

def test_detection_keeps_the_rate_line_it_came_from():
    rng = np.random.default_rng(2)
    q = rp.symbol.load("qpsk")
    x = np.zeros(8*4000, complex)
    x[::8] = q.points[rng.integers(0, 4, 4000)]
    x = np.convolve(x, rp.signal.filters.rrc_pulse((np.arange(-64, 65))/8, 0.35), mode="same")
    det = rp.sync.detect(x.astype(np.complex64), 8e6)
    assert det.line > 5 # A clean signal's rate line stands far above the floor
    noise = (rng.standard_normal(32000) + 1j*rng.standard_normal(32000)).astype(np.complex64)
    assert rp.sync.detect(noise, 8e6).line < 5

def test_a_good_lock_no_code_fits_is_read_again():
    """The retries a lock with no code gets (rpps._effort "retries"): the search's runner-up constellation, then twice
    and half the rate, within the channel; none for a doubtful lock, a found code or a name"""
    from types import SimpleNamespace as N

    from rpps.analysis.identify.capture._chain import _Chain
    from rpps.analysis.identify.capture._result import SignalID
    det = N(baud=1e6, scores={"qpsk": 0.4, "8psk": 0.1, "bpsk": -1.0})
    ch = _Chain.__new__(_Chain)
    ch.dead, ch.sig, ch.ch = False, N(width=1.35e6), N(Fs=8e6)
    ch.stream = N(det=det, est={"fec": N(found=False, complete=True)})
    p = SignalID("s", ch.sig)
    p.add("acquire", "QPSK at 1 MBd")
    assert ch.retries(p, 4) == [(1e6, ["8psk"]), (5e5, None)] # (twice the rate: wider than the box)
    ch.sig.width = 2.7e6 # (a box twice the rate's: locked at half its rate, maybe)
    assert ch.retries(p, 4) == [(1e6, ["8psk"]), (2e6, None), (5e5, None)]
    assert ch.retries(p, 2) == [(1e6, ["8psk"]), (2e6, None)] and ch.retries(p, 0) == []
    p.steps[0].note = "fit doubtful: ..."
    assert ch.retries(p, 4) == []

@pytest.mark.kernels
def test_a_retry_at_another_rate_replaces_a_reading_that_found_no_code(dvbs_capture, monkeypatch):
    """The first reading at half the rate (a hint) finds no code; read again at twice it, the code and the profile are
    found, and the profile says it was a retry"""
    from rpps.analysis.identify.capture._chain import _Chain
    monkeypatch.setattr(_Chain, "retries", lambda self, p, n: [(2*5e5, None)]
                        if self.stream.det is not None and not p.profile_name and abs(self.stream.det.baud - 5e5) < 5e3 else [])
    monkeypatch.setattr(_Chain, "cyclic_rate", lambda self, p: None) # (the retry alone: no second pass at the cyclic rate)
    fresh = lambda: rp.source.File("ci16", dvbs_capture.path, Fs=8e6)
    half = lambda s: {"baud": 5e5, "blind": False} if abs(s.mid - 1.7e6) < 2e5 else None
    p = min(rp.analysis.identify.signals(fresh(), blind=False, hint=half), key=lambda p: abs(p.signal.mid - 1.7e6) - p.signal.width)
    assert p.profile_name == "dvbs/qpsk_3_4" and p.steps[1].kind == "retry" and "1000 kBd (2" in p.steps[1].what

def test_a_chain_that_never_ran_has_no_retries():
    """A chain whose channel failed (dead, no stream): nothing to read again, and no error"""
    from types import SimpleNamespace as N

    from rpps.analysis.identify.capture._chain import _Chain
    from rpps.analysis.identify.capture._result import SignalID
    ch = _Chain.__new__(_Chain)
    ch.dead, ch.sig = True, N(width=1e3)
    assert ch.retries(SignalID("s", ch.sig), 4) == []
