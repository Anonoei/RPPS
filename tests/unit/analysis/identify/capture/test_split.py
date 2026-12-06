"""rp.analysis.identify.signals: which carriers of a box are profiled"""
import numpy as np
import pytest

import rpps as rp

@pytest.mark.slow
@pytest.mark.kernels
def test_a_box_holding_two_carriers_is_split_at_the_cyclic_rate():
    """Two DVB-S carriers side by side, given as one survey box: no lock on the box, the cyclic spectrum's 1 MBd needs
    well under its width, so each carrier in it is profiled at that rate"""
    import copy
    rng = np.random.default_rng(12)
    def carrier(f, n_pk=400):
        ts = rng.integers(0, 256, (n_pk, 188)).astype(np.uint8)
        ts[:, 0] = 0x47
        w = rp.profile.load("dvbs/qpsk_3_4", sps=8).tx()(rp.Data(np.unpackbits(ts.reshape(-1)).astype(bool), Fs=1e6, sps=1, flush=True))
        x = np.asarray(w.data)
        return x*np.exp(2j*np.pi*f/8e6*np.arange(len(x)))
    a, b = carrier(-0.75e6), carrier(0.75e6)
    n = min(len(a), len(b))
    y = (a[:n] + b[:n] + 0.03*(rng.standard_normal(n) + 1j*rng.standard_normal(n))).astype(np.complex64)
    src = rp.source.Memory(y, Fs=8e6)
    sv = list(rp.analysis.survey(src))
    box = copy.copy(sv[0])
    box.mid, box.width = 0.0, 2.9e6
    box.lo, box.hi = -1.45e6, 1.45e6
    ps = rp.analysis.identify.signals(src, signals=[box], survey=sv + [box], blind=False)
    solved = [p for p in ps if p.solved and p.profile_name == "dvbs/qpsk_3_4"]
    assert len(solved) == 2 and all("." in p.name.split(":")[0] for p in solved)
    assert all(abs(abs(p.signal.mid) - 0.75e6) < 30e3 for p in solved) and sorted(np.sign(p.signal.mid) for p in solved) == [-1, 1]

@pytest.mark.kernels
def test_a_box_wider_than_its_one_carrier_is_narrowed_to_it():
    """One DVB-S carrier off centre in a survey box twice its width: profiled on the carrier, not the box"""
    import copy
    rng = np.random.default_rng(5)
    ts = rng.integers(0, 256, (400, 188)).astype(np.uint8)
    ts[:, 0] = 0x47
    w = rp.profile.load("dvbs/qpsk_3_4", sps=8).tx()(rp.Data(np.unpackbits(ts.reshape(-1)).astype(bool), Fs=1e6, sps=1, flush=True))
    x = np.asarray(w.data)
    x = x*np.exp(2j*np.pi*0.6e6/8e6*np.arange(len(x)))
    y = (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    src = rp.source.Memory(y, Fs=8e6)
    sv = list(rp.analysis.survey(src))
    box = copy.copy(sv[0])
    box.mid, box.width = 0.0, 2.9e6
    box.lo, box.hi = -1.45e6, 1.45e6
    ps = rp.analysis.identify.signals(src, signals=[box], survey=sv + [box], blind=False)
    assert len(ps) == 1 and ps[0].solved and ps[0].profile_name == "dvbs/qpsk_3_4", ps
    assert round(ps[0].signal.mid/1e5) == 6

@pytest.mark.kernels
def test_carriers_a_notch_separates_are_each_profiled():
    """Three QPSK carriers at 400 kBd, 520 kHz apart, given as one survey box: a fine spectrum of the box's own samples
    shows the notches between them, and each is profiled on its own, every one listed"""
    import copy
    rng = np.random.default_rng(21)
    Fs, sps = 8e6, 20
    shape = rp.wave.Shape(sps, rp.signal.filters.load("pulse/rrc/0p25"))
    q = rp.symbol.load("qpsk")
    n_sym = 40000
    y = np.zeros(n_sym*sps, np.complex64)
    for f in (-520e3, 0.0, 520e3):
        s = q.modulate(rng.integers(0, 2, 2*n_sym).astype(np.uint8)).astype(np.complex64)
        w = np.asarray((rp.Data(s, Fs=Fs/sps, sps=1) + shape).data)[:len(y)]
        y[:len(w)] += w*np.exp(2j*np.pi*f/Fs*np.arange(len(w)))
    y = (y + 0.02*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64)
    src = rp.source.Memory(y, Fs=Fs)
    sv = list(rp.analysis.survey(src))
    box = copy.copy(sv[0])
    box.mid, box.width = 0.0, 1.55e6
    box.lo, box.hi = -0.775e6, 0.775e6
    ps = rp.analysis.identify.signals(src, signals=[box], survey=sv + [box], blind=False)
    mids = sorted(round(p.signal.mid/1e4) for p in ps)
    assert len(ps) == 3 and mids == [-52, 0, 52], [(p.name, p.signal.mid) for p in ps]
    assert all(any(s.kind == "split" and "notches" in s.what for s in p.steps) for p in ps)

def _carriers(levels, spacing, snr_db, n_sym=40000, seed=21, Fs=8e6, sps=20):
    """QPSK carriers at 400 kBd, `spacing` apart around 0 Hz, each at its level (amplitude), the strongest's spectrum
    `snr_db` over the noise's"""
    rng = np.random.default_rng(seed)
    shape = rp.wave.Shape(sps, rp.signal.filters.load("pulse/rrc/0p25"))
    q = rp.symbol.load("qpsk")
    y = np.zeros(n_sym*sps, np.complex64)
    for i, a in enumerate(levels):
        f = (i - (len(levels) - 1)/2)*spacing
        s = q.modulate(rng.integers(0, 2, 2*n_sym).astype(np.uint8)).astype(np.complex64)
        w = np.asarray((rp.Data(s, Fs=Fs/sps, sps=1) + shape).data)[:len(y)]
        y[:len(w)] += a*w*np.exp(2j*np.pi*f/Fs*np.arange(len(w)))
    top = np.mean(np.abs(y)**2)/sum(a**2 for a in levels)*max(levels)**2 # (the strongest's power, over 400 kHz)
    sigma = np.sqrt(top*(Fs/400e3)/10**(snr_db/10)/2)
    y = (y + sigma*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64)
    return rp.source.Memory(y, Fs=Fs)

@pytest.mark.slow
def test_carriers_at_different_levels_are_cut_only_at_their_notches():
    """Three carriers, two of them 6 dB under the first, in one box: cut at the two notches between them, not where the
    weaker ones' tops ripple across a level set by the strongest"""
    import copy
    src = _carriers([1.0, 0.5, 0.5], 600e3, 30)
    sv = list(rp.analysis.survey(src))
    box = copy.copy(sv[0])
    box.mid, box.width = 0.0, 1.75e6
    box.lo, box.hi = -0.875e6, 0.875e6
    ps = rp.analysis.identify.signals(src, signals=[box], survey=sv + [box], blind=False)
    mids = sorted(round(p.signal.mid/1e4) for p in ps)
    assert len(ps) == 3 and mids == [-60, 0, 60], [(p.name, p.signal.mid, p.signal.width) for p in ps]

@pytest.mark.slow
def test_a_neighbours_slope_at_the_box_edge_is_no_carrier():
    """Five carriers 520 kHz apart, the box over the middle three with its edges on the outer two's rising slopes: the
    slopes, cut off by valleys, are no carriers (a piece whose top is its edge bin was once a channel of no width)"""
    import copy
    src = _carriers([1.0]*5, 520e3, 25)
    sv = list(rp.analysis.survey(src))
    box = copy.copy(sv[0])
    box.mid, box.width = 0.0, 1.7e6
    box.lo, box.hi = -0.85e6, 0.85e6
    ps = rp.analysis.identify.signals(src, signals=[box], survey=sv + [box], blind=False)
    assert sorted(round(p.signal.mid/1e4) for p in ps) == [-52, 0, 52], [(p.name, p.signal.width) for p in ps]

def test_a_weak_carrier_between_neighbours_is_fitted_above_the_floor():
    """A carrier 7 dB over the noise between two like it 520 kHz away, its box narrow and off to one side: the fit
    stops halfway down to the floor, where the neighbours' gaps are, instead of walking through the noise into them"""
    import copy
    from rpps.analysis.spectrum.boxes import refit_boxes
    src = _carriers([1.0, 1.0, 1.0], 520e3, 7, seed=4)
    sv = list(rp.analysis.survey(src))
    box = copy.copy(sv[0])
    box.mid, box.width = 60e3, 330e3
    box.lo, box.hi = box.mid - box.width/2, box.mid + box.width/2
    r = refit_boxes(src, [box])[0]
    assert r.refit and 350e3 < r.width < 550e3 and abs(r.mid) < 30e3, (r.mid, r.width)

@pytest.mark.kernels
def test_a_box_off_its_signal_is_fitted_to_it():
    """A survey box twice as wide as its DVB-S carrier and off to one side: the box is fitted to the carrier in a fine
    spectrum of the capture before the chain is built, and the profile says it was"""
    import copy
    rng = np.random.default_rng(8)
    ts = rng.integers(0, 256, (400, 188)).astype(np.uint8)
    ts[:, 0] = 0x47
    w = rp.profile.load("dvbs/qpsk_3_4", sps=8).tx()(rp.Data(np.unpackbits(ts.reshape(-1)).astype(bool), Fs=1e6, sps=1, flush=True))
    x = np.asarray(w.data)
    x = x*np.exp(2j*np.pi*1.0e6/8e6*np.arange(len(x)))
    y = (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    src = rp.source.Memory(y, Fs=8e6)
    sv = list(rp.analysis.survey(src))
    box = copy.copy(sv[0])
    box.mid, box.width = 0.6e6, 2.2e6
    box.lo, box.hi = box.mid - box.width/2, box.mid + box.width/2
    p = rp.analysis.identify.signals(src, signals=[box], survey=sv + [box], blind=False)[0]
    assert p.solved and p.profile_name == "dvbs/qpsk_3_4", p
    assert abs(p.signal.mid - 1.0e6) < 50e3 and 1.0e6 < p.signal.width < 1.6e6
    assert any(s.kind == "box" for s in p.steps)

@pytest.mark.kernels
def test_a_clean_lock_is_not_cut_at_notches_its_data_makes(tmp_path, monkeypatch):
    """Repeating data leaves notches in a carrier's spectrum: pieces of it that lock no better do not replace it"""
    import copy
    from support.signals import shaped
    from rpps.analysis.identify.capture import _reading
    rng = np.random.default_rng(1)
    x, _ = shaped(rng, rp.symbol.load("qpsk").points, 40000, 8, esn0_db=30.0)
    def halves(sig, *a, **kw):
        if sig.width < 100e3:
            return []
        out = []
        for side in (-1, 1):
            s = copy.copy(sig)
            s.mid, s.width = sig.mid + side*sig.width/4, sig.width/2.5
            s.lo, s.hi = s.mid - s.width/2, s.mid + s.width/2
            out.append(s)
        return out
    monkeypatch.setattr(_reading, "carriers_in", halves)
    ps = rp.analysis.identify.signals(rp.source.Memory(x, Fs=2e6), blind=False, seconds=len(x)/2e6)
    assert len(ps) == 1 and not any(s.kind == "split" for s in ps[0].steps)
    assert abs(ps[0].det.baud - 250e3) < 100
