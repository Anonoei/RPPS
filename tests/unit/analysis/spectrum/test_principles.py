"""What the survey and the Finder must do, whatever the reading is made of: scenes of known carriers, found as a proof is
judged (a box's centre within a quarter of the carrier's width, its width half to twice), steady ones steady, bursting
ones timed, and the same boxes whatever the gain, and shifted or mirrored with the spectrum.
A change that costs one of these costs it on a real capture too."""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis.spectrum.boxes import Finder

from support.signals import psd_noise, rc

FS = 20e6
BLOCK = 32768


def _noise(rng, N):
    return psd_noise(rng, N, FS, lambda f: 1 + 0*f)


def _carrier(rng, N, c, baud, snr_db, on=None):
    """A raised-cosine carrier of `baud` at c [Hz], snr_db over the noise in its band, on where `on` (a bool per sample)"""
    y = psd_noise(rng, N, FS, lambda f: 10**(snr_db/10)*rc(f - c, baud))
    return y if on is None else y*on


def _is(box, c, baud):
    """The grade's rule: a box is the carrier (occupied width baud*1.35) when its centre is within a quarter of that width and its
    width is half to twice it"""
    w = 1.35*baud
    return abs(box.mid - c) <= w/4 and 0.5 <= box.width/w <= 2


def _closed_set(seed):
    """3 to 6 carriers 60 kHz to 1.5 MHz wide at 3 to 12 dB in-band SNR, one to a slot of the band"""
    r = np.random.default_rng(100 + seed)
    slots = np.linspace(-8e6, 8e6, int(r.integers(3, 7)))
    cars = [(c + r.uniform(-.3e6, .3e6), 10**r.uniform(np.log10(60e3), np.log10(1.5e6)), r.uniform(3, 12)) for c in slots]
    rng = np.random.default_rng(seed)
    x = _noise(rng, 1 << 20)
    for c, b, s in cars:
        x = x + _carrier(rng, len(x), c, b, s)
    return x.astype(np.complex64), cars


def _boxes_match(a, b, shift=0.0, mirror=False):
    """The Signals of two surveys are the same boxes (shifted by `shift` Hz, or mirrored), to a bin or so"""
    if len(a) != len(b):
        return False
    sign = -1 if mirror else 1
    a = sorted(((sign*s.mid + shift, s.width) for s in a))
    b = sorted(((s.mid, s.width) for s in b))
    return all(abs(m - n) <= 0.05*w + 5e3 and abs(w - v) <= 0.1*w + 5e3 for (m, w), (n, v) in zip(a, b))


# --- the survey: steady carriers -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(10))
def test_every_steady_carrier_of_a_closed_set_is_found_once_steady_and_nothing_else_is(seed):
    x, cars = _closed_set(seed)
    sv = rp.analysis.survey(x, FS, baud=False)
    used = set()
    for c, b, s in cars:
        hit = [i for i, g in enumerate(sv) if _is(g, c, b)]
        assert len(hit) == 1, f"{c/1e3:.0f} kHz, {b/1e3:.0f} kBd, {s:.1f} dB found {len(hit)} times in {[(g.mid/1e3, g.width/1e3) for g in sv]}"
        g = sv[hit[0]]
        assert not g.bursts and g.duty == 1.0, "a steady carrier is not bursts"
        assert abs(g.snr - s) < 2.0, "its SNR is its in-band SNR"
        used.add(hit[0])
    assert len(sv) == len(used), "no box but the carriers'"


def test_noise_alone_has_no_box_over_many_draws():
    boxes = sum(len(rp.analysis.survey(_noise(np.random.default_rng(s), 1 << 19).astype(np.complex64), FS, baud=False)) for s in range(20))
    assert boxes <= 1


@pytest.mark.parametrize("how", ["gain", "shift", "mirror", "reverse"])
def test_the_boxes_move_with_the_centre_and_mirror_with_the_side_and_do_not_depend_on_gain(how):
    x, _ = _closed_set(3)
    ref = rp.analysis.survey(x, FS, baud=False)
    shift = 0.0
    if how == "gain":
        y = x*np.float32(37.0)
    elif how == "shift":
        shift = 1e6
        y = (x*np.exp(2j*np.pi*shift*np.arange(len(x))/FS)).astype(np.complex64)
    elif how == "mirror":
        y = np.conj(x)
    else:
        y = x[::-1].copy()
    other = rp.analysis.survey(y, FS, baud=False)
    # (the power spectrum of samples in reverse is the mirror of the original's)
    assert _boxes_match(ref, other, shift=shift, mirror=how in ("mirror", "reverse"))


# --- the survey: bursts -------------------------------------------------------------------------------------------------

def _tdma(seed):
    """One steady carrier and three that are on for 8 to 60% of the time, in periods of 2 to 10 ms, 8 to 16 dB"""
    N = 1 << 21
    r = np.random.default_rng(seed)
    x = _noise(r, N)
    t = np.arange(N)
    truth = []
    for i, c in enumerate((-6e6, -2e6, 2e6, 6e6)):
        b, s = 10**r.uniform(np.log10(80e3), np.log10(800e3)), r.uniform(8, 16)
        if i == 0:
            on, duty = np.ones(N, bool), 1.0
        else:
            period, duty = int(r.uniform(2e-3, 10e-3)*FS), r.uniform(.08, .6)
            on = ((t + int(r.uniform(0, period))) % period) < duty*period
        x = x + _carrier(r, N, c, b, s, on)
        truth.append((c, b, on, duty))
    return x.astype(np.complex64), truth


def _on_mask(g, T, n=2000):
    m = np.zeros(n, bool)
    for a, b in g.bursts:
        m[int(a/T*n):max(int(a/T*n) + 1, int(np.ceil(b/T*n)))] = True
    return m


@pytest.mark.parametrize("seed", range(4))
def test_bursting_carriers_are_found_marked_as_bursts_and_timed_and_a_steady_one_is_not(seed):
    x, truth = _tdma(seed)
    N = len(x)
    sv = rp.analysis.survey(x, FS, baud=False)
    ious = []
    for c, b, on, duty in truth:
        g = next((g for g in sv if _is(g, c, b)), None)
        assert g is not None, f"{c/1e3:.0f} kHz at duty {duty:.2f} is found"
        if duty == 1.0:
            assert not g.bursts, "a steady carrier is not bursts"
            continue
        assert g.bursts, f"{c/1e3:.0f} kHz at duty {duty:.2f} is marked as bursts"
        truth_on = np.interp(np.linspace(0, N - 1, 2000), np.arange(N), on.astype(float)) > .5
        got = _on_mask(g, N/FS)
        ious.append((truth_on & got).sum()/(truth_on | got).sum())
    # (a burst under about two frames over a narrow box is timed by those frames: its on-time comes out wider, IoU about 0.4)
    assert min(ious) > 0.3 and np.median(ious) > 0.8, ious


# --- the Finder: steady carriers ---------------------------------------------------------------------------------------

def _stream_scene(seed=5, N=1 << 20):
    r = np.random.default_rng(seed)
    cars = [(-5e6, 1e6, 12), (-1e6, 400e3, 9), (3e6, 300e3, 8)]
    x = _noise(r, N)
    for c, b, s in cars:
        x = x + _carrier(r, N, c, b, s)
    return x.astype(np.complex64), cars


def _steps(f, x):
    for k in range(0, len(x), BLOCK):
        sv = f.step(x[k:k + BLOCK])
        if sv is not None:
            yield k + BLOCK, sv


def test_the_finder_holds_every_steady_carrier_step_after_step_with_its_id_and_box():
    x, cars = _stream_scene()
    f = Finder(FS, nfft=1024, frames=64, hold=0)
    ids, centres, steps = {}, {}, 0
    for end, sv in _steps(f, x):
        if end < 4*BLOCK:
            continue
        steps += 1
        assert len(sv) == len(cars), [(g.mid, g.width) for g in sv]
        for c, b, s in cars:
            g = next(g for g in sv if _is(g, c, b))
            assert not g.bursts and not g.stale
            assert ids.setdefault(c, g.id) == g.id, "each keeps its id"
            centres.setdefault(c, []).append((g.mid, g.width))
    assert steps > 20
    for c, v in centres.items():
        m, w = np.array(v).T
        assert np.ptp(m) < 0.15*np.median(w) and np.ptp(w) < 0.3*np.median(w), "a steady box does not wander"


def test_the_finder_makes_no_box_of_noise_over_many_steps():
    f = Finder(FS, nfft=1024, frames=64, hold=0)
    n = sum(len(sv) for _, sv in _steps(f, _noise(np.random.default_rng(1), 1 << 20).astype(np.complex64)))
    assert n == 0


def test_a_reset_finder_is_a_new_one():
    x, _ = _stream_scene()
    a, b = Finder(FS, nfft=1024, frames=64), Finder(FS, nfft=1024, frames=64)
    for _ in _steps(a, x[:1 << 18]):
        pass
    a.reset()
    ra = [[(round(g.lo), round(g.hi), g.id) for g in sv] for _, sv in _steps(a, x)]
    rb = [[(round(g.lo), round(g.hi), g.id) for g in sv] for _, sv in _steps(b, x)]
    assert ra == rb


# --- the Finder: active and inactive, and bursts ---------------------------------------------------------------------

def _on_off(N=1 << 20, ms=20.0):
    r = np.random.default_rng(7)
    on = ((np.arange(N)//int(ms*1e-3*FS)) % 2) == 0
    return (_noise(r, N) + _carrier(r, N, 2e6, 300e3, 12, on)).astype(np.complex64), on


def _row(f, x, on, c=2e6):
    out = []
    for end, sv in _steps(f, x):
        g = [g for g in sv if abs(g.mid - c) < 1e5]
        out.append((end, bool(on[end - 1]), g[0] if g else None))
    return out


def test_a_carrier_that_goes_off_is_held_stale_for_its_hold_and_back_with_its_id():
    x, on = _on_off()
    window = 64*512/FS # (the frames held: what a carrier that went off is still in)
    rows = _row(Finder(FS, nfft=1024, frames=64, hold=-1), x, on)
    first = next(g for _, _, g in rows if g is not None).id
    for end, is_on, g in rows:
        t = end/FS
        since = t - (int(t/20e-3))*20e-3 # (into this half-period)
        if is_on and since > 2*window and t > 5e-3:
            assert g is not None and not g.stale and g.id == first, "on: active, and the same one"
        if not is_on and since > 2*window and t > 25e-3:
            assert g is not None and g.stale and g.id == first, "off: kept, stale"
    seen = [g.seen for _, _, g in rows if g is not None]
    assert seen == sorted(seen)


def test_with_no_hold_a_carrier_gone_is_gone_and_one_back_is_found_again():
    x, on = _on_off()
    rows = _row(Finder(FS, nfft=1024, frames=64, hold=0), x, on)
    window = 64*512/FS
    gone = [g for end, is_on, g in rows if not is_on and 20e-3 < end/FS % 40e-3 - 20e-3 + 20e-3 and (end/FS) % 40e-3 > 20e-3 + 2*window]
    assert gone and all(g is None for g in gone)
    back = [g for end, is_on, g in rows if is_on and end/FS > 45e-3 and (end/FS) % 40e-3 > 2*window]
    assert back and all(g is not None and not g.stale for g in back)


@pytest.mark.parametrize("duty,per", [(0.25, 0.4e-3), (0.5, 0.4e-3)])
def test_a_carrier_on_part_of_every_few_frames_is_bursts_with_about_its_duty_and_a_steady_one_beside_it_is_not(duty, per):
    N = 1 << 20
    r = np.random.default_rng(3)
    P = int(per*FS)
    on = (np.arange(N) % P) < duty*P
    x = (_noise(r, N) + _carrier(r, N, 2e6, 400e3, 13, on) + _carrier(r, N, -4e6, 500e3, 12)).astype(np.complex64)
    n = 0
    for end, sv in _steps(Finder(FS, nfft=1024, frames=64, hold=0), x):
        if end < 4*BLOCK:
            continue
        n += 1
        b = next(g for g in sv if abs(g.mid - 2e6) < 1e5)
        s = next(g for g in sv if abs(g.mid + 4e6) < 1e5)
        assert b.bursts and abs(b.duty - duty) < 0.12 + 0.3*duty, (b.duty, duty)
        assert not s.bursts
    assert n > 20
