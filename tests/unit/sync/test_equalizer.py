"""Equalizers: CMA, LMS with training, fractionally spaced"""
import numpy as np
import pytest

import rpps as rp


def qpsk_symbols(rng, n):
    return (np.exp(1j*(np.pi/4 + np.pi/2*rng.integers(0, 4, n)))).astype(np.complex64)

# --- equalizers ---
def test_cma_opens_the_eye_through_multipath(rng):
    s = qpsk_symbols(rng, 30000)
    chan = rp.signal.channel.Multipath([1.0, 0.45, 0.25j], [0, 1, 2])
    x = rp.Data(s, sps=1) + chan + rp.signal.channel.AWGN(30, seed=1)
    ref = np.abs(x.data[100:2000])
    out = (x + rp.sync.loops.CMA(9, 0.002)).data
    # Modulus spread: before, the ISI makes |x| scatter; after, it sits near 1
    assert np.std(np.abs(out[-3000:])) < 0.5*np.std(ref)

def test_lms_with_training_converges(rng):
    s = qpsk_symbols(rng, 6000)
    x = rp.Data(s, sps=1) + rp.signal.channel.Multipath([1.0, 0.4], [0, 1])
    eq = rp.sync.loops.LMS(7, 0.02, points=[1/np.sqrt(2)*(a + 1j*b) for a in (1, -1) for b in (1, -1)])
    out = (x + eq).data
    pts = np.array([a + 1j*b for a in (1, -1) for b in (1, -1)])/np.sqrt(2)
    tail = out[-1000:]
    err = np.min(np.abs(tail[:, None] - pts[None, :]), axis=1)
    assert np.mean(err) < 0.2

def test_fractionally_spaced_equalizer_halves_the_rate(rng):
    x = rp.Data((rng.normal(size=2000) + 1j*rng.normal(size=2000)).astype(np.complex64), Fs=2e4, sps=2)
    out = x + rp.sync.loops.CMA(9, 0.001)
    assert len(out) == 1000 and out.Fs == 1e4 and out.sps == 1

def test_lms_takes_the_detected_constellation(rng):
    s = qpsk_symbols(rng, 6000)
    x = rp.Data(s, sps=1) + rp.signal.channel.Multipath([1.0, 0.4], [0, 1])
    eq = rp.sync.loops.LMS(7, 0.02) # No points: they come from the detection
    assert len(x + eq) == 0 # Nothing detected yet: nothing to decide against, nothing out
    x.stream.det = type("Det", (), {"mod": "qpsk"})()
    out = (x + eq).data
    pts = np.array([a + 1j*b for a in (1, -1) for b in (1, -1)])/np.sqrt(2)
    assert np.mean(np.min(np.abs(out[-1000:, None] - pts[None, :]), axis=1)) < 0.2

def _raised_cosine(shift, sps, span=8, beta=0.35):
    t = np.arange(-span*sps, span*sps + 1)/sps - shift/sps
    return np.sinc(t)*np.cos(np.pi*beta*t)/(1 - (2*beta*t)**2 + 1e-12)

@pytest.mark.parametrize("shift", [0.0, 1.0])
def test_block_ls_with_half_symbol_taps_takes_out_a_timing_a_symbol_spaced_one_cannot(shift):
    """The same QPSK stream with an echo, sampled twice a symbol, half a symbol off the instants (shift 1): taps at T cannot
    open the eye on the samples between the symbols; taps at T/2 (`sps=2`) do, from the same blind start"""
    rng = np.random.default_rng(3)
    N, sps = 6000, 2
    sym = np.exp(1j*(np.pi/4 + np.pi/2*rng.integers(0, 4, N)))
    p = _raised_cosine(shift, sps)
    x = np.zeros(N*sps + len(p) + 8, complex)
    for k, s in enumerate(sym):
        x[k*sps:k*sps + len(p)] += s*p
    y = x.copy()
    y[3:] += 0.4*x[:-3]
    y = y[8*sps:]
    def evm(out):
        o = np.asarray(out.data)[-2000:]
        d = np.exp(1j*(np.pi/4 + np.pi/2*np.round((np.angle(o) - np.pi/4)/(np.pi/2))))
        return float(np.sqrt(np.mean(np.abs(o - d)**2)))
    qpsk = rp.symbol.load("QPSK")
    kw = dict(taps=9, blind=True, window=0.02, min_symbols=1000)
    t1 = rp.Data(y[::sps][:N - 40].astype(np.complex64), Fs=1e5, sps=1, flush=True) + rp.sync.equalize.BlockLS(qpsk, **kw)
    t2 = rp.Data(y[:2*(N - 40)].astype(np.complex64), Fs=2e5, sps=2, flush=True) + rp.sync.equalize.BlockLS(qpsk, sps=2, **kw)
    assert len(t2.data) == len(t1.data) and t2.Fs == 1e5 and t2.sps == 1
    assert evm(t2) < 0.1
    if shift:
        assert evm(t1) > 0.3

def test_block_ls_with_half_symbol_taps_is_the_same_for_any_block_cut():
    rng = np.random.default_rng(4)
    x = (rng.normal(size=4000) + 1j*rng.normal(size=4000)).astype(np.complex64)
    qpsk = rp.symbol.load("QPSK")
    whole = np.asarray((rp.Data(x, Fs=2e5, sps=2, flush=True) + rp.sync.equalize.BlockLS(qpsk, sps=2, taps=5, min_symbols=500, blind=True)).data)
    op = rp.sync.equalize.BlockLS(qpsk, sps=2, taps=5, min_symbols=500, blind=True)
    st, parts = None, []
    for i, n in enumerate((1, 777, 1501, 1)):
        a = sum((1, 777, 1501, 1)[:i])
        last = i == 3
        d = rp.Data(x[a:a + n] if not last else x[a:], Fs=2e5, sps=2, flush=last, stream=st)
        st = d.stream
        parts.append(np.asarray((d + op).data))
    assert np.allclose(np.concatenate(parts), whole, atol=1e-5)

@pytest.mark.parametrize("name, turned", [("qpsk", False), ("32apsk", True)])
def test_blind_taps_are_turned_by_a_moment_only_when_it_shows(rng, name, turned):
    """32APSK's fourth moment is 6e-4 of its power, far under its own noise here: turned by it, the taps took a random
    phase. QPSK's puts a turned signal back"""
    op = rp.sync.equalize.BlockLS(rp.symbol.load_or_generate(name), sps=1, taps=1, blind=True)
    pts = op.points/np.sqrt(np.mean(np.abs(op.points)**2))
    angle = 0.2
    X = (pts[rng.integers(0, len(pts), 2000)]*np.exp(1j*angle)).astype(np.complex128)[:, None]
    XH = X.conj().T
    w = op._cma(X, XH, XH @ X, np.ones(1, np.complex128))
    assert np.angle(w[0]) == pytest.approx(0.0 if turned else -angle, abs=0.02)
