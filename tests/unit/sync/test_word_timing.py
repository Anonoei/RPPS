"""Timing and segment alignment from a periodic word (rp.sync.time.WordTiming), and frames of a layout found and
equalized to real levels (rp.sync.equalize.FrameLS)"""
import numpy as np
import pytest

import rpps as rp

R, P = 1e6, 200
WORD = [5, -5, -5, 5]

def stream(x, op, cut, **kw):
    st, out = None, []
    for i in range(0, max(len(x), 1), cut):
        d = rp.Data(x[i:i + cut], flush=i + cut >= len(x), stream=st, **kw)
        st = d.stream
        out.append((d + op).data)
    return np.concatenate(out), st

@pytest.mark.parametrize("ppm,snr", [(0.0, 30), (60.0, 18), (-40.0, 14)])
def test_word_timing_follows_a_clock_and_aligns_segments(rng, ppm, snr):
    segs = 900
    a = 2.0*rng.integers(0, 8, (segs, P)) - 7
    a[:, :4] = WORD
    a = a.reshape(-1)
    x = (rp.Data(a.astype(np.complex64), Fs=R, sps=1, flush=True) + rp.wave.VSB(2) + rp.sync.ToneLock(-0.25, unit="baud", ki=0, kp=0)
         + rp.wave.VSBMatched()).data
    at = np.arange(13*P + 7.3, len(x) - 20, 1 + ppm*1e-6) # starts part way through a segment, its own clock
    y = rp.math.interp.interpolate(x, at).astype(np.complex64)
    y += (np.sqrt(10.5/10**(snr/10))*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64)
    y = np.concatenate((0.3*(rng.standard_normal(40000) + 0j), y)).astype(np.complex64) # noise before it starts
    op = rp.sync.time.WordTiming(WORD, P, window=32)
    out, st = stream(y, op, len(y), Fs=2*R, sps=2)
    cut, _ = stream(y, op, 13001, Fs=2*R, sps=2)
    assert len(out) == len(cut) and np.allclose(out, cut, atol=1e-3)
    est = st.est["timing"]
    assert est["locks"] == 1 and abs(est["ppm"] - ppm) < 8
    heads = out[:len(out)//P*P].real.reshape(-1, P)[40:, :4]
    assert np.mean(np.sign(heads) == np.sign(WORD)) > 0.97

def layout():
    rng = np.random.default_rng(5)
    pn = [5.0 if b else -5.0 for b in rng.integers(0, 2, 120)]
    runs = lambda sense: [{"at": 0, "values": WORD}, {"at": 4, "values": [sense*v for v in pn]},
                          {"at": 124, "n": 76, "value": 1}, {"at": P, "values": WORD, "every": P, "count": 20}]
    return rp.symbol.load_layout({"data": 20*(P - 4), "frames": [{"runs": runs(1)}, {"runs": runs(-1)}]})

def test_frames_are_found_and_equalized(rng):
    L = layout()
    levels = np.arange(-7, 8, 2.0)
    data = rng.choice(levels, 14*L.data)
    tx = rp.symbol.Pilots(L, repeat=True)
    a = (rp.Data(data.astype(np.complex64), sps=1, flush=True)*tx).data.real
    assert len(a) == 14*L.frame(0).total
    # a complex channel and a pilot's constant; the stream starts in the second kind of frame
    h = np.array([0.05j, 1.0, 0.3 - 0.25j, 0, -0.12j])
    z = np.convolve(a + 1.25, h)[L.frame(0).total*1 + 57:]
    z = (z + 0.25*(rng.standard_normal(len(z)) + 1j*rng.standard_normal(len(z)))).astype(np.complex64)
    op = rp.sync.equalize.FrameLS(L, levels, taps=24, pre=8, train=1000, ignore=[[124, 76]])
    out, st = stream(z, op, len(z), Fs=1e6, sps=1)
    cut, _ = stream(z, op, 977, Fs=1e6, sps=1)
    F = L.frame(0).total
    assert len(out) % F == 0 and len(out) >= 10*F and np.allclose(out, cut, atol=1e-3)
    got = (rp.Data(out.astype(np.complex64), sps=1, flush=True)/rp.symbol.Pilots(L, repeat=True)).data.real
    # frames come out from the first of the layout's cycle: here the transmission's third
    want = data[2*L.data:][:len(got)]
    sliced = levels[np.argmin(np.abs(got[:, None] - levels[None, :]), axis=1)]
    assert np.mean(sliced != want) < 0.01
    assert st.est["equalizer"]["snr"] > 18 and st.est["equalizer"]["lost"] == 0

def test_frame_equalizer_refuses_what_it_cannot_find():
    with pytest.raises(ValueError):
        rp.sync.equalize.FrameLS(rp.symbol.load_layout({"data": 10, "runs": [{"at": 0, "n": 4, "value": 1}]}), [-1, 1])
