"""rp.sync.PatternTrack: a spreading code found, then its delay and frequency followed"""
import numpy as np
import pytest

import rpps as rp

FS = 2.046e6
L1 = 1575.42e6

def gps(bits, prn, cn0, doppler, delay, seed=0, gap=None):
    """A C/A signal at two samples a chip: 20 code periods a bit, the code rate following the Doppler"""
    rng = np.random.default_rng(seed)
    code = rp.sequence.load("gps_ca", prn=prn)[0]
    n = np.arange(int(len(bits)*0.02*FS + delay))
    chips = (n - delay)*(1 + doppler/L1)/FS*1.023e6
    bit = np.floor(chips/20460).astype(np.int64)
    sym = np.where((bit >= 0) & (bit < len(bits)), (1.0 - 2.0*bits)[np.clip(bit, 0, len(bits) - 1)], 1.0)
    x = code[np.floor(chips).astype(np.int64) % 1023]*sym*np.exp(1j*(2*np.pi*doppler*n/FS + 0.4))
    if gap is not None:
        x[gap[0]:gap[1]] = 0
    sigma = np.sqrt(FS/10**(cn0/10)/2)
    return (x + sigma*(rng.standard_normal(len(n)) + 1j*rng.standard_normal(len(n)))).astype(np.complex64)

def track(x, prn=7, cuts=None, **kw):
    stage = rp.sync.PatternTrack(rp.sequence.load("pattern/gps_l1ca", prn=prn), freq=6000, carrier=L1, sps=20, **kw)
    sizes = [len(x)]
    if cuts is not None:
        rng, sizes = np.random.default_rng(cuts), []
        while sum(sizes) < len(x):
            sizes.append(min(int(rng.choice([0, 1, 3000, 65536, 300000])), len(x) - sum(sizes)))
    st, i, out = None, 0, []
    for k, n in enumerate(sizes):
        d = rp.Data(x[i:i + n], Fs=FS, sps=2, stream=st, flush=k == len(sizes) - 1)
        st, i = d.stream, i + n
        o = d + stage
        out.append(o)
    return out, st

def wrong_bits(y, bits):
    """The share of bit changes wrong among the prompts, a bit 20 periods from the first (the sign unknown)"""
    z = y[:len(y)//20*20].reshape(-1, 20).sum(axis=1)
    got = np.real(z[1:]*np.conj(z[:-1])) < 0
    want = (bits[1:] ^ bits[:-1]).astype(bool)
    return np.mean(got[20:len(want)] != want[20:len(got)])

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_prompts_carry_the_bits(seed):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, 80)
    doppler, delay = rng.uniform(-5000, 5000), rng.uniform(100, 1900)
    out, st = track(gps(bits, 7, 42, doppler, delay, seed))
    y = np.concatenate([o.data for o in out])
    est = st.est["follow"]
    assert out[-1].Fs == 1000.0 and out[-1].sps == 20 and len(y) >= 1590
    assert est["locked"] and est["searches"] == 1 and abs(est["freq"] - doppler) < 3
    assert abs(est["delay"] + doppler/L1*len(bits)*0.02*FS) < 1.0 # The code rate followed (samples of delay by the end)
    assert wrong_bits(y, bits) == 0
    assert abs(np.mean(np.abs(y[200:])) - 1) < 0.15

def test_samples_for_a_despreader():
    bits = np.random.default_rng(3).integers(0, 2, 30)
    out, _ = track(gps(bits, 3, 50, 1200.0, 700.3), prn=3, output="samples")
    y = np.concatenate([o.data for o in out])
    assert abs(out[-1].Fs - FS) < 1e-6 and len(y) % 2046 == 0
    d = rp.Data(y, Fs=FS, sps=2) + rp.symbol.Despread(rp.sequence.load("gps_ca", prn=3))
    assert wrong_bits(np.asarray(d.data), bits) <= 0.0

def test_blocks():
    bits = np.random.default_rng(4).integers(0, 2, 40)
    x = gps(bits, 7, 45, -2500.0, 1500.7, 4)
    whole, _ = track(x)
    cut, _ = track(x, cuts=5)
    a, b = (np.concatenate([o.data for o in v]) for v in (whole, cut))
    assert np.array_equal(a, b)
    assert next(o for o in cut if len(o)).meta.pos == next(o for o in whole if len(o)).meta.pos

def test_lost_and_found_again():
    bits = np.random.default_rng(5).integers(0, 2, 100)
    x = gps(bits, 7, 47, 800.0, 300.0, 5, gap=(int(0.4*FS), int(1.2*FS)))
    out, st = track(x, misses=20)
    assert st.est["follow"]["locked"] and st.est["follow"]["searches"] > 1 and abs(st.est["follow"]["freq"] - 800) < 5
    cut, _ = track(x, cuts=6, misses=20)
    assert np.array_equal(*(np.concatenate([o.data for o in v]) for v in (out, cut)))

def test_refusals():
    p = rp.sequence.load("pattern/gps_l1ca")
    with pytest.raises(ValueError, match="repeat"):
        rp.sync.PatternTrack(rp.sequence.load("pattern/ft8"))
    for kw in ({"output": "bits"}, {"window": 1}, {"sps": 0}, {"spacing": 0}):
        with pytest.raises(ValueError):
            rp.sync.PatternTrack(p, **kw)
