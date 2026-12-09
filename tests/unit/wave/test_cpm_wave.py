"""Coherent continuous-phase modulation (rpps.wave.cpm, rpps.sync.CPMSync)"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError, StreamError
from rpps.math.interp import interpolate
from rpps.wave.cpm import Modulation, Modulator, Precoder, load

MODS = sorted(f"{group}/{name}" for group, names in rp._config.ls("cpm").items() if group != "precoder" for name in names)

def heavy(names):
    """The ARTM cases marked `kernels`: their 64 and 256 state searches take minutes in the Python forward-backward"""
    return [pytest.param(n, marks=pytest.mark.kernels) if "artm" in n else n for n in names]

def bits_of(seed, n):
    return np.random.default_rng(seed).integers(0, 2, n).astype(bool)

def unsure(mod, b, alt):
    """The bits a receiver that missed the start may give: the signal can't tell them apart without a differential
    encoder (SOQPSK: complement, every other one inverted; GSM's precoding, not recursive: complement)"""
    name = None if mod.precoder is None else mod.precoder.name
    if name == "soqpsk":
        return [b, ~b, b ^ alt, ~(b ^ alt)]
    return [b, ~b] if name == "gsm" else [b]

def errors(got, sent, mod, skip=0, shifts=range(-2, 3)):
    """Wrong bits at the best alignment of whole symbols"""
    k, best = mod.bits_per_symbol, None
    for s in shifts:
        a, b = got[max(0, s*k):], sent[max(0, -s*k):]
        n = min(len(a), len(b)) - 16*k
        a, b = a[skip:n], b[skip:n]
        alt = (np.arange(len(b)) + skip) % 2 == 1
        for v in unsure(mod, b, alt):
            e = int(np.sum(a != v))
            best = e if best is None else min(best, e)
    return best

def received(mod, bits, sps, ebn0, seed=0, cfo=0.0, ppm=0.0, phase=1.0, delay=0.3):
    """The signal at `sps` samples a symbol: delayed, the carrier `cfo` cycles a symbol off, the clock `ppm`, noise"""
    over = 32
    y = mod.modulate(bits, over)
    t = np.arange(int((len(bits)//mod.bits_per_symbol + mod.L - 2)*sps))*(over/sps)*(1 + ppm*1e-6) + delay*over
    t = t[t < len(y) - 10]
    z = interpolate(y, t)*np.exp(1j*(phase + 2*np.pi*cfo*np.arange(len(t))/sps))
    rng = np.random.default_rng(seed)
    s = np.sqrt(sps/mod.bits_per_symbol/2/10**(ebn0/10))
    return (z + s*(rng.standard_normal(len(z)) + 1j*rng.standard_normal(len(z)))).astype(np.complex64)

def run(x, sps, *stages, cuts=None):
    """x through stages, whole or cut at `cuts`; the output joined, and the last block"""
    at = [0, *sorted(cuts or []), len(x)]
    stream, out = None, []
    for i, (a, b) in enumerate(zip(at[:-1], at[1:])):
        d = rp.Data(x[a:b], Fs=sps*1e6, sps=sps, stream=stream, flush=i == len(at) - 2)
        stream = d.stream
        for s in stages:
            d = d + s
        out.append(d.data)
    return np.concatenate(out), d

def cuts_of(n, seed, count=40):
    rng = np.random.default_rng(seed)
    c = rng.integers(0, n, count)
    return sorted([*c, c[0], 1, n - 1]) # (an empty block, a single sample)

# ---- definitions: the numbers of the standards

def test_irig106_soqpsk_precoder():
    """IRIG 106-23 Table B-3 (the phase step, in quarter turns) and Equations 2-17, 2-22"""
    pre = load("precoder/soqpsk")
    table = {(-1, -1, 1): -1, (-1, 1, 1): 1, (1, -1, -1): 1, (1, 1, -1): -1, (-1, -1, -1): 0, (1, 1, 1): 0}
    for (i_k, q, i_before), step in table.items(): # map k even, from I_k; odd, from Q_k+1 with the signs turned
        for parity, want in ((0, step), (1, -step)):
            state = (tuple(int(v > 0) for v in (i_before, q)),)
            got, _ = pre.apply([int(i_k > 0)], state, parity)
            assert got[0] == want, (i_k, q, i_before, parity)
    diff = load("precoder/soqpsk_irig106")
    b = bits_of(0, 64).astype(int)
    d = []
    for n, v in enumerate(b): # d_2i = b_2i ^ !d_(2i-1), d_(2i+1) = b_(2i+1) ^ d_2i, d_-1 = 0
        before = d[-1] if d else 0
        d.append(v ^ (before if n % 2 else 1 - before))
    got, _ = diff.apply(b, diff.reset, 0)
    want, _ = pre.apply(d, pre.reset, 0)
    assert np.array_equal(got, want)

def test_irig106_pulses_and_artm():
    artm = load("multih/artm")
    assert [str(h) for h in artm.h] == ["1/4", "5/16"] and artm.L == 3 and artm.period == 2
    dibits = np.array([0, 0, 0, 1, 1, 0, 1, 1])
    assert artm.symbols(artm.inputs(dibits), (), 0)[0].tolist() == [-3, -1, 1, 3] # Table 2-5
    t = np.linspace(0.01, 2.99, 50)
    assert np.allclose(artm.frequency(t), (1 - np.cos(2*np.pi*t/3))/6, atol=1e-6) # Equation 2-26
    tg = load("soqpsk/irig106")
    assert tg.L == 8 and np.allclose(tg.frequency(4 - t), tg.frequency(4 + t))
    assert load("soqpsk/milstd188181").q(0.5) == pytest.approx(0.5)

@pytest.mark.parametrize("name", MODS)
def test_definitions(name):
    mod = load(name)
    assert mod.q(0) == 0 and mod.q(mod.L) == 0.5
    t = (np.arange(mod.L*64) + 0.5)/64
    assert np.sum(mod.frequency(t))/64 == pytest.approx(0.5, abs=1e-3)
    assert rp.load(f"cpm/{name}").M == mod.M

def test_trellis_sizes():
    """Full-response SOQPSK has the 4 states of the literature; pulse truncation keeps the longer pulses small"""
    assert load("soqpsk/rect").receiver(8).trellis.S == 4
    assert load("fsk/msk").receiver(8).trellis.S == 2
    assert load("soqpsk/irig106").receiver(8).trellis.S == 8
    assert load("soqpsk/irig106").receiver(8, 8).trellis.S == 512
    assert load("multih/artm").receiver(8, 3).trellis.S == 256
    assert load("soqpsk/irig106").receiver(8).ambiguity == pytest.approx(np.pi)
    assert load("multih/artm").receiver(8).ambiguity == pytest.approx(np.pi/8)

def test_mistakes():
    with pytest.raises(ConfigError, match="power of 2"):
        Modulation("rect/frequency", M=3)
    with pytest.raises(ConfigError, match="frequency pulse"):
        Modulation("rrc/0p35")
    with pytest.raises(ConfigError, match="differential"):
        Precoder([{"filter": {}}])
    with pytest.raises(ValueError, match="even number"):
        load("soqpsk/irig106").receiver(5, 1)
    x = rp.Data(np.zeros(64, np.complex64), Fs=7.5, sps=7.5)
    with pytest.raises(ValueError, match="whole number"):
        x + rp.wave.CPMDemod("fsk/msk")

# ---- the transmitter

@pytest.mark.parametrize("name", ["soqpsk/irig106", "multih/artm", "gmsk/gsm"])
def test_transmit_does_not_depend_on_the_cuts(name):
    mod = load(name)
    b = bits_of(1, 3000)
    whole = mod.modulate(b, 8)
    assert len(whole) == (3000//mod.bits_per_symbol + mod.L - 1)*8
    assert np.allclose(np.abs(whole), 1, atol=1e-6)
    assert np.max(np.abs(np.angle(whole[1:]*np.conj(whole[:-1])))) < np.pi*float(max(mod.h))*(mod.M - 1)/8*3
    stage = rp.wave.CPM(name, 8)
    stream, out = None, []
    at = [0, *cuts_of(len(b), 2), len(b)]
    for i, (a, z) in enumerate(zip(at[:-1], at[1:])):
        d = rp.Data(b[a:z], Fs=1e6, stream=stream, flush=i == len(at) - 2)
        stream = d.stream
        y = d + stage
        assert y.REP == rp.Rep.SAMPLES and y.Fs == 8e6 and y.sps == 8
        out.append(y.data)
    assert np.array_equal(np.concatenate(out), whole)

def test_modulator_matches_the_defining_sum():
    """theta(t) = 2 pi sum_k h_k a_k q(t - k), for symbols after the start (before it: the idle symbols' pulses)"""
    mod = load("multih/artm")
    u = np.random.default_rng(3).integers(0, 4, 40)
    y = Modulator(mod, 4).run(u)
    t = np.arange(len(y))/4
    before = -np.arange(mod.L - 1, 0, -1)
    k = np.concatenate((before, np.arange(len(u))))
    a = np.concatenate((mod.idle(before), 2*u - 3))
    h = np.array([float(mod.h[i % 2]) for i in k])
    theta = 2*np.pi*sum(h[j]*a[j]*(mod.q(t - k[j]) - 0.5*(k[j] < 0)) for j in range(len(k)))
    assert np.allclose(y, np.exp(1j*theta), atol=1e-5)

def test_representations():
    llr = rp.Data(np.zeros(64, np.complex64), Fs=8.0, sps=8, flush=True) + rp.wave.CPMDemod("fsk/msk")
    assert llr.REP == rp.Rep.CHANNEL and llr.DT == rp.dtype.LLR and llr.Fs == 1.0 and llr.sps == 1
    with pytest.raises(StreamError):
        llr + rp.wave.CPMDemod("fsk/msk")
    with pytest.raises(StreamError):
        rp.Data(np.zeros(64, np.complex64), Fs=8.0, sps=8) + rp.wave.CPM("fsk/msk")
    with pytest.raises(ValueError, match="symbols"): # (a binary modulation's symbols are +1 and -1)
        rp.Data(np.zeros(8, np.complex64), sps=1) + rp.wave.CPM("fsk/msk")
    bits = np.random.default_rng(0).integers(0, 2, 40).astype(bool)
    sym = rp.Data(np.where(bits, -1, 1).astype(np.complex64), Fs=1.0, sps=1, flush=True) + rp.wave.CPM("fsk/msk")
    assert np.array_equal(sym.data, (rp.Data(bits, Fs=1.0, flush=True) + rp.wave.CPM("fsk/msk")).data)

# ---- the receiver

@pytest.mark.parametrize("name", MODS)
def test_loopback(name):
    """Clean, aligned: no errors with the whole pulse or the reduced one, from the first symbols on"""
    mod = load(name)
    b = bits_of(4, 1200*mod.bits_per_symbol)
    x = mod.modulate(b, 8)
    for reduce in {mod.reduce, mod.L if mod.L <= 4 else mod.reduce}:
        llr, _ = run(x, 8, rp.wave.CPMDemod(mod, reduce=reduce, phase=False, offset=0))
        assert errors(llr < 0, b, mod, skip=4*mod.bits_per_symbol, shifts=[0]) == 0

@pytest.mark.parametrize("name", heavy(MODS))
def test_stream_receiver(name):
    """Timing, carrier phase and frequency and a clock offset unknown, in noise (measured: no errors to 3e-4 over seeds)"""
    mod = load(name)
    b = bits_of(5, 12000*mod.bits_per_symbol)
    cfo = 0.003 if mod.P == 2 else 0.001
    x = received(mod, b, 5.3, 12.0, cfo=cfo, ppm=30, phase=4.0)
    llr, last = run(x, 5.3, rp.sync.CPMSync(mod), rp.wave.CPMDemod(mod))
    assert errors(llr < 0, b, mod, skip=200) <= 2e-3*len(b)
    est = last.stream.est
    assert est["cpm"]["fit"] > 0.75 and est["cpm_sync"]["windows"] > 0
    if mod.P == 2:
        assert est["cpm_sync"]["frequency"] == pytest.approx(cfo*1e6, abs=100)
    assert est["cpm_sync"]["ppm"] == pytest.approx(30, abs=15)

@pytest.mark.parametrize("name,ebn0,most", [("soqpsk/irig106", 8.0, 2.5e-3), ("gmsk/bt0p3", 7.0, 4e-3)])
def test_near_the_coherent_bound(name, ebn0, most):
    """Bit error rates measured: SOQPSK-TG 8e-4 ideal and 1e-3 acquired at 8 dB, GMSK BT 0.3 2e-3 at 7 dB"""
    mod = load(name)
    b = bits_of(6, 40000)
    x = received(mod, b, 6.0, ebn0, cfo=0.001)
    llr, _ = run(x, 6.0, rp.sync.CPMSync(mod), rp.wave.CPMDemod(mod))
    assert errors(llr < 0, b, mod, skip=200) <= most*len(b)

@pytest.mark.parametrize("name", heavy(["soqpsk/irig106", "multih/artm", "fsk/pcmfm"]))
def test_receiver_does_not_depend_on_the_cuts(name):
    mod = load(name)
    b = bits_of(7, 5000*mod.bits_per_symbol)
    x = received(mod, b, 4.6, 10.0, cfo=0.0008, ppm=-25)
    stages = lambda: (rp.sync.CPMSync(mod, window=512), rp.wave.CPMDemod(mod, window=2e-4))
    whole, _ = run(x, 4.6, *stages())
    cut, _ = run(x, 4.6, *stages(), cuts=cuts_of(len(x), 8))
    assert len(whole) >= len(b) - 4*mod.bits_per_symbol
    assert np.array_equal(whole, cut)
    # the end told apart: all the data, then an empty flush
    late, _ = run(x, 4.6, *stages(), cuts=[len(x)])
    assert np.array_equal(whole, late)

@pytest.mark.kernels
def test_short_and_empty_streams():
    for n in (0, 3, 200):
        x = np.exp(1j*np.zeros(n)).astype(np.complex64)
        llr, _ = run(x, 8, rp.sync.CPMSync("gmsk/bt0p3"), rp.wave.CPMDemod("gmsk/bt0p3"))
        assert len(llr) <= n//8
    noise = np.random.default_rng(9).standard_normal(40000).astype(np.complex64)
    llr, _ = run(noise, 8, rp.sync.CPMSync("multih/artm", window=256), rp.wave.CPMDemod("multih/artm"))
    assert np.isfinite(llr).all()

@pytest.mark.parametrize("name", ["gmsk/bt0p3", "soqpsk/irig106"])
def test_comes_back_after_a_dropout(name):
    """The signal gone for a while, back with another carrier phase and frequency: the search runs again"""
    mod = load(name)
    b = bits_of(10, 30000)
    x = received(mod, b, 8.0, 14.0, delay=0.0)
    n = len(x)
    x[n//3:n//2] = received(mod, bits_of(11, 30000), 8.0, -20.0, seed=3)[n//3:n//2]
    x[n//2:] *= np.exp(1j*(2.0 + 2*np.pi*0.0015*np.arange(n - n//2)/8))
    llr, _ = run(x, 8, rp.wave.CPMDemod(mod, offset=0))
    tail = len(b)*2//3
    assert np.sum((llr[tail:len(b) - 16] < 0) != b[tail:len(b) - 16]) < 10

@pytest.mark.kernels
@pytest.mark.parametrize("lead", [256, 301, 384])
def test_a_signal_that_begins_part_way_through_the_first_window(lead):
    """Noise, then ARTM CPM part way into the first search's 512 symbols: what the noise made the search choose (a
    frequency the trellis follows by slipping symbols, the other symbol of the period first) is searched again when the
    signal arrives"""
    mod = load("multih/artm")
    b = bits_of(12, 4000*mod.bits_per_symbol)
    x = received(mod, b, 8, 20.0, seed=4, delay=0.0)
    rng = np.random.default_rng(5)
    s = np.sqrt(8/mod.bits_per_symbol/2/10**(20.0/10))
    noise = (s*(rng.standard_normal(lead*8) + 1j*rng.standard_normal(lead*8))).astype(np.complex64)
    llr, last = run(np.concatenate((noise, x)), 8, rp.wave.CPMDemod(mod))
    got = llr[lead*mod.bits_per_symbol:] < 0
    skip = 1024*mod.bits_per_symbol # (the first windows: what was decoded before the search ran again)
    assert errors(got, b, mod, skip=skip, shifts=[0]) == 0
    assert last.stream.est["cpm"]["fit"] > 0.95

# ---- soft output into a decoder

def test_soft_output_decodes():
    mod = load("soqpsk/milstd188181")
    conv = rp.code.load("conv/k7_171_133/1_2")
    data = rp.Data(np.random.default_rng(12).integers(0, 256, 1000).astype(np.uint8), flush=True)
    coded = data*conv
    x = received(mod, coded.as_bits().data, 8.0, 7.0, delay=0.0, phase=0.5)
    llr = rp.Data(x, Fs=8e6, sps=8, flush=True) + rp.sync.CPMSync(mod) + rp.wave.CPMDemod(mod)
    llr.data = llr.data[:len(coded)]
    out = (llr/conv).as_bits().data[:8000]
    assert np.array_equal(out[:7900], np.unpackbits(data.data)[:7900])

# ---- profiles

@pytest.mark.parametrize("name", ["irig106/soqpsk_tg", pytest.param("irig106/artm_cpm", marks=pytest.mark.kernels),
                                  "irig106/pcmfm", "milstd188181/soqpsk"])
def test_profiles(name):
    p = rp.profile.load(name)
    b = bits_of(13, 8000)
    tx = p.tx()(rp.Data(b, Fs=1e6, flush=True))
    assert tx.sps == 8 and tx.Fs == 8e6
    rx = p.rx()(rp.Data(tx.data, Fs=tx.Fs, sps=tx.sps, flush=True))
    got = rx.bits()
    assert len(got) >= len(b) - 16 and np.sum(got[32:len(b) - 32] != b[32:len(got)][:len(b) - 64]) == 0

def test_a_step_read_on_its_laurent_approximation():
    """`"receive": "laurent"` turns the samples back pi h a symbol (GMSK: a quarter turn) and transmits the modulator"""
    from rpps.profile.profile import Profile
    from rpps.errors import ConfigError
    p = Profile("t", {"steps": [{"wave": "cpm", "name": "gmsk/gsm", "sps": 4, "receive": "laurent"}]})
    x = (np.ones(64)*np.exp(1j*np.pi/2*np.arange(64)/4)).astype(np.complex64)
    y = p.rx()(rp.Data(x, Fs=4.0, sps=4, flush=True))
    assert np.allclose(y.data, 1, atol=1e-5)
    bits = np.random.default_rng(0).integers(0, 2, 40).astype(bool)
    sent = p.tx()(rp.Data(bits, Fs=1.0, flush=True))
    assert np.array_equal(sent.data, (rp.Data(bits, Fs=1.0, flush=True) + rp.wave.CPM("gmsk/gsm", 4)).data)
    with pytest.raises(ConfigError, match="binary modulation of one index"):
        Profile("t", {"steps": [{"wave": "cpm", "name": "multih/artm", "sps": 4, "receive": "laurent"}]}).rx()

@pytest.mark.parametrize("name", ["gmsk/bt0p3", "soqpsk/irig106"])
@pytest.mark.parametrize("lead", [1, 3])
def test_a_lead_of_noise_does_not_start_the_loop(name, lead):
    """Whole windows of noise before the signal (a capture started early): their lines are not there, so the timing
    loop starts on the signal's first window, not on noise it then has to pull out of; the one window before it comes
    out too (the signal may start in it)"""
    mod = load(name)
    b = bits_of(12, 6000*mod.bits_per_symbol)
    x = received(mod, b, 8.0, 20.0)
    rng = np.random.default_rng(4) # (the noise of x's 20 dB)
    noise = (np.sqrt(8.0/mod.bits_per_symbol/2/100)*(rng.standard_normal(lead*512*8) + 1j*rng.standard_normal(lead*512*8)))
    llr, last = run(np.concatenate((noise, x)).astype(np.complex64), 8.0, rp.sync.CPMSync(mod, window=512), rp.wave.CPMDemod(mod))
    extra = len(llr) - len(b)
    assert 0 <= extra <= 512 + 8 # (one window of the noise, no more)
    k = mod.bits_per_symbol
    assert errors(llr < 0, b, mod, skip=600, shifts=range(extra//k - 10, extra//k + 3)) == 0
