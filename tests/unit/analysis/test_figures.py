"""rpps.analysis.figures, on signals whose picture is known"""
import numpy as np
import pytest

from rpps.analysis import figures as F

rng = np.random.default_rng(7)

def noise(n, level=1.0, g=None):
    g = rng if g is None else g
    return (level*(g.standard_normal(n) + 1j*g.standard_normal(n))/np.sqrt(2)).astype(np.complex64)

def test_an_eye_of_a_square_signal_is_open():
    x = np.repeat(rng.integers(0, 2, 400)*2 - 1, 8).astype(np.float32)
    traces = F.eye(x, 8, F.Part.I)
    assert traces.shape[1] == 17 and np.all(np.abs(traces[:, 4]) == 1)

def test_a_constant_envelope_gets_the_eye_of_its_frequency():
    f = np.repeat(rng.integers(0, 2, 400)*2 - 1, 8)*0.05
    x = np.exp(2j*np.pi*np.cumsum(f))
    traces = F.eye(x, 8)
    assert np.allclose(np.abs(traces[:, 4]), 0.05*8, atol=1e-6) # (Hz at a sample rate of sps)

def test_a_frames_length_is_a_peak_of_the_autocorrelation():
    frame = rng.integers(0, 2, 312).astype(np.uint8)
    bits = np.concatenate([np.concatenate((frame[:64], rng.integers(0, 2, 248))) for _ in range(120)]).astype(np.uint8)
    assert F.peaks(F.autocorrelation(bits, 1500))[0] % 312 == 0

@pytest.mark.parametrize("spec, bits", [("0x7e", [0, 1, 1, 1, 1, 1, 1, 0]), ("01 11", [0, 1, 1, 1])])
def test_a_word_is_read_as_bits_or_hex(spec, bits):
    assert F.word(spec).tolist() == bits

def test_what_is_no_word_is_refused():
    with pytest.raises(ValueError, match="hex digits"):
        F.word("no such thing")

def test_a_word_correlates_where_it_is_and_inverted():
    w = F.word("0x1acffc1d")
    x = rng.integers(0, 2, 4000).astype(np.uint8)
    x[700:732], x[2500:2532] = w, 1 - w
    at = np.flatnonzero(F.correlate(x, w) > 0.999)
    assert at.tolist() == [700, 2500]

def test_columns_tell_a_constant_a_counter_and_noise():
    rows = rng.integers(0, 2, (2000, 16))
    rows[:, 0] = 1
    rows[:, 1] = np.arange(2000) % 2
    ones, flips = F.columns(rows.ravel(), 16)
    assert ones[0] == 1 and flips[0] == 0 and flips[1] == 1 and abs(ones[9] - 0.5) < 0.05

def test_evm_is_the_noise_put_on():
    p = np.exp(1j*np.pi*(np.arange(4)/2 + 0.25))
    x = 3*(p[rng.integers(0, 4, 20000)] + noise(20000, 0.1))
    e = F.evm(x, p)
    assert abs(np.sqrt(np.mean(e**2)) - 10) < 0.5

def test_persistence_shows_how_often_a_tone_is_on():
    n = 1 << 17
    x = noise(n, 0.01)
    x[:n//4] += np.exp(2j*np.pi*0.25*np.arange(n//4)).astype(np.complex64)
    p = F.persistence(x, 256)
    column = p["share"][:, 192]
    strong = column[int(0.75*len(column)):].sum()
    assert abs(strong - 0.25) < 0.03 and abs(column.sum() - 1) < 1e-9

def test_the_symbol_rate_is_a_line_of_the_envelope():
    s = (rng.integers(0, 2, 16384)*2 - 1).astype(float)
    up = np.zeros(16384*8)
    up[::8] = s
    pulse = np.sinc(np.arange(-64, 65)/8)*np.hanning(129)
    x = np.convolve(up, pulse, "same") + 0j
    _, _, found = F.lines(x, 80e3)
    assert found and abs(found[0] - 10e3) < 50

def test_a_carrier_offset_is_a_line_of_the_square():
    x = (rng.integers(0, 2, 65536)*2 - 1)*np.exp(2j*np.pi*0.031*np.arange(65536))
    _, _, found = F.lines(x, 1.0, F.Law.SQUARED)
    assert abs(found[0] - 0.062) < 1e-3

def test_a_resource_grid_finds_its_symbols_and_empty_carriers():
    nfft, cp, k = 64, 16, 40
    X = np.exp(2j*np.pi*rng.random((k, nfft)))
    X[:, :12] = X[:, -12:] = 0
    t = np.fft.ifft(np.fft.ifftshift(X, axes=1), axis=1)
    x = np.concatenate((np.zeros(23), np.concatenate((t[:, -cp:], t), axis=1).ravel())).astype(np.complex64)
    P, got_cp, offset = F.resource_grid(x, nfft, cp)
    assert got_cp == cp and abs(offset - 23) <= 1
    power = P.mean(axis=0)
    assert power[20:44].min() > 100*power[:10].max()

def hopper(Fs=1e6, hops=(-300e3, 100e3, 300e3, -100e3), dwell=0.01, on=0.006, cycles=25):
    n = int(dwell*Fs)
    x = noise(n*len(hops)*cycles, 0.02)
    for k in range(len(hops)*cycles):
        f, m = hops[k % len(hops)], int(on*Fs)
        t = np.arange(m)
        bits = np.repeat(rng.integers(0, 2, m//50 + 1)*2 - 1, 50)[:m]
        a = k*n + n//5
        x[a:a + m] += np.exp(2j*np.pi*(f*t/Fs + np.cumsum(bits)*0.005)).astype(np.complex64)
    return x, Fs

def test_a_hoppers_channels_and_cycle():
    x, Fs = hopper()
    b = F.bursts(x, Fs)
    assert len(b.centers) == 4
    assert np.allclose(b.centers, [-300e3, -100e3, 100e3, 300e3], atol=15e3)
    assert abs(b.duty().sum() - 0.6) < 0.08
    assert abs(F.frame_period(b) - 0.04) < 0.001

def test_bursts_at_random_have_no_period():
    t0 = np.sort(rng.random(60)*10)
    b = F.Bursts(t0, t0 + 0.004, np.zeros(60), np.full(60, 1e4), np.full(60, 20.0), np.zeros(60, int), np.zeros(1), 10.0)
    assert F.frame_period(b) is None

def test_an_echo_is_a_second_peak_at_its_delay():
    p = np.exp(1j*np.pi*(np.arange(4)/2 + 0.25))
    s = p[rng.integers(0, 4, 20000)]
    x = s.copy()
    x[5:] += 0.2*s[:-5]
    delay, db = F.impulse(x + noise(20000, 0.02), p)
    assert db[delay == 0] == 0 and abs(db[delay == 5][0] + 14) < 1.5 and db[delay == 11][0] < -30

def test_a_channel_at_the_center_is_counted():
    x, Fs = hopper(hops=(-300e3, 40e3, 300e3, -40e3))
    assert len(F.bursts(x, Fs).centers) == 4

def test_eye_skips_silence():
    sps = 8
    s = np.repeat(np.random.default_rng(3).choice([-1.0, 1.0], 400), sps)
    x = np.exp(1j*np.cumsum(s)*np.pi/(2*sps)).astype(np.complex64)
    lead = np.zeros(2*sps*600, np.complex64)
    traces = F.eye(np.concatenate([lead, x]), sps, "frequency", most=100)
    assert len(traces) == 100
    assert np.median(np.ptp(traces, axis=1)) > 0

def shaped(sps=8, n=40000, snr_db=16, seed=None):
    g = rng if seed is None else np.random.default_rng(seed) # (a seed: the same draw whatever ran before it)
    u = np.zeros(n*sps, complex)
    u[::sps] = (g.choice([-1, 1], n) + 1j*g.choice([-1, 1], n))/np.sqrt(2)
    k = np.arange(-10*sps, 10*sps + 1)/sps
    with np.errstate(all="ignore"):
        h = np.sinc(k)*np.cos(np.pi*0.35*k)/(1 - (0.7*k)**2)
    h[~np.isfinite(h)] = np.pi/4*np.sinc(1/0.7)
    y = np.convolve(u, h, "same")
    return (y + noise(len(y), np.sqrt(np.mean(np.abs(y)**2)/10**(snr_db/10)), g)).astype(np.complex64)

def test_noisy_qpsk_has_one_line_at_its_symbol_rate():
    found = F.lines(shaped(), 800e3)[2]
    assert len(found) == 1 and abs(found[0] - 100e3) < 50

def test_a_pulses_shape_is_no_repeat():
    r = F.autocorrelation(shaped(seed=2), 8192)
    assert F.peaks(r, first=F.settled(r)) == []

def test_noise_between_bursts_is_not_signal():
    x = noise(30000, np.sqrt(0.1))
    x[10000:20000] += np.exp(0.3j*np.arange(10000)).astype(np.complex64)
    on = F.present(x)
    assert on[10100:19900].mean() > 0.99 and on[:9900].mean() < 0.01 and on[20100:].mean() < 0.01

def test_a_stretch_of_noise_alone_holds_no_signal():
    x = noise(30000, np.sqrt(0.1))
    x[20000:] += np.exp(0.3j*np.arange(10000)).astype(np.complex64)
    assert F.present(x[:10000], of=x).mean() < 0.01

@pytest.mark.parametrize("weaker_db", [6, 10, 15])
def test_a_weak_burst_beside_a_strong_one_is_signal(weaker_db):
    x = noise(90000, 0.03)
    x[10000:30000] += np.exp(0.3j*np.arange(20000)).astype(np.complex64)
    x[50000:70000] += (10**(-weaker_db/20)*np.exp(0.3j*np.arange(20000))).astype(np.complex64)
    on = F.present(x)
    assert on[10100:29900].mean() > 0.99 and on[50100:69900].mean() > 0.99
    assert on[31000:49000].mean() < 0.01

def test_a_signal_with_no_gaps_is_signal_throughout():
    assert F.present(shaped(n=5000)).mean() > 0.99

def test_exact_zeros_are_no_signal():
    x = np.zeros(30000, np.complex64)
    x[10000:20000] = np.exp(0.3j*np.arange(10000))
    on = F.present(x)
    assert on[10100:19900].all() and not on[:9900].any() and not on[20100:].any()

@pytest.mark.parametrize("call", [F.evm, F.decide])
def test_a_large_constellation_takes_little_memory(call):
    import tracemalloc
    p = np.exp(2j*np.pi*np.arange(1024)/1024)
    s = p[rng.integers(0, 1024, 1 << 15)]
    tracemalloc.start()
    call(s, p)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 64 << 20
