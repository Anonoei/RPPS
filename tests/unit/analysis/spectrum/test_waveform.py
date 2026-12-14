"""rpps.analysis.spectrum.waveform: tones, OFDM (and which system), bursts, constant envelope"""
import numpy as np

import rpps as rp
from rpps.analysis.spectrum import waveform as W

RNG = np.random.default_rng(7)

def _ofdm(nfft, cp, symbols, used, rng=RNG):
    """OFDM: QPSK on the `used` subcarriers around DC (not DC), each symbol with a cyclic prefix of `cp` samples"""
    out = []
    k = np.concatenate((np.arange(-used//2, 0), np.arange(1, used//2 + 1))) % nfft
    for _ in range(symbols):
        X = np.zeros(nfft, complex)
        X[k] = (rng.choice([-1, 1], len(k)) + 1j*rng.choice([-1, 1], len(k)))/np.sqrt(2)
        s = np.fft.ifft(X)
        out.append(np.concatenate((s[-cp:], s)))
    return np.concatenate(out)

def _noise(n, snr_db, x, rng=RNG):
    p = np.mean(np.abs(x)**2)/10**(snr_db/10)
    return x + np.sqrt(p/2)*(rng.standard_normal(n) + 1j*rng.standard_normal(n))

def test_lte_like_ofdm_is_named_by_its_subcarriers_and_prefix():
    # 15 kHz subcarriers, normal prefix (144 of 2048) at 7.68 MS/s: FFT 512, prefix 36
    x = _ofdm(512, 36, 600, 300)
    o = W.ofdm(_noise(len(x), 10, x), 7.68e6)
    assert o is not None and abs(o.scs - 15e3) < 30 and abs(o.tcp - 4.69e-6) < 0.3e-6
    assert o.systems[0][0].startswith("LTE / NR 15 kHz, normal CP")

def test_wifi_ofdm_is_found_with_its_guard_interval():
    x = _ofdm(64, 16, 4000, 52) # 802.11a/g at 20 MS/s: 3.2 us symbols, 0.8 us guard
    o = W.ofdm(_noise(len(x), 15, x), 20e6)
    assert o is not None and o.systems and o.systems[0][0].startswith("Wi-Fi 802.11a/g/n/ac") and "long GI" in o.systems[0][0]

def test_a_single_carrier_whose_frame_repeats_is_not_ofdm():
    # QPSK with a 90-symbol preamble every 2000 symbols: correlates at the frame length, but is no Gaussian
    q = rp.symbol.load("qpsk").points
    pre = q[RNG.integers(0, 4, 90)]
    syms = np.concatenate([np.concatenate((pre, q[RNG.integers(0, 4, 1910)])) for _ in range(40)])
    up = np.zeros(4*len(syms), complex)
    up[::4] = syms
    x = np.convolve(up, rp.signal.filters.rrc_pulse(np.arange(-32, 33)/4, 0.35), mode="same")
    assert W.ofdm(_noise(len(x), 15, x), 4e6) is None
    w = W.classify(_noise(len(x), 15, x), 4e6)
    assert w.kind is None and w.tones is None

def test_tones_and_their_spacing():
    fs, n = 8000.0, 4096
    t = np.arange(n)/fs
    x = np.exp(2j*np.pi*-490*t) + 0.95*np.exp(2j*np.pi*130*t + 1)
    tn = W.tones(_noise(n, 30, x), fs)
    assert tn is not None and len(tn.lines) == 2
    assert abs(sorted(f for f, _ in tn.lines)[1] - sorted(f for f, _ in tn.lines)[0] - 620) < 2*fs/n
    w = W.classify(_noise(n, 30, x), fs)
    assert w.kind == "tones" and w.bursts is None # Two tones beat: not bursts
    assert W.tones(_noise(n, 0, 0*x + 1e-3), fs) is None # Noise has no lines

def test_tdd_bursts_and_their_period():
    fs = 1e6
    x = _noise(int(0.05*fs), 20, np.exp(2j*np.pi*RNG.random(int(0.05*fs))))
    t = np.arange(len(x))/fs
    x = x*((t % 5e-3) < 3.7e-3) + 1e-3*(RNG.standard_normal(len(x)))
    b = W.on_off(x, fs)
    assert b is not None and abs(b.period - 5e-3) < 0.05e-3 and abs(b.duty - 0.74) < 0.03
    assert W.on_off(_noise(len(x), 20, np.ones(len(x))), fs) is None # Steady

def test_short_bursts_in_a_long_frame():
    """Bursts much shorter than their frame (a TDMA return link: 4 ms in 30 ms, 2 ms in 110 ms): the period, not the
    smallest lag searched (inside one burst the autocorrelation is near 1 at every lag)"""
    fs = 200e3
    for on, period, secs in ((4e-3, 30e-3, 0.3), (2e-3, 110e-3, 0.6)):
        n = int(secs*fs)
        sym = np.repeat(RNG.choice([1, 1j, -1, -1j], n//2 + 1), 2)[:n] # (QPSK at 2 samples a symbol: its envelope swings)
        h = np.sinc(np.arange(-8, 9)/2)*np.hanning(17)
        x = _noise(n, 20, np.convolve(sym, h/np.sqrt(np.sum(h**2)), "same"))
        t = np.arange(n)/fs
        x = x*((t % period) < on) + 1e-3*RNG.standard_normal(n)
        b = W.on_off(x, fs)
        assert b is not None and abs(b.period - period) < 0.2e-3, (on, period, b and b.period)

def test_constant_envelope():
    fs = 1e6
    t = np.arange(2**16)/fs
    fm = np.exp(1j*2*np.pi*50e3*np.cumsum(np.sin(2*np.pi*1e3*t))/fs)
    w = W.classify(_noise(len(t), 30, fm), fs)
    assert w.kind == "constant envelope" and w.envelope < 1.1

def test_a_pilot_comb_is_named_by_its_grid_not_its_repeat():
    # Symbols using every 3rd subcarrier of a 15 kHz grid repeat three times within the symbol: the lag is Tu/3 (a "45 kHz"
    # OFDM by the prefix test alone), and correlates at 2 Tu/3 too. The system is the 15 kHz grid's
    nfft, cp = 512, 36 # 7.68 MS/s
    out = []
    k = np.concatenate((np.arange(-150, 0, 3), np.arange(3, 151, 3))) % nfft
    for _ in range(600):
        X = np.zeros(nfft, complex)
        X[k] = (RNG.choice([-1, 1], len(k)) + 1j*RNG.choice([-1, 1], len(k)))/np.sqrt(2)
        s = np.fft.ifft(X)
        out.append(np.concatenate((s[-cp:], s)))
    x = np.concatenate(out)
    o = W.ofdm(_noise(len(x), 15, x), 7.68e6)
    assert o is not None and o.comb == 3 and abs(o.tu - 66.67e-6/3) < 0.3e-6
    assert o.systems and o.systems[0][0].startswith("LTE / NR 15 kHz") and "every 3rd subcarrier" in str(o)

def test_filtered_psk_in_bursts_is_not_constant_envelope():
    """The envelope of bursts is judged inside them by the smoothed power, so filtered PSK's dips between symbols count:
    over 20 seeds and noise up to 0.1, QPSK bursts measured 1.19 at least and FM bursts 1.02 at most (threshold 1.15)"""
    from rpps.analysis.framing import frames as FR
    fs, q = 1e6, rp.symbol.load("qpsk").points
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x = np.zeros(50000, complex)
        for k in range(5): # 35% duty, every 10 ms
            w = FR.word_waveform(q[rng.integers(0, 4, 350)], 10.0)
            a = k*10000 + int(rng.integers(0, 2000))
            x[a:a + len(w)] += w[:len(x) - a]
        n = 0.05*(rng.standard_normal(50000) + 1j*rng.standard_normal(50000))/np.sqrt(2)
        r = W.classify(x + n, fs)
        assert r.bursts is not None and r.kind != "constant envelope" and r.envelope > 1.17
        fm = np.exp(1j*np.cumsum(rng.standard_normal(50000)*0.3))*((np.arange(50000) % 10000) < 3500)
        r = W.classify(fm + n, fs)
        assert r.bursts is not None and r.kind == "constant envelope"

# ---- chirps

def css(rng, sf=8, os_=2, n_sym=40, snr=None):
    """Up-chirps as chirp spread spectrum sends them: each symbol a cyclic shift of the base sweep, at os_ samples a chip"""
    n = (1 << sf)*os_
    t = np.arange(n)/os_
    base = np.exp(1j*np.pi*t*t/(1 << sf)) # frequency t/2^sf cycles per chip: the sweep over the bandwidth
    out = []
    for _ in range(n_sym):
        k = int(rng.integers(0, 1 << sf))*os_
        out.append(np.roll(base, -k))
    x = np.concatenate(out)
    if snr is not None:
        x = x + np.sqrt(10**(-snr/10)/2)*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64)

def test_chirp_spread_spectrum_is_read_as_chirps():
    rng = np.random.default_rng(0)
    for sf, os_, snr in [(8, 2, None), (7, 4, 20), (9, 2, 12)]:
        x = css(rng, sf, os_, snr=snr)
        c = W.chirps(x, 1.0)
        assert c is not None and c.rate > 0, (sf, os_, snr)
        assert abs(c.span - 1/os_*0.9) < 0.2/os_ and abs(c.sweep - (1 << sf)*os_*0.9) < 0.25*(1 << sf)*os_
        assert W.classify(x, 1.0).kind == "chirps"
    assert W.chirps(np.conj(css(rng)), 1.0).rate < 0 # a down-chirp

def test_other_signals_are_not_chirps():
    rng = np.random.default_rng(1)
    n = 40000
    sym = 2*rng.integers(0, 2, n//8) - 1
    bpsk = np.repeat(sym, 8).astype(np.complex64)
    fsk = np.exp(1j*np.cumsum(np.repeat(0.3*sym, 8)))
    noise = rng.standard_normal(n) + 1j*rng.standard_normal(n)
    tone = np.exp(1j*0.2*np.arange(n))
    ofdm = np.fft.ifft(rng.standard_normal((200, 64)) + 1j*rng.standard_normal((200, 64)), axis=1).reshape(-1)
    for x in (bpsk, fsk, noise, tone, ofdm):
        assert W.chirps(x, 1.0) is None
