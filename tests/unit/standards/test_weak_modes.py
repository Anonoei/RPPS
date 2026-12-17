"""FT8, JT65A and WSPR end to end through their profiles, against encoders written here from WSJT-X (lib/ft8/genft8.f90,
lib/gen65.f90, lib/interleave63.f90, lib/wsprd/wsprsim_utils.c): every signal at a random time and frequency in noise,
over seeds. SNRs are the signal's power over the noise in 2500 Hz, as WSJT-X gives them"""
import math

import numpy as np
import pytest

import rpps as rp


def noise(rng, n, snr, Fs):
    sigma = np.sqrt(Fs/(10**(snr/10)*2500)/2)
    return sigma*(rng.standard_normal(n) + 1j*rng.standard_normal(n))

def fsk(tones, sps):
    """Continuous phase FSK: tone numbers in cycles a symbol"""
    f = np.repeat(np.asarray(tones, float), sps)
    return np.exp(2j*np.pi*(np.cumsum(f) - f)/sps)

def gfsk(tones, sps, bt=2.0):
    """FT8's Gaussian-smoothed FSK (QEX July/August 2020)"""
    k = math.pi*math.sqrt(2/math.log(2))*bt
    u = (np.arange(3*sps) - 1.5*sps + 0.5)/sps
    pulse = np.array([0.5*(math.erf(k*(v + 0.5)) - math.erf(k*(v - 0.5))) for v in u])
    f = np.zeros((len(tones) + 2)*sps)
    for i, v in enumerate([tones[0], *tones, tones[-1]]):
        a, b = max((i - 1)*sps, 0), min((i + 2)*sps, len(f))
        f[a:b] += v*pulse[a - (i - 1)*sps:b - (i - 1)*sps]
    return np.exp(2j*np.pi*np.cumsum(f[sps:-sps])/sps)

def ft8_tones(message):
    value = rp.link.load("crc/crc14_ft8").encoder.compute_bits(np.concatenate((message, np.zeros(5, int))))
    info = np.concatenate((message, (value >> np.arange(13, -1, -1)) & 1)).astype(bool)
    c = rp.code.load("block/ldpc/ft8_174_91").encoder.encode(info).astype(int) # (its rows: tests/unit/code/test_osd.py)
    gray = [0, 1, 3, 2, 5, 6, 4, 7]
    data = [gray[4*c[i] + 2*c[i + 1] + c[i + 2]] for i in range(0, 174, 3)]
    costas = [3, 1, 4, 0, 6, 5, 2]
    return costas + data[:29] + costas + data[29:] + costas

NPRC = [int(v) for v in # lib/gen65.f90
        "100110001111110101000101100100011100111101101111000110101011001101010100100000011000000011010010110101010011001001000011111111"]

def jt65_tones(bits):
    sent = rp.code.load("block/rs/jt65").encoder.encode(bits).reshape(63, 6) @ (1 << np.arange(5, -1, -1))
    inter = np.empty(63, int)
    for i in range(7): # interleave63: d2(j, i) = d1(i, j), column major
        for j in range(9):
            inter[j + 9*i] = sent[i + 7*j]
    data = iter(inter ^ (inter >> 1))
    return [0 if sync else int(next(data)) + 2 for sync in NPRC]

PR3 = [int(v) for v in # lib/wsprd/wsprsim_utils.c
        "110000001000111000100101111000000010010100000010110011010001101000011010101010010010110001101010001000001001001110110011"
        "010001110000010100110000000110101100011000"]

def wspr_tones(bits):
    data = rp.code.load("block/sequential/wspr").encoder.encode(bits).astype(int) # (test_sequential.py)
    return [2*int(d) + s - 1.5 for d, s in zip(data, PR3)]

#                 samples a symbol, baud, message bits, the modulator, SNR dB, span of frequencies, of starts [s]
MODES = {"ft8/standard": (64, 6.25, 77, lambda b: gfsk(ft8_tones(b), 64), -18.0, (-90, 40), (0.1, 1.8)),
         "jt65/a": (256, 11025/4096, 72, lambda b: fsk(jt65_tones(b), 256), -22.0, (-15, 15), (0.1, 2.5)),
         "wspr/wspr2": (64, 12000/8192, 50, lambda b: fsk(wspr_tones(b), 64), -27.0, (-10, 10), (0.2, 6.0))}

def capture(name, seed, snr=None, drift=0.0, signals=1):
    sps, baud, k, modulate, at, freqs, starts = MODES[name]
    rng = np.random.default_rng(seed)
    Fs = sps*baud
    sent = []
    bits = rng.integers(0, 2, (signals, k)).astype(bool)
    waves = [modulate(b) for b in bits]
    x = noise(rng, len(waves[0]) + int((starts[1] + 0.8)*Fs), at if snr is None else snr, Fs)
    for i, (b, w) in enumerate(zip(bits, waves)):
        f = rng.uniform(*freqs) if signals == 1 else (-80.0, 20.0)[i] + rng.uniform(-3, 3)
        s = int(rng.uniform(*starts)*Fs)
        r = rng.uniform(-drift, drift)
        t = np.arange(len(w))/Fs
        x[s:s + len(w)] += w*np.exp(2j*np.pi*(f*t + 0.5*r*t*t + rng.random()))
        sent.append((b, f, s, r))
    return x.astype(np.complex64), Fs, sent

def receive(name, x, Fs, cuts=None, **params):
    rx, st, messages, i = rp.profile.load(name, **params).rx(), None, [], 0
    sizes = [len(x)]
    if cuts is not None:
        rng, sizes = np.random.default_rng(cuts), []
        while sum(sizes) < len(x):
            sizes.append(min(int(rng.choice([0, 1, 777, 4096, 20000])), len(x) - sum(sizes)))
    for k, n in enumerate(sizes):
        d = rp.Data(x[i:i + n], Fs=Fs, stream=st, flush=k == len(sizes) - 1)
        st, i = d.stream, i + n
        rx(d)
        messages += rx.take_messages()
    return messages

def decoded(messages, sent):
    """The signals sent that came out with a good check; nothing else may"""
    got = set()
    for m in messages:
        if m.crc_ok:
            bits = np.unpackbits(np.frombuffer(m.payload, np.uint8))[:len(sent[0][0])].astype(bool)
            i, = [i for i, s in enumerate(sent) if np.array_equal(s[0], bits)]
            d = m.fields["detection"]
            assert abs(d["freq"] - sent[i][1]) < 1.0 and abs(d["start"] - sent[i][2]) < 40
            got.add(i)
    return len(got)

@pytest.mark.parametrize("name", MODES)
def test_weak_signals(name):
    """At FT8 -18 dB, JT65A -22 dB, WSPR -27 dB: 20 of 20 seeds measured (half at about -20, -23.5, -29 dB)"""
    good = 0
    for seed in range(5):
        x, Fs, sent = capture(name, seed)
        good += decoded(receive(name, x, Fs), sent)
    assert good >= 4

def test_ft8_two_signals():
    good = 0
    for seed in range(5):
        x, Fs, sent = capture("ft8/standard", seed, snr=-15, signals=2)
        good += decoded(receive("ft8/standard", x, Fs), sent)
    assert good >= 9

def test_wspr_drift():
    """+-0.03 Hz/s (3 Hz over a transmission) searched"""
    good = 0
    for seed in range(4):
        x, Fs, sent = capture("wspr/wspr2", seed, snr=-26, drift=0.03)
        msgs = receive("wspr/wspr2", x, Fs, drift=0.036)
        good += decoded(msgs, sent)
        assert all(abs(m.fields["detection"]["drift"] - sent[0][3]) < 0.006 for m in msgs if m.crc_ok)
    assert good >= 3

@pytest.mark.parametrize("name", MODES)
def test_blocks(name):
    x, Fs, sent = capture(name, 1, snr=-17)
    whole = receive(name, x, Fs)
    cut = receive(name, x, Fs, cuts=3)
    key = lambda m: (m.sample, m.fields, m.payload, m.crc_ok)
    assert decoded(whole, sent) == 1 and list(map(key, cut)) == list(map(key, whole))

@pytest.mark.parametrize("name", [n if n == "ft8/standard" else pytest.param(n, marks=pytest.mark.kernels) for n in MODES])
def test_transmit(name):
    """The profile's transmit side makes the waveform the standard's encoder does (to a phase a symbol), and receives it"""
    sps, baud, k, modulate, *_ = MODES[name]
    rng = np.random.default_rng(2)
    bits = rng.integers(0, 2, k).astype(bool)
    out = rp.profile.load(name).tx()(rp.Data(bits, Fs=baud, sps=1, flush=True), at=1.0, flush=True)
    y = np.asarray(out.data)
    assert out.Fs == sps*baud
    start = int(round(out.Fs))
    want = fsk(ft8_tones(bits), sps) if name.startswith("ft8") else modulate(bits)
    got = y[start:start + len(want)].reshape(-1, sps)
    match = np.abs(np.sum(got*np.conj(want.reshape(-1, sps)), axis=1))/sps
    assert match.min() > 0.99
    x = np.concatenate((y, np.zeros(len(y)//8))) + noise(rng, len(y) + len(y)//8, -10, out.Fs)
    assert decoded(receive(name, x.astype(np.complex64), out.Fs), [(bits, 0.0, start)]) == 1
