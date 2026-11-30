"""Waveform sets and the keying that picks one a symbol (rpps.sequence.waveforms, rpps.symbol.Keying)"""
from math import erf

import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError

def bits_of(rng, n):
    return rng.integers(0, 2, n).astype(bool)

def chips_data(x, Fs=1e6, **kw):
    """x as chips arriving at a receiver"""
    d = rp.Data(np.asarray(x, np.complex64), Fs=Fs, sps=1, **kw)
    return d.derive(d.data, rp.Category.SYMBOL, rp.dtype.SYMBOLS, rp.base.Mod, dict(d.ctx))

def noise(rng, n, var):
    return np.sqrt(var/2)*(rng.standard_normal(n) + 1j*rng.standard_normal(n))

def send(k, bits):
    return np.asarray((rp.Data(bits, Fs=1e6, sps=1, flush=True) * k).data)

def receive(k, x):
    return np.asarray((chips_data(x) / k).data)

# ---- the sets

def test_generators_are_what_they_say():
    t = rp.sequence.tones(8, 8)
    assert np.allclose(t.waveforms @ t.waveforms.conj().T, 8*np.eye(8))
    half = rp.sequence.tones(4, 16, spacing=0.5) # orthogonal only with the phase known
    g = half.waveforms @ half.waveforms.conj().T
    assert np.allclose(g.real, 16*np.eye(4), atol=1.5) and not half.has_fft
    h = rp.sequence.walsh(16)
    assert np.array_equal(h.waveforms @ h.waveforms.T, 16*np.eye(16))
    c = rp.sequence.cyclic(rp.sequence.chirp(64))
    assert c.count == 64 and np.allclose(c.waveforms @ c.waveforms.conj().T, 64*np.eye(64), atol=1e-9)
    assert np.allclose(c[3], np.roll(c[0], -3))
    z = rp.sequence.cyclic(rp.sequence.zadoff_chu(5, 63), step=9)
    assert z.count == 7 and np.allclose(z.waveforms @ z.waveforms.conj().T, 63*np.eye(7))
    assert np.allclose(rp.sequence.chirp(63)[:2], np.exp(1j*np.pi*(np.arange(2)**2/63 - np.arange(2))))

@pytest.mark.parametrize("s", [rp.sequence.tones(8, 32), rp.sequence.tones(16, 16, spacing=1, first=-3.25),
                               rp.sequence.tones(5, 32, spacing=3), rp.sequence.cyclic(rp.sequence.chirp(128)),
                               rp.sequence.cyclic(rp.sequence.chirp(100), step=7), rp.sequence.cyclic(rp.sequence.zadoff_chu(5, 63), 9)],
                         ids=lambda s: f"{s.name}{s.count}x{s.length}")
def test_fft_backend_is_the_matrix_product(s, rng):
    x = noise(rng, 5*s.length, 1.0)
    assert s.has_fft
    assert np.allclose(s.correlate(x, "fft"), s.correlate(x, "matrix"), atol=1e-9)

def test_a_chirp_set_is_dechirping(rng):
    """The cyclic set's metric is the dechirped block's spectrum"""
    N = 128
    u = rp.sequence.chirp(N)
    x = noise(rng, 4*N, 1.0)
    dechirped = np.abs(np.fft.fft(x.reshape(4, N)*np.conj(u), axis=1))
    assert np.allclose(np.abs(rp.sequence.cyclic(u).correlate(x)), dechirped)

def test_definitions(config_layer, tmp_path):
    root = tmp_path
    config_layer(root)
    (root / "sequence" / "mine").mkdir(parents=True)
    defs = {"written": '{"type": "waveforms", "waveforms": [[1, 1], [[0, 1], {"mag": 1, "pha": -90}]]}',
            "fsk": '{"type": "tones", "count": {"param": "m"}, "length": 8, "map": "gray", "params": {"m": {"default": 4}}}',
            "css": '{"type": "cyclic", "length": 32, "count": 8, "step": 4}',
            "zc": '{"type": "cyclic", "shifted": [1, [0, 1], -1], "map": [2, 0, 1]}',
            "had": '{"type": "walsh", "length": 8, "bit_order": "lsb"}',
            "bad": '{"type": "tones", "count": 9, "length": 8}', "less": '{"type": "walsh"}'}
    for name, text in defs.items():
        (root / "sequence" / "mine" / f"{name}.json").write_text(text)
    assert np.allclose(rp.sequence.load("mine/written").waveforms, [[1, 1], [1j, -1j]])
    fsk = rp.sequence.load("mine/fsk")
    assert fsk.count == 4 and list(fsk.labels) == [0, 1, 3, 2]
    assert rp.sequence.load("mine/fsk", m=8).count == 8
    assert rp.sequence.load("mine/css").count == 8
    assert list(rp.sequence.load("mine/zc").labels) == [2, 0, 1]
    assert rp.sequence.load("mine/had").bit_order == "lsb"
    for bad in ("mine/bad", "mine/less"):
        with pytest.raises(ConfigError):
            rp.sequence.load(bad)

def test_keying_refuses_what_it_cannot_carry():
    for bad in (rp.sequence.tones(3, 8), rp.sequence.load("barker11")):
        with pytest.raises(ValueError):
            rp.symbol.Keying(bad)
    with pytest.raises(ValueError):
        rp.symbol.Keying(rp.sequence.tones(4, 8), pair=True)
    with pytest.raises(ValueError):
        rp.symbol.Keying(rp.sequence.tones(4, 8), noise="guess")
    with pytest.raises(ValueError):
        rp.symbol.Spread(rp.sequence.load("ieee802154_2450"))

@pytest.mark.parametrize("mapping,order", [("natural", "msb"), ("gray", "msb"), ("natural", "lsb"), ([2, 0, 3, 1], "msb")])
def test_labels_and_bit_order(mapping, order):
    s = rp.sequence.tones(4, 8, map=mapping, bit_order=order)
    k = rp.symbol.Keying(s)
    bits = np.array([0, 1, 1, 0, 0, 0, 1, 1], bool)
    x = send(k, bits).reshape(4, 8)
    entry = np.argmax(np.abs(s.correlate(x.reshape(-1))), axis=1)
    value = [2*a + b if order == "msb" else a + 2*b for a, b in bits.reshape(4, 2).astype(int)]
    assert [int(s.labels[e]) for e in entry] == value
    assert np.array_equal(receive(k, x.reshape(-1)) < 0, bits)

# ---- error rates

def orthogonal_ber(M, ebn0_db):
    """Bit error rate of M orthogonal waveforms detected noncoherently (Proakis, Digital Communications, 4.5)"""
    k = int(np.log2(M))
    g = k*10**(ebn0_db/10)
    a = np.sqrt(2*g) # The right waveform's correlation is Rician (a), the M - 1 others Rayleigh: right when it is the largest
    r, dr = np.linspace(0, a + 12, 20001, retstep=True)
    rician = r*np.exp(-(r - a)**2/2)*np.exp(-a*r)*np.i0(a*r)
    ps = np.sum(rician*(1 - (1 - np.exp(-r*r/2))**(M - 1)))*dr
    return ps*M/2/(M - 1)

def ber(k, ebn0_db, symbols, rng, phase=True):
    nb = symbols*k.bits_per_symbol
    bits = bits_of(rng, nb)
    x = send(k, bits)
    var = k.waveforms.length/(k.bits_per_symbol*10**(ebn0_db/10)) # Es = N (unit samples)
    if phase:
        x = x*np.exp(2j*np.pi*rng.random())
    return np.mean((receive(k, x + noise(rng, len(x), var)) < 0) != bits)

@pytest.mark.parametrize("M,ebn0", [(2, 9.0), (4, 7.0), (16, 5.0)])
def test_mfsk_noncoherent_ber_is_the_theory(M, ebn0, rng):
    k = rp.symbol.Keying(rp.sequence.tones(M, M))
    got, want = ber(k, ebn0, 60000, rng), orthogonal_ber(M, ebn0)
    assert 0.85*want < got < 1.15*want, (got, want) # (about 500+ errors: 3 sigma is within 13%)

def test_coherent_beats_noncoherent(rng):
    s = rp.sequence.tones(2, 8)
    known = ber(rp.symbol.Keying(s, coherent=True), 7.0, 100000, rng, phase=False)
    unknown = ber(rp.symbol.Keying(s), 7.0, 100000, rng, phase=False)
    theory = 0.5*(1 - erf(np.sqrt(10**0.7/2))) # Q(sqrt(Eb/N0))
    assert 0.8*theory < known < 1.2*theory and known < 0.75*unknown

@pytest.mark.parametrize("method", ["matrix", "fft"])
def test_chirp_spread_spectrum_under_the_noise(method, rng):
    """128 cyclic shifts of a chirp: 7 bits a symbol at -7.4 dB SNR per sample, as orthogonal signalling should do"""
    k = rp.symbol.Keying(rp.sequence.cyclic(rp.sequence.chirp(128), map="gray"), method=method)
    ebn0 = 5.0
    assert 10*np.log10(7*10**(ebn0/10)/128) < -4
    got, want = ber(k, ebn0, 8000, rng), orthogonal_ber(128, ebn0)
    assert 0.6*want < got < 1.4*want, (got, want) # (bits of a symbol error come together: fewer independent events)

def test_walsh_roundtrip(rng):
    k = rp.symbol.Keying(rp.sequence.walsh(64))
    bits = bits_of(rng, 600)
    x = send(k, bits)*np.exp(0.9j)
    assert len(x) == 6400 and np.array_equal(receive(k, x + noise(rng, len(x), 2.0)) < 0, bits)

# ---- soft output

def test_unscaled_llrs_are_correlation_differences(rng):
    """The +-1 sets: the best |correlation| of each bit value, one less the other"""
    code = rp.sequence.load("ieee802154_2450")
    x = (code.spread(np.ones(20), index=rng.integers(0, 16, 20)) + noise(rng, 640, 1.0).real).astype(np.complex64)
    mag = np.abs(x.reshape(20, 32) @ code.chips.T)
    bit = ((np.arange(16)[:, None] >> np.arange(4)) & 1) # (least significant first)
    want = np.stack([mag[:, bit[:, b] == 0].max(axis=1) - mag[:, bit[:, b] == 1].max(axis=1) for b in range(4)], axis=1)
    assert np.allclose(receive(rp.symbol.Keying(code), x), want.reshape(-1), atol=1e-4)

@pytest.mark.parametrize("coherent", [False, True])
def test_noise_estimate_scales_the_llrs(coherent, rng):
    s = rp.sequence.walsh(64, 16)
    bits = bits_of(rng, 4000)
    x = send(rp.symbol.Keying(s), bits)
    var = 16.0
    y = x + noise(rng, len(x), var)
    est = receive(rp.symbol.Keying(s, noise="estimate", coherent=coherent), y)
    given = receive(rp.symbol.Keying(s, noise=var, coherent=coherent), y)
    plain = receive(rp.symbol.Keying(s, coherent=coherent), y)
    assert np.allclose(given, plain*2/var, rtol=1e-5)
    m = np.abs(given) > 1
    assert abs(np.median(est[m]/given[m]) - 1) < 0.1

# ---- bits on the phase

def test_phase_bits_of_one_waveform_are_differential_spreading(rng):
    """A set of one waveform: the same chips and LLRs as constellation, Differential, Spread"""
    barker = rp.sequence.load("barker11")
    c, d, s = rp.symbol.load("qpsk_axes"), rp.symbol.Differential(), rp.symbol.Spread(barker)
    k = rp.symbol.Keying(barker, phase="qpsk_axes")
    bits = bits_of(rng, 200)
    x = send(k, bits)
    assert np.allclose(x, np.asarray((rp.Data(bits, flush=True) * c * d * s).data), atol=1e-5)
    y = x*np.exp(0.3j) + noise(rng, len(x), 0.5)
    want = np.asarray((chips_data(y) / s / d / c).data)
    assert np.allclose(receive(k, y), want, rtol=1e-4)

def test_complementary_codes_are_the_published_table():
    """IEEE 802.11b-1999 Table 109: the four 5.5 Mb/s code words (phi1 = 0), d2 d3 = 00, 01, 10, 11"""
    j = 1j
    table = [[j, 1, j, -1, j, 1, -j, 1], [-j, -1, -j, 1, j, 1, -j, 1], [-j, 1, -j, -1, -j, 1, j, 1], [j, -1, j, 1, -j, 1, j, 1]]
    s = rp.sequence.load("cck_4")
    assert np.array_equal(s.waveforms, np.array(table)) and list(s.labels) == [0, 1, 2, 3] and s.rotate == (0, 180)

def cck(phi2, phi3, phi4):
    """The code word of equation (1) of 18.4.6.5, phi1 = 0"""
    e = lambda a: np.exp(1j*a)
    return np.array([e(phi2 + phi3 + phi4), e(phi3 + phi4), e(phi2 + phi4), -e(phi4), e(phi2 + phi3), e(phi3), -e(phi2), 1])

def test_complementary_codes_11():
    s = rp.sequence.load("cck_64")
    q = np.pi/2*np.arange(4) # Table 110, binary coded
    for v in range(64):
        assert np.allclose(s[v], cck(q[v >> 4], q[(v >> 2) & 3], q[v & 3])), v
    g = np.abs(s.waveforms @ s.waveforms.conj().T)
    assert np.allclose(np.diag(g), 8) and np.max(g - 8*np.eye(64)) < 8 - 1

def test_complementary_code_symbols_follow_the_phase_table():
    """Table 108: d0 d1 change phi1 by 0, 90, 180, 270 degrees (00, 01, 11, 10), odd symbols by 180 more"""
    k = rp.symbol.Keying(rp.sequence.load("cck_4"), phase="qpsk_axes")
    bits = np.array([0,1,0,0,  1,1,0,0,  1,0,0,0,  0,0,0,0], bool)
    last = send(k, bits).reshape(4, 8)[:, 7] # chip c7 carries the symbol's phase
    ph = np.round(np.degrees(np.angle(np.concatenate(([1], last)))))
    # d0 d1 = 01, 11, 10, 00 on symbols 0..3: 90, then 180 + 180, then 270, then 0 + 180
    assert list(np.diff(ph) % 360) == [90, 0, 270, 180]

@pytest.mark.parametrize("name,sigma2", [("cck_4", 0.4), ("cck_64", 0.25)])
def test_complementary_keying_through_noise_and_a_turned_carrier(name, sigma2, rng):
    k = rp.symbol.Keying(rp.sequence.load(name), phase="qpsk_axes", noise="estimate")
    assert k.bits_per_symbol == (4 if name == "cck_4" else 8)
    bits = bits_of(rng, 8000)
    x = send(k, bits)*np.exp(1.1j)
    got = receive(k, x + noise(rng, len(x), sigma2)) < 0
    assert np.mean(got[8:] != bits[8:]) < 5e-3 # (the first symbol's change has no reference)

def test_rates():
    d = rp.Data(np.zeros(32, bool), Fs=250e3, sps=1)
    zig = rp.symbol.Keying(rp.sequence.load("ieee802154_2450"), pair=True)
    chips = d * zig
    assert chips.Fs == pytest.approx(1e6) and (chips / zig).Fs == pytest.approx(62.5e3)
    for name, phase in (("barker11", "bpsk"), ("barker11", "qpsk_axes"), ("cck_4", "qpsk_axes"), ("cck_64", "qpsk_axes")):
        k = rp.symbol.Keying(rp.sequence.load(name), phase=phase)
        assert (rp.Data(np.zeros(32, bool), Fs=1e6, sps=1) * k).Fs == pytest.approx(11e6), name # (the chip rate holds)
    own = rp.symbol.Keying(rp.sequence.walsh(8, 1), phase="bpsk")
    assert (rp.Data(np.zeros(32, bool), Fs=1e6, sps=1) * own).Fs == pytest.approx(8e6)

# ---- streaming

def in_blocks(k, x, cuts, make):
    ctx, out, i = {}, [], 0
    for n, c in enumerate(cuts):
        d = make(x[i:i + c])
        d = d.derive(d.data, d.CAT, d.DT, ctx={**ctx, **({"flush": True} if n == len(cuts) - 1 else {})}, rep=d.REP)
        o = k(d)
        ctx, i = dict(o.ctx), i + c
        out.append(np.asarray(o.data))
    return np.concatenate(out)

def cuts(n):
    return ([n], [n//3, n//3, n - 2*(n//3)], [1]*60 + [0, n - 60], [7]*(n//7) + [n % 7])

STREAMS = {"phase": lambda: rp.symbol.Keying(rp.sequence.load("cck_64"), phase="qpsk_axes", noise="estimate"),
           "tones": lambda: rp.symbol.Keying(rp.sequence.tones(8, 16), noise="estimate"),
           "pair": lambda: rp.symbol.Keying(rp.sequence.load("ieee802154_2450"), pair=True, noise="estimate")}

@pytest.mark.parametrize("which", STREAMS)
def test_decoding_does_not_depend_on_the_blocks(which, rng, monkeypatch):
    monkeypatch.setattr(rp.symbol.Keying, "WINDOW", 5)
    monkeypatch.setattr(rp.symbol.Keying, "CHUNK", 200) # (a few symbols at a time)
    k = STREAMS[which]()
    x = send(k, bits_of(rng, 24*k.bits_per_symbol))
    x = x + noise(rng, len(x), 0.05)
    out = [in_blocks(lambda d: d / op, x, c, chips_data) for c in cuts(len(x)) for op in [STREAMS[which]()]]
    assert len(out[0]) == 24*k.bits_per_symbol
    for got in out[1:]:
        # (the phase bits' demapper takes its noise from the block: their scale moves with it, as a Constellation's)
        if which == "phase":
            assert np.array_equal(got < 0, out[0] < 0)
            assert np.allclose(got.reshape(-1, 8)[:, 2:], out[0].reshape(-1, 8)[:, 2:], rtol=1e-4)
        else:
            assert np.allclose(got, out[0], rtol=1e-4)

@pytest.mark.parametrize("which", STREAMS)
def test_encoding_does_not_depend_on_the_blocks(which, rng):
    bits = bits_of(rng, 24*STREAMS[which]().bits_per_symbol)
    out = [in_blocks(lambda d: d * op, bits, c, rp.Data) for c in cuts(len(bits)) for op in [STREAMS[which]()]]
    for got in out[1:]:
        assert np.allclose(got, out[0], atol=1e-5)

def test_control_changes_the_set_between_symbols(rng):
    """Barker bits, then complementary codes, then Barker: the phase reference carries over and the rotation restarts"""
    tx, rx = (rp.symbol.Keying(rp.sequence.load("barker11"), phase="bpsk") for _ in range(2))
    plan = [("barker11", "bpsk", 10), ("cck_64", "qpsk_axes", 5), ("barker11", "bpsk", 6), ("cck_4", "qpsk_axes", 3)]
    ctx_t, ctx_r, sent, got = {}, {}, [], []
    for name, phase, symbols in plan:
        tx.control(name=name, phase=phase)
        rx.control(name=name, phase=phase)
        bits = bits_of(rng, symbols*tx.bits_per_symbol)
        d = rp.Data(bits)
        o = d.derive(d.data, d.CAT, d.DT, ctx=ctx_t, rep=d.REP) * tx
        r = chips_data(o.data)
        back = r.derive(r.data, r.CAT, r.DT, ctx=ctx_r, rep=r.REP) / rx
        ctx_t, ctx_r = dict(o.ctx), dict(back.ctx)
        sent.append(bits)
        got.append(np.asarray(back.data) < 0)
    assert np.array_equal(np.concatenate(got), np.concatenate(sent))
