"""RDS / RBDS groups and GPS legacy navigation subframes from their definitions, against encoders written here from
NRSC-4-A (2.3, annex A) and IS-GPS-200N (Table 20-XIV, 20.3.3)"""
import numpy as np
import pytest

import rpps as rp


def bits_of(v, n):
    return [(v >> i) & 1 for i in range(n - 1, -1, -1)]

def noise(n, sigma, seed):
    rng = np.random.default_rng(seed)
    return sigma*(rng.standard_normal(n) + 1j*rng.standard_normal(n))

def receive(name, x, Fs, sps, cuts=None, **params):
    rx, st, msgs, i = rp.profile.load(name, **params).rx(), None, [], 0
    sizes = [len(x)]
    if cuts is not None:
        rng, sizes = np.random.default_rng(cuts), []
        while sum(sizes) < len(x):
            sizes.append(min(int(rng.choice([0, 1, 53, 999, 8192])), len(x) - sum(sizes)))
    for k, n in enumerate(sizes):
        d = rp.Data(x[i:i + n].astype(np.complex64), Fs=Fs, sps=sps, stream=st, flush=k == len(sizes) - 1)
        st, i = d.stream, i + n
        rx(d)
        msgs += rx.take_messages()
    return msgs, st

# ---- RDS

OFFSETS = {"A": 0x0FC, "B": 0x198, "C": 0x168, "C'": 0x350, "D": 0x1B4}

def block(info, offset):
    r = info << 10
    for i in range(25, 9, -1):
        if r >> i & 1:
            r ^= 0b10110111001 << (i - 10) # x^10+x^8+x^7+x^5+x^4+x^3+1
    return bits_of(info, 16) + bits_of(r ^ OFFSETS[offset], 10)

def groups(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        g = [int(v) for v in rng.integers(0, 1 << 16, 4)]
        g[0] = 0x54A8
        g[1] = (g[1] & ~0x0800) | (k % 2) << 11 # B0: version A and B in turn
        out.append(g)
    return out

def rds_bits(gs):
    return np.array([b for g in gs for i, w in enumerate(g)
                     for b in block(w, ("A", "B", "C'" if g[1] >> 11 & 1 else "C", "D")[i])])

def rds_signal(bits, sps=8, cfo=0.0, phase=0.0, lead=41):
    d = np.cumsum(np.concatenate((np.random.default_rng(1).integers(0, 2, lead), bits, [0]*8))) % 2 # differential
    half = np.concatenate((np.ones(sps//2), -np.ones(sps//2)))
    x = np.kron(1 - 2*d, half)
    x = np.convolve(x, np.ones(2)/2) # (a little band limit)
    return x*np.exp(1j*(phase + 2*np.pi*cfo*np.arange(len(x))/(1187.5*sps)))

def check_rds(msgs, sent, least):
    got = [[m.fields["pi"]] + [m.fields["group_type"] << 12 | m.fields["version_b"] << 11 | m.fields["tp"] << 10 |
            m.fields["pty"] << 5 | m.fields["block2"], int.from_bytes(m.payload[:2], "big"),
            int.from_bytes(m.payload[2:4], "big")] for m in msgs if m.crc_ok is not False]
    assert len(got) >= least and all(g in sent for g in got)
    at = [sent.index(g) for g in got]
    assert at == sorted(at)

def test_rds_block_matches_definition():
    gs = groups(6)
    sent = rds_bits(gs)
    data = np.concatenate([bits_of(w, 16) for g in gs for w in g]).astype(bool)
    out = rp.Data(data, Fs=1, sps=1)*rp.code.load("words/rds")
    assert np.array_equal(np.asarray(out.data), sent.astype(bool))
    back = rp.Data(sent.astype(bool), Fs=1, sps=1)/rp.code.load("words/rds")
    assert np.array_equal(np.asarray(back.data), data) and not back.errors.any()

def test_rds_groups():
    gs = groups(60)
    x = rds_signal(rds_bits(gs), cfo=2.0, phase=1.0)
    msgs, st = receive("rds/groups", x + noise(len(x), 0.4, 2), 9500, 8)
    check_rds(msgs, gs, 55)
    assert st.est["align"]["locked"]

def test_rds_noise_margin():
    """Es/N0 11 dB a bit: at least 9 groups in 10 after lock, none wrong, over seeds"""
    sigma = np.sqrt(8/10**1.1/2)
    for seed in range(8):
        gs = groups(50, seed)
        x = rds_signal(rds_bits(gs), cfo=np.random.default_rng(seed).uniform(-3, 3), phase=seed, lead=30 + seed*13)
        msgs, _ = receive("rds/groups", x + noise(len(x), sigma, seed), 9500, 8)
        check_rds(msgs, gs, 36)

def test_rds_blocks():
    gs = groups(30)
    x = rds_signal(rds_bits(gs)) + noise(len(rds_signal(rds_bits(gs))), 0.5, 3)
    whole, _ = receive("rds/groups", x, 9500, 8)
    cut, _ = receive("rds/groups", x, 9500, 8, cuts=4)
    key = lambda m: (m.sample, m.fields, m.payload, m.crc_ok)
    assert len(whole) > 20 and list(map(key, cut)) == list(map(key, whole))

# ---- GPS

EQUATIONS = [(29, [1, 2, 3, 5, 6, 10, 11, 12, 13, 14, 17, 18, 20, 23]),
             (30, [2, 3, 4, 6, 7, 11, 12, 13, 14, 15, 18, 19, 21, 24]),
             (29, [1, 3, 4, 5, 7, 8, 12, 13, 14, 15, 16, 19, 20, 22]),
             (30, [2, 4, 5, 6, 8, 9, 13, 14, 15, 16, 17, 20, 21, 23]),
             (30, [1, 3, 5, 6, 7, 9, 10, 14, 15, 16, 17, 18, 21, 22, 24]),
             (29, [3, 5, 6, 8, 9, 10, 11, 13, 15, 19, 22, 23, 24])]

def word(d, d29, d30):
    """D1..D30 of data bits d1..d24 after a word ending d29, d30"""
    p = {29: d29, 30: d30}
    return [b ^ d30 for b in d] + [(p[s] + sum(d[i - 1] for i in terms)) % 2 for s, terms in EQUATIONS]

def solved(d22, d29, d30):
    """The word of 22 data bits with d23, d24 chosen so that D29 = D30 = 0 (words 2 and 10)"""
    for t in range(4):
        w = word(d22 + [t >> 1, t & 1], d29, d30)
        if w[28:] == [0, 0]:
            return d22 + [t >> 1, t & 1], w
    raise AssertionError("no solution")

def subframes(n, seed=0):
    rng = np.random.default_rng(seed)
    sent, bits = [], []
    prev = [0, 0]
    for k in range(n):
        data = []
        for i in range(10):
            d = [int(v) for v in rng.integers(0, 2, 24)]
            if i == 0:
                d[:8] = [1, 0, 0, 0, 1, 0, 1, 1]
            if i == 1:
                d = d[:22]
                d[:17], d[19:22] = bits_of(1000 + k, 17), bits_of(k % 5 + 1, 3)
            if i in (1, 9):
                d, w = solved(d[:22], *prev)
            else:
                w = word(d, *prev)
            prev = w[28:]
            data.append(d)
            bits += w
        sent.append(data)
    return sent, np.array(bits)

def gps_signal(bits, sps=20, cfo=0.0, phase=0.0, lead=77, invert=False, seed=5):
    all_ = np.concatenate((np.random.default_rng(seed).integers(0, 2, lead), bits, [0, 1]*20))
    x = np.repeat(1.0 - 2.0*(all_ ^ int(invert)), sps)
    x = np.convolve(x, np.ones(3)/3)
    return x*np.exp(1j*(phase + 2*np.pi*cfo*np.arange(len(x))/(50*sps)))

def check_gps(msgs, sent, first=0):
    assert all(m.crc_ok is not False for m in msgs)
    assert [m.fields["tow"] for m in msgs] == list(range(1000 + first, 1000 + len(sent)))
    for m, d in zip(msgs, sent[first:]):
        assert m.fields["preamble"] == 0x8B and m.fields["subframe"] == (m.fields["tow"] - 1000) % 5 + 1
        assert np.array_equal(np.unpackbits(np.frombuffer(m.payload, np.uint8))[:190], np.concatenate(d[2:])[:190]) # (word
        # 10's last two bits are its parity's, not the payload's)

def test_gps_words_match_definition():
    sent, bits = subframes(3)
    data = np.array(sent).reshape(-1).astype(bool)
    out = rp.Data(data, Fs=1, sps=1)*rp.code.load("words/gps_lnav")
    assert np.array_equal(np.asarray(out.data), bits.astype(bool))
    for inverted in (False, True): # the data come out the same either way once the word before is known
        back = rp.Data(bits.astype(bool) ^ inverted, Fs=1, sps=1)/rp.code.load("words/gps_lnav")
        got, errors = np.asarray(back.data), back.errors
        assert np.array_equal(got[24*10:], data[24*10:]) and not errors[10:].any()
        assert (errors[:1] != 0).any() == inverted

@pytest.mark.parametrize("invert", [False, True])
def test_gps_subframes(invert):
    sent, bits = subframes(6)
    x = gps_signal(bits, cfo=0.7, phase=0.5, invert=invert)
    msgs, st = receive("gps/lnav", x + noise(len(x), 0.8, 1), 1000, 20)
    check_gps(msgs, sent)
    assert st.est["align"]["locked"]

def test_gps_noise_margin():
    """Es/N0 12 dB a bit: every subframe, over seeds"""
    sigma = np.sqrt(20/10**1.2/2)
    for seed in range(5):
        sent, bits = subframes(5, seed)
        x = gps_signal(bits, cfo=np.random.default_rng(seed).uniform(-1, 1), phase=seed, lead=40 + 61*seed, invert=seed % 2 == 1, seed=seed)
        msgs, _ = receive("gps/lnav", x + noise(len(x), sigma, seed), 1000, 20)
        check_gps(msgs, sent)

def test_gps_blocks():
    sent, bits = subframes(4)
    x = gps_signal(bits)
    x = x + noise(len(x), 0.8, 2)
    whole, _ = receive("gps/lnav", x, 1000, 20)
    cut, _ = receive("gps/lnav", x, 1000, 20, cuts=3)
    check_gps(whole, sent)
    key = lambda m: (m.sample, m.fields, m.payload, m.crc_ok)
    assert list(map(key, cut)) == list(map(key, whole))

# ---- GPS from samples: profile gps/l1ca

def l1ca_samples(bits, prn, cn0, doppler, delay, seed, block=1 << 18):
    """Blocks of a C/A signal at 2.046 MS/s carrying `bits` (20 code periods each), the code rate following the Doppler"""
    rng = np.random.default_rng(seed)
    Fs = 2.046e6
    code = rp.sequence.load("gps_ca", prn=prn)[0]
    sigma = np.sqrt(Fs/10**(cn0/10)/2)
    total = int(len(bits)*0.02*Fs + delay)
    for a in range(0, total, block):
        n = np.arange(a, min(a + block, total))
        chips = (n - delay)*(1 + doppler/1575.42e6)/Fs*1.023e6
        bit = np.floor(chips/20460).astype(np.int64)
        sym = np.where((bit >= 0) & (bit < len(bits)), (1.0 - 2.0*bits)[np.clip(bit, 0, len(bits) - 1)], 1.0)
        x = code[np.floor(chips).astype(np.int64) % 1023]*sym*np.exp(1j*(2*np.pi*doppler*n/Fs + 0.4))
        x += sigma*(rng.standard_normal(len(n)) + 1j*rng.standard_normal(len(n)))
        yield x.astype(np.complex64), a + len(n) >= total

@pytest.mark.parametrize("seed", [0, 1])
def test_gps_l1ca_from_samples(seed):
    """C/N0 40 dB-Hz, a random satellite, Doppler within 5 kHz and code phase: both subframes (10 of 10 seeds measured at
    40 and at 38 dB-Hz)"""
    rng = np.random.default_rng(seed)
    sent, bits = subframes(2, seed)
    bits = np.concatenate((rng.integers(0, 2, 15), bits, [0, 1]*4))
    prn, doppler, delay = int(rng.integers(1, 33)), float(rng.uniform(-5000, 5000)), float(rng.uniform(0, 2046))
    rx, st, msgs = rp.profile.load("gps/l1ca", prn=prn, acquire=1).rx(), None, []
    for x, last in l1ca_samples(bits, prn, 40.0, doppler, delay, seed):
        d = rp.Data(x, Fs=2.046e6, sps=2, stream=st, flush=last)
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    check_gps(msgs, sent)
    assert st.est["follow"]["locked"] and abs(st.est["follow"]["freq"] - doppler) < 3

def _value(bits):
    return int("".join(map(str, bits)), 2)

def test_the_l1ca_transmitter_sends_the_icds_signal():
    """The profile's transmitter: subframes of the fields and payload given, every word's parity, the t bits solved
    (20.3.5.2), each bit 20 periods of the C/A code at 2 samples a chip: the samples written here from IS-GPS-200"""
    sent, bits = subframes(2, 3)
    fields = [{"preamble": _value(d[0][:8]), "tlm_message": _value(d[0][8:22]), "integrity": d[0][22], "reserved": d[0][23],
               "tow": _value(d[1][:17]), "alert": d[1][17], "anti_spoof": d[1][18], "subframe": _value(d[1][19:22])}
              for d in sent]
    payload = np.concatenate([np.concatenate(d[2:])[:190] for d in sent]).astype(bool) # (word 10's t bits: solved)
    tx = rp.profile.load("gps/l1ca", prn=7).tx()
    out = tx(rp.Data(payload, Fs=50, sps=1, flush=True), fields=fields)
    assert out.Fs == 2.046e6
    code = rp.sequence.load("gps_ca", prn=7)[0]
    n = np.arange(len(bits)*40920)
    want = np.repeat(1.0 - 2.0*bits, 40920)*code[(n//2) % 1023]
    y = np.asarray(out.data)
    assert len(y) >= len(want) and not np.any(y[len(want):]) # (then the pulse's tail, at the flush)
    assert np.allclose(y[:len(want)]/y[0]*want[0], want, atol=1e-5)
