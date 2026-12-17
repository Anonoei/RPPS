"""IEEE 802.11ah S1G_1M, the SIG (profile/ieee80211ah/sig_1m) and the data field at MCS 0 (ieee80211ah/mcs0_1m), against bursts built here in numpy"""
import zlib

import numpy as np
import pytest

import rpps as rp

LTF = [1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1, -1, -1, 1, -1, 1, 1, 1, -1]
USED = [k for k in range(-13, 14) if k]
DATA = [k for k in USED if abs(k) != 7]

def polarity():
    s, out = [1]*7, []
    for _ in range(127):
        b = s[6] ^ s[3]
        s = [b] + s[:6]
        out.append(1 - 2*b)
    return out

def crc4(bits):
    c = 0xF
    for b in bits:
        top = ((c >> 3) & 1) ^ b
        c = ((c << 1) & 0xF) ^ (3 if top else 0)
    return c ^ 0xF

def sig_bits(mcs, length, short_gi=0, aggregation=0, travelling=0, ndp=0):
    lsb = lambda v, n: [(v >> i) & 1 for i in range(n)]
    f = [0, 0, short_gi, 0, 0, 0, 0] + lsb(mcs, 4) + [aggregation] + lsb(length, 9) + [0, 0, 0, travelling, ndp]
    c = crc4(f)
    return f + [(c >> (3 - i)) & 1 for i in range(4)] + [0]*6

def convolve(bits):
    reg, out = 0, []
    for b in bits:
        reg = (reg >> 1) | (b << 6)
        out += [bin(reg & 0o133).count("1") & 1, bin(reg & 0o171).count("1") & 1]
    return out

def symbol(cells, cp):
    f = np.zeros(32, complex)
    for k, v in cells.items():
        f[k % 32] = v
    t = np.fft.ifft(f)*32/np.sqrt(26)
    return np.concatenate((t[32 - cp:], t)) if cp else t

def burst(bits, rng, data_symbols=20):
    stf = symbol({k: (1 + 1j)*np.sqrt(26/9)*s for k, s in zip((-12, -8, -4, 4, 8, 12), (0.5, -1, 1, -1, -1, -0.5))}, 0)
    out = [np.tile(stf, 5)] # four symbols of 40 samples, of period 8
    ltf = dict(zip(USED, LTF))
    out += [symbol(ltf, 16), symbol(ltf, 0), symbol(ltf, 8), symbol(ltf, 8)]
    coded = convolve(bits)
    s = [1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1]
    p = polarity()
    for n in range(6 + data_symbols):
        if n < 6:
            twelve = coded[12*n:12*n + 12]
            x = twelve + [b ^ t for b, t in zip(twelve, s)]
            sent = [0]*24
            for k in range(24):
                sent[3*(k % 8) + k//8] = x[k]
        else:
            sent = list(rng.integers(0, 2, 24))
        cells = {k: 2*b - 1 for k, b in zip(DATA, sent)}
        sign = p[n % 127]*(1 if n % 2 == 0 else -1)
        cells[-7], cells[7] = sign, -sign
        out.append(symbol(cells, 8))
    return np.concatenate(out)

def receive(x, block=1 << 20):
    rx, st, msgs = rp.profile.load("ieee80211ah/sig_1m").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=1e6, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return [m for m in msgs if m.kind == "sig"]

def on_air(bursts, seed, noise=0.03, cfo=0.0, taps=(1,)):
    rng = np.random.default_rng(seed)
    parts = [np.zeros(1500, complex)]
    for b in bursts:
        parts += [np.convolve(b, taps), np.zeros(1500, complex)]
    x = np.concatenate(parts)
    x = x*np.exp(2j*np.pi*cfo*np.arange(len(x))/1e6)
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

CASES = [(0, 100, 0), (1, 256, 1), (10, 37, 0), (2, 511, 1)]

def test_the_check():
    assert rp.link.load("crc/crc4_ieee80211ah").encoder.compute_bits(np.array(sig_bits(3, 77)[:26], bool)) == crc4(sig_bits(3, 77)[:26])

@pytest.mark.parametrize("cfo, taps", [(0.0, (1,)), (2500.0, (1, 0.3j)), (-4100.0, (0.8, 0, -0.25))])
def test_sig_fields(cfo, taps):
    rng = np.random.default_rng(3)
    x = on_air([burst(sig_bits(m, n, short_gi=g), rng) for m, n, g in CASES], 1, cfo=cfo, taps=taps)
    got = [(m.fields["mcs"], m.fields["length"], m.fields["short_gi"]) for m in receive(x) if m.crc_ok]
    assert got == CASES

def test_however_it_is_cut():
    rng = np.random.default_rng(4)
    x = on_air([burst(sig_bits(m, n, short_gi=g), rng) for m, n, g in CASES], 2)
    assert [(m.sample, m.fields["length"]) for m in receive(x, 2311)] == [(m.sample, m.fields["length"]) for m in receive(x)]

def test_a_sig_that_does_not_check():
    bits = sig_bits(0, 100)
    bits[14] ^= 1
    assert not [m for m in receive(on_air([burst(bits, np.random.default_rng(5))], 3)) if m.crc_ok]

# SIGs as read from real HaLow frames (IQEngine, 802.11ah WiFi HaLow 1 MHz, channel 43), their 26 bits before the CRC
ON_AIR = [
    ("00001010000111101010010010", {"mcs": 0, "length": 87, "aggregation": 1, "response": 1, "travelling_pilots": 1}),
    ("00101010101011111000000010", {"mcs": 10, "length": 31, "aggregation": 0, "short_gi": 1, "travelling_pilots": 1}),
    ("00001010100110111010110010", {"mcs": 2, "length": 349, "aggregation": 1, "response": 1, "travelling_pilots": 1}),
    ("00001010101001001110010010", {"mcs": 10, "length": 114, "aggregation": 0, "response": 1, "travelling_pilots": 1}),
]

@pytest.mark.parametrize("sent, said", ON_AIR)
def test_a_sig_from_the_air(sent, said):
    f = [int(c) for c in sent]
    c = crc4(f)
    x = on_air([burst(f + [(c >> (3 - i)) & 1 for i in range(4)] + [0]*6, np.random.default_rng(6))], 4)
    got = [m.fields for m in receive(x) if m.crc_ok]
    assert len(got) == 1 and {k: got[0][k] for k in said} == said
    assert got[0]["reserved"] == 1 and got[0]["ldpc_extra"] == 1 and got[0]["ndp"] == 0 # (BCC sets the LDPC bit)

@pytest.mark.parametrize("mcs, length, short_gi", CASES)
def test_the_transmitter_sends_the_training_fields_and_the_sig(mcs, length, short_gi):
    """Sample by sample against the burst built here (its short training field as measured off a transmission)"""
    tx = rp.profile.load("ieee80211ah/sig_1m").tx()
    fields = {"sig": {"mcs": mcs, "length": length, "short_gi": short_gi, "nsts": 0, "coding": 0, "ldpc_extra": 0, "stbc": 0,
                      "reserved": 0, "aggregation": 0, "response": 0, "smoothing": 0, "travelling_pilots": 0, "ndp": 0}}
    outs = [tx([{"sig": np.zeros(0, bool)}], fields=[fields], rate=1e6), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    want = burst(sig_bits(mcs, length, short_gi=short_gi), None, data_symbols=0)
    lag = int(np.argmax(np.abs(np.correlate(x, want, "valid")))) if len(x) > len(want) else 0
    got = x[lag:lag + len(want)]
    scale = np.vdot(want, got)/np.vdot(want, want)
    assert np.linalg.norm(got - scale*want) < 0.01*np.linalg.norm(got)

def ampdu(mpdu, seed):
    """The PPDU of one MPDU (bytes, less its FCS) at MCS 0 as an A-MPDU, with travelling pilots, built here"""
    def lsb(data):
        return [(b >> i) & 1 for b in data for i in range(8)]
    body = mpdu + zlib.crc32(mpdu).to_bytes(4, "little")
    head = [1, 0, 0, 0] + [(len(body) >> i) & 1 for i in range(12)]
    c = 0xFF
    for b in head:
        top = ((c >> 7) & 1) ^ b
        c = ((c << 1) & 0xFF) ^ (7 if top else 0)
    records = head + [((c ^ 0xFF) >> (7 - i)) & 1 for i in range(8)] + lsb(b"N" + body)
    records += [0]*(-len(records) % 32)
    nsym = -(-(8 + len(records) + 6)//12)
    bits = [0]*8 + records
    bits += [0]*(12*nsym - len(bits))
    state = [(seed >> i) & 1 for i in range(7)]
    for i in range(len(bits)):
        b = state[6] ^ state[3]
        state = [b] + state[:6]
        bits[i] ^= b
    bits[-6:] = [0]*6
    coded, p = convolve(bits), polarity()
    f = sig_bits(0, nsym, aggregation=1, travelling=1)
    f[4] = f[6] = 1 # (the LDPC bit, set with BCC, and the reserved one)
    f[26:30] = [(crc4(f[:26]) >> (3 - i)) & 1 for i in range(4)]
    first = burst(f, None, data_symbols=0)
    out = [first]
    for n in range(nsym):
        sent = [0]*24
        for k in range(24):
            sent[3*(k % 8) + k//8] = coded[24*n + k]
        a = -13 + (11 + 5*(n % 13)) % 13
        pilots = (a, a + 14)
        data = [k for k in USED if k not in pilots]
        cells = {k: 2*b - 1 for k, b in zip(data, sent)}
        sign = 1.5*p[(n + 6) % 127]*(1 if n % 2 == 0 else -1)
        cells[a], cells[a + 14] = sign, -sign
        out.append(symbol(cells, 8))
    return np.concatenate(out), nsym

def mpdus():
    rng = np.random.default_rng(8)
    return [b"\x88\x03" + bytes(rng.integers(0, 256, n, dtype=np.uint8)) for n in (40, 117, 63)]

def receive_data(x, block=1 << 20):
    rx, st, msgs = rp.profile.load("ieee80211ah/mcs0_1m").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=1e6, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

@pytest.mark.parametrize("cfo, taps, block", [(0.0, (1,), 1 << 20), (-3600.0, (0.9, 0.2j), 3001)])
def test_the_data_field(cfo, taps, block):
    built = [ampdu(m, s) for m, s in zip(mpdus(), (93, 24, 101))]
    msgs = receive_data(on_air([b for b, _ in built], 7, noise=0.02, cfo=cfo, taps=taps), block)
    assert [m.fields["length"] for m in msgs if m.kind == "sig"] == [n for _, n in built]
    assert [bytes(m.payload) for m in msgs if m.kind == "psdu" and m.crc_ok] == mpdus()

def test_a_data_field_at_another_rate_gives_its_sig_alone():
    msgs = receive_data(on_air([burst(sig_bits(2, 40, travelling=1), np.random.default_rng(9), 40)], 8))
    assert [(m.kind, m.fields["mcs"]) for m in msgs if m.crc_ok] == [("sig", 2)]

@pytest.mark.parametrize("which, seed", [(0, 93), (1, 24), (2, 101)])
def test_the_transmitter_sends_the_data_field(which, seed):
    """Sample by sample against the PPDU built here, the pad and the tail included"""
    mpdu = mpdus()[which]
    tx = rp.profile.load("ieee80211ah/mcs0_1m").tx()
    bits = np.unpackbits(np.frombuffer(mpdu, np.uint8)).astype(bool)
    outs = [tx([{"data": bits}], fields=[{"scr": {"seed": seed}}], rate=1e6), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    want, _ = ampdu(mpdu, seed)
    lag = int(np.argmax(np.abs(np.correlate(x, want, "valid")))) if len(x) > len(want) else 0
    got = x[lag:lag + len(want)]
    assert len(got) == len(want)
    scale = np.vdot(want, got)/np.vdot(want, want)
    assert np.linalg.norm(got - scale*want) < 0.01*np.linalg.norm(got)
