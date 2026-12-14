"""NXDN traffic channels from their definitions (profile/nxdn/traffic), against a transmitter written here from g4klx's
MMDVMHost (NXDNControl.cpp's scrambler, NXDNLICH.cpp, NXDNSACCH.cpp, NXDNFACCH1.cpp, NXDNUDCH.cpp, NXDNCRC.cpp)"""
import numpy as np
import pytest

from support.radio_tx import field, octets, conv, puncture, crc, rrc, fsk, receive

SCRAMBLER = bytes.fromhex("00000082A0888A00A2A8828A820220088A20AAA28208228AAA0828882828000A028220288"
                          "22AAA202280A88A08A0AA02")
LEVEL = {(0, 1): 3, (0, 0): 1, (1, 0): -1, (1, 1): -3}
G = ((0, 3, 4), (0, 1, 2, 4))
CRC = {6: (0x27, 0x3F), 12: (0x80F, 0xFFF), 15: (0x4CC5, 0x7FFF)}

def coded(bits, width, pattern, cols, size):
    """The bits and their CRC, 4 flush bits, rate 1/2, punctured, interleaved over `cols` columns"""
    poly, init = CRC[width]
    word = np.concatenate((bits, field(crc(bits, width, poly, init), width)))
    sent = puncture(conv(word, G, 4), pattern)
    assert len(sent) == size
    out = np.zeros(size, np.uint8)
    for i, b in enumerate(sent):
        out[size//cols*(i % cols) + i//cols] = b
    return out

def sacch(bits26):
    return coded(bits26, 6, [1, 1, 1, 1, 1, 0], 12, 60)

def facch1(bits80):
    return coded(bits80, 12, [1, 0, 1, 1], 16, 144)

def udch(bits184):
    return coded(bits184, 15, [1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1], 12, 348)

def frame(rng, rfct, usc, option, sa=None, first=None, second=None, data=None, body=None):
    """A frame's 384 bits; body: its 348 after the LICH before the channels are written over them (voice)"""
    lich = np.concatenate((field(rfct, 2), field(usc, 2), field(option, 2), field(1, 1)))
    lich = np.append(lich, 1 if (rfct << 6 | usc << 4) in (0x80, 0xB0) else 0)
    body = rng.integers(0, 2, 348).astype(np.uint8) if body is None else body.copy()
    if sa is not None:
        body[:60] = sacch(sa)
    if first is not None:
        body[60:204] = facch1(first)
    if second is not None:
        body[204:] = facch1(second)
    if data is not None:
        body = udch(data)
    bits = np.concatenate((field(0xCDF59, 20), np.column_stack((lich, np.ones(8, np.uint8))).reshape(-1), body))
    assert len(bits) == 384
    return bits ^ octets(SCRAMBLER)

def tx_pulse(sps=10):
    """Root raised cosine 0.2 and the transmit side's x / sin x over its band"""
    h = rrc(0.2, sps, 16)
    n = 4096
    f = np.fft.fftfreq(n, 1/sps)
    comp = np.fft.fft(np.roll(np.pad(h, (0, n - len(h))), -(len(h)//2)))
    return np.fft.fftshift(np.fft.ifft(comp/np.where(np.abs(f) < 0.7, np.sinc(f), 1.0)).real)[n//2 - 80:n//2 + 81]

PULSE = tx_pulse()
DEVIATION = {2400: 350.0, 4800: 800.0}      # Hz at the +-1 symbol, 4800 and 9600 bit/s (TS 1-A table 3.3-1)

def signal(seed, esn0=None, invert=False, symbol_rate=2400):
    rng = np.random.default_rng(seed)
    r = lambda n: rng.integers(0, 2, n).astype(np.uint8)
    msg = r(72)                      # a layer 3 message over four SACCHs
    parts = [np.concatenate((field(3 - k, 2), field(5, 6), msg[18*k:18*k + 18])) for k in range(4)]
    facch = [r(80) for _ in range(4)]
    long = r(184)
    frames = [frame(rng, 1, 0, 0, sa=parts[0], first=facch[0], second=facch[1])]
    frames += [frame(rng, 1, 2, 3, sa=parts[0]), frame(rng, 1, 2, 1, sa=parts[1], first=facch[2]),
               frame(rng, 1, 2, 2, sa=parts[2], second=facch[3]), frame(rng, 1, 2, 3, sa=parts[3]),
               frame(rng, 2, 1, 0, data=long)]
    bits = np.concatenate(frames)
    levels = np.array([LEVEL[tuple(map(int, p))] for p in bits.reshape(-1, 2)], float)
    quiet = lambda: rng.choice([-3.0, -1.0, 1.0, 3.0], 200)
    levels = np.concatenate((quiet(), levels, quiet()))
    x = fsk(-levels if invert else levels, 10, symbol_rate, DEVIATION[symbol_rate], PULSE, esn0, seed)
    return x, msg, parts, facch, long

def check(msgs, msg, parts, facch, long):
    of = lambda kind: [m for m in msgs if m.kind == kind and m.crc_ok is not False]
    bits = lambda m, names: np.concatenate([field(m.fields[n], w) if isinstance(w, int) else octets(m.fields[n])
                                            for n, w in names])
    assert [(m.fields["rfct"], m.fields["usc"], m.fields["option"]) for m in of("lich")] == \
           [(1, 0, 0), (1, 2, 3), (1, 2, 1), (1, 2, 2), (1, 2, 3), (2, 1, 0)]
    got = [np.concatenate((field(m.fields["structure"], 2), field(m.fields["ran"], 6),
                           np.unpackbits(np.frombuffer(m.payload, np.uint8))[:18])) for m in of("sacch")]
    assert np.array_equal(got, [parts[0], parts[0], parts[1], parts[2], parts[3]])
    f3 = (("flags", 2), ("message", 6), ("data", None))
    layer3 = of("layer3")
    assert len(layer3) == 1 and np.array_equal(bits(layer3[0], f3), msg)
    assert np.array_equal([bits(m, f3) for m in of("facch1")], [facch[0], facch[2]])
    assert np.array_equal([bits(m, f3) for m in of("facch1_2")], [facch[1], facch[3]])
    assert np.array_equal([bits(m, (("structure", 2), ("ran", 6), ("data", None))) for m in of("udch")], [long])

@pytest.mark.parametrize("block, invert, rate", [(None, False, 2400), (4096, True, 2400), (1777, False, 4800)])
def test_nxdn(block, invert, rate):
    x, *sent = signal(1, invert=invert, symbol_rate=rate)
    check(receive("nxdn/traffic", x, rate, 10, block, symbol_rate=rate), *sent)

@pytest.mark.parametrize("seed", range(6))
def test_nxdn_noise(seed):
    x, *sent = signal(seed, esn0=18)
    check(receive("nxdn/traffic", x, 2400, 10, 3000), *sent)

# ---- the transmitter

def test_the_transmitter_sends_mmdvms_frames():
    """LICH (its parity, the dibits' second bits), SACCH, FACCH1 or voice in either half, UDCH, scrambled; through
    the transmit filter: what this file's transmitter sends, sample by sample"""
    import rpps as rp
    rng = np.random.default_rng(9)
    r = lambda n: rng.integers(0, 2, n).astype(np.uint8)
    msg = r(72)
    parts = [np.concatenate((field(3 - k, 2), field(5, 6), msg[18*k:18*k + 18])) for k in range(4)]
    facch = [r(80) for _ in range(3)]
    long = r(184)
    plan = [(1, 0, 0, parts[0], facch[0], facch[1], None), (1, 2, 3, parts[0], None, None, None),
            (1, 2, 1, parts[1], facch[2], None, None), (2, 1, 0, None, None, None, long)]
    want, frames, each = [], [], []
    for rfct, usc, option, sa, first, second, data in plan:
        body = r(348)
        want.append(frame(rng, rfct, usc, option, sa, first, second, data, body))
        f = {"lich": {"rfct": rfct, "usc": usc, "option": option, "direction": 1}}
        given = {}
        if sa is not None:
            f["sacch"] = {"structure": int(sa[0]*2 + sa[1]), "ran": 5}
            given["sacch"] = sa[8:].astype(bool)
        for name, part, at in (("facch1", first, 60), ("facch1_2", second, 204)):
            if part is not None:
                f[name] = {"flags": int(part[0]*2 + part[1]), "message": int("".join(map(str, part[2:8])), 2),
                           "data": np.packbits(part[8:]).tobytes()}
            elif usc != 1:
                given["voice" if at == 60 else "voice_2"] = body[at:at + 144].astype(bool)
        if data is not None:
            f["udch"] = {"structure": int(data[0]*2 + data[1]), "ran": int("".join(map(str, data[2:8])), 2),
                         "data": np.packbits(data[8:]).tobytes()}
        frames.append(given)
        each.append(f)
    levels = np.array([LEVEL[tuple(map(int, q))] for q in np.concatenate(want).reshape(-1, 2)], float)
    ref = fsk(levels, 10, 2400, 350.0, PULSE)
    tx = rp.profile.load("nxdn/traffic").tx()
    outs = [tx(frames, fields=each, rate=2400), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    a, b = (np.angle(v[1:]*np.conj(v[:-1])) for v in (x, ref))
    lag = int(np.argmax(np.correlate(a, b, "full"))) - (len(b) - 1) # (the pulse's delay)
    assert 0 <= lag <= 100 and len(a) - lag - len(b) <= 100
    assert np.linalg.norm(a[lag:lag + len(b)] - b) < 0.01*np.linalg.norm(b)
