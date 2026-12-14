"""Yaesu System Fusion from its definitions (profile/ysf/dn), against a transmitter written here from g4klx's MMDVMHost
(YSFFICH.cpp, YSFPayload.cpp, YSFConvolution.cpp)"""
import numpy as np
import pytest

from support.radio_tx import field, octets, value, conv, crc, remainder, rrc, fsk, receive

SYNC = bytes.fromhex("D471C9634D")
WHITE = bytes.fromhex("93D751219C2F6CD0EF0FF83DF1732094ED1E7CD8")
LEVEL = {(0, 1): 3, (0, 0): 1, (1, 0): -1, (1, 1): -3}
G = ((0, 3, 4), (0, 1, 2, 4))

def checked(data):
    return data + crc(octets(data), 16, 0x1021, 0, 0xFFFF).to_bytes(2, "big")

def golay(v):
    w = v << 11 | remainder(v, 12, 0xC75)
    return field(w << 1 | bin(w).count("1") & 1, 24)

def interleave(coded, cols, rows):
    """Dibit i goes to bit table[i] = 2*(i//cols) + 40*(i % cols), as MMDVMHost's tables list it"""
    out = np.zeros_like(coded)
    for i in range(cols*rows):
        n = 2*(i//cols) + 40*(i % cols)
        out[n:n + 2] = coded[2*i:2*i + 2]
    return out

def fich(fi, fn, ft, dt):
    head = checked(bytes([fi << 6, fn << 3 | ft, dt, 0]))
    v = value(octets(head))
    words = np.concatenate([golay(v >> s & 0xFFF) for s in (36, 24, 12, 0)])
    return interleave(conv(words, G, 4), 5, 20)

def channel(data, cols):
    """A data channel: whitened, its CRC over the whitened bytes, coded and interleaved"""
    white = bytes(a ^ b for a, b in zip(data, WHITE))
    return interleave(conv(octets(checked(white)), G, 4), cols, 20)

def frame(rng, fi, fn, dt, first=None, second=None, short=None, payload=None):
    """A frame's bits; payload: its 720 before the data channels are written over them (voice)"""
    payload = rng.integers(0, 2, 720).astype(np.uint8) if payload is None else payload.copy()
    for half, data in ((0, first), (72, second)):
        if data is not None:
            coded = channel(data, 9)
            for k in range(5):
                payload[144*k + half:144*k + half + 72] = coded[72*k:72*k + 72]
    if short is not None:
        coded = channel(short, 5)
        for k in range(5):
            payload[144*k:144*k + 40] = coded[40*k:40*k + 40]
    return np.concatenate((octets(SYNC), fich(fi, fn, 7, dt), payload))

def signal(seed, esn0=None, invert=False):
    rng = np.random.default_rng(seed)
    raw = lambda n: bytes(rng.integers(0, 256, n, dtype=np.uint8))
    calls = (b"ALL       " + b"N0CALL    ", b"GB3XX     " + b"GB3YY     ")
    short = [raw(10) for _ in range(3)]
    full = [raw(20) for _ in range(4)]
    frames = [frame(rng, 0, 0, 2, *calls)]
    frames += [frame(rng, 1, fn, 2, short=d) for fn, d in enumerate(short)]
    frames += [frame(rng, 1, 0, 0, first=full[0]), frame(rng, 1, 1, 1, first=full[1], second=full[2]),
               frame(rng, 1, 0, 3), frame(rng, 1, 2, 0, first=full[3]), frame(rng, 2, 0, 2, *calls)]
    bits = np.concatenate(frames)
    levels = np.array([LEVEL[tuple(map(int, p))] for p in bits.reshape(-1, 2)], float)
    quiet = lambda: rng.choice([-3.0, -1.0, 1.0, 3.0], 200)
    levels = np.concatenate((quiet(), levels, quiet()))
    x = fsk(-levels if invert else levels, 10, 4800, 900.0, rrc(0.2, 10), esn0=esn0, seed=seed)
    return x, calls, short, full

def check(msgs, calls, short, full):
    of = lambda kind: [m for m in msgs if m.kind == kind and m.crc_ok]
    assert [(m.fields["fi"], m.fields["fn"], m.fields["dt"]) for m in of("fich")] == \
           [(0, 0, 2), (1, 0, 2), (1, 1, 2), (1, 2, 2), (1, 0, 0), (1, 1, 1), (1, 0, 3), (1, 2, 0), (2, 0, 2)]
    assert [(m.fields["dest"], m.fields["source"]) for m in of("csd1")] == [("ALL", "N0CALL")]*2
    assert [(m.fields["downlink"], m.fields["uplink"]) for m in of("csd2")] == [("GB3XX", "GB3YY")]*2
    assert [bytes(m.fields["data"]) for m in of("short")] == short
    assert [bytes(m.fields["data"]) for m in of("data")] == [full[0], full[1], full[3]]
    assert [bytes(m.fields["data"]) for m in of("data2")] == [full[2]]

@pytest.mark.parametrize("block, invert", [(None, False), (4096, True), (1777, False)])
def test_ysf(block, invert):
    x, *sent = signal(1, invert=invert)
    check(receive("ysf/dn", x, 4800, 10, block), *sent)

@pytest.mark.parametrize("seed", range(6))
def test_ysf_noise(seed):
    x, *sent = signal(seed, esn0=18)
    check(receive("ysf/dn", x, 4800, 10, 3000), *sent)

# ---- the transmitter

def test_the_transmitter_sends_mmdvms_frames():
    """Sync, FICH, the data channels and each mode's voice channels: what this file's transmitter sends"""
    import rpps as rp
    rng = np.random.default_rng(11)
    raw = lambda n: bytes(rng.integers(0, 256, n, dtype=np.uint8))
    calls = (b"ALL       " + b"N0CALL    ", b"GB3XX     " + b"GB3YY     ")
    csd = {"csd1": {"dest": "ALL", "source": "N0CALL"}, "csd2": {"downlink": "GB3XX", "uplink": "GB3YY"}}
    plan = [(0, 0, 2, dict(first=calls[0], second=calls[1]), csd), (1, 0, 2, dict(short=raw(10)), None),
            (1, 1, 0, dict(first=raw(20)), None), (1, 2, 1, dict(first=raw(20), second=raw(20)), None),
            (1, 3, 3, {}, None), (2, 0, 2, dict(first=calls[0], second=calls[1]), csd)]
    want, frames, each = [], [], []
    for fi, fn, dt, chans, heads in plan:
        payload = rng.integers(0, 2, 720).astype(np.uint8)
        want.append(frame(rng, fi, fn, dt, payload=payload, **chans))
        blocks = payload.reshape(5, 144)
        given, f = {}, {"fich": {"fi": fi, "fn": fn, "ft": 7, "dt": dt}}
        if heads:
            f.update(heads)
        elif dt == 0:
            given["voice_vd1"], f["data"] = blocks[:, 72:].reshape(-1).astype(bool), {"data": chans["first"]}
        elif dt == 2:
            given["voice_vd2"], f["short"] = blocks[:, 40:].reshape(-1).astype(bool), {"data": chans["short"]}
        elif dt == 1:
            f["data"], f["data2"] = {"data": chans["first"]}, {"data": chans["second"]}
        else:
            given["voice_fr"] = payload.astype(bool)
        frames.append(given)
        each.append(f)
    levels = np.array([LEVEL[tuple(map(int, q))] for q in np.concatenate(want).reshape(-1, 2)], float)
    ref = fsk(levels, 10, 4800, 900.0, rrc(0.2, 10, span=25)) # (the pulse as long as the profile's)
    tx = rp.profile.load("ysf/dn").tx()
    outs = [tx(frames, fields=each, rate=4800), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    a, b = (np.angle(v[1:]*np.conj(v[:-1])) for v in (x, ref))
    lag = int(np.argmax(np.correlate(a, b, "full"))) - (len(b) - 1) # (the pulse's delay)
    assert 0 <= lag <= 200 and len(a) - lag - len(b) <= 200
    assert np.linalg.norm(a[lag:lag + len(b)] - b) < 0.01*np.linalg.norm(b)
