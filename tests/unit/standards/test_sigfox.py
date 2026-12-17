"""Sigfox uplink (profile/sigfox/uplink) against frames built here from the reverse-engineered radio protocol (renard-spec):
preamble 0xAAAAA, 12-bit frame type, packet (flags, 12-bit sequence number, little-endian device ID, payload, MAC), CRC-16/CCITT
(poly 0x1021, start 0) inverted, DBPSK (a 1 keeps the phase, a 0 turns it), 100 baud"""
import numpy as np
import pytest

import rpps as rp

SPS = 8
RATE = 100.0
FIRST = {"A": 0x06b, "B": 0x08d, "C": 0x35f, "D": 0x611, "E": 0x94c}
REPLICA = {1: {"A": 0x6e0, "B": 0x0d2, "C": 0x598, "D": 0x6bf, "E": 0x971}, 2: {"A": 0x034, "B": 0x302, "C": 0x5a3, "D": 0x72c, "E": 0x997}}
MAXPAY = {"B": 1, "C": 4, "D": 8, "E": 12}

def crc16(data):
    r = 0
    for byte in data:
        r ^= byte << 8
        for _ in range(8):
            r = ((r << 1) ^ 0x1021) & 0xFFFF if r & 0x8000 else (r << 1) & 0xFFFF
    return r

def bits_of(data):
    return [(b >> (7 - i)) & 1 for b in data for i in range(8)]

def packet(payload, sn, dev, mac_key=0x5A, single=None, downlink=False):
    """Class and the packet bytes: flags (N the MAC's extra octets in the top two bits), sequence number, device ID, payload, MAC"""
    if single is not None:
        flags, cls, body, mac = 0b1000 | (single << 2) | int(downlink) << 1, "A", b"", bytes([mac_key, mac_key ^ 0xFF])
    else:
        cls = next(c for c in "BCDE" if len(payload) <= MAXPAY[c])
        n = MAXPAY[cls] - len(payload)
        flags, body, mac = n << 2, payload, bytes((mac_key + i) & 255 for i in range(2 + n))
    head = ((flags << 12) | sn).to_bytes(2, "big") + dev.to_bytes(4, "little")
    return cls, head + body + mac

def frame(cls, pkt, replica=0):
    """The bits: preamble, frame type, then packet and CRC, which a replica (1: G1 = X^2 + 1, 2: G2 = X^2 + X + 1, by the polynomial
    product over GF(2) truncated to the frame, renard-spec's Transmission Repetitions) sends as that product"""
    crc = ~crc16(pkt) & 0xFFFF
    u = bits_of(pkt) + [(crc >> (15 - i)) & 1 for i in range(16)]
    if replica:
        taps = (0, 2) if replica == 1 else (0, 1, 2)
        u = [sum(u[i - t] for t in taps if i - t >= 0) & 1 for i in range(len(u))]
    ftype = FIRST[cls] if not replica else REPLICA[replica][cls]
    return bits_of(b"\xaa\xaa\xa0")[:20] + [(ftype >> (11 - i)) & 1 for i in range(12)] + u

def dbpsk(bits, cfo=0.0, lead=24, noise=0.02, seed=0, rate=RATE):
    bits = [1] + list(bits) + [1, 1] # The sender's ramp bits
    sym, s = [1.0], 1.0
    for b in bits:
        s = s if b else -s
        sym.append(s)
    nrz = np.repeat(np.array(sym), SPS)
    g = np.hanning(SPS + 1)[:-1] if False else np.exp(-0.5*((np.arange(-SPS, SPS + 1))/(0.45*SPS))**2)
    base = np.convolve(nrz, g/g.sum(), "same") * 1.0
    t = np.arange(len(base))/(rate*SPS)
    x = base*np.exp(2j*np.pi*cfo*t + 0.7j)
    rng = np.random.default_rng(seed)
    x = np.concatenate((np.zeros(lead*SPS), x, np.zeros(lead*SPS)))
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, block=1 << 20, rate=RATE, **params):
    rx, st, msgs = rp.profile.load("sigfox/uplink", rate=rate, **params).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=rate*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

def test_the_check_is_the_known_crc():
    assert crc16(b"123456789") == 0x31C3
    assert rp.link.load("crc/crc16_gsm").encoder.compute(b"123456789") == 0xCE3C == ~0x31C3 & 0xFFFF

@pytest.mark.parametrize("payload", [b"\x01", b"abcd", b"abcde", b"12345678", b"hello, sigfox", b"\xde\xad\xbe\xef\x00\x11"])
@pytest.mark.parametrize("block", [1 << 20, 997])
def test_a_frame_of_each_class(payload, block):
    payload = payload[:12]
    cls, pkt = packet(payload, 0x2A5, 0x00ABCDEF)
    got = [m for m in receive(dbpsk(frame(cls, pkt)), block=block) if m.payload is not None]
    assert len(got) == 1 and got[0].crc_ok
    f = got[0].fields["payload"]
    assert f["device_id"] == 0x00ABCDEF and f["sequence"] == 0x2A5 and f["data"] == payload

def test_a_single_bit_frame():
    cls, pkt = packet(b"", 7, 0x1234ABCD, single=1, downlink=True)
    got = [m for m in receive(dbpsk(frame(cls, pkt))) if m.payload is not None]
    assert len(got) == 1 and got[0].crc_ok
    f = got[0].fields["payload"]
    assert f["flags"] == 0b1110 and f["data"] == b"" and f["device_id"] == 0x1234ABCD

def test_a_wrong_crc_is_not_good():
    cls, pkt = packet(b"abcd", 1, 99)
    bits = frame(cls, pkt)
    bits[-3] ^= 1
    got = [m for m in receive(dbpsk(bits)) if m.payload is not None]
    assert not any(m.crc_ok for m in got)

@pytest.mark.parametrize("seed", range(4))
def test_noise_and_carrier_offset(seed):
    cls, pkt = packet(bytes(range(seed, seed + 6)), 100 + seed, 0xC0FFEE00 + seed)
    got = [m for m in receive(dbpsk(frame(cls, pkt), cfo=-9.0 + 6*seed, noise=0.12, seed=seed)) if m.payload is not None and m.crc_ok]
    assert len(got) == 1 and got[0].fields["payload"]["device_id"] == 0xC0FFEE00 + seed

def hiss(n):
    """The channel's own noise between frames (an exactly silent gap has no noise floor to measure)"""
    r = np.random.default_rng(9)
    return (1e-3*(r.standard_normal(n) + 1j*r.standard_normal(n))).astype(np.complex64)

def test_two_frames_apart():
    a = packet(b"first", 1, 5)
    b = packet(b"second!", 2, 6)
    x = np.concatenate((dbpsk(frame(*a), seed=1), hiss(80*SPS), dbpsk(frame(*b), seed=2)))
    got = [m for m in receive(x) if m.payload is not None and m.crc_ok]
    assert [m.fields["payload"]["sequence"] for m in got] == [1, 2]

def test_600_baud_and_its_carrier_offset():
    cls, pkt = packet(b"600 baud ok", 9, 0x77)
    got = [m for m in receive(dbpsk(frame(cls, pkt), cfo=40.0, noise=0.1, rate=600.0), rate=600.0) if m.crc_ok]
    assert len(got) == 1 and got[0].fields["payload"]["data"] == b"600 baud ok"


@pytest.mark.parametrize("replica", [1, 2])
@pytest.mark.parametrize("payload", [b"\x01", b"abcd", b"12345678", b"hello, sigfox"])
def test_a_replica_is_the_frame_through_the_convolutional_code(replica, payload):
    """The second and third transmissions: the same packet in the other frame types, its bits after the type through X^2 + 1 or X^2 + X + 1"""
    payload = payload[:12]
    cls, pkt = packet(payload, 0x155, 0x00ABCDEF)
    got = [m for m in receive(dbpsk(frame(cls, pkt, replica))) if m.payload is not None and m.crc_ok]
    assert len(got) == 1
    f = got[0].fields
    assert f["replica"] == replica and f["payload"]["data"] == payload and f["payload"]["device_id"] == 0x00ABCDEF

def test_a_replica_with_a_first_transmissions_type_is_not_read():
    cls, pkt = packet(b"abcd", 1, 5)
    bits = frame(cls, pkt, 1)
    bits[20:32] = [(FIRST[cls] >> (11 - i)) & 1 for i in range(12)]
    assert not [m for m in receive(dbpsk(bits)) if m.payload is not None and m.crc_ok]

# ---- the downlink, against a frame builder written out here from librenard's downlink.c (none of RPPS's definitions)

DL_FS, DL_SPS = 600.0*8, 8
DL_H = ["100010011010111", "010011010111100", "001001101011110", "000100110101111"]

def dl_scramble(frame, devid, seqnum):
    state = (devid*seqnum) & 0x1FF or 0x1FF
    out = bytearray(frame)
    def step(s):
        for _ in range(8):
            s = ((((s >> 5) ^ s) & 1) << 8) | (s >> 1)
        return s
    for j in range(8):
        state = step(state)
        out[j] ^= (state >> (j + 1)) & 0xFF
        out[j + 1] ^= ((state & ((1 << (j + 1)) - 1)) << (7 - j)) & 0xFF
    for j in range(6):
        state = step(state)
        out[j + 9] ^= (state >> (j + 1)) & 0xFF
        if j != 5:
            out[j + 10] ^= ((state & ((1 << (j + 1)) - 1)) << (7 - j)) & 0xFF
    return bytes(out)

def dl_crc(data):
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 0x2F) & 0xFF if c & 0x80 else (c << 1) & 0xFF
    return c

def dl_frame(body, devid, seqnum):
    frame = bytearray(4) + bytearray(body) + bytes([dl_crc(body)])
    for k in range(8):
        data = [(frame[4 + d] >> (7 - k)) & 1 for d in range(11)]
        for r in range(4):
            frame[r] |= (sum(int(DL_H[r][4 + d])*data[d] for d in range(11)) & 1) << (7 - k)
    return dl_scramble(frame, devid, seqnum)

def dl_signal(frame, seed=0, noise=0.03):
    bits = "0" + "01"*45 + "1001000100111" + "".join(format(b, "08b") for b in frame) + "01"
    nrz = np.repeat(np.array([1.0 if c == "1" else -1.0 for c in bits]), DL_SPS)
    t = np.arange(-2*DL_SPS, 2*DL_SPS + 1)/DL_SPS
    g = np.exp(-t**2/(2*(np.sqrt(np.log(2))/(2*np.pi*0.5))**2))
    nrz = np.convolve(nrz, g/g.sum(), "same")
    phase = 2*np.pi*800.0*np.cumsum(nrz)/DL_FS
    x = np.concatenate((np.zeros(800, complex), np.exp(1j*phase), np.zeros(800, complex)))
    rng = np.random.default_rng(seed)
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def dl_receive(x, devid, seqnum):
    rx = rp.profile.load("sigfox/downlink", devid=devid, seqnum=seqnum).rx()
    rx(rp.Data(x, Fs=DL_FS, sps=DL_SPS, flush=True))
    return rx.take_messages()

DL_CASES = [(0x004D33DB, 0x012), (0x0030A1B2, 0x7FF), (0x12345678, 0x001), (0x00ABCD00, 0x200)] # the last: the seed of all ones

@pytest.mark.parametrize("devid, seqnum", DL_CASES)
def test_a_downlink(devid, seqnum):
    body = bytes(np.random.default_rng(seqnum).integers(0, 256, 10, dtype=np.uint8))
    good = [m for m in dl_receive(dl_signal(dl_frame(body, devid, seqnum)), devid, seqnum) if m.crc_ok]
    assert [m.payload for m in good] == [body]

def test_a_downlink_with_a_bit_error_in_every_word():
    devid, seqnum = DL_CASES[0]
    body = bytes(range(1, 11))
    frame = bytearray(dl_frame(body, devid, seqnum))
    for k in range(8):
        frame[(3*k + 1) % 15] ^= 1 << (7 - k)
    assert [m.payload for m in dl_receive(dl_signal(bytes(frame)), devid, seqnum) if m.crc_ok] == [body]

def test_a_downlink_for_another_device_does_not_check():
    devid, seqnum = DL_CASES[0]
    assert not [m for m in dl_receive(dl_signal(dl_frame(bytes(range(10)), devid, seqnum)), devid + 1, seqnum) if m.crc_ok]

@pytest.mark.parametrize("devid, seqnum", DL_CASES)
def test_the_downlink_transmitter_sends_the_same_bits(devid, seqnum):
    body = bytes(np.random.default_rng(7).integers(0, 256, 10, dtype=np.uint8))
    p = rp.profile.load("sigfox/downlink", devid=devid, seqnum=seqnum)
    out = p.tx()([rp.Data(np.unpackbits(np.frombuffer(body, np.uint8)).astype(bool), Fs=600.0, sps=1)], flush=True)
    x = np.asarray(out.data)
    f = np.angle(x[1:]*np.conj(x[:-1]))
    f = f[np.argmax(np.abs(f) > 0.01):]
    want = "1011001000100111" + "".join(format(b, "08b") for b in dl_frame(body, devid, seqnum))
    reads = ["".join("1" if v > 0 else "0" for v in f[k::DL_SPS]) for k in range(DL_SPS)]
    assert any(want in r for r in reads)
    assert any("10"*40 in r[:r.find(want)] for r in reads if want in r) # the whole preamble before it

# Frames as sent after the sync word. The first is published by renard (github.com/Jeija/renard, "Downlink Encoding");
# the next two are downlinks received over the air (renard-phy's sample recordings, demodulated); the rest are
# librenard's encoder
DL_VECTORS = [
    (0x004D33DB, 0x1A1, "deadbeef02468ace", "3516816cc7ce125ef60d5b6d78c1c1"),
    (0x004D33DB, 0x14C, "0000000000000000", "1860f451a1c54b62f91e76a562b288"),
    (0x004D33DB, 0x1FA, "deadbeefdeadbeef", "f66fa9ceee8f9fdf66c0b0c526fea3"),
    (0x004D33DB, 0x012, "0123456789abcdef", "11fc6e6094f13d8f8745b4bd3860e1"),
    (0x0030A1B2, 0x7FF, "deadbeef00ff55aa", "bbf1e25b908ee963913a26d6883965"),
    (0x12345678, 0x001, "0000000000000000", "0b15cc5faa5a8f190199cd7f3a5700"),
    (0x00ABCD00, 0x200, "ffffffffffffffff", "05e458ab23d733b715c28b7854bb98"),
    (0x0000BEEF, 0xFFF, "8040201008040201", "85fbe4c7f114fb2f4f998b58fc5e1a"),
]

@pytest.mark.parametrize("devid, seqnum, payload, air", DL_VECTORS)
def test_a_downlink_frame_from_renard(devid, seqnum, payload, air):
    frame = bytes.fromhex(air)
    good = [m for m in dl_receive(dl_signal(frame), devid, seqnum) if m.crc_ok]
    assert [m.payload[:8].hex() for m in good] == [payload]
    body = good[0].payload
    assert dl_frame(body, devid, seqnum) == frame
    p = rp.profile.load("sigfox/downlink", devid=devid, seqnum=seqnum)
    out = p.tx()([rp.Data(np.unpackbits(np.frombuffer(body, np.uint8)).astype(bool), Fs=600.0, sps=1)], flush=True)
    x = np.asarray(out.data)
    f = np.angle(x[1:]*np.conj(x[:-1]))
    f = f[np.argmax(np.abs(f) > 0.01):]
    want = "1011001000100111" + "".join(format(b, "08b") for b in frame)
    assert any(want in "".join("1" if v > 0 else "0" for v in f[k::DL_SPS]) for k in range(DL_SPS))
