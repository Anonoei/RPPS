"""UAT 978 MHz from its definitions (profile/uat/adsb, uat/uplink), against a transmitter written here from dump978
(the synchronization words, the Reed-Solomon codes, the uplink interleaver)"""
import numpy as np
import pytest

import rpps as rp
from support.radio_tx import field, octets, fsk, receive

EXP = [1]
for _ in range(254):
    v = EXP[-1] << 1
    EXP.append(v ^ 0x187 if v & 0x100 else v)
LOG = {v: i for i, v in enumerate(EXP)}

def mul(a, b):
    return EXP[(LOG[a] + LOG[b]) % 255] if a and b else 0

def rs(data, roots):
    """Systematic Reed-Solomon over GF(256), polynomial 0x187, roots alpha^120 up"""
    g = [1]
    for j in range(roots):
        r = EXP[(120 + j) % 255]
        g = [a ^ mul(b, r) for a, b in zip(g + [0], [0] + g)]
    rem = [0]*roots
    for d in data:
        f = d ^ rem[0]
        rem = [a ^ mul(f, c) for a, c in zip(rem[1:] + [0], g[1:])]
    return bytes(data) + bytes(rem)

def burst(word, coded, seed, esn0):
    bits = np.concatenate(([1, 0]*4, field(word, 36), octets(coded), [0, 0, 0, 0]))
    t = np.arange(-8, 9)/4
    g = np.exp(-2*(np.pi*0.5*t)**2/np.log(2))
    return fsk(2.0*bits - 1, 4, 1041667, 312500.0, np.convolve(g/g.sum(), np.ones(4)), esn0, seed)

def air(bursts, seed, esn0):
    """Each burst alone, 1.5 ms of the same noise before and after"""
    rng = np.random.default_rng(1000 + seed)
    sigma = 1e-3 if esn0 is None else np.sqrt(4/10**(esn0/10)/2)
    gap = lambda: (sigma*(rng.standard_normal(6000) + 1j*rng.standard_normal(6000))).astype(np.complex64)
    parts = [gap()]
    for k, (word, coded) in enumerate(bursts):
        parts += [burst(word, coded, seed + k, esn0), gap()]
    return np.concatenate(parts)

def signal_adsb(seed, esn0=None):
    rng = np.random.default_rng(seed)
    msgs = []
    for k in range(6):
        long = k % 2
        m = bytes([(int(rng.integers(1, 32)) << 3 if long else 0) | 1]) + bytes(rng.integers(0, 256, 33 if long else 17, dtype=np.uint8))
        msgs.append(m)
    return air([(0xEACDDA4E2, rs(m, 14 if len(m) == 34 else 12)) for m in msgs], seed, esn0), msgs

def check_adsb(got, msgs):
    ok = [m for m in got if m.crc_ok is not False]
    out = [bytes([m.fields["mdb_type"] << 3 | m.fields["address_qualifier"]]) + m.fields["address"].to_bytes(3, "big")
           + bytes(m.payload) for m in ok]
    assert out == msgs and [m.kind for m in ok] == ["long" if len(m) == 34 else "basic" for m in msgs]

def signal_uplink(seed, esn0=None):
    rng = np.random.default_rng(seed)
    data = [bytes(rng.integers(0, 256, 432, dtype=np.uint8)) for _ in range(2)]
    frames = []
    for d in data:
        blocks = [rs(d[72*b:72*b + 72], 20) for b in range(6)]
        sent = bytes(blocks[b][i] for i in range(92) for b in range(6))
        frames.append((0x153225B1D, sent))
    return air(frames, seed, esn0), data

UPLINK = (("lat", 23), ("lon", 24), ("position_valid", 1), ("utc_coupled", 1), ("reserved_a", 1), ("app_data_valid", 1),
          ("slot_id", 5), ("tisb_site_id", 4), ("reserved_b", 4)) # the ground station's 8 bytes (uat_decode.c)

def uplink_bytes(m):
    """The 432 bytes again: the station's header from the fields, then the application data"""
    head = 0
    for name, n in UPLINK:
        head = head << n | int(m.fields[name])
    return head.to_bytes(8, "big") + bytes(m.payload)

def check_uplink(got, data):
    assert [uplink_bytes(m) for m in got if m.crc_ok is not False] == data

@pytest.mark.parametrize("block", [None, 4096, 1777])
def test_uat_adsb(block):
    x, msgs = signal_adsb(1)
    check_adsb(receive("uat/adsb", x, 1041667, 4, block), msgs)

@pytest.mark.parametrize("block", [None, 4096])
def test_uat_uplink(block):
    x, data = signal_uplink(1)
    check_uplink(receive("uat/uplink", x, 1041667, 4, block), data)

@pytest.mark.parametrize("seed", range(6))
def test_uat_noise(seed):
    x, msgs = signal_adsb(seed, esn0=16)
    check_adsb(receive("uat/adsb", x, 1041667, 4, 3000), msgs)
    x, data = signal_uplink(seed, esn0=16)
    check_uplink(receive("uat/uplink", x, 1041667, 4, 3000), data)

def test_the_uplink_transmitter_sends_dump978s_frame():
    """The profile's transmitter: the station's header and application data, Reed-Solomon coded and interleaved as
    dump978 has them, after the synchronization word (bits, before the FSK)"""
    rng = np.random.default_rng(5)
    fields = {"lat": 1234567, "lon": 7654321, "position_valid": 1, "utc_coupled": 1, "app_data_valid": 1, "slot_id": 6,
              "tisb_site_id": 8}
    app = bytes(rng.integers(0, 256, 424, dtype=np.uint8))
    head = 0
    for name, n in UPLINK:
        head = head << n | fields.get(name, 0)
    d = head.to_bytes(8, "big") + app
    blocks = [rs(d[72*b:72*b + 72], 20) for b in range(6)]
    want = np.concatenate((field(0x153225B1D, 36), octets(bytes(blocks[b][i] for i in range(92) for b in range(6)))))
    run = rp.profile.load("uat/uplink").tx().make_post()
    x = np.asarray(run(rp.Data(app, Fs=1041667, sps=1, flush=True), fields=fields).data)
    turn = np.angle(x[1:]*np.conj(x[:-1])) # the frequency: a bit's sign (dump978's: up a 1), 4 samples a bit
    got = [turn[k::4] > 0 for k in range(4)]
    assert any(len(g) >= len(want) and any(np.array_equal(g[a:a + len(want)], want.astype(bool)) for a in range(len(g) - len(want) + 1))
               for g in got)

def sent_bits(x, want):
    """Whether the FSK samples x (4 a bit) carry the bits `want` (a 1 the higher frequency, as dump978 has it)"""
    turn = np.angle(x[1:]*np.conj(x[:-1]))
    want = np.asarray(want, bool)
    return any(any(np.array_equal(g[a:a + len(want)], want) for a in range(len(g) - len(want) + 1))
               for g in (turn[k::4] > 0 for k in range(4)))

@pytest.mark.parametrize("kind,n,roots", [("basic", 14, 12), ("long", 30, 14)])
def test_the_adsb_transmitter_sends_dump978s_message(kind, n, roots):
    rng = np.random.default_rng(len(kind))
    body = bytes(rng.integers(0, 256, n, dtype=np.uint8))
    fields = {"mdb_type": 0 if kind == "basic" else 3, "address_qualifier": 2, "address": 0x4CA1F3}
    msg = bytes([fields["mdb_type"] << 3 | 2]) + (0x4CA1F3).to_bytes(3, "big") + body
    tx = rp.profile.load("uat/adsb").tx()
    parts = [tx({kind: np.unpackbits(np.frombuffer(body, np.uint8)).astype(bool)}, fields={kind: fields}, rate=1041667),
             tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in parts if o is not None and len(o.data)])
    assert sent_bits(x, np.concatenate((field(0xEACDDA4E2, 36), octets(rs(msg, roots)))))
