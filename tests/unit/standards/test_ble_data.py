"""Bluetooth LE data channel packets (profile/ble/data) against packets built here from the Core spec Vol 6 Part B: the preamble from the
access address's first bit, the PDU header and payload, the CRC-24 from the connection's CRCInit, whitened with the data channel's LFSR"""
import numpy as np
import pytest

import rpps as rp

SPS = 4

def lsb(value, n):
    return [(value >> i) & 1 for i in range(n)]

def crc24(bits, init):
    """x^24 + x^10 + x^9 + x^6 + x^4 + x^3 + x + 1, the register loaded with CRCInit position 0 at the least significant bit"""
    reg = lsb(init, 24)
    for b in bits:
        fb = b ^ reg[23]
        reg = [0] + reg[:23]
        if fb:
            for k in (1, 3, 4, 6, 9, 10):
                reg[k] ^= 1
            reg[0] = 1
    return reg[::-1]

def whiten(bits, channel):
    """x^7 + x^4 + 1: position 0 set to 1, positions 1 to 6 the channel index (MSB first)"""
    reg = [1] + [(channel >> (5 - i)) & 1 for i in range(6)]
    out = []
    for b in bits:
        o = reg[6]
        out.append(b ^ o)
        reg = [o] + reg[:6]
        reg[4] ^= o
    return out

def packet(aa, crc_init, channel, llid, payload, nesn=0, sn=0, md=0):
    header = lsb(llid, 2) + [nesn, sn, md, 0, 0, 0] + lsb(len(payload), 8)
    pdu = header + [b for byte in payload for b in lsb(byte, 8)]
    body = pdu + crc24(pdu, crc_init)
    preamble = lsb(0xAA if aa % 2 == 0 else 0x55, 8)
    ramp = preamble[:2][::-1] # (two more bits of the alternation before it: a transmitter's ramp-up; the burst step needs a start to find)
    return ramp + preamble + lsb(aa, 32) + whiten(body, channel)

def gfsk(bits, h=0.5, bt=0.5, lead=1100, tail=1300, noise=0.03, seed=0):
    nrz = np.repeat(2.0*np.array(bits) - 1, SPS)
    t = np.arange(-2*SPS, 2*SPS + 1)/SPS
    g = np.exp(-t**2/(2*(np.sqrt(np.log(2))/(2*np.pi*bt))**2))
    phase = np.pi*h*np.cumsum(np.convolve(nrz, g/g.sum(), "same"))/SPS
    x = np.concatenate((np.zeros(lead*SPS, complex), np.exp(1j*phase), np.zeros(tail*SPS, complex)))
    rng = np.random.default_rng(seed)
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, block=1 << 20, **params):
    rx, st, msgs = rp.profile.load("ble/data", **params).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=1e6*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

def test_the_check_is_the_specs():
    from_spec = crc24(lsb(0x1234, 16), 0x555555)
    got = rp.link.load("crc/crc24_ble_conn").encoder.field(np.array(lsb(0x1234, 16), bool))
    assert list(np.asarray(got).astype(int)) == from_spec
    other = rp.link.load("crc/crc24_ble_conn", init=0xABCDEF).encoder.field(np.array(lsb(0x1234, 16), bool))
    assert list(np.asarray(other).astype(int)) == crc24(lsb(0x1234, 16), 0xABCDEF)
    ble = rp.link.load("crc/crc24_ble").encoder.field(np.array(lsb(0x1234, 16), bool))
    assert list(np.asarray(ble).astype(int)) == from_spec

@pytest.mark.parametrize("aa,crc_init,channel", [(0x50829AE0, 0x555555, 0), (0x71764129, 0xA7B1C3, 17), (0xAF9A8E5C, 0x123456, 36)])
@pytest.mark.parametrize("block", [1 << 20, 997])
def test_a_data_packet(aa, crc_init, channel, block):
    payload = bytes(range(7, 7 + 27))
    x = gfsk(packet(aa, crc_init, channel, 2, payload, nesn=1, sn=0, md=1))
    got = [m for m in receive(x, block, aa=aa, crc_init=crc_init, channel=channel) if m.crc_ok]
    assert len(got) == 1 and got[0].payload == payload
    assert (got[0].fields["llid"], got[0].fields["nesn"], got[0].fields["sn"], got[0].fields["md"]) == (2, 1, 0, 1)

def test_an_empty_packet_and_a_wrong_connection():
    x = gfsk(packet(0x50829AE0, 0xA7B1C3, 5, 1, b""))
    assert [m.payload for m in receive(x, aa=0x50829AE0, crc_init=0xA7B1C3, channel=5) if m.crc_ok] == [b""]
    assert not [m for m in receive(x, aa=0x50829AE0, crc_init=0xA7B1C4, channel=5) if m.crc_ok]
    assert not [m for m in receive(x, aa=0x50829AE0, crc_init=0xA7B1C3, channel=6) if m.crc_ok]
    assert not receive(x, aa=0x71764129, crc_init=0xA7B1C3, channel=5)

@pytest.mark.parametrize("seed", range(4))
def test_noise_and_carrier_offset(seed):
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, 40, dtype=np.uint8))
    x = gfsk(packet(0x71764129, 0x555555, 9, 2, payload), noise=0.08, seed=seed)
    x = x*np.exp(2j*np.pi*rng.uniform(-100e3, 100e3)*np.arange(len(x))/(1e6*SPS))
    got = [m for m in receive(x.astype(np.complex64), aa=0x71764129, channel=9) if m.crc_ok]
    assert [m.payload for m in got] == [payload]

def test_it_receives_what_it_transmits():
    p = rp.profile.load("ble/data", aa=0x71764129, crc_init=0xA7B1C3, channel=22)
    pdus = [rp.Data(np.random.default_rng(k).integers(0, 2, 8*n).astype(bool), Fs=1e6, sps=1) for k, n in enumerate((5, 30))]
    out = p.tx()(pdus, fields={"llid": 2, "sn": 1}, flush=True)
    x = np.asarray(out.data)
    got = [m for m in receive(x, aa=0x71764129, crc_init=0xA7B1C3, channel=22) if m.crc_ok]
    assert [len(m.payload) for m in got] == [5, 30] and all(m.fields["sn"] == 1 for m in got)

def test_a_connect_ind_gives_the_connections_parameters():
    """CONNECT_IND (Core Vol 6 Part B 2.3.3.1): InitA, AdvA, then LLData: AA, CRCInit, WinSize, WinOffset, Interval, Latency, Timeout, ChM, Hop and SCA"""
    ll = (0x71764129).to_bytes(4, "little") + (0xA7B1C3).to_bytes(3, "little") + bytes([3]) + (5).to_bytes(2, "little") \
        + (24).to_bytes(2, "little") + (0).to_bytes(2, "little") + (72).to_bytes(2, "little") + bytes([0xFF, 0xFF, 0xFF, 0xFF, 0x1F]) \
        + bytes([(2 << 5) | 9])
    payload = bytes(range(1, 7)) + bytes(range(21, 27)) + ll
    assert len(payload) == 34
    x = gfsk(adv_packet(payload))
    got = [m for m in receive_adv(x) if m.crc_ok]
    assert len(got) == 1
    f = got[0].payload_fields if hasattr(got[0], "payload_fields") else got[0].fields["payload"]
    assert f["access_address"] == 0x71764129 and f["crc_init"] == 0xA7B1C3
    assert (f["win_size"], f["win_offset"], f["interval"], f["latency"], f["timeout"], f["hop"], f["sca"]) == (3, 5, 24, 0, 72, 9, 2)
    assert f["adv_a"] == bytes(range(21, 27))[::-1] and f["channel_map"] == bytes([0x1F, 0xFF, 0xFF, 0xFF, 0xFF])

def adv_packet(payload, channel=37):
    pdu = lsb(5, 4) + [0, 1, 0, 0] + lsb(len(payload), 8) + [b for byte in payload for b in lsb(byte, 8)]
    body = pdu + crc24(pdu, 0x555555)
    return lsb(0x55, 2) + lsb(0xAA, 8) + lsb(0x8E89BED6, 32) + whiten(body, channel)

def receive_adv(x):
    rx, st, msgs = rp.profile.load("ble/adv", channel=37).rx(), None, []
    d = rp.Data(x, Fs=1e6*SPS, sps=SPS, flush=True)
    rx(d)
    return rx.take_messages()
