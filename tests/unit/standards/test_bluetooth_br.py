"""Bluetooth BR/EDR access code and packet header (profile/btbr/header) against the Core spec Vol 2's sample data (access codes, HEC
and header, whitening) and against packets built here from its Part B: the sync word's block code, the HEC and whitening registers"""
import numpy as np
import pytest

import rpps as rp
from support.bluetooth import SPS, access_code, acl, crc16, dh1, ev, fec23, fhs, gfsk, header, hec, hv, whiten
from support.radio_tx import lsb


def receive(x, block=1 << 20, **params):
    rx, st, msgs = rp.profile.load("btbr/header", **params).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=1e6*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

SAMPLES = [ # (LAP, preamble, sync word, trailer) from Vol 2 Appendix sample data 3
    (0x000000, 0x5, 0x7e7041e34000000d, 0x5), (0xffffff, 0xa, 0xe758b5227ffffff2, 0xa), (0x9e8b33, 0x5, 0x475c58cc73345e72, 0xa),
    (0x9e8b39, 0xa, 0xc05747b9e7345e72, 0xa), (0x9e8b81, 0x5, 0x0ca96681e0745e72, 0xa), (0x9e8e3f, 0xa, 0x94c6ab9cff1c5e72, 0xa)]

@pytest.mark.parametrize("lap,pre,sync,trail", SAMPLES)
def test_the_access_code_is_the_specs(lap, pre, sync, trail):
    bits = access_code(lap)
    word = int("".join(map(str, bits)), 2)
    assert word == (pre << 68) | (sync << 4) | trail
    # the profile derives the same word (its sync step's word is what it searches for)
    p = rp.profile.load("btbr/header", lap=lap)
    assert next(st.spec["word"] for st in p.steps if st.kind == "find_word") == word & (1 << 68) - 1 # (the burst's first bit may be lost: the word starts at the sync word)

def test_the_hec_and_header_are_the_specs():
    for uap, data, octal in ((0x00, 0x123, "770007007070000777"), (0x47, 0x123, "770007007007700000"), (0x47, 0x11f, "777770007007007000")):
        h = lsb(data, 10)
        assert "".join("7" if b else "0" for b in h + hec(h, uap)) == octal # (each bit sent three times: an octal digit of 7 or 0)
        got = rp.link.load("crc/crc8_bt_hec", init=uap).encoder.field(np.array(h, bool))
        assert list(np.asarray(got).astype(int)) == hec(h, uap)

def test_the_whitening_is_the_specs():
    seq = [1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1]
    assert whiten([0]*len(seq), 63) == seq
    assert list(np.asarray(rp.sequence.load("bt_whiten", clk=63).bits(len(seq))).astype(int).ravel()) == seq

CASES = [(0x9E8B33, 0x00, 0, (1, 1, 0, 0, 0)), (0x123456, 0x47, 37, (3, 0, 1, 1, 0)), (0xA5A5A5, 0xC3, 63, (5, 15, 1, 0, 1))]

@pytest.mark.parametrize("lap,uap,clk,fields", CASES)
@pytest.mark.parametrize("block", [1 << 20, 997])
def test_a_header_of_a_known_clock(lap, uap, clk, fields, block):
    lt, ty, fl, aq, sq = fields
    x = gfsk(access_code(lap) + header(lt, ty, fl, aq, sq, uap, clk), cfo=20e3)
    got = [m for m in receive(x, block, lap=lap, uap=uap, clk=clk) if m.crc_ok]
    assert len(got) == 1
    f = got[0].fields
    assert (f["lt_addr"], f["type"], f["flow"], f["arqn"], f["seqn"]) == (lt, ty, fl, aq, sq)

@pytest.mark.parametrize("lap,uap,clk,fields", CASES)
def test_a_header_of_an_unknown_clock_checks_under_it_and_its_complement(lap, uap, clk, fields):
    """The 18 header bits whitened under CLK6-1 and under its complement differ by a word of the HEC's code: the header checks
    under both (the payload's CRC, whitened on, is what tells them apart); under no other of the 64"""
    lt, ty, fl, aq, sq = fields
    x = gfsk(access_code(lap) + header(lt, ty, fl, aq, sq, uap, clk), cfo=-15e3)
    got = {m.fields["clk"]: m.fields for m in receive(x, lap=lap, uap=uap) if m.crc_ok}
    assert set(got) == {clk, clk ^ 63}
    assert (got[clk]["lt_addr"], got[clk]["type"], got[clk]["flow"], got[clk]["arqn"], got[clk]["seqn"]) == (lt, ty, fl, aq, sq)

def test_a_wrong_uap_gives_no_header():
    x = gfsk(access_code(0x123456) + header(3, 0, 1, 1, 0, 0x47, 37))
    assert len([m for m in receive(x, lap=0x123456, uap=0x48, clk=37) if m.crc_ok]) == 0


def receive_dh1(x, block=1 << 20, **params):
    rx, st, msgs = rp.profile.load("btbr/acl", **params).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=1e6*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

def test_the_dh1_sample_packet_is_the_specs():
    """Vol 2 Appendix 6.1: LT_ADDR 3, DH1, ARQN 1, UAP 0x47, payload 01 02 03 04 05 (L_CH 2, FLOW 1), no whitening"""
    x = dh1(3, 4, 0, 1, 0, 0x47, 0, [1, 2, 3, 4, 5], whitened=False)
    assert "".join(map(str, x[:54])) == "111111000" "000000111000" "000111000" "000111111000000000000000"
    assert "".join(map(str, x[54:])) == "01110100" "10000000" "01000000" "11000000" "00100000" "10100000" "1110110000110110"

def test_the_payload_crc_is_the_specs():
    """Section 5 of the sample data: UAP 0x47 over 4e 01 02 .. 09 gives 6d d2 (each byte sent least significant bit first)"""
    data = [0x4E, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    bits = [b for d in data for b in lsb(d, 8)]
    got = rp.link.load("crc/crc16_bt", init=0x47).encoder.field(np.array(bits, bool))
    assert list(np.asarray(got).astype(int)) == crc16(bits, 0x47)
    assert bytes(sum(b << i for i, b in enumerate(crc16(bits, 0x47)[k:k + 8])) for k in (0, 8)) == bytes([0x6D, 0xD2])

DH1 = [(0x9E8B33, 0x00, 0, [], 0), (0x123456, 0x47, 21, [10, 20, 30, 40, 50, 60, 70], 20e3), (0xA5A5A5, 0xC3, 63, list(range(27)), -30e3)]

@pytest.mark.parametrize("lap,uap,clk,data,cfo", DH1)
@pytest.mark.parametrize("block", [1 << 20, 1009])
def test_a_dh1_packet(lap, uap, clk, data, cfo, block):
    x = gfsk(access_code(lap) + dh1(3, 4, 1, 0, 1, uap, clk, data), cfo=cfo)
    got = [m for m in receive_dh1(x, block, lap=lap, uap=uap, clk=clk) if m.crc_ok]
    assert len(got) == 1
    f = got[0].fields
    assert (f["lt_addr"], f["type.name"], f["flow"], f["arqn"], f["seqn"]) == (3, "DH1", 1, 0, 1)
    assert f["payload"]["length"] == len(data) and f["payload"]["l_ch"] == 2 and list(f["payload"]["data"]) == data

def test_a_dh1_packet_of_another_piconet_or_clock_is_not_read():
    x = gfsk(access_code(0x123456) + dh1(3, 4, 0, 1, 0, 0x47, 21, [1, 2, 3]))
    assert not [m for m in receive_dh1(x, lap=0x123456, uap=0x48, clk=21) if m.crc_ok]
    assert not [m for m in receive_dh1(x, lap=0x123456, uap=0x47, clk=22) if m.crc_ok]

def test_the_dh1_profile_transmits_what_it_receives():
    c = rp.profile.check("btbr/acl", loopback=True, bytes=9, clk=33)
    assert c.ok and c.loopback["messages"] == {"acl": (3, 3)}


PACKETS = [("dm1", 3, 17, False, True), ("dh3", 11, 183, True, False), ("dm3", 10, 121, True, True), ("dh5", 15, 339, True, False),
           ("dm5", 14, 224, True, True)]

@pytest.mark.parametrize("packet, type_, most, long, fec", PACKETS)
@pytest.mark.parametrize("size", ["some", "most"])
def test_a_multi_slot_or_fec_acl_packet(packet, type_, most, long, fec, size):
    """DM1 (the 2/3 FEC), DH3 and DH5 (the 2-byte payload header), DM3 and DM5 (both), built from the spec's text: the payload
    header's length of up to 10 bits, the FEC's LFSR, the tail bits"""
    n = 7 if size == "some" else most
    data = [(37*i + 5) % 256 for i in range(n)]
    x = gfsk(access_code(0x123456) + acl(3, type_, 1, 0, 1, 0x47, 21, data, long, fec), cfo=15e3)
    got = [m for m in receive_dh1(x, lap=0x123456, uap=0x47, clk=21, packet=packet) if m.crc_ok]
    assert len(got) == 1
    p = got[0].fields["payload"]
    assert got[0].fields["type.name"] == packet.upper() and list(p["data"]) == data and p["l_ch"] == 2
    if long:
        assert p["length_low"] + 32*p["length_high"] == n

def test_the_2_3_fec_is_the_figures_lfsr_and_corrects_a_bit_in_each_block():
    """Figure 7.11's register against the code definition, and one flipped bit a (15,10) block is corrected"""
    bits = list(np.random.default_rng(3).integers(0, 2, 40))
    code = rp.code.load("block/hamming/bt_15_10")
    sent = np.asarray(code.encoder.encode(np.array(bits, bool))).astype(int)
    assert list(sent) == fec23(bits)
    bad = sent.copy()
    bad[[3, 22, 41, 59]] ^= 1
    assert list(np.asarray(code.decoder.decode(bad.astype(bool))).astype(int)) == bits

def test_a_multi_slot_packet_of_another_type_is_not_read():
    x = gfsk(access_code(0x123456) + acl(3, 11, 1, 0, 1, 0x47, 21, [1, 2, 3], True, False))
    assert not [m for m in receive_dh1(x, lap=0x123456, uap=0x47, clk=21, packet="dh1") if m.crc_ok]
    assert not [m for m in receive_dh1(x, lap=0x123456, uap=0x47, clk=21, packet="dm3") if m.crc_ok]

@pytest.mark.parametrize("packet, bytes_", [("dm1", 12), ("dh3", 100), ("dm3", 60), ("dh5", 300), ("dm5", 200)])
def test_the_acl_profile_transmits_what_it_receives_in_every_packet_type(packet, bytes_):
    c = rp.profile.check("btbr/acl", loopback=True, packet=packet, bytes=bytes_, clk=33)
    assert c.ok and c.loopback["messages"] == {"acl": (3, 3)}


def test_an_fhs_packet_and_the_profile_that_transmits_it():
    """The FHS packet's fields (Table 6.2) from the text: the sender's address and clock come out; another type or UAP is not read"""
    kw = dict(lt_addr=5, flow=0, arqn=1, seqn=0, uap=0, clk=17, lap=0x123456, nap=0xBEEF, cod=0x5A020C, parity=0x2ABCDEF01, clk27=0x2345678, psm=1)
    x = gfsk(access_code(0x9E8B33) + fhs(**kw), cfo=10e3)
    rx = rp.profile.load("btbr/fhs", lap=0x9E8B33, uap=0, clk=17).rx()
    d = rp.Data(x, Fs=1e6*SPS, sps=SPS, flush=True)
    rx(d)
    got = [m for m in rx.take_messages() if m.crc_ok]
    assert len(got) == 1
    f = got[0].fields
    p = f["payload"]
    assert f["type.name"] == "FHS" and (p["lap"], p["nap"], p["cod"], p["lt_addr"], p["clk"], p["psm"], p["parity"]) == (
        0x123456, 0xBEEF, 0x5A020C, 5, 0x2345678, 1, 0x2ABCDEF01)
    rx2 = rp.profile.load("btbr/fhs", lap=0x9E8B33, uap=1, clk=17).rx()
    rx2(rp.Data(x, Fs=1e6*SPS, sps=SPS, flush=True))
    assert not [m for m in rx2.take_messages() if m.crc_ok]
    c = rp.profile.check("btbr/fhs", loopback=True)
    assert c.ok and c.loopback["messages"] == {"fhs": (3, 3)}


@pytest.mark.parametrize("packet, n, type_", [("hv1", 10, 5), ("hv2", 20, 6), ("hv3", 30, 7)])
def test_a_voice_packet_and_the_profile_that_transmits_it(packet, n, type_):
    """HV1 (1/3 FEC), HV2 (2/3), HV3 (none): 10, 20 or 30 voice bytes after the header, no payload header and no CRC"""
    data = [(53*i + 9) % 256 for i in range(n)]
    x = gfsk(access_code(0x123456) + hv(2, 0, 1, 1, 0x47, 21, data, packet), cfo=-12e3)
    rx = rp.profile.load("btbr/sco", lap=0x123456, uap=0x47, clk=21, bytes=n).rx()
    rx(rp.Data(x, Fs=1e6*SPS, sps=SPS, flush=True))
    got = [m for m in rx.take_messages() if m.crc_ok]
    assert len(got) == 1 and got[0].fields["type"] == type_ and list(got[0].fields["payload"]["data"]) == data
    rx = rp.profile.load("btbr/sco", lap=0x123456, uap=0x47, clk=21, bytes=30 if n != 30 else 20).rx()
    rx(rp.Data(x, Fs=1e6*SPS, sps=SPS, flush=True))
    assert not [m for m in rx.take_messages() if m.crc_ok]
    c = rp.profile.check("btbr/sco", loopback=True, bytes=n, data_bytes=n)
    assert c.ok and c.loopback["messages"] == {"sco": (3, 3)}


@pytest.mark.parametrize("packet, most", [("ev3", 30), ("ev4", 120), ("ev5", 180)])
@pytest.mark.parametrize("size", ["some", "most"])
def test_an_extended_synchronous_packet_and_the_profile_that_transmits_it(packet, most, size):
    """EV3, EV4 (the 2/3 FEC) and EV5: the data and CRC with no payload header, the length found by the CRC; another type is not read"""
    n = 11 if size == "some" else most
    data = [(29*i + 7) % 256 for i in range(n)]
    x = gfsk(access_code(0x123456) + ev(1, 1, 0, 1, 0x47, 21, data, packet), cfo=9e3)
    rx = rp.profile.load("btbr/ev", lap=0x123456, uap=0x47, clk=21, packet=packet).rx()
    rx(rp.Data(x, Fs=1e6*SPS, sps=SPS, flush=True))
    got = [m for m in rx.take_messages() if m.crc_ok]
    assert len(got) == 1 and got[0].fields["type.name"] in ("HV3", "EV3", "EV4", "EV5") and list(got[0].fields["payload"]["data"]) == data
    rx = rp.profile.load("btbr/ev", lap=0x123456, uap=0x47, clk=21, packet="ev5" if packet != "ev5" else "ev3").rx()
    rx(rp.Data(x, Fs=1e6*SPS, sps=SPS, flush=True))
    assert not [m for m in rx.take_messages() if m.crc_ok]
    c = rp.profile.check("btbr/ev", loopback=True, packet=packet, bytes=15)
    assert c.ok and c.loopback["messages"] == {"ev": (3, 3)}


# ---- EDR (btbr/edr): the DPSK part of a packet, built from Part A tables 3.3 and 3.4 and Part B 6.6.1

from support.bluetooth import edr_burst, edr_payload


def receive_edr(x, block=1 << 20, **params):
    rx, st, msgs = rp.profile.load("btbr/edr", **params).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=1e6*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

@pytest.mark.parametrize("mod", [2, 3])
@pytest.mark.parametrize("block", [1 << 20, 997])
def test_an_edr_payload(mod, block):
    data = bytes(range(20, 20 + 41))
    lap, uap, clk = 0x123456, 0x47, 37
    x = edr_burst(access_code(lap) + header(1, 4, 0, 1, 0, uap, clk), edr_payload(uap, clk, data), mod)
    got = [m for m in receive_edr(x, block=block, mod=mod, uap=uap, clk=clk) if m.payload is not None]
    assert len(got) == 1 and got[0].payload == data

@pytest.mark.parametrize("mod", [2, 3])
@pytest.mark.parametrize("n", [0, 1, 2, 27, 54, 100])
def test_edr_lengths_with_noise_and_a_carrier_offset(mod, n):
    rng = np.random.default_rng(n + mod)
    data = bytes(rng.integers(0, 256, n, dtype=np.uint8))
    lap, uap, clk = 0x9E8B33, 0xC3, 5
    x = edr_burst(access_code(lap) + header(3, 11, 1, 0, 1, uap, clk), edr_payload(uap, clk, data), mod, noise=0.05, cfo=15e3, seed=n)
    got = [m for m in receive_edr(x, mod=mod, uap=uap, clk=clk) if m.crc_ok]
    assert [m.payload for m in got] == [data]

def test_edr_a_wrong_uap_or_clock_is_not_a_packet():
    data = bytes(range(30))
    x = edr_burst(access_code(1) + header(1, 4, 0, 0, 0, 7, 9), edr_payload(7, 9, data))
    assert [m.payload for m in receive_edr(x, uap=7, clk=9) if m.crc_ok] == [data]
    assert not [m for m in receive_edr(x, uap=8, clk=9) if m.crc_ok]
    assert not [m for m in receive_edr(x, uap=7, clk=10) if m.crc_ok]

def test_one_capture_gives_the_header_and_the_edr_payload():
    lap, uap, clk, data = 0x123456, 0x47, 37, bytes(range(60, 90))
    x = edr_burst(access_code(lap) + header(2, 4, 0, 1, 1, uap, clk), edr_payload(uap, clk, data))
    head = receive(x, lap=lap, uap=uap, clk=clk)
    assert head and head[0].fields["type"] == 4 and head[0].fields["lt_addr"] == 2
    assert [m.payload for m in receive_edr(x, uap=uap, clk=clk) if m.crc_ok] == [data]

from support.bluetooth import edr_ev_payload


@pytest.mark.parametrize("mod", [2, 3])
def test_edr_a_blind_clock_is_found_by_the_crc(mod):
    data = bytes(range(5, 55))
    for clk in (0, 31, 63):
        x = edr_burst(access_code(0x654321) + header(1, 4, 0, 0, 0, 0x21, clk), edr_payload(0x21, clk, data), mod)
        assert [m.payload for m in receive_edr(x, mod=mod, uap=0x21) if m.crc_ok] == [data]

@pytest.mark.parametrize("mod,limit,n", [(2, 60, 1), (2, 60, 60), (3, 90, 45), (3, 90, 90), (2, 360, 200)])
def test_an_edr_esco_payload_of_any_length(mod, limit, n):
    data = bytes(np.random.default_rng(n).integers(0, 256, n, dtype=np.uint8))
    uap, clk = 0x5A, 22
    x = edr_burst(access_code(0x111111) + header(1, 7 if mod == 3 else 6, 0, 0, 0, uap, clk), edr_ev_payload(uap, clk, data), mod, noise=0.05, seed=n)
    got = [m for m in receive_edr(x, mod=mod, uap=uap, clk=clk, packet="ev", limit=limit) if m.crc_ok]
    assert [m.payload for m in got] == [data]

from support.bluetooth import aux1


@pytest.mark.parametrize("n", [0, 1, 13, 29])
def test_an_aux1_packet_has_no_crc_and_is_taken_by_its_length(n):
    data = list(range(100, 100 + n))
    lap, uap, clk = 0x9E8B33, 0x47, 21
    x = gfsk(access_code(lap) + aux1(1, 0, 1, 0, uap, clk, data))
    got = receive_dh1(x, lap=lap, uap=uap, clk=clk, packet="aux1")
    ok = [m for m in got if m.crc_ok]
    assert len(ok) == 1 and list(ok[0].fields["payload"]["data"]) == data and ok[0].fields["type"] == 9

from support.bluetooth import dv


@pytest.mark.parametrize("n", [0, 1, 5, 9])
@pytest.mark.parametrize("block", [1 << 20, 1009])
def test_a_dv_packet_has_voice_and_a_data_field_of_its_own(n, block):
    lap, uap, clk = 0x123456, 0x47, 21
    voice, data = list(range(200, 210)), list(range(70, 70 + n))
    x = gfsk(access_code(lap) + dv(1, 0, 1, 0, uap, clk, voice, data), cfo=10e3)
    rx, st, msgs = rp.profile.load("btbr/dv", lap=lap, uap=uap, clk=clk).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=1e6*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    got = [m for m in msgs if m.crc_ok]
    assert len(got) == 1
    f = got[0].fields
    assert f["type"] == 8 and f["payload"]["length"] == n and list(f["payload"]["data"]) == data and list(f["payload"]["voice"]) == voice

def test_a_dv_voice_field_is_not_checked():
    lap, uap, clk = 0x123456, 0x47, 21
    bits = access_code(lap) + dv(1, 0, 1, 0, uap, clk, list(range(10)), [1, 2, 3])
    bits[72 + 54 + 10] ^= 1 # a voice bit
    x = gfsk(bits)
    rx = rp.profile.load("btbr/dv", lap=lap, uap=uap, clk=clk).rx()
    rx(rp.Data(x, Fs=1e6*SPS, sps=SPS, flush=True))
    got = [m for m in rx.take_messages() if m.crc_ok]
    assert len(got) == 1 and list(got[0].fields["payload"]["data"]) == [1, 2, 3]
