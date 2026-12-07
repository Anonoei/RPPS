"""Bluetooth BR/EDR access code and packet header (profile/btbr/header) against the Core spec Vol 2's sample data (access codes, HEC
and header, whitening) and against packets built here from its Part B: the sync word's block code, the HEC and whitening registers"""
import numpy as np
import pytest

import rpps as rp
from support.bluetooth import SPS, access_code, crc16, dh1, gfsk, header, hec, whiten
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
    assert next(st.spec["word"] for st in p.steps if st.kind == "delimit") == word & (1 << 68) - 1 # (the burst's first bit may be lost: the word starts at the sync word)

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
    rx, st, msgs = rp.profile.load("btbr/dh1", **params).rx(), None, []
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
    c = rp.profile.check("btbr/dh1", loopback=True, bytes=9, clk=33)
    assert c.ok and c.loopback["messages"] == {"acl": (3, 3)}
