"""A header's payload as blocks of data each followed by its CRC (Wireless M-Bus frames A and B)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError
from rpps.link.header import Header


def crc_field(data):
    return np.asarray(rp.link.load("crc/crc16_en13757").encoder.field(np.asarray(data, bool)), bool)

def as_bits(octets):
    return np.unpackbits(np.asarray(octets, np.uint8)).astype(bool)

def data(h, bits):
    d = rp.Data(np.asarray(bits, bool), flush=True)
    return d.derive(d.data, d.CAT, d.DT, rep=Rep.DATA)

def send(h, octets):
    return np.asarray((data(h, as_bits(octets)) * h).data).astype(bool)

def receive(h, frame):
    out = data(h, frame) / h
    return [m[2] for m in out.meta.stream.control.messages], [m[4] for m in out.meta.stream.control.messages], np.asarray(out.data).astype(bool)

def frame_a(octets, c=0, m=0, a=0):
    """Frame format A written from the standard's layout, not from the header definition"""
    first = np.concatenate((as_bits([9 + len(octets), c]), as_bits([m >> 8, m & 255]), as_bits(list(a.to_bytes(6, "big")))))
    out = [first, crc_field(first)]
    for i in range(0, len(octets), 16):
        block = as_bits(octets[i:i + 16])
        out += [block, crc_field(block)]
    return np.concatenate(out)

def frame_b(octets, c=0, m=0, a=0):
    n = 1 if len(octets) <= 116 else 2
    L = 9 + len(octets) + 2*n
    first = np.concatenate((as_bits([L, c]), as_bits([m >> 8, m & 255]), as_bits(list(a.to_bytes(6, "big")))))
    one = np.concatenate((first, as_bits(octets[:116]))) # the first CRC is over L, C, M and A too
    out = [one, crc_field(one)]
    if n == 2:
        out += [as_bits(octets[116:]), crc_field(as_bits(octets[116:]))]
    return np.concatenate(out)

@pytest.mark.parametrize("n", [1, 15, 16, 17, 40, 48])
def test_frame_a_is_the_standards_layout_and_reads_back(n):
    octets = np.random.default_rng(n).integers(0, 256, n).astype(np.uint8)
    sent = send(rp.link.load("header/wmbus_a"), octets)
    h = rp.link.load("header/wmbus_a")
    assert np.array_equal(sent, frame_a(octets))
    fields, ok, got = receive(h, sent)
    assert ok == [True] and fields[0]["blocks_ok"] == [True]*(-(-n//16)) and fields[0]["l"] == 9 + n
    assert np.array_equal(got, as_bits(octets))

@pytest.mark.parametrize("n", [10, 115, 116, 117, 127])
def test_frame_b_is_the_standards_layout_and_reads_back(n):
    octets = np.random.default_rng(n).integers(0, 256, n).astype(np.uint8)
    sent = send(rp.link.load("header/wmbus_b"), octets)
    h = rp.link.load("header/wmbus_b")
    assert np.array_equal(sent, frame_b(octets))
    fields, ok, got = receive(h, sent)
    assert ok == [True] and fields[0]["blocks_ok"] == [True]*(1 if n <= 116 else 2)
    assert np.array_equal(got, as_bits(octets))

# A Mode N telegram as received over the air (bennesp.github.io/posts/007-wmbus), from the L field: two blocks
ON_AIR_B = bytes.fromhex(
    "8c4434352554741021037db33000800101db00753000001bc688bb11ab6992bfe71c7f4130ed586a02a8eef4bbd86eb0919a242577df74a2"
    "a2a0ca187c617c34cf70c9fb4bcbbf3da84c8bf6c48778b6e6213d8885020143a0152c1d3ed5ce45a7c5ce0fb4c5f084e5d8459976e902e2"
    "230fd8c13aec20d4e20f08f7022397da7a00ae56451f4e7e157a923e24")

def test_frame_b_reads_a_telegram_from_the_air_and_sends_it_back():
    h = rp.link.load("header/wmbus_b")
    fields, ok, got = receive(h, as_bits(list(ON_AIR_B)))
    assert ok == [True] and fields[0]["blocks_ok"] == [True, True] and fields[0]["l"] == 140
    data_octets = ON_AIR_B[10:126] + ON_AIR_B[128:139]
    assert np.array_equal(got, as_bits(list(data_octets)))
    tx = rp.link.load("header/wmbus_b")
    tx.control(c=ON_AIR_B[1], m=int.from_bytes(ON_AIR_B[2:4], "big"), a=int.from_bytes(ON_AIR_B[4:10], "big"))
    assert np.array_equal(send(tx, list(data_octets)), as_bits(list(ON_AIR_B)))

def test_the_header_is_under_frame_bs_first_crc():
    h = rp.link.load("header/wmbus_b")
    frame = frame_b(np.arange(30, dtype=np.uint8))
    frame[12] ^= True # (a bit of the C field)
    fields, ok, got = receive(h, frame)
    assert ok == [False] and fields[0]["blocks_ok"] == [False] and not len(got)

def test_a_failed_block_fails_the_frame_and_says_which():
    h = rp.link.load("header/wmbus_a")
    octets = np.arange(40, dtype=np.uint8)
    frame = frame_a(octets)
    frame[96 + 144 + 20] ^= True # a data bit of the second data block
    fields, ok, got = receive(h, frame)
    assert ok == [False] and fields[0]["blocks_ok"] == [True, False, True] and not len(got)

def test_the_first_blocks_crc_is_the_headers():
    h = rp.link.load("header/wmbus_a")
    frame = frame_a(np.arange(20, dtype=np.uint8))
    frame[12] ^= True
    fields, ok, got = receive(h, frame)
    assert ok == [False] and not len(got) # a header whose CRC fails: counted, its frame dropped

def test_the_message_has_the_data_without_the_crcs():
    h = rp.link.load("header/wmbus_a")
    octets = np.arange(20, dtype=np.uint8)
    out = data(h, send(rp.link.load("header/wmbus_a"), octets)) / h
    message = out.meta.stream.control.messages[0]
    assert np.array_equal(message[3], as_bits(octets)) and message[4] is True

def test_blocks_are_a_definition_not_a_guess():
    for bad in ({"crc": "crc16_en13757"}, {"crc": "crc16_en13757", "bytes": []}, {"crc": "crc16_en13757", "bytes": [0]}):
        with pytest.raises(ConfigError):
            Header("t", [{"name": "l", "bits": 8}], payload="8", blocks=bad)
    with pytest.raises(ConfigError): # (no length on the wire to read)
        Header("t", [{"name": "l", "bits": 8}], blocks={"crc": "crc16_en13757", "bytes": [16]})
    with pytest.raises(ConfigError):
        Header("t", [{"name": "l", "bits": 8}], payload="8", fcs="crc16_xmodem", blocks={"crc": "crc16_en13757", "bytes": [16]})
    with pytest.raises(ConfigError): # (the header has a CRC of its own)
        Header("t", [{"name": "l", "bits": 8}], crc="crc16_en13757", payload="8", blocks={"crc": "crc16_en13757", "bytes": [16], "header": True})

def test_frame_b_short_enough_for_one_crc_has_the_header_under_it():
    """A format B telegram of 55 octets from wmbusmeters' tests (testinternals.cc, test_compact_crc)"""
    frame = bytes.fromhex("3644372c235708273c068d20af00000000098079f3a9a73b000000000709000018080000413b00002e000000ffffffffffff1f2616bf70")
    fields, ok, got = receive(rp.link.load("header/wmbus_b"), as_bits(list(frame)))
    assert ok == [True] and fields[0]["blocks_ok"] == [True]
    assert np.array_equal(got, as_bits(list(frame[10:53])))
