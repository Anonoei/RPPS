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
    n = 1 if len(octets) <= 115 else 2
    L = 9 + len(octets) + 2*n
    first = np.concatenate((as_bits([L, c]), as_bits([m >> 8, m & 255]), as_bits(list(a.to_bytes(6, "big")))))
    out = [first]
    for chunk in (octets[:115], octets[115:]):
        if len(chunk):
            out += [as_bits(chunk), crc_field(as_bits(chunk))]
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

@pytest.mark.parametrize("n", [10, 115, 116, 126])
def test_frame_b_is_the_standards_layout_and_reads_back(n):
    octets = np.random.default_rng(n).integers(0, 256, n).astype(np.uint8)
    sent = send(rp.link.load("header/wmbus_b"), octets)
    h = rp.link.load("header/wmbus_b")
    assert np.array_equal(sent, frame_b(octets))
    fields, ok, got = receive(h, sent)
    assert ok == [True] and fields[0]["blocks_ok"] == [True]*(1 if n <= 115 else 2)
    assert np.array_equal(got, as_bits(octets))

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
