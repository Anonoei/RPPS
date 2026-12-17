"""DAB packet mode packets (EN 300 401 5.3.2) built here: header bits as figure 11 draws them, the data field padded with zeros, the
CRC (x^16 + x^12 + x^5 + 1, all ones at the start, complemented) by long division"""
import numpy as np
import pytest

import rpps as rp
from support.signals import as_data_bits, hard


def crc(bits):
    reg = 0xFFFF
    for b in bits:
        top = ((reg >> 15) & 1) ^ b
        reg = (reg << 1) & 0xFFFF
        if top:
            reg ^= 0x1021
    return [(~reg >> (15 - i)) & 1 for i in range(16)]

def packet(data, length_type=0, address=5, cont=1, first=1, last=1, command=0):
    field = 19 + 24*length_type
    head = f"{length_type:02b}{cont:02b}{first}{last}{address:010b}{command}{len(data):07b}"
    body = [int(c) for c in head] + list(np.unpackbits(np.frombuffer(bytes(data).ljust(field, b"\0"), np.uint8)))
    return np.array(body + crc(body), bool)

@pytest.mark.parametrize("length_type", range(4))
def test_a_packet_is_read(length_type):
    data = bytes(range(1, 12))
    out = as_data_bits(packet(data, length_type)) / rp.link.load("header/dab_packet")
    h = out.stream.est["dab_packet"]
    assert h["frames"] == 1 and h["last"]["address"] == 5 and h["last"]["useful"] == len(data) and h["last"]["packet_length"] == length_type
    assert bytes(np.packbits(hard(out))) [:len(data)] == data and len(hard(out)) == 8*(19 + 24*length_type)

def test_a_damaged_packet_fails_its_crc():
    bits = packet(bytes(range(10)))
    bits[40] ^= True
    out = as_data_bits(bits) / rp.link.load("header/dab_packet")
    assert len(out) == 0 and out.stream.est["dab_packet"]["fcs_failed"] == 1

def test_a_packet_is_transmitted_as_figure_11_draws_it():
    data = bytes(range(1, 20))
    h = rp.link.load("header/dab_packet")
    h.override = {"packet_length": 0, "continuity": 1, "first": 1, "last": 1, "address": 5, "command": 0}
    tx = rp.Data(np.unpackbits(np.frombuffer(data, np.uint8)).astype(bool)) * h
    assert np.array_equal(np.asarray(tx.data).astype(bool), packet(data))
