"""DECT full-slot B-field (EN 300 175-3 6.2.4, 6.2.5.4): scrambled by the frame number's sequence, the X-field's 4-bit CRC over 80
of the scrambled bits (16 of each 64) written out here by long division"""
import numpy as np
import pytest

import rpps as rp
from support.dect import literal


def x_crc(scrambled, m=80, skip=48):
    """x^4 + 1 over r_i = b_(i + skip (1 + i div 16)) (b_i for the half slot), i < m, the remainder as the X-field"""
    reg = 0
    for i in range(m):
        top = ((reg >> 3) & 1) ^ int(scrambled[i + skip*(1 + i//16) if skip else i])
        reg = (reg << 1) & 0xF
        if top:
            reg ^= 0x1
    return [(reg >> (3 - k)) & 1 for k in range(4)]

def wire(data, frame, m=80, skip=48):
    s = np.array(data) ^ np.array(literal(frame, len(data)))
    return np.concatenate((s, x_crc(s, m, skip))).astype(bool)

@pytest.mark.parametrize("frame", [0, 3, 6, 11])
def test_a_b_field_is_descrambled_and_its_x_crc_checked(frame):
    rng = np.random.default_rng(frame)
    data = rng.integers(0, 2, 320)
    h = rp.link.load("header/dect_b_full", frame=frame)
    out = rp.Data(wire(data, frame), flush=True) / h
    assert np.array_equal(np.asarray(out.data).astype(int), data) and out.stream.est["dect_b_full"]["frames"] == 1

def test_the_x_crc_is_over_the_bits_as_sent_so_the_frame_number_is_not_in_it():
    data = np.random.default_rng(1).integers(0, 2, 320)
    w = wire(data, 2)
    out = rp.Data(w, flush=True) / rp.link.load("header/dect_b_full", frame=5)
    assert out.stream.est["dect_b_full"]["frames"] == 1 # (checks the same: a channel-quality check, the scrambled bits as sent)
    assert not np.array_equal(np.asarray(out.data).astype(int), data) # but the bits are the wrong frame's descrambled
    flipped = w.copy()
    flipped[48] ^= True # (a covered bit)
    out = rp.Data(flipped, flush=True) / rp.link.load("header/dect_b_full", frame=2)
    assert len(out) == 0 and out.stream.est["dect_b_full"]["fcs_failed"] == 1
    flipped = w.copy()
    flipped[40] ^= True # (a bit the X-CRC does not cover)
    out = rp.Data(flipped, flush=True) / rp.link.load("header/dect_b_full", frame=2)
    assert out.stream.est["dect_b_full"]["frames"] == 1

def test_a_transmitted_b_field_is_the_wire_above():
    data = np.random.default_rng(2).integers(0, 2, 320)
    tx = rp.Data(data.astype(bool)) * rp.link.load("header/dect_b_full", frame=4)
    assert np.array_equal(np.asarray(tx.data).astype(bool), wire(data, 4))


# (header, B-field bits, test bits before the X-field, the spacing of the 16-bit groups: Table 6.40 and the half slot's r_i = b_i)
SLOTS = [("dect_b_half", 80, 80, 0), ("dect_b_long640", 640, 160, 48), ("dect_b_long672", 672, 160, 48), ("dect_b_double", 800, 160, 64)]

@pytest.mark.parametrize("name,j,m,skip", SLOTS)
def test_the_other_slot_types(name, j, m, skip):
    data = np.random.default_rng(j).integers(0, 2, j)
    w = wire(data, 5, m, skip)
    out = rp.Data(w, flush=True) / rp.link.load(f"header/{name}", frame=5)
    assert np.array_equal(np.asarray(out.data).astype(int), data) and out.stream.est[name]["frames"] == 1
    bad = w.copy()
    bad[(0 + skip*(1 + 0//16) if skip else 3) + 1] ^= True # a covered bit
    out = rp.Data(bad, flush=True) / rp.link.load(f"header/{name}", frame=5)
    assert len(out) == 0 and out.stream.est[name]["fcs_failed"] == 1
    tx = rp.Data(data.astype(bool)) * rp.link.load(f"header/{name}", frame=5)
    assert np.array_equal(np.asarray(tx.data).astype(bool), w)
