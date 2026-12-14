"""DECT B-field scrambling sequences against EN 300 175-3 annex E, table E.1 (first 16 bits, b78, b79 and the last three of a full slot)"""
import pytest

import rpps as rp
from support.dect import literal

# columns: frame numbers 0..7 (and 8..15, the same); rows: bit numbers
E1 = {
    0: "00000000", 1: "00000001", 2: "11110001", 3: "11001101", 4: "10101011", 5: "00110010", 6: "11010100", 7: "10111101",
    8: "11100111", 9: "11111000", 10: "00111111", 11: "01010110", 12: "11111100", 13: "11001111", 14: "01101010", 15: "10011010",
    78: "01010110", 79: "00001100", 317: "10111101", 318: "11100111", 319: "11111000",
}

@pytest.mark.parametrize("frame", range(16))
def test_the_sequence_matches_the_table(frame):
    bits = rp.sequence.load("dect_scramble", frame=frame).bits(320)
    for i, row in E1.items():
        assert int(bits[i]) == int(row[frame % 8]), (frame, i)

def test_the_inversion_repeats_every_62_bits():
    bits = rp.sequence.load("dect_scramble", frame=3).bits(200)
    assert (bits[:138] == bits[62:200]).all()
    assert (bits[:31] == 1 - bits[31:62]).all() # the m-sequence has period 31; the toggle inverts every other period

@pytest.mark.parametrize("frame", range(8))
def test_the_sequence_is_the_register_stepped(frame):
    assert rp.sequence.load("dect_scramble", frame=frame).bits(640).tolist() == literal(frame, 640)
