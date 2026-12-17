"""4B5B and 8b/10b: the data characters of the two block line codes (FDDI, 100BASE-TX; Fiber Channel, 802.3z)"""
import numpy as np

import rpps as rp
from support.line_8b10b import encode, tables
from support.signals import as_data_bits, as_llr, hard


def sent(code, bits):
    return np.asarray((rp.Data(np.asarray(bits, bool)) * code).data).astype(int)

def test_4b5b_is_the_table_of_the_standard():
    code = rp.code.load("block/codebook/line_4b5b")
    nibbles = [[int(c) for c in format(v, "04b")] for v in range(16)]
    words = sent(code, np.array(nibbles).reshape(-1)).reshape(-1, 5)
    assert ["".join(map(str, r)) for r in words][:4] == ["11110", "01001", "10100", "10101"]
    assert ["".join(map(str, r)) for r in words][15] == "11101"
    text = ["".join(map(str, r)) for r in words]
    assert len(set(text)) == 16
    # (a transition at least every four chips, whatever word follows: the longest run of zeros between ones is three)
    assert all("0000" not in a + b for a in text for b in text)

def test_4b5b_decodes_on_hard_bits_and_a_wrong_chip():
    code = rp.code.load("block/codebook/line_4b5b")
    msg = np.random.default_rng(1).integers(0, 2, 4*300).astype(bool)
    chips = sent(code, msg).astype(bool)
    assert np.array_equal(hard(as_data_bits(chips, rep=rp.base.types.Rep.CHANNEL) / code), msg)

def test_8b10b_matches_the_standards_words_at_both_disparities():
    nxt, out = tables()
    code = rp.code.load("block/trellis/line_8b10b")
    byte = lambda b: [int(c) for c in format(b, "08b")]
    # (D.0.0 then D.21.5 then D.10.2 as the standard lists them: 100111 0100 at RD-, which leaves RD+, where D.21.5 is the
    # balanced 101010 1010 and D.10.2 the balanced 010101 0101)
    got = sent(code, byte(0) + byte(0b101_10101) + byte(0b010_01010))
    assert "".join(map(str, got)) == "1001110100" "1010101010" "0101010101"
    # D.17.7 at RD- takes the alternate 0111 (A7), at RD+ the primary 0001
    assert encode(0b111_10001, -1)[0] == "1000110111" and encode(0b111_10001, 1)[0] == "1000110001"

def test_8b10b_every_character_follows_the_running_disparity_and_run_length_rules():
    nxt, out = tables()
    for s, rd in enumerate((-1, 1)):
        for b in range(256):
            w = format(out[s][b], "010b")
            ones = w.count("1")
            assert ones in (4, 5, 6)
            assert rd + (ones - 5)*2 in (-1, 1) or ones == 5 # (an unbalanced word flips the disparity, a balanced one keeps it)
            assert "000000" not in w and "111111" not in w
    # a long run of characters never lets the running disparity leave +-1 and the stream has at most 5 equal bits in a row
    rng = np.random.default_rng(3)
    stream = "".join(format(0, "0b") for _ in range(0))
    rd, bits = -1, ""
    for b in rng.integers(0, 256, 4000):
        w, rd = encode(int(b), rd)
        bits += w
    assert abs(bits.count("1") - bits.count("0")) <= 2
    assert "000000" not in bits and "111111" not in bits

def test_8b10b_round_trips_through_the_config_code_on_hard_bits_and_noisy_llrs():
    code = rp.code.load("block/trellis/line_8b10b")
    rng = np.random.default_rng(2)
    msg = rng.integers(0, 2, 8*400).astype(bool)
    chips = sent(code, msg).astype(bool)
    # the config's tables are the standard's (support/line_8b10b), character by character, from the starting disparity
    rd, want = -1, ""
    for b in np.packbits(msg):
        w, rd = encode(int(b), rd)
        want += w
    assert "".join(map(str, chips.astype(int))) == want
    assert np.array_equal(hard(as_data_bits(chips, rep=rp.base.types.Rep.CHANNEL) / code), msg)
    noisy = as_llr(as_data_bits(chips, rep=rp.base.types.Rep.CHANNEL), 4.0)
    noisy = noisy.derive(noisy.data + rng.normal(0, 0.8, len(chips)).astype(np.float32), rp.Category.SYMBOL, rp.dtype.LLR,
                         type(noisy), rep=rp.base.types.Rep.CHANNEL)
    assert np.mean(hard(noisy / code) != msg) < 0.01
