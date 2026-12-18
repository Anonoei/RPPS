"""GPS L1C ranging and overlay codes against IS-GPS-800J's tables of first and last chips"""
import numpy as np
import pytest

import rpps as rp
from support.gps_l1c import OVERLAY, RANGING


def _octal(bits):
    """Bits as octal digits, padded on the left to a whole number of digits"""
    bits = [int(b) for b in bits]
    bits = [0] * (-len(bits) % 3) + bits
    return "".join(str(bits[i] * 4 + bits[i + 1] * 2 + bits[i + 2]) for i in range(0, len(bits), 3))

@pytest.mark.parametrize("prn", sorted(RANGING))
@pytest.mark.parametrize("kind,at", [("cp", 0), ("cd", 2)])
def test_ranging_code_ends_match_the_table(prn, kind, at):
    code = rp.sequence.load(f"weil/gps_l1{kind}", prn=prn)
    assert code.chips.shape == (1, 10230) and code.rate == 1.023e6
    bits = code.bits()[0]
    assert (_octal(bits[:24]), _octal(bits[-24:])) == RANGING[prn][at:at + 2]

@pytest.mark.parametrize("prn", sorted(OVERLAY))
def test_overlay_ends_match_the_table(prn):
    bits = rp.sequence.load("gps_l1co", prn=prn).bits(1800)
    first, last = OVERLAY[prn]
    assert (int(_octal(bits[:11]), 8), int(_octal(bits[-11:]), 8)) == (int(first, 8) & 2047, int(last, 8) & 2047)

def test_the_expansion_is_inserted_before_the_insertion_index():
    from rpps.sequence.code import weil
    base = weil(10223, 5111, 0)
    code = weil(10223, 5111, 412, "0110100")
    assert len(code) == 10230 and list(code[411:418]) == [0, 1, 1, 0, 1, 0, 0]
    assert (code[:411] == base[:411]).all() and (code[418:] == base[411:]).all()

def _boc(chip, m):
    """One spreading symbol written out as the standard draws it: a chip's `m` cycles of a square wave, 12 samples a chip
    (Figure 3.3-2: BOC(1,1) is binary 10, BOC(6,1) 101010101010, a 1 positive, the chip's 1 a sign change)"""
    half = 12//(2*m)
    wave = np.array(([1]*half + [-1]*half)*m, float)
    return (1.0 - 2.0*chip)*wave

def test_the_pilot_pattern_is_the_tmboc_the_standard_draws():
    """IS-GPS-800J 3.3.2.2: t = ut + 33 vt; BOC(6,1) where ut is 0, 4, 6 or 29, BOC(1,1) elsewhere"""
    prn = 7
    bits = rp.sequence.load("weil/gps_l1cp", prn=prn).bits()[0]
    pat = rp.sequence.load("pattern/gps_l1cp", prn=prn, periods=1)
    got = np.asarray(pat.waves[0]).real
    want = np.concatenate([_boc(bits[t], 6 if t % 33 in (0, 4, 6, 29) else 1) for t in range(10230)])
    assert len(got) == 10230*12 and np.array_equal(got, want)
    assert sum(1 for t in range(10230) if t % 33 in (0, 4, 6, 29)) == 1240 # (4 in 33: 310 groups, 1240 chips)
