"""shipped: the variants of a profile that share what finds the sync word are not run when one found none"""
from rpps.analysis.identify.capture import _framed as F

DVBRCS = dict(sps=4, baud=256000.0, preamble="0x1acffc1d", preamble_bits=32)

def head(**p):
    return F._head("dvbrcs/trf", {**DVBRCS, **p})

def test_variants_that_differ_after_the_sync_word_have_one_key():
    a, b = head(rate="1/2", order="natural", bytes=53), head(rate="1/2", order="reverse", bytes=53)
    assert a is not None and a[0] == b[0] # (a code's order comes after the preamble and the delimiter)

def test_a_burst_window_is_left_out_of_the_key_and_kept_apart():
    a, b = head(rate="1/2", order="natural", bytes=53), head(rate="1/2", order="natural", bytes=12)
    assert a[1][0] < a[1][1] and b[1][1] < a[1][1] # (shorter bursts: a shorter window)
    assert "min_s" not in a[0] and "max_s" not in a[0]
    assert a[0] != b[0] # (the delimiter's length is the burst's)

def test_another_preamble_is_another_key():
    other = F._head("dvbrcs/trf", {**DVBRCS, "preamble": "0x1acffc1e", "rate": "1/2", "order": "natural", "bytes": 53})
    assert other[0] != head(rate="1/2", order="natural", bytes=53)[0]

def test_a_window_is_covered_only_by_the_lengths_already_tried():
    assert F._covered((2.0, 3.0), [(1.0, 2.5), (2.4, 4.0)])
    assert not F._covered((2.0, 3.0), [(1.0, 2.5), (2.6, 4.0)]) # (a gap: lengths 2.5 to 2.6 were never seen)
    assert not F._covered((0.5, 3.0), [(1.0, 4.0)])
    assert F._covered(None, [])
