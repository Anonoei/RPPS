"""boxes.read._valleys, _merge: the valleys a thing is cut at"""
import numpy as np

from rpps.analysis.spectrum.boxes.read import _merge, _valleys

def test_a_valley_is_cut_at_its_middle_when_prominent_enough():
    x = np.array([5, 5, 6, 4, 4, 4, 6, 6, 3, 6, 6, 6.])
    assert _valleys(x, 1.5) == [4, 8]
    assert _valleys(x, 2.5) == [8]           # (the lower of the two peaks beside it, 2, is under 2.5)
    assert _valleys(x, 4.0) == []

def test_the_ends_and_slopes_are_not_valleys():
    assert _valleys(np.array([1, 2, 3, 4, 5.]), 0.1) == []
    assert _valleys(np.array([5, 1, 1, 1, 1.]), 0.1) == []

def test_cuts_of_every_scale_are_merged_when_closer_than_a_line():
    assert _merge([10, 12, 30, 33, 60], 8) == [10, 30, 60]
    assert _merge([], 8) == []

def _comb(kids):
    """A comb of 16-bin carriers with 4-bin notches over bins 100..420 (a thing), and `kids` things of 30 bins on it"""
    from types import SimpleNamespace
    from rpps.analysis.spectrum.boxes.read import _cut
    A = np.ones(512)
    for k in range(16):
        A[100 + 20*k:116 + 20*k] = 10.0
    c = SimpleNamespace(nfft=512, hop=256, M=64, bin_hz=3e3, A=A)
    y = 10*np.log10(A)
    things = [dict(lo=100.0, hi=420.0, over=None, top=10.0)]
    for j in range(kids):
        things.append(dict(lo=130.0 + 60*j, hi=160.0 + 60*j, over=0, top=12.0))
    return _cut(c, y, things, 0, 512)

def test_what_a_few_things_stand_on_is_cut_where_none_stands_and_what_many_stand_on_is_not():
    few = _comb(2)
    assert sum(t["over"] is None for t in few) > 8      # (the comb in pieces, the kids over the piece they stand in)
    assert all(t["over"] is None or few[t["over"]]["lo"] <= t["lo"] < few[t["over"]]["hi"] for t in few)
    many = _comb(6)                                     # (6 over the one: a signal with lines on it)
    assert (many[0]["lo"], many[0]["hi"]) == (100.0, 420.0) and sum(t["over"] is None for t in many) == 1
