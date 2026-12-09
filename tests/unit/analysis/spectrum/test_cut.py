"""boxes.read._valleys, _erode: the valleys a thing is cut at"""
import numpy as np

from rpps.analysis.spectrum.boxes.read import _erode, _merge, _valleys

def test_a_valley_is_cut_at_its_middle_when_prominent_enough():
    x = np.array([5, 5, 6, 4, 4, 4, 6, 6, 3, 6, 6, 6.])
    assert _valleys(x, 1.5) == [4, 8]
    assert _valleys(x, 2.5) == [8]           # (the lower of the two peaks beside it, 2, is under 2.5)
    assert _valleys(x, 4.0) == []

def test_the_ends_and_slopes_are_not_valleys():
    assert _valleys(np.array([1, 2, 3, 4, 5.]), 0.1) == []
    assert _valleys(np.array([5, 1, 1, 1, 1.]), 0.1) == []

def test_erosion_keeps_cores_and_drops_narrow_peaks():
    x = np.zeros(21); x[5] = 9; x[10:17] = 3
    e = _erode(x, 2)
    assert e[5] == 0 and e[13] == 3 and e[10] == 0

def test_cuts_of_every_scale_are_merged_when_closer_than_a_line():
    assert _merge([10, 12, 30, 33, 60], 8) == [10, 30, 60]
    assert _merge([], 8) == []
