import numpy as np

from rpps.math.mask import held_runs, runs, runs_2d


def test_runs_2d_is_runs_row_by_row():
    m = np.random.default_rng(0).random((5, 40)) > 0.5
    r, s, e = runs_2d(m)
    for k in range(5):
        a, b = runs(m[k])
        assert np.array_equal(s[r == k], a) and np.array_equal(e[r == k], b)

def test_held_runs_keeps_the_runs_that_reach_the_high_threshold():
    y = np.array([0, 2, 5, 2, 0, 2, 2, 0, 6, 0.])
    s, e = held_runs(y > 1, y > 4)
    assert (s.tolist(), e.tolist()) == ([1, 8], [4, 9])

def test_clusters_split_where_sorted_values_are_further_apart_than_the_gap():
    from rpps.math.mask import clusters
    lab, n = clusters([10.0, 0.0, 1.0, 11.0, 30.0], 2.0)
    assert n == 3 and lab.tolist() == [1, 0, 0, 1, 2]
    assert clusters([], 1.0)[1] == 0
