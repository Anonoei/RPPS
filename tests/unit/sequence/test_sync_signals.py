"""The synchronization signals of LTE and NR as sequence definitions equal the ones the old grid code builds"""
import numpy as np
import pytest

import rpps as rp
from support.gridref.lte import cell as lte_cell
from support.gridref.nr import phy as nr_phy


@pytest.mark.parametrize("n_id2", [0, 1, 2])
def test_lte_pss_is_a_zadoff_chu_root_without_its_middle_element(n_id2):
    got = rp.sequence.load("lte_pss", n_id2=n_id2).symbols
    assert np.allclose(got, lte_cell.pss(lte_cell.ROOTS[n_id2]))


@pytest.mark.parametrize("n_id2", [0, 1, 2])
@pytest.mark.parametrize("half", [0, 1])
def test_lte_sss_of_every_cell_group_equals_the_standard_formula(n_id2, half):
    for n_id1 in range(168):
        got = rp.sequence.load("lte_sss", n_id1=n_id1, n_id2=n_id2, half=half).symbols
        assert np.allclose(got, lte_cell.sss(n_id1, n_id2, half)), n_id1


@pytest.mark.parametrize("n_id2", [0, 1, 2])
def test_nr_pss_and_sss_equal_the_standard_formulas(n_id2):
    assert np.allclose(rp.sequence.load("nr_pss", n_id2=n_id2).symbols, nr_phy.pss(n_id2))
    for n_id1 in range(0, 336, 7):
        got = rp.sequence.load("nr_sss", n_id1=n_id1, n_id2=n_id2).symbols
        assert np.allclose(got, nr_phy.sss(n_id1, n_id2)), n_id1
