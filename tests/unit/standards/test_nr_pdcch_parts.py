"""NR's PDCCH as definitions: the CORESET's candidate map (REG interleaver, DM-RS, data cells) against the old grid code"""
import numpy as np
import pytest

from support.gridref.nr import phy
from rpps.symbol import resource


@pytest.mark.parametrize("pci, slot, cce, L, first, nsym, n_rb, bin0",
                         [(17, 3, 2, 4, 0, 2, 24, 100), (5, 9, 0, 8, 1, 1, 48, 20), (300, 19, 4, 8, 0, 3, 48, 30), (1, 0, 0, 16, 0, 2, 48, 0)])
def test_the_coreset_map_has_the_old_candidates_cells_and_dmrs(pci, slot, cce, L, first, nsym, n_rb, bin0):
    m = resource.load_map("nr/coreset", n_fft=1024, pci=pci, slot=slot, bin0=bin0, n_rb=n_rb, nsym=nsym, first=first, cce=cce, L=L)
    (db, ds), (pb, ps, pi) = phy.pdcch_res(bin0, n_rb, nsym, first, pci, cce, L)
    for l in range(14):
        c = m.symbol(l)
        assert np.array_equal(c.data, db[ds == l]) and np.array_equal(c.pilots, pb[ps == l])
        if len(c.pilots):
            assert np.allclose(c.values[c.pilots], phy.pdcch_dmrs(pci, slot, l, 3*n_rb)[pi[ps == l]])


@pytest.mark.parametrize("n_rb, first, count, vrb, tdra, dmrs_pos, blocks",
                         [(24, 0, 24, 0, 0, 2, ()), (24, 3, 9, 1, 2, 2, ()), (48, 5, 20, 1, 5, 3, ()), (24, 2, 12, 0, 7, 2, ()),
                          (24, 0, 24, 0, 0, 2, ((2, 6, 200, 328),)), (96, 10, 60, 1, 12, 2, ((0, 4, 100, 240),))])
def test_the_pdsch_map_has_the_old_allocations_cells_and_dmrs(n_rb, first, count, vrb, tdra, dmrs_pos, blocks):
    bin0, pci, slot = 20, 17, 4
    t = phy.tdra(tdra, dmrs_pos)
    ssb = dict(zip(("ssb_first", "ssb_end", "ssb_low", "ssb_high"), blocks[0])) if blocks else {}
    m = resource.load_map("nr/pdsch", n_fft=1024, pci=pci, slot=slot, bin0=bin0, n_rb=n_rb, first=first, count=count, vrb=vrb,
                          start=t["s"], nlen=t["l"], dm=t["dm"], **ssb)
    prbs = np.arange(first, first + count)
    if vrb:
        prbs = phy.vrb_interleaver(n_rb)[prbs]
    (db, ds), (pb, ps, pi) = phy.pdsch_res(bin0, prbs, t["s"], t["l"], t["mapping"], dmrs_pos, blocks)
    for l in range(14):
        c = m.symbol(l)
        assert np.array_equal(c.data, db[ds == l]), l
        assert np.array_equal(np.sort(c.pilots), np.sort(pb[ps == l])), l
        if len(c.pilots):
            assert np.allclose(c.values[c.pilots], phy.pdsch_dmrs(pci, slot, l, int(pi.max()) + 1)[(c.pilots - bin0)//2])
