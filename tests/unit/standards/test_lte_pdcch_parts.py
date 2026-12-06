"""The parts of LTE's PDCCH as definitions and operators, each against support.gridref.lte.phy, before the chain is put together"""
import numpy as np
import pytest

import rpps as rp
from rpps.base import Mod, dtype
from rpps.base.types import Category, Rep
from support.gridref.lte import phy


def soft(x):
    d = rp.Data(np.asarray(x, np.float32), flush=True)
    return d.derive(d.data, Category.CODE, dtype.LLR, Mod, {}, rep=Rep.CHANNEL)


@pytest.mark.parametrize("M", [8, 21, 75, 100, 250])
@pytest.mark.parametrize("pci", [0, 5, 77, 503])
def test_the_reg_interleaver_undoes_what_the_old_pdcch_undid(M, pci):
    """Soft bits of the groups in the order they are mapped: the old `cces` took them back to the order sent"""
    rng = np.random.default_rng(M + pci)
    wbar = rng.standard_normal((M, 8)).astype(np.float32)
    w = wbar[(np.arange(M) - pci) % M]
    z = np.zeros_like(w)
    z[np.asarray(phy.subblock_perm(M))] = w
    code = rp.code.load("interleave/block/lte_pdcch_regs", length=M, pci=pci)
    got = np.asarray((soft(wbar.reshape(-1)) / code).data).reshape(M, 8)
    assert np.array_equal(got, z)


@pytest.mark.parametrize("n_rb", list(range(6, 111)))
def test_the_dci_headers_have_phys_sizes_and_fields(n_rb):
    """Sizes of format 1A (FDD and TDD) and 1C, and each field the old parser read from the same bits"""
    rng = np.random.default_rng(n_rb)
    for tdd in (0, 1):
        duplex = "tdd" if tdd else "fdd"
        h = rp.link.load("header/lte_dci_1a", n_rb=n_rb, tdd=tdd)
        K = phy.dci_1a_size(n_rb, duplex)
        assert h.header_bits == K and h.fcs_bits == 16
        bits = rng.integers(0, 2, K).astype(bool)
        fields, _ = h.parse(bits)
        want = phy.parse_1a(bits, n_rb, duplex)
        assert {k: fields[k] for k in want if k != "gap"} == {k: v for k, v in want.items() if k != "gap"}
    h = rp.link.load("header/lte_dci_1c", n_rb=n_rb)
    K = phy.dci_1c_size(n_rb)
    assert h.header_bits == K
    bits = rng.integers(0, 2, K).astype(bool)
    assert h.parse(bits)[0] == phy.parse_1c(bits, n_rb)
