"""LTE's resource maps (config/ofdm/lte) against support.gridref.lte.phy, the oracle they replace: the same cells and the same
reference-signal values for every cell id, subframe, port count and bandwidth. A map covers a radio frame, 10 subframes of
14 symbols: symbol l of subframe sf is `map.symbol(14*sf + l)`"""
import numpy as np
import pytest

import rpps as rp
from support.gridref.lte import phy

BANDS = [(6, 128), (15, 256), (25, 512), (50, 1024), (75, 1536), (100, 2048)]


def cell_map(n_rb, n_fft, **p):
    return rp.symbol.load_map("lte/subframe", n_rb=n_rb, n_fft=n_fft, **p)


@pytest.mark.parametrize("n_rb, n_fft", BANDS)
def test_the_timing_is_the_numerology_of_36_211_6_12(n_rb, n_fft):
    m = cell_map(n_rb, n_fft)
    cp0, cp = phy.cp_lengths(n_fft)
    assert [m.length(l) - n_fft for l in range(14)] == [cp0] + [cp]*6 + [cp0] + [cp]*6
    assert sum(m.length(l) for l in range(14)) == phy.subframe_len(n_fft)
    assert len(m.active) == 12*n_rb and 0 not in m.active and m.frame == 14 and m.frames == 10


def test_the_cfi_code_words_are_table_6_7_4_1_and_decode_as_the_old_pcfich_chose(rng):
    """The message bits are the CFI (two bits); a soft decode picks what the old PCFICH's correlation with the three words did"""
    code = rp.code.load("block/linear/lte_cfi")
    for cfi, word in phy.CFI_WORDS.items():
        assert np.array_equal(code.encoder.encode(np.array([cfi >> 1 & 1, cfi & 1], bool)).astype(int), word)
    same = trials = 0
    for t in range(450):
        cfi = 1 + t % 3
        llr = (1 - 2.0*phy.CFI_WORDS[cfi])*0.6 + rng.standard_normal(32)
        old = max(phy.CFI_WORDS, key=lambda q: float(np.sum(llr*phy.sign(phy.CFI_WORDS[q]))))
        got = np.asarray(code.decoder.decode(llr)).astype(int)
        same += old == got[0]*2 + got[1]
        trials += 1
    assert same >= 0.98*trials


@pytest.mark.parametrize("n_rb, n_fft", BANDS)
@pytest.mark.parametrize("pci", range(0, 504, 7))
def test_the_pcfich_cells_are_phys_in_its_order_in_every_subframe(n_rb, n_fft, pci):
    m = rp.symbol.load_map("lte/pcfich", n_rb=n_rb, n_fft=n_fft, pci=pci)
    k, l = phy.pcfich_res(pci, n_rb, 2)
    for sf in range(10):
        assert np.array_equal(m.symbol(14*sf).data, k)
        assert not any(len(m.symbol(14*sf + j).data) for j in range(1, 14))


@pytest.mark.parametrize("n_rb, n_fft", BANDS)
@pytest.mark.parametrize("pci", range(0, 504, 29))
def test_the_pbch_cells_are_phys_in_subframe_0_only(n_rb, n_fft, pci):
    m = rp.symbol.load_map("lte/pbch", n_rb=n_rb, n_fft=n_fft, pci=pci)
    k, l = phy.pbch_res(pci, n_rb)
    for j in range(14):
        assert np.array_equal(m.symbol(j).data, k[l == j])
    assert m.data_cells(0, 14) == 240 and m.data_cells(14, 126) == 0


CONTROL = [(ng, ext, short, mi) for ng in phy.PHICH_NG for ext, short in ((0, 0), (1, 0), (1, 1)) for mi in (1, 0, 2)]


def control_args(n_rb, n_fft, pci, ports, cfi, ng, ext, short, mi):
    return dict(n_rb=n_rb, n_fft=n_fft, pci=pci, ports=ports, symbols=phy.control_symbols(cfi, n_rb),
                groups=phy.phich_groups(ng, n_rb, mi), extended=ext, short=short)


@pytest.mark.parametrize("n_rb, n_fft", BANDS)
@pytest.mark.parametrize("pci", [0, 5, 77, 311, 503])
@pytest.mark.parametrize("ports", [1, 2, 4])
@pytest.mark.parametrize("ng, ext, short, mi", CONTROL[::5])
def test_the_phich_cells_are_phys_regs_cells(n_rb, n_fft, pci, ports, ng, ext, short, mi):
    a = control_args(n_rb, n_fft, pci, ports, 1, ng, ext, short, mi)
    m = rp.symbol.load_map("lte/phich", **{k: v for k, v in a.items() if k != "symbols"})
    regs = phy.phich_regs(pci, n_rb, a["groups"], ports, bool(ext), bool(short))
    want = {(int(k), int(l)) for k, l in zip(*phy._res(sorted(regs), pci, ports))}
    got = {(int(i), l) for l in range(3) for i in m.symbol(l).data}
    assert got == want


@pytest.mark.parametrize("n_rb, n_fft", BANDS)
@pytest.mark.parametrize("pci", [0, 5, 77, 311, 503])
@pytest.mark.parametrize("ports", [1, 2, 4])
@pytest.mark.parametrize("cfi", [1, 2, 3])
@pytest.mark.parametrize("ng, ext, short, mi", CONTROL[::4])
def test_the_pdcch_cells_are_phys_in_its_order(n_rb, n_fft, pci, ports, cfi, ng, ext, short, mi):
    """What is left of the control region's REGs, taken time first: the old `control_res`, in its order"""
    a = control_args(n_rb, n_fft, pci, ports, cfi, ng, ext, short, mi)
    m = rp.symbol.load_map("lte/control", **a)
    cells = [(int(i), l) for l in range(14) for i in m.symbol(l).data] # (symbol after symbol, as `Carriers` gives them)
    ordered = [cells[j] for j in m.frame_order()]
    k, l = phy.control_res(pci, n_rb, a["symbols"], a["groups"], ports, bool(ext), bool(short))
    assert ordered == list(zip(k.tolist(), l.tolist()))


@pytest.mark.parametrize("n_rb, n_fft", BANDS)
@pytest.mark.parametrize("pci", [0, 1, 5, 77, 311, 503])
@pytest.mark.parametrize("ports", [1, 2, 4])
def test_reference_signals_are_phys_for_every_port_and_subframe(n_rb, n_fft, pci, ports):
    """Each port's pilots are where `crs_mask` says and hold `crs_values`; the other ports' cells are null"""
    if n_rb not in (6, 50) and pci != 77:
        pytest.skip("the other widths at one cell")
    for port in range(ports):
        m = cell_map(n_rb, n_fft, pci=pci, ports=ports, port=port)
        for sf in range(10):
            for slot in (0, 1):
                for l in range(7):
                    c = m.symbol(14*sf + slot*7 + l)
                    if l in phy.CRS_SYMBOLS[port]:
                        want = (phy.crs_shift(port, 2*sf + slot, l) + pci) % 6 + 6*np.arange(2*n_rb)
                        assert np.array_equal(c.pilots, want)
                        assert np.allclose(c.values[c.pilots], phy.crs_values(pci, 2*sf + slot, l, n_rb), atol=1e-12)
                    else:
                        assert not len(c.pilots)
            others = np.zeros((14, 12*n_rb), bool)
            for q in range(ports):
                if q != port:
                    for slot in (0, 1):
                        for l in phy.CRS_SYMBOLS[q]:
                            others[slot*7 + l, (phy.crs_shift(q, 2*sf + slot, l) + pci) % 6::6] = True
            assert np.array_equal(np.array([m.symbol(14*sf + l).roles == 4 for l in range(14)]), others)


def pdsch_args(n_rb, riv, fmt, distributed, gap):
    """The arguments of lte/pdsch for a DCI, worked out as the old allocation does"""
    if fmt == "1C":
        step = phy.step_1c(n_rb)
        n = phy.gaps(n_rb)[1]//step
        first, count = phy.riv_decode(riv, n)
        return dict(first=first*step, count=count*step, distributed=1, dvrb=2*n_rb + gap)
    first, count = phy.riv_decode(riv, n_rb)
    return dict(first=first, count=count, distributed=int(distributed), dvrb=2*n_rb + gap if distributed else 0)


@pytest.mark.parametrize("n_rb, n_fft", [b for b in BANDS if b[0] in (6, 25, 50, 100)])
@pytest.mark.parametrize("pci", [0, 77, 503])
@pytest.mark.parametrize("ports", [1, 2, 4])
@pytest.mark.parametrize("tdd", [0, 1])
def test_the_pdsch_cells_are_phys_for_any_allocation(n_rb, n_fft, pci, ports, tdd):
    """Localized and distributed 1A, 1C: the same cells, symbol after symbol, in every subframe"""
    rng = np.random.default_rng(n_rb + pci + ports + tdd)
    checked = 0
    for _ in range(40):
        fmt = ("1A", "1C")[rng.integers(0, 2)]
        distributed = bool(rng.integers(0, 2))
        gap = int(n_rb >= 50 and rng.integers(0, 2))
        riv = int(rng.integers(0, n_rb*(n_rb + 1)//2))
        d = {"format": fmt, "riv": riv, "mcs": 3, "tpc": 0, "distributed": int(distributed), "gap": gap}
        if fmt == "1C" and phy.step_1c(n_rb) and riv >= (phy.gaps(n_rb)[1]//phy.step_1c(n_rb))**2:
            continue
        got = phy.allocation(d, n_rb)
        if got is None:
            continue
        blocks = got[0]
        a = pdsch_args(n_rb, riv, fmt, distributed, gap)
        symbols = int(rng.integers(1, 4))
        for sf in range(10):
            m = rp.symbol.load_map("lte/pdsch", n_rb=n_rb, n_fft=n_fft, pci=pci, ports=ports, tdd=tdd, symbols=symbols, sf=sf, **a)
            if tdd and sf == 1:
                assert not any(len(m.symbol(l).data) for l in range(14))
                continue
            k, l = phy.pdsch_res(blocks, symbols, pci, sf, n_rb, ports, "tdd" if tdd else "fdd")
            ours = [(int(i), j) for j in range(14) for i in m.symbol(j).data]
            assert ours == list(zip(k.tolist(), l.tolist())), (fmt, distributed, riv, sf)
        checked += 1
    assert checked >= 3
