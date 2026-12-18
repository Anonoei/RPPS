"""OFDM resource maps (rpps.symbol.resource) and the carriers operator that follows them"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError


def small(**more):
    """8 active carriers of 16, a burst: a training symbol, then pilots that move one carrier a symbol"""
    return {"n_fft": 16, "cp": 4, "cps": [8], "carriers": {"from": -4, "to": 4}, "null": [0], "period": 4,
            "cells": [{"role": "training", "symbols": 0, "values": [1, -1, 1, 1, -1, 1, -1, -1]},
                      {"role": "pilot", "symbols": {"from": 1}, "where": "i == (l - 1) % 4", "value": [0, 1],
                       "boost": 2}], **more}


def test_cells_and_time_structure():
    m = rp.symbol.load_map(small())
    assert list(m.active) == [-4, -3, -2, -1, 1, 2, 3, 4] and m.head == 1 and m.data_per_symbol == 7
    assert [m.length(l) for l in range(3)] == [24, 20, 20]
    c = m.symbol(2)
    assert list(c.pilots) == [1] and c.values[1] == 2j and len(c.data) == 7 and not len(c.training)
    assert m.key(6) == m.key(2) and m.pattern_period() == 4 and m.has_training()
    t = m.waveform(0)
    assert len(t) == 24 and np.allclose(t[:8], t[-8:]) # the prefix is the symbol's end
    assert rp.symbol.load_map(m) is m


def test_values_from_sequences_and_factors():
    m = rp.symbol.load_map({"n_fft": 8, "cp": 0, "carriers": [-2, -1, 1, 2], "period": 127, "cells": [
        {"role": "pilot", "carriers": [-2, 2], "values": [1, -1],
         "times": [{"sequence": "ieee80211a_ofdm", "index": "l % 127", "map": [1, -1]}]}]})
    p = 1 - 2*np.asarray(rp.sequence.load("ieee80211a_ofdm").bits(127), int)
    for l in (0, 5, 126, 130):
        c = m.symbol(l)
        assert np.array_equal(c.values[c.pilots], np.array([1, -1])*p[l % 127])


@pytest.mark.parametrize("cells, match", [
    ([{"role": "pilot", "carriers": [1]}], "need a value"),
    ([{"role": "data", "value": 1}], "no known value"),
    ([{"role": "pilot", "carriers": [7], "value": 1}], "not active"),
    ([{"role": "pilot", "value": 1, "where": "k > 0 and k < 2"}], "& and"),
    ([{"role": "pilot", "values": [1, 1]}], "2 values for 4"),
    ([{"role": "spare"}], "role"),
    ([{"role": "data", "carrier": [1]}], "unknown keys \"carrier\"")])
def test_mistakes_are_named(cells, match):
    with pytest.raises(ConfigError, match=match):
        rp.symbol.load_map({"n_fft": 8, "cp": 0, "carriers": [-2, -1, 1, 2], "cells": cells})


def test_a_scale_is_sent_and_not_known():
    """"scale": what the symbols send (the carriers, a known symbol's samples) times it; the known values a receiver
    compares with stay as they are (it has the scale in its channel)"""
    one, half = rp.symbol.load_map(small()), rp.symbol.load_map(small(scale="0.25**0.5"))
    x = np.ones(14, np.complex64)
    a, b = ((rp.Data(x, sps=1, flush=True)*rp.symbol.Carriers(m)).data for m in (one, half))
    assert np.allclose(b, 0.5*np.asarray(a)) and np.allclose(half.waveform(0), 0.5*one.waveform(0))
    assert np.array_equal(half.grid(1), one.grid(1)) and np.array_equal(half.symbol(1).values, one.symbol(1).values)


def test_copied_cells_send_what_their_carriers_do():
    """"copy": reserved cells that send carrier k + copy's value, data or known; receivers read the data cells alone"""
    m = rp.symbol.load_map({"n_fft": 16, "cp": 0, "carriers": [-4, -3, -2, -1, 1, 2, 3, 4], "cells": [
        {"role": "reserved", "where": "k > 0", "copy": -5},
        {"role": "pilot", "carriers": [-4, 1], "value": 1}]})
    c = m.symbol(0)
    assert len(c.data) == 3 and list(m.active[m.copies(0)[0]]) == [2, 3, 4]
    x = np.array([1j, -1, -1j], np.complex64)
    g = np.asarray((rp.Data(x, sps=1, flush=True)*rp.symbol.Carriers(m)).data)
    assert np.allclose(g[[2, 3, 4]], x) and np.allclose(g[[-3, -2, -1]], x) and g[1] == 1 and g[-4] == 1
    assert np.allclose((rp.Data(g, sps=1, flush=True)/rp.symbol.Carriers(m)).data, x)
    for bad in ({"role": "pilot", "where": "k > 0", "value": 1, "copy": -5}, {"role": "reserved", "copy": 9}):
        with pytest.raises(ConfigError, match="copy"):
            rp.symbol.load_map({"n_fft": 16, "cp": 0, "carriers": [-4, -3, -2, -1, 1, 2, 3, 4], "cells": [bad]})


def blocks(op, data, cuts, encode=True):
    out, ctx, stream, at = [], None, None, 0
    for n in cuts:
        d = rp.Data(data[at:at + n], sps=1, ctx=ctx, stream=stream, flush=at + n >= len(data))
        stream = d.stream
        y = d*op if encode else d/op
        ctx, at = y.ctx, at + n
        out.append(np.asarray(y.data))
    return np.concatenate(out)


@pytest.mark.parametrize("differential", [None, "time", "frequency"])
def test_carriers_any_block_cut(rng, differential):
    m = small(differential=differential) if differential != "frequency" else {
        "n_fft": 16, "cp": 4, "carriers": {"from": -4, "to": 4}, "null": [0], "differential": "frequency",
        "cells": [{"role": "pilot", "carriers": [-4], "value": 1}]}
    c = rp.symbol.Carriers(m)
    x = np.exp(0.5j*np.pi*rng.integers(0, 4, 100)).astype(np.complex64)
    grid = (rp.Data(x, sps=1, flush=True)*c).data
    assert np.allclose(blocks(c, x, [1, 0, 6, 8, 30, 55]), grid, atol=1e-6)
    back = (rp.Data(grid, sps=1, flush=True)/c).data
    assert np.allclose(back[:100]/np.abs(back[:100]) if differential else back[:100], x, atol=1e-5) # (a boosted reference)
    assert np.allclose(blocks(c, grid, [3, 17, 100, len(grid) - 120], encode=False), back, atol=1e-6)


def test_differential_needs_no_channel(rng):
    """Changes from the same carrier a symbol before: any phase per carrier, held over two symbols, cancels"""
    c = rp.symbol.Carriers({"n_fft": 16, "cp": 0, "carriers": {"from": -4, "to": 4}, "frame": 5, "differential": "time",
                            "cells": [{"role": "reserved", "symbols": 0, "value": 1}]})
    x = np.exp(0.5j*np.pi*rng.integers(0, 4, 72)).astype(np.complex64)
    grid = (rp.Data(x, sps=1, flush=True)*c).data.reshape(-1, 16)
    assert len(grid) == 10 # whole frames
    turned = grid*np.exp(2j*np.pi*rng.random(16))
    assert np.allclose((rp.Data(turned.reshape(-1).astype(np.complex64), sps=1)/c).data, x, atol=1e-5)


# ---- the shipped maps and permutations against the standards' formulas, written out here

@pytest.mark.parametrize("mode, kmax, data", [("2k", 1704, 1512), ("8k", 6816, 6048)])
def test_dvbt_cells(mode, kmax, data):
    m = rp.symbol.load_map(f"dvbt/{mode}")
    register = [1]*11 # EN 300 744 4.5.2, x^11 + x^2 + 1
    w = []
    for _ in range(kmax + 1):
        w.append(register[0])
        register = register[1:] + [register[0] ^ register[2]]
    for l in range(8):
        c = m.symbol(l)
        assert len(c.data) == data
        scattered = np.arange(3*(l % 4), kmax + 1, 12)
        k = m.active[c.pilots] + kmax//2
        assert set(scattered) <= set(k)
        assert np.allclose(c.values[c.pilots], 4/3*(1 - 2*np.array(w)[k]))
    assert m.pattern_period() == 4


@pytest.mark.parametrize("mode, mmax, nmax", [("2k", 2048, 1512), ("8k", 8192, 6048)])
def test_dvbt_symbol_interleaver(mode, mmax, nmax):
    bits = mmax.bit_length() - 2 # N_r - 1
    wire = {"2k": "0 7 5 1 8 2 6 9 3 4", "8k": "5 11 3 0 10 8 6 9 2 4 1 7"}[mode].split() # tables 3a, 3b: from the top bit
    H, r = [], 0
    for i in range(mmax):
        if i < 2:
            r = 0
        elif i == 2:
            r = 1
        else:
            f = 0
            for t in ((0, 3) if mode == "2k" else (0, 1, 4, 6)):
                f ^= (r >> t) & 1
            r = (r >> 1) | (f << (bits - 1))
        a = sum(((r >> (bits - 1 - j)) & 1) << int(w) for j, w in enumerate(wire))
        a += (i % 2) << bits
        if a < nmax:
            H.append(a)
    x = np.arange(2*nmax)
    even, odd = np.empty(nmax, int), np.empty(nmax, int)
    for q in range(nmax):
        even[H[q]] = x[q]
        odd[q] = x[nmax + H[q]]
    sent = rp.code.load(f"interleave/block/dvbt_symbol_{mode}").encoder.src
    assert np.array_equal(sent, np.concatenate((even, odd)))


@pytest.mark.parametrize("v", [2, 4, 6])
def test_dvbt_bit_interleaver(v):
    demux = {2: [0, 1], 4: [0, 2, 1, 3], 6: [0, 2, 4, 1, 3, 5]}[v] # x_di -> stream (4.3.4.1)
    streams = np.empty((v, 126), int)
    for di in range(126*v):
        streams[demux[di % v], di//v] = di
    want = [streams[e, (w + off) % 126] for w in range(126) for e, off in enumerate([0, 63, 105, 42, 21, 84][:v])]
    assert np.array_equal(rp.code.load("interleave/block/dvbt_bit", v=v).encoder.src, want)


def test_dab_map_and_interleavers():
    m = rp.symbol.load_map("dab/mode1")
    assert m.frame_samples == 196608 and m.data_cells(0, 77) == 75*1536 and not len(m.symbol(0).data)
    ref = m.symbol(1).values
    assert np.allclose(np.abs(ref), 1) and np.allclose(ref**4, 1)
    # EN 300 401 table 25: QPSK symbol n -> carrier k
    src = rp.code.load("interleave/block/dab_frequency").encoder.src
    carrier = m.active[np.argsort(src)]
    assert list(carrier[:12]) == [-513, -14, 329, 692, -733, 13, 680, 273, -36, 43, 85, -432]
    assert list(carrier[-3:]) == [652, 606, 197]
    assert list(rp.sequence.load("drm_energy").bits(16)) == [0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0] # table 12


@pytest.mark.parametrize("n, level, units", [(4, "1-A", 48), (8, "2-A", 64), (8, "3-A", 48), (16, "3-A", 96), (8, "4-A", 32)])
def test_dab_equal_protection_sizes(n, level, units):
    """The sub-channel sizes in capacity units of EN 300 401 table 8"""
    code = rp.code.load("block/uep/dab_eep", n=n, level=level).encoder
    assert (code.num, code.den) == (192*n, 64*units)


def ranked(rank, **more):
    """16 active carriers; the data cells are those with i % 4 == 1 (1, 5, 9, 13), taken in the order `rank` gives"""
    return {"n_fft": 32, "cp": 4, "carriers": {"from": -8, "to": 7}, "frame": 1,
            "cells": [{"role": "reserved"}, {"role": "data", "where": "i % 4 == 1", **({"rank": rank} if rank else {}), **more}]}


def test_rank_orders_the_data_cells_of_a_symbol():
    """A standard counts a channel's cells in an order of its own (a REG list that wraps round the band): `rank` says each
    cell's place, the cells taken in increasing rank, ties by carrier"""
    assert list(rp.symbol.load_map(ranked(None)).symbol(0).data) == [1, 5, 9, 13]
    assert list(rp.symbol.load_map(ranked("(i - 9) % 16")).symbol(0).data) == [9, 13, 1, 5]
    assert list(rp.symbol.load_map(ranked("-i")).symbol(0).data) == [13, 9, 5, 1]
    assert list(rp.symbol.load_map(ranked("l*0")).symbol(0).data) == [1, 5, 9, 13] # (a single value: no order of its own)


def test_rank_moves_the_data_symbols_with_it():
    """The carriers operator puts data symbol j on the j-th cell of that order, and takes it back from there"""
    m = rp.symbol.load_map(ranked("(i - 9) % 16"))
    c = rp.symbol.Carriers(m)
    syms = np.array([1, 2, 3, 4], np.complex64)
    grid = np.asarray((rp.Data(syms, sps=1, flush=True) * c).data).reshape(32)
    at = {int(m.bins[i]): v for i, v in zip(m.symbol(0).data, syms)}
    assert all(grid[b] == v for b, v in at.items()) and at == {m.bins[9]: 1, m.bins[13]: 2, m.bins[1]: 3, m.bins[5]: 4}
    back = rp.Data(grid, sps=1, flush=True) / c
    assert np.array_equal(np.asarray(back.data), syms)


QPSK4 = [[1, 1], [1, -1], [-1, 1], [-1, -1]] # (value of the bit pair 00, 01, 10, 11, before the 1/sqrt 2)


def test_a_sequence_gives_values_bit_pairs_at_a_time():
    """`bits`: each cell takes that many of the sequence's bits, from index*bits on, as the number that picks its value from
    `map` (LTE's reference signals: a pair of the Gold sequence's bits a QPSK value)"""
    from support.gridref.lte import phy
    pci, ns, l, n_rb = 77, 6, 4, 6
    r = 2**-0.5
    m = rp.symbol.load_map({"n_fft": 128, "cp": 9, "carriers": {"from": -36, "to": 36}, "null": [0], "frame": 1, "cells": [
        {"role": "pilot", "where": "i % 6 == 0", "sequence": "lte_gold", "args": {"c_init": (1 << 10)*(7*(ns + 1) + l + 1)*(2*pci + 1) + 2*pci + 1},
         "bits": 2, "index": "i//6 + 110 - 6", "map": [[r*a, r*b] for a, b in QPSK4]}]})
    c = m.symbol(0)
    assert np.allclose(c.values[c.pilots], phy.crs_values(pci, ns, l, n_rb))


def test_a_sequence_argument_may_follow_the_symbol():
    """`{"calc": expression}` in a sequence's args is worked out for each symbol, over l, m (the frame of the cycle), s and the
    params: a reference signal seeded by its slot and symbol (and, with `frames`, by its subframe)"""
    from support.gridref.lte import phy
    pci, n_rb = 77, 6
    r = 2**-0.5
    m = rp.symbol.load_map({"n_fft": 128, "cp": 9, "carriers": {"from": -36, "to": 36}, "null": [0], "frame": 3, "frames": 4,
                            "params": {"pci": 77}, "cells": [
        {"role": "pilot", "where": "i % 6 == 0", "sequence": "lte_gold", "bits": 2, "index": "i//6 + 110 - 6",
         "args": {"c_init": {"calc": "1024*(7*(2*m + 1) + l + 1)*(2*pci + 1) + 2*pci + 1"}},
         "map": [[r*a, r*b] for a, b in QPSK4]}]})
    for sf in range(4):
        for l in range(3):
            c = m.symbol(3*sf + l)
            assert np.allclose(c.values[c.pilots], phy.crs_values(pci, 2*sf, l, n_rb)), (sf, l)
    assert not np.allclose(m.symbol(0).values, m.symbol(3).values) # (another subframe: other values)


def test_bits_need_a_map_of_that_many_values():
    with pytest.raises(ConfigError, match="bits"):
        rp.symbol.load_map({"n_fft": 16, "cp": 0, "carriers": [-2, -1, 1, 2], "frame": 1, "cells": [
            {"role": "pilot", "sequence": "lte_gold", "args": {"c_init": 1}, "bits": 2, "index": "i", "map": [1, -1]}]})


def test_rank_is_only_for_cells_with_a_place_in_an_order():
    with pytest.raises(ConfigError, match="rank is the order of data cells"):
        rp.symbol.load_map({**ranked(None), "cells": [{"role": "reserved", "rank": "i"}]})
