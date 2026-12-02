"""The Forney interleaver is branch j delayed by delays[j] of its own symbols, whatever the cut (a gather over all the
branches was tried and measured slower than the strided copies per branch on long blocks of few branches)"""
import numpy as np
import pytest

from rpps.code import serial


def forney(delays, symbol=8):
    return serial.init("f", {"base": "interleave", "type": "forney", "delays": delays, "symbol": symbol}).encoder


def reference(delays, sym, rev):
    """Branch j delays its own symbols (sym[j::I]) by delays[j], or max - delays[j] on the way back, zeros first"""
    I = len(delays)
    d = [max(delays) - x for x in delays] if rev else delays
    out = np.zeros_like(sym)
    for j in range(I):
        x = sym[j::I]
        out[j::I] = np.concatenate((np.zeros((d[j],) + sym.shape[1:], sym.dtype), x))[:len(x)]
    return out


DELAYS = [[0, 17, 34, 51], [0, 3, 3, 9, 0], [5], [0, 0, 0], list(range(0, 130, 2))]


@pytest.mark.parametrize("delays", DELAYS)
@pytest.mark.parametrize("rev", [False, True])
@pytest.mark.parametrize("n", [0, 1, 7, 130, 1001])
def test_one_shot_matches_the_branch_loops(rng, delays, rev, n):
    sym = rng.integers(0, 256, n)
    assert np.array_equal(forney(delays)._run(sym, rev), reference(delays, sym, rev))


@pytest.mark.parametrize("delays", DELAYS)
@pytest.mark.parametrize("rev", [False, True])
def test_llr_rows_match(rng, delays, rev):
    sym = rng.standard_normal((len(delays)*23 + 3, 8))
    assert np.array_equal(forney(delays)._run(sym, rev), reference(delays, sym, rev))


@pytest.mark.parametrize("delays", DELAYS)
@pytest.mark.parametrize("rev", [False, True])
def test_cut_into_whole_rows_with_state_is_the_one_shot(rng, delays, rev):
    c, I = forney(delays), len(delays)
    rows = rng.multinomial(57, np.ones(12)/12) # Rows in each block, some of them none
    sym = rng.integers(0, 256, I*57)
    state, parts, a = {}, [], 0
    for r in rows:
        parts.append(c._run(sym[a:a + I*r], rev, state))
        a += I*r
    assert np.array_equal(np.concatenate(parts), reference(delays, sym, rev))
