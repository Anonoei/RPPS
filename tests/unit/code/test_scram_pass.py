"""An additive scrambler that passes over positions of its period: the sequence neither touches them nor advances over them
(NR's PBCH payload: three of its 32 bits are sent as they are)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base import Digital, dtype
from rpps.base.types import Category, Rep
from support.gridref.nr import phy


def word(bits):
    d = rp.Data(np.asarray(bits, bool), flush=True)
    return d.derive(d.data, Category.CODE, dtype.BITS, Digital, {}, rep=Rep.CHANNEL)


@pytest.mark.parametrize("pci", [0, 17, 503, 1007])
@pytest.mark.parametrize("v", [0, 1, 2, 3])
def test_the_pbch_payload_scrambling_is_the_old_ones(pci, v):
    scr = rp.code.scram.load("additive/nr_pbch_payload", pci=pci, v=v)
    bits = np.random.default_rng(pci + v).integers(0, 2, 32).astype(np.uint8)
    want = bits ^ phy.payload_scramble(pci, v)
    assert np.array_equal(scr.encode(bits, 0).astype(np.uint8), want)
    assert np.array_equal(np.asarray((word(bits) / scr).data).astype(np.uint8), want)
    soft = np.where(bits, -3.0, 3.0)
    assert np.array_equal(np.sign(scr.soft(soft, 0)), np.where(want, -1.0, 1.0))


def test_a_passed_position_is_sent_as_it_is_and_the_sequence_goes_on_past_it():
    scr = rp.code.scram.load("additive/nr_pbch_payload", pci=5, v=0)
    assert list(phy.UNSCRAMBLED) == [0, 6, 24]
    zeros = scr.encode(np.zeros(32, np.uint8), 0).astype(np.uint8)
    ones = scr.encode(np.ones(32, np.uint8), 0).astype(np.uint8)
    assert all(zeros[i] == 0 and ones[i] == 1 for i in (0, 6, 24)) # (sent as they are)
    assert np.array_equal(zeros ^ ones, np.ones(32, np.uint8)) # (the rest flipped by the sequence: zeros ^ ones is all ones)
    assert zeros[[i for i in range(32) if i not in (0, 6, 24)]].any()


def test_the_period_repeats_and_a_block_cut_does_not_matter():
    scr = rp.code.scram.load("additive/nr_pbch_payload", pci=77, v=2)
    bits = np.random.default_rng(1).integers(0, 2, 96).astype(np.uint8)
    whole = np.asarray((word(bits) / scr).data).astype(np.uint8)
    assert np.array_equal(whole, np.concatenate([bits[32*k:32*(k + 1)] ^ phy.payload_scramble(77, 2) for k in range(3)]))
    parts, ctx = [], {}
    for a, b in ((0, 13), (13, 40), (40, 96)):
        d = rp.Data(bits[a:b].astype(bool), flush=b == 96)
        d = d.derive(d.data, Category.CODE, dtype.BITS, Digital, dict(ctx), rep=Rep.CHANNEL)
        out = d / scr
        parts.append(np.asarray(out.data).astype(np.uint8))
        ctx = dict(out.ctx)
    assert np.array_equal(np.concatenate(parts), whole)


@pytest.mark.parametrize("pci", [17, 503])
@pytest.mark.parametrize("v", range(8))
def test_a_periodic_scrambler_starts_each_period_at_its_offset(pci, v):
    """NR's PBCH scrambling: 864 bits of the sequence from 864 v, whatever the block index"""
    scr = rp.code.scram.load("additive/nr_pbch", pci=pci, v=v)
    bits = np.random.default_rng(v).integers(0, 2, 2*864).astype(np.uint8)
    want = np.concatenate([bits[:864] ^ phy.pbch_scramble(pci, v), bits[864:] ^ phy.pbch_scramble(pci, v)])
    assert np.array_equal(np.asarray((word(bits) / scr).data).astype(np.uint8), want)
