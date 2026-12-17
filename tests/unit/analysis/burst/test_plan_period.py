"""learn_plan's frame is the period the bursts repeat at, not a divisor of it that holds together"""
import numpy as np
import pytest

from rpps.analysis.burst import check_plan, learn_plan


def bursts(slots, frame, btu, frames=60, filled=0.85, seed=1):
    """Bursts of a plan: slots [(carrier Hz, BTU in the frame, length s)], each used in `filled` of the frames"""
    rng = np.random.default_rng(seed)
    return [{"freq": f, "start": 0.011 + (n*frame + b)*btu + rng.normal(0, 5e-6), "length": length}
            for n in range(frames) for f, b, length in slots if rng.random() < filled]

@pytest.mark.parametrize("seed", range(3))
def test_slots_that_also_fit_a_divisor_of_the_frame(seed):
    slots = [(-900e3, 0, 4e-3), (-900e3, 3, 2e-3), (-600e3, 1, 4e-3), (-600e3, 5, 4e-3), (-300e3, 2, 2e-3),
             (-300e3, 6, 2e-3), (-300e3, 7, 2e-3)]
    b = bursts(slots, 8, 5e-3, seed=seed)
    g = learn_plan(b)
    assert g.scores["frame"] == pytest.approx(40e-3, rel=1e-4)
    assert check_plan(g.plan, b).explained == 1.0

def hopping(sequence, dwells, heard=1.0, seed=1):
    """Bursts of a network that hops over 200 kHz channels in `sequence`: two slots in every 4 ms dwell"""
    rng = np.random.default_rng(seed)
    return [{"freq": sequence[d % len(sequence)]*200e3, "kind": kind,
             "start": 0.0123 + d*4e-3 + slot*1e-3 + rng.normal(0, 5e-6), "length": length}
            for d in range(dwells) for slot, kind, length in ((0, "a", 1.8e-3), (2, "b", 0.8e-3)) if rng.random() < heard]

def test_one_slot_on_each_carrier_in_turn_is_a_hop():
    slots = [(400e3 + 50e3*((7*k) % 16), k, 1.2e-3) for k in range(16)] # (one length: any divisor holds together)
    b = bursts(slots, 16, 7.5e-3, frames=25, filled=1.0)
    g = learn_plan(b)
    s, = g.plan.sequences.values()
    assert g.scores["frame"]*g.scores["hops"] == pytest.approx(120e-3, rel=1e-4)
    assert s.hop.channels == [400e3 + 50e3*((7*k) % 16) for k in range(16)]
    assert check_plan(g.plan, b).explained == 1.0

@pytest.mark.parametrize("length,heard", [(8, 1.0), (23, 1.0), (97, 0.7)])
def test_the_dwell_and_the_cycle_of_a_network_that_hops(length, heard):
    sequence = [int(c) for c in np.random.default_rng(length).permutation(length) % 16]
    b = hopping(sequence, max(400, 6*length), heard)
    g = learn_plan(b)
    s, = g.plan.sequences.values()
    assert g.scores["frame"] == pytest.approx(4e-3, rel=1e-3)
    assert len(s.frames) == 1 and s.hop.channels == [c*200e3 for c in sequence]
    assert check_plan(g.plan, b).explained == 1.0

def test_carriers_used_at_once_are_not_a_hop():
    slots = [(0.0, 0, 4e-3), (0.0, 3, 2e-3), (300e3, 0, 2e-3), (300e3, 5, 4e-3)]
    g = learn_plan(bursts(slots, 8, 5e-3, filled=0.95))
    assert next(iter(g.plan.sequences.values())).hop is None and "hops" not in g.scores
