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

def test_a_hop_sequence_is_the_frame():
    slots = [(400e3 + 50e3*((7*k) % 16), k, 1.2e-3) for k in range(16)] # (one length: any divisor holds together)
    b = bursts(slots, 16, 7.5e-3, frames=25, filled=1.0)
    assert learn_plan(b).scores["frame"] == pytest.approx(120e-3, rel=1e-4)
