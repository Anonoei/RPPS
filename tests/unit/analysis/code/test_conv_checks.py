"""The annihilators (syndrome checks) the blind convolutional searches screen with (rpps.analysis.code.conv.checks)"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis.code.conv import checks as C


@pytest.mark.parametrize("name", rp.code.names("conv"))
def test_checks_of_a_shipped_code_hold_on_it_and_at_its_alignment_only(name):
    code = rp.code.cached(f"conv/{name}")
    enc = code.encoder
    found = C.annihilators(enc.generator, enc.puncture, enc.invert)
    if len(enc.generator) == 1: # (a rate-one code is its input: nothing in the output to check)
        assert found is None
        return
    assert found is not None
    rng = np.random.default_rng(1)
    stream = {} if enc.termination == "tailbiting" else {"state": {}, "final": False} # (a tail-biting code: whole frames)
    bits = np.asarray(enc.encode(rng.integers(0, 2, 6000).astype(bool), **stream), np.uint8)
    for taps, parity in zip(found.taps, found.parity): # Every check, a period at a time, on a clean stream
        at = np.arange(0, len(bits) - int(taps[-1]), found.period)
        assert not ((bits[at[:, None] + taps].sum(axis=1) + parity) & 1).any()
    cut = 1 if found.period > 1 else 0
    z = C.screen(bits[cut:][None], found)[0]
    assert z[(found.period - cut) % found.period] > 20


def test_screen_sees_through_errors_and_not_in_noise():
    rng = np.random.default_rng(2)
    enc = rp.code.cached("conv/k7_171_133/7_8").encoder
    found = C.annihilators(enc.generator, enc.puncture, enc.invert)
    n = 20000
    bits = np.asarray(enc.encode(rng.integers(0, 2, n).astype(bool)), np.uint8)
    noisy = bits ^ (rng.random(len(bits)) < 0.01)
    assert C.screen(noisy[None], found)[0, 0] > 10
    noise = rng.integers(0, 2, (200, 4096)).astype(np.uint8)
    z = C.screen(noise, found)
    assert abs(z.mean()) < 0.2 and 0.8 < z.std() < 1.2 and z.max() < 5.5 # (1600 draws of a standard normal)
    llr = rng.normal(0, 3, (200, 4096))
    z = C.screen(llr < 0, found, np.log(np.clip(np.tanh(np.abs(llr)/2), 1e-12, 1.0)))
    assert abs(z.mean()) < 0.2 and z.std() < 1.3 and z.max() < 6.5


def test_a_code_keeping_one_output_a_step_has_no_check():
    assert C.annihilators([[1, 1, 1], [1, 0, 1]], puncture=[[1], [0]]) is None


def test_settings_take_effect_at_the_next_call(monkeypatch):
    g = [[1, 0, 1, 1, 0, 1, 1], [1, 1, 1, 1, 0, 0, 1]]
    monkeypatch.setattr(rp.analysis.settings.checks, "KEEP", 2)
    assert len(C.annihilators(g).taps) == 2
