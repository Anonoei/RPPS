"""A search of many hypotheses against a short check passes on noise: such passes verify nothing"""
import pytest

from rpps.analysis.identify.capture import _framed


@pytest.mark.parametrize("passed,failed,expected,verifies", [
    (3, 17, 1.2, False), (2, 4, 0.36, False), (3, 10, 0.78, False),
    (2, 0, 0.12, True), (12, 8, 1.2, True), (3, 17, 0.001, True)])
def test_passes_are_weighed_against_noise(passed, failed, expected, verifies):
    chk = _framed.Checks({"s": (passed, failed)}, chance={"s": expected})
    assert (_framed.evidence(chk)[0] == ["s"]) == verifies


def test_a_step_that_says_nothing_of_chance_is_as_it_was():
    assert _framed.evidence({"s": (3, 17)}) == (["s"], [])


def test_a_try_step_counts_what_noise_would_pass():
    from types import SimpleNamespace

    from rpps.profile.search import Try
    hyps = [{"slice": [0, 8*n + 16]} for n in range(10)]
    step = Try(hyps, SimpleNamespace(spec=[]), None, 96, None, params=("unused",))
    step._chain = lambda hyp: [(None, SimpleNamespace(fcs_bits=16))]
    assert step._chance(96) == pytest.approx(10/65536)
    assert step._chance(40) == pytest.approx(4/65536) # (only the lengths the frame holds)
