"""rp.sync.solve_word: the match rules' false alarms and misses against every word there is, and the rule it picks"""
import itertools

import numpy as np
import pytest

import rpps as rp
from rpps import cli


def exact(n, ber, burst):
    """Every error pattern of n bits with its probability, by brute force"""
    stay = ber if burst <= 1 else 1 - 1/burst
    start = ber if burst <= 1 else ber*(1 - stay)/(1 - ber)
    for pat in itertools.product((False, True), repeat=n):
        p = ber if pat[0] else 1 - ber
        for last, now in zip(pat, pat[1:]):
            q = stay if last else start
            p *= q if now else 1 - q
        yield pat, p


@pytest.mark.parametrize("ber,burst", [(0.05, 1), (0.2, 1), (0.08, 3)])
def test_misses_are_exact(ber, burst):
    n = 12
    plan = rp.sync.solve_word(n, ber=ber, burst=burst)
    errors, runs = np.zeros(n + 1), np.zeros(n + 1)
    for pat, p in exact(n, ber, burst):
        errors[:sum(pat)] += p
        longest = max((len(list(g)) for wrong, g in itertools.groupby(pat) if not wrong), default=0)
        runs[longest + 1:] += p
    np.testing.assert_allclose([r.miss for r in plan.errors], errors, atol=1e-12)
    np.testing.assert_allclose([r.miss for r in plan.runs], runs[1:], atol=1e-12)


def test_false_alarms_are_exact():
    n = 12
    plan = rp.sync.solve_word(n, positions=5)
    errors, runs = np.zeros(n + 1), np.zeros(n + 1)
    for pat, p in exact(n, 0.5, 1):
        errors[sum(pat):] += p
        longest = max((len(list(g)) for wrong, g in itertools.groupby(pat) if not wrong), default=0)
        runs[:longest + 1] += p
    np.testing.assert_allclose([r.false_alarm for r in plan.errors], 5*errors)
    np.testing.assert_allclose([r.false_alarm for r in plan.runs], 5*runs[1:])


@pytest.mark.parametrize("ber,burst", [(0.05, 1), (0.08, 3)])
def test_both_together_are_exact(ber, burst):
    n = 12
    plan = rp.sync.solve_word(n, ber=ber, burst=burst, false_alarm=0.05)
    assert plan.both
    def mass(rule, ber, burst):
        return sum(p for pat, p in exact(n, ber, burst) if sum(pat) <= rule.errors and
                   max((len(list(g)) for wrong, g in itertools.groupby(pat) if not wrong), default=0) >= rule.run)
    for rule in plan.both:
        assert rule.false_alarm == pytest.approx(mass(rule, 0.5, 1)) and rule.false_alarm <= 0.05
        assert rule.miss == pytest.approx(1 - mass(rule, ber, burst), abs=1e-12)


def test_both_beat_the_count_alone():
    plan = rp.sync.solve_word(32, ber=0.02, positions=8160)
    assert plan.best is plan.joint
    assert plan.joint.errors > plan.count.errors and plan.joint.miss < plan.count.miss


def test_delimiter_takes_both():
    word = rp.sync.Delimiter(0x1ACFFC1D, 32).word
    def found(wrong, **kw):
        sent = np.concatenate((np.zeros(40, bool), word, np.ones(8, bool)))
        sent[40 + np.asarray(wrong)] ^= True
        d = rp.sync.Delimiter(word, errors=3, length=8, **kw)
        return len(d._starts(sent, 0)[0])
    assert found([7, 15, 23]) == found([29, 30, 31]) == 1
    assert found([7, 15, 23], run=16) == 0 and found([29, 30, 31], run=16) == 1


def test_count_agrees_with_word_errors():
    for n, fa, places, pol in ((32, 1e-3, 8160, False), (64, 1e-6, 4096, True), (800, 1e-9, 1, False)):
        plan = rp.sync.solve_word(n if n < 100 else 100, false_alarm=fa, positions=places, polarity=pol)
        assert plan.count.errors == rp.sync.word_errors(plan.bits, fa, places, pol)


def test_count_wins_on_independent_errors_and_a_run_on_long_bursts():
    spread = rp.sync.solve_word(64, ber=0.05, positions=4096)
    assert spread.count.miss < spread.run.miss
    bursty = rp.sync.solve_word(96, ber=0.12, burst=40, positions=4096)
    assert bursty.run.miss < bursty.count.miss


def test_no_rule_for_a_word_too_short():
    plan = rp.sync.solve_word(8, positions=100000)
    assert plan.best is None and "no rule" in str(plan)


@pytest.mark.parametrize("word", ["32", "0x1ACFFC1D", "00011010110011111111110000011101"])
def test_command(word, capsys):
    assert cli.main(["syncword", word, "--ber", "0.02", "--places", "8160"]) == 0
    out = capsys.readouterr().out
    assert "right in a row  (false" in out and "wrong + in a row" in out
