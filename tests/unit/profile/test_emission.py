"""A search leaves out profiles whose link says the signal cannot be one: always on for a signal seen in bursts, always in bursts for a steady one"""
import importlib

from rpps.profile import settings

cat = importlib.import_module("rpps.profile.catalogue")


def names(**measured):
    return {n for n, _ in cat.candidates(baud=4800, measured=measured)}

def test_a_signal_seen_in_bursts_is_not_one_that_is_always_on():
    every, bursty = names(), names(duty=0.3)
    assert bursty < every
    assert all(cat._emission(n) != {"continuous"} for n in bursty)
    assert {n for n in every - bursty} and all(cat._emission(n) == {"continuous"} for n in every - bursty)

def test_a_steady_signal_is_not_one_that_is_always_in_bursts_when_seen_for_longer_than_a_burst():
    every, steady = names(), names(duty=1.0, seen=settings.catalogue.STEADY_SECONDS)
    assert steady < every
    assert all(cat._emission(n) == {"burst"} for n in every - steady)
    assert names(duty=1.0, seen=settings.catalogue.STEADY_SECONDS/10) == every # (a burst may be longer than what was seen)

def test_an_unknown_duty_leaves_every_profile():
    assert names(duty=None) == names()
