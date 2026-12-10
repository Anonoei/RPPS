"""A profile's "reach" param (the carrier offsets it searches) is widened for a channel with room about the box"""
from rpps.analysis import settings
from rpps.analysis.identify.capture._framed import _reached


def test_a_reach_param_goes_as_far_as_the_channel_leaves_room():
    got = _reached("nr/downlink", {}, 6.912e6, 0.25e6)
    assert got == {"span": min((6.912e6 - 0.25e6)/2, settings.framed.REACH)}


def test_it_is_not_narrowed_and_not_widened_without_room():
    assert _reached("nr/downlink", {"span": 2e6}, 6.912e6, 0.25e6) == {}
    assert _reached("nr/downlink", {}, 0.3e6, 0.3e6) == {}


def test_a_profile_without_one_is_left_alone():
    assert _reached("dvbs/qpsk", {}, 6.912e6, 0.25e6) == {}
