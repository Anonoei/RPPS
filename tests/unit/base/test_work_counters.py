"""rpps._work: counters that are off unless asked, and that count what a profile does"""
import rpps as rp
from rpps import _work


def test_nothing_is_counted_unless_counting():
    assert not _work.on()
    _work.count("x", 5)
    with _work.counting() as c:
        assert _work.on()
        _work.count("x", 2)
        _work.count("x")
    assert c["x"] == 3 and not _work.on()


def test_counting_does_not_nest_into_the_outer_count():
    with _work.counting() as outer:
        _work.count("a")
        with _work.counting() as inner:
            _work.count("a", 4)
        _work.count("a")
    assert outer["a"] == 2 and inner["a"] == 4


def test_a_profile_check_counts_its_builds_and_loads():
    with _work.counting() as c:
        rp.profile.check("demo/hdlc_header", loopback=True)
    assert c["profile_builds"] >= 1 and c["step_builds"] >= 1 and sum(v for k, v in c.items() if k.startswith("loads.")) >= 1
