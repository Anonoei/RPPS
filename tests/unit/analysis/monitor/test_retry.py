"""A signal the Monitor read nothing of can be identified again on request (`Identifier.retry`)"""
from types import SimpleNamespace

from rpps.analysis import settings
from rpps.analysis.monitor.ask import Identifier
from rpps.analysis.monitor.tracks import Tracks


def identifier():
    ids = Identifier.__new__(Identifier) # (no processes: only what `retry` reads)
    ids.tracks = Tracks()
    return ids

def test_a_signal_read_to_nothing_is_asked_again_at_the_next_chance():
    ids = identifier()
    track = ids.tracks[3]
    track.made, track.answers, track.answered, track.unread = True, 1, 500, False
    track.trials, track.tried, track.tried_at = 2, 5, 400
    assert ids.retry(3)
    assert track.answered < 0 and track.unread and track.trials == track.tried == 0
    assert 0 < track.answers < max(settings.monitor.TRIES, 2)

def test_what_has_an_answer_or_is_being_read_or_is_unknown_is_left():
    ids = identifier()
    ids.tracks[1].demod = {"profile": "p/q"}
    ids.tracks[2].job = SimpleNamespace()
    assert not ids.retry(1) and not ids.retry(2) and not ids.retry(99)
    assert 99 not in ids.tracks
