"""An FM broadcast station is one signal of the file, however the survey boxes it"""
from types import SimpleNamespace

from rpps.analysis.signalfile import SignalFile


def _file(*signals):
    return SignalFile({"file": "stream", "Fs": 2.4e6, "cf": 98e6}, list(signals))

def _fm(id, offset):
    return {"id": id, "offset": offset, "width": 200e3, "demod": {"profile": None, "solved": True, "analog": "FM broadcast"}}

def test_the_pieces_in_a_stations_band_fold_into_it():
    f = _file(_fm(1, 500e3), {"id": 2, "offset": 560e3, "width": 10e3}, {"id": 3, "offset": 420e3, "width": 60e3},
              {"id": 4, "offset": 670e3, "width": 60e3}, {"id": 5, "offset": -500e3, "width": 15e3})
    assert f.fold(1) == (1, [2, 3])
    assert [s["id"] for s in f.signals] == [1, 4, 5]

def test_the_same_station_read_from_a_later_box_keeps_the_first_id():
    f = _file(_fm(1, 500e3), _fm(9, 503e3))
    assert f.fold(9) == (1, [9])

def test_what_has_a_profile_or_was_said_of_stays():
    f = _file(_fm(1, 500e3), {"id": 2, "offset": 510e3, "width": 10e3, "demod": {"profile": "pocsag/1200"}},
              {"id": 3, "offset": 520e3, "width": 10e3, "skip": True})
    assert f.fold(1) == (1, [])

def test_a_steady_box_inside_a_station_is_no_new_signal():
    f = _file(_fm(1, 500e3))
    for _ in range(200):
        f.update([SimpleNamespace(mid=540e3, width=12e3, snr=10.0, baud_est=None, duty=1.0)], near=True)
    assert [s["id"] for s in f.signals] == [1]
