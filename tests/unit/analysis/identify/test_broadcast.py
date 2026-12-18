"""FM broadcast stations, by their stereo pilot"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis.identify.capture import _broadcast

FS = 960e3

class Box:
    def __init__(self, mid, width):
        self.mid, self.width, self.holds, self.Fs = mid, width, 0, FS

class Source:
    Fs, cf = FS, 98e6
    def __init__(self, x):
        self.x = x
    def __call__(self, n):
        return (rp.Data(self.x[i:i + n], Fs=FS) for i in range(0, len(self.x), n))

def _fm(multiplex, at=100e3, deviation=75e3, noise=0.01):
    rng = np.random.default_rng(1)
    phase = 2*np.pi*np.cumsum(at + deviation*multiplex)/FS
    n = len(phase)
    return (np.exp(1j*phase) + noise*(rng.standard_normal(n) + 1j*rng.standard_normal(n))).astype(np.complex64)

def _audio(n, seed=2):
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spec[np.fft.rfftfreq(n, 1/FS) > 15e3] = 0
    a = np.fft.irfft(spec, n)
    return a/np.abs(a).max()

def _stereo(seconds=0.3):
    n = int(seconds*FS)
    t = np.arange(n)/FS
    return 0.4*_audio(n) + 0.3*_audio(n, 3)*np.sin(2*np.pi*38e3*t) + 0.1*np.sin(2*np.pi*19e3*t)

def test_a_stereo_station_is_found_at_its_center():
    found = _broadcast.stations(Source(_fm(_stereo())), [Box(108e3, 150e3)])
    assert len(found) == 1
    center, pilot, _ = found[0]
    assert abs(center - 100e3) < 5e3 and abs(pilot - 19e3) < 50

@pytest.mark.parametrize("mid,width,on", [(100e3, 160e3, True), (112e3, 40e3, True), (190e3, 15e3, True),
                                          (270e3, 60e3, False), (-300e3, 15e3, False)])
def test_which_boxes_are_part_of_the_station(mid, width, on):
    assert (_broadcast.on(Box(mid, width), [(100e3, 19e3, 40.0)]) is not None) == on

def test_mono_fm_is_not_claimed():
    n = int(0.3*FS)
    assert _broadcast.stations(Source(_fm(0.7*_audio(n))), [Box(100e3, 150e3)]) == []

@pytest.mark.parametrize("baud", [19.2e3, 38.4e3, 9600])
def test_fsk_is_not_claimed(baud):
    n = int(0.3*FS)
    bits = np.random.default_rng(4).integers(0, 2, int(n*baud/FS) + 1)
    m = (2*bits - 1)[(np.arange(n)*baud/FS).astype(int)]
    assert _broadcast.stations(Source(_fm(m.astype(float), deviation=20e3)), [Box(100e3, 80e3)]) == []

def test_noise_is_not_claimed():
    rng = np.random.default_rng(5)
    x = (rng.standard_normal(300000) + 1j*rng.standard_normal(300000)).astype(np.complex64)
    assert _broadcast.stations(Source(x), [Box(0.0, 150e3)]) == []

def test_a_capture_too_slow_or_too_short_is_left_alone():
    assert _broadcast.stations(Source(_fm(_stereo(0.01))), [Box(100e3, 150e3)]) == []

def test_identify_says_fm_broadcast():
    out = rp.analysis.identify.signals(rp.source.Memory(_fm(_stereo(1.0)), Fs=FS), blind=False, seconds=1.0)
    named = [p for p in out if p.analog == "FM broadcast"]
    assert named and all(not p.carries_data for p in named)
    assert "FM broadcast" in named[0].summary

def test_the_workbench_search_names_a_station_and_adds_nothing():
    with rp.analysis.chain.Chain(_fm(_stereo(1.0)), "samples", Fs=FS) as chain:
        found = chain.search()
    named = [f for f in found if "FM broadcast" in f["what"]]
    assert named and all(not f["steps"] for f in named)
    assert not [f for f in found if "on-off" in f["what"] or "FSK" in f["what"]]

def test_a_survey_gives_a_station_no_symbol_rate():
    from rpps.analysis.survey.capture import _drop_analog_bauds
    station, other = Box(108e3, 150e3), Box(-300e3, 20e3)
    station.baud_est = other.baud_est = 19e3
    _drop_analog_bauds([station, other], _fm(_stereo()), FS)
    assert station.baud_est is None and other.baud_est == 19e3
