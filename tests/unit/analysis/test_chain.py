"""rp.analysis.chain: a chain searched and built from arrays, and the steps that take a band out"""
import numpy as np
import pytest

from rpps import events
from rpps.analysis import Region
from rpps.analysis.chain import Chain, turn_step, turned


def test_search_all_from_samples(rng, tmp_path, config_layer):
    """FSK frames in samples: demodulated, cut at their sync word, saved as a profile"""
    Fs, sps = 1e6, 20
    head = np.concatenate((np.tile([1, 0], 16), (0x2DD4 >> np.arange(15, -1, -1)) & 1))
    bits = np.concatenate([np.concatenate((head, np.unpackbits(np.frombuffer(bytes([0xA5, i]) + rng.bytes(12), np.uint8))))
                           for i in range(150)])
    x = np.exp(2j*np.pi*np.cumsum(np.repeat(2.0*bits - 1, sps)*25e3 + 80e3)/Fs)
    x = x + (rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))*0.04
    with Chain(x, "samples", Fs=Fs) as c:
        c.build()
        assert c.layers[-1]["rep"] == "messages" or len(c.layers[-1]["messages"]) >= 140, c.steps
        assert c.save("mine/fsk", tmp_path)[-1].exists()

def test_search_all_after_bursts_are_cut_with_no_symbol_rate(rng):
    """A burst cutter given no rate gives samples with no samples a symbol: what a search finds still says its own"""
    Fs, sps = 80e3, 4
    k = np.arange(-8*sps, 8*sps + 1)/sps + 1e-9
    h = (np.sin(np.pi*k*0.65) + 1.4*k*np.cos(np.pi*k*1.35))/(np.pi*k*(1 - (1.4*k)**2))
    x = [np.zeros(8000)]
    for _ in range(4):
        up = np.zeros(2400*sps)
        up[::sps] = rng.integers(0, 2, 2400)*2 - 1
        x += [np.convolve(up, h), np.zeros(8000)]
    x = np.concatenate(x)
    x = x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    with Chain(x.astype(np.complex64), "samples", Fs=Fs) as c:
        c.add({"sync": "burst", "factor": 6.0, "window_samples": 8, "min_s": 0.06, "max_s": 0.24, "carriers": [{"freq": 0.0, "width": 30e3}]})
        assert not c.layers[-1]["sps"]
        c.build()
        assert c.layers[-1]["rep"] == "bits", c.steps

def test_a_band_taken_out():
    steps, sps, Fs = Region(30e3, 90e3).steps(1e6, 4)
    assert [s["signal"] for s in steps] == ["shift", "resample"] and steps[0]["freq"] == -60e3
    assert Fs == pytest.approx(1e6*steps[1]["up"]/steps[1]["down"]) and sps*Fs/1e6 >= 2 # (still samples)
    assert Region(-400e3, 400e3).steps(1e6, 4) is None and Region(t0=1.0).steps(1e6, 4) is None

def test_the_signals_a_region_holds():
    from types import SimpleNamespace as box
    signals = [box(mid=-200e3), box(mid=50e3, t0=None, t1=None), box(mid=60e3, t0=0.1, t1=0.2), box(mid=70e3, t0=5.0, t1=6.0)]
    assert Region(0, 100e3).of(signals) == signals[1:]
    assert Region(0, 100e3, 1.0, 5.5).of(signals) == [signals[1], signals[3]]
    assert Region().of(signals) == signals
    assert Region(t0=1.0, t1=2.0).span(1e3, 1500) == (1000, 500)
    with pytest.raises(ValueError, match="band"):
        Region(1.0, 1.0)

def test_a_region_cut_from_an_array(rng):
    x = (rng.standard_normal(100_000) + 1j*rng.standard_normal(100_000)).astype(np.complex64)
    with Chain(x, "samples", Fs=1e6) as c:
        assert c.cut(Region(100e3, 150e3, 0.02, 0.05)).startswith("cut out 0.03 s from 0.02 s, 50 kHz")
        assert c.input.start == 20_000 and len(c.input.data) == 30_000 and c.layers[-1]["Fs"] == pytest.approx(400e3)
        c.look_at(None)
        assert len(c.input.data) == 100_000

def test_a_search_keeps_to_the_band_cut_out(rng):
    """A neighbor left in the samples by the cut, a louder one, is not what a search reads"""
    Fs, sps, n = 1e6, 20, 8000
    def fsk(offset):
        bits = rng.integers(0, 2, n)
        return np.exp(2j*np.pi*np.cumsum(np.repeat(2.0*bits - 1, sps)*12.5e3 + offset)/Fs)
    x = fsk(-50e3) + 3*fsk(130e3) + (rng.standard_normal(n*sps) + 1j*rng.standard_normal(n*sps))*0.03
    with Chain(x, "samples", Fs=Fs) as c:
        c.cut(Region(-90e3, -10e3))
        found = c.search()
        assert found
        offsets = [float(f["what"].split(", ")[1].split(" kHz")[0]) for f in found]
        assert all(abs(k) <= 40 for k in offsets), [f["what"] for f in found]
        c.add({"signal": "dc_block"}) # (a step that moves no frequency: still that band)
        assert all(abs(float(f["what"].split(", ")[1].split(" kHz")[0])) <= 40 for f in c.search())

def test_symbols_turned(rng):
    assert turn_step(0) is None and turn_step(360) is None and turned(turn_step(90)) == 90
    x = np.exp(2j*np.pi*rng.integers(0, 4, 200)/4).astype(np.complex64)
    with Chain(x, "symbols", Fs=1e3) as c:
        c.rotate(0, 90)
        assert np.allclose(c.layers[-1]["data"], 1j*x, atol=1e-5)
        c.rotate(1, 90)
        assert len(c.steps) == 1 and np.allclose(c.layers[-1]["data"], -x, atol=1e-5)
        c.rotate(1, -180)
        assert not c.steps

def test_what_a_chain_starts_from():
    with Chain(np.zeros(100, np.uint8), "bits") as c:
        assert c.layers[0]["rep"] == "bits"
    with pytest.raises(ValueError, match="rate"):
        Chain(np.zeros(100, np.complex64), "samples")
    with pytest.raises(ValueError, match="kind"):
        Chain(np.zeros(100), "levels")

def test_what_a_stop_leaves(rng):
    """A progress callback that raises stops the work: a change is not made at all"""
    class Stop(BaseException):
        pass
    def stop(event):
        raise Stop
    x = (rng.standard_normal(100_000) + 1j*rng.standard_normal(100_000)).astype(np.complex64)
    with Chain(x, "samples", Fs=1e6) as c:
        with pytest.raises(Stop), events.watching(stop):
            c.cut(Region(100e3, 150e3, 0.02, 0.05))
        assert not c.steps and c.span is None and len(c.input.data) == 100_000 and c.input.sps == c.layers[0]["sps"]
        with pytest.raises(Stop):
            c.build(progress=stop)
        assert not c.steps and not c.building and not c.searching

def test_a_search_is_stopped_between_events(rng):
    """rp.events.stopping ends a search at a checkpoint, with no event to carry it"""
    class Stop(BaseException):
        pass
    calls = []
    def stop():
        calls.append(None)
        if len(calls) > 50:
            raise Stop
    with Chain(rng.integers(0, 2, 40_000, np.uint8), "bits") as c:
        with pytest.raises(Stop), events.stopping(stop):
            c.search()
        assert not c.searching and len(calls) == 51

def test_a_step_that_gives_nothing_says_so(rng):
    """Rectangular pulses have no symbol-rate line in |x|^2: timing recovery gives no symbols, and the layer says why"""
    s = np.exp(1j*(np.pi/4 + np.pi/2*rng.integers(0, 4, 4000)))
    with Chain(np.repeat(s, 4).astype(np.complex64), "samples", Fs=1e6, sps=4) as c:
        c.add({"sync": "timing"})
        assert not len(c.layers[1]["data"]) and "no symbol timing" in c.layers[1]["note"]

@pytest.mark.parametrize("pulse, idle", [("gaussian/bt0p4", True), ("rrc/0p35", False)])
def test_a_pulse_with_no_receive_filter_says_so(rng, pulse, idle):
    x = rng.standard_normal(4000).astype(np.float32)
    with Chain(x, "samples", Fs=48e3, sps=5) as c:
        c.add({"wave": "shape", "pulse": pulse, "sps": 5})
        assert not c.layers[1]["error"]
        assert ("transmit only" in (c.layers[1]["note"] or "")) == idle
