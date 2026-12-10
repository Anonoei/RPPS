"""Chain: a step previewed, and the profile a search named opened on its signal"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis.chain import Chain

FS = 1e6

def _noise(n=4096):
    rng = np.random.default_rng(0)
    return (rng.standard_normal(n) + 1j*rng.standard_normal(n)).astype(np.complex64)

def test_a_preview_changes_nothing():
    with Chain(_noise(), "samples", Fs=FS) as c:
        c.add({"signal": "shift", "freq": 1000.0})
        steps, layers = list(c.steps), list(c.layers)
        got = c.preview({"signal": "resample", "up": 1, "down": 2})
        assert got["Fs"] == FS/2 and len(got["data"]) == 2048
        assert c.steps == steps and c.layers == layers
        assert c.preview({"signal": "resample", "up": 1, "down": 2}, drop=1)["Fs"] == FS/2
        with pytest.raises(ValueError):
            c.preview()
        with pytest.raises(Exception):
            c.preview({"symbol": "constellation", "name": "no/such"})
        assert c.steps == steps

def test_the_profile_of_what_was_found_goes_on_its_signal():
    p = rp.profile.load("ax25/afsk1200")
    baud, sps = rp.profile.info("ax25/afsk1200").requires["baud"], p.params["sps"]
    with Chain(_noise(), "samples", Fs=4*baud*sps) as c:
        c.found = [c._item("signal", profile="ax25/afsk1200", offset=1500.0)]
        said = c.open_found(0)
        assert said.startswith("opened ax25/afsk1200")
        assert c.steps[0] == {"signal": "shift", "freq": -1500.0}
        assert c.steps[1] == {"signal": "resample", "up": 1, "down": 4}
        assert len(c.steps) == 2 + len(p.obj["steps"])
        assert not c.layers[2]["error"] and c.layers[2]["Fs"] == baud*sps

def test_what_has_no_profile_is_refused():
    with Chain(_noise(), "samples", Fs=FS) as c:
        c.found = [c._item("signal")]
        with pytest.raises(ValueError, match="no profile"):
            c.open_found(0)
        with pytest.raises(ValueError, match="nothing of that number"):
            c.preview_found(3)

def test_the_steps_run_again_on_another_record():
    from rpps.analysis.chain import Input, Kind
    with Chain(_noise(), "samples", Fs=FS) as c:
        c.add({"signal": "resample", "up": 1, "down": 2})
        steps = list(c.steps)
        c.reread(Input(Kind.SAMPLES, _noise(1000), FS))
        assert c.steps == steps and len(c.layers[-1]["data"]) == 500
        with pytest.raises(ValueError):
            c.reread(Input(Kind.BITS, np.zeros(8, np.uint8)))
        assert len(c.input.data) == 1000
