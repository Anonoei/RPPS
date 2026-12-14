"""The workbench started from a profile's chain"""
import numpy as np
import pytest

import rpps as rp
from rpps.profile import _check, info
from rpps.ui.workbench import Workbench, profiles

REF = "ccsds/tm_rs"

@pytest.fixture
def capture(tmp_path):
    """Samples of CCSDS TM frames, as the profile's own loopback sends them"""
    spec = dict(rp._config.read(rp._config.find("profile", REF)).get("loopback") or {})
    parts = list(_check.send(REF, spec.get("params", {}), spec, info(REF).requires.get("baud"), []))
    x = np.concatenate([np.asarray(q.data).ravel() for q in parts]).astype(np.complex64)
    path = tmp_path/"tm.cf32"
    np.concatenate((np.zeros(2048, np.complex64), x, np.zeros(2048, np.complex64))).tofile(path)
    return path, float(parts[0].Fs)

def test_a_profiles_chain_is_run_saved_and_undone(tmp_path, capture):
    path, Fs = capture
    assert REF in profiles()
    with Workbench(path, fs=Fs, dest=tmp_path/"mine") as w:
        assert w.start_from(REF) == f"opened {REF}"
        layers = w.state()["layers"]
        assert len(layers) > 5 and not any(y["error"] for y in layers) and w.state()["profile"] == REF
        assert layers[-1]["words"]["words"] and not layers[-1]["words"]["failed"]
        w.remove(len(w.steps) - 1) # (the chain is the workbench's to change)
        assert w.save("mine/tm")[-1].exists()
        rp.add_config_path(tmp_path/"mine")
        try:
            assert rp.profile.load("mine/tm", depth=5).rx()
        finally:
            rp._config.remove_config_path(tmp_path/"mine")
        assert w.undo() and w.undo() and not w.steps and w.state()["profile"] is None

def test_a_capture_at_another_rate_is_resampled(tmp_path, capture):
    path, Fs = capture
    with Workbench(path, fs=Fs, dest=tmp_path/"mine") as w:
        w.start_from(REF)
        count = w.state()["layers"][-1]["count"]
    with Workbench(path, fs=2*Fs, dest=tmp_path/"mine") as w:
        said = w.start_from("ble/adv") # (whose rate the file is not at)
        assert "resampling" in said and w.steps[0]["signal"] == "resample"
    assert count

def test_bits_start_at_the_first_step_that_takes_bits(tmp_path, rng):
    path = tmp_path/"bits.bin"
    path.write_bytes(rng.integers(0, 256, 4096, np.uint8).tobytes())
    with Workbench(path) as w:
        said = w.start_from("ax25/afsk1200")
        assert "the first that takes bits" in said and next(iter(w.steps[0])) in ("code", "sync", "link")
