"""rpps.profile.idle: a continuous transmitter's filler, warm-up and tail; a profile's "receive_only" """
import numpy as np
import pytest

import rpps as rp
from rpps._config import format_json
from rpps.errors import ConfigError

STEPS = [{"wave": "shape", "pulse": "rrc/0p35", "sps": 4}, {"sync": "timing"},
         {"symbol": "constellation", "name": "psk/qpsk"}, {"code": "uncoded"}]
IDLE = {"unit": {"bits": 16, "head": "0x47", "fill": 255}, "warm": 3, "tail": 2, "frame": 5}
UNIT = np.unpackbits(np.array([0x47, 0xFF], np.uint8)).astype(bool)
U = {"link": "header", "id": "u", "name": "test_unit"} # (a step that makes units of the data: idle "at" it)


@pytest.fixture
def profiles(tmp_path, config_layer):
    d = tmp_path / "profile" / "test"
    d.mkdir(parents=True)
    (d / "plain.json").write_text(format_json({"comment": "x", "steps": STEPS}))
    (d / "idle.json").write_text(format_json({"comment": "x", "idle": IDLE, "steps": STEPS}))
    (d / "deaf.json").write_text(format_json({"comment": "x", "receive_only": "no reason", "steps": STEPS}))
    (d / "units.json").write_text(format_json({"comment": "x", "idle": {**IDLE, "at": "u"}, "steps": STEPS + [U]}))
    (d / "nowhere.json").write_text(format_json({"comment": "x", "idle": {**IDLE, "at": "v"}, "steps": STEPS + [U]}))
    h = tmp_path / "header" / "link"
    h.mkdir(parents=True)
    (h / "test_unit.json").write_text(format_json({"type": "link", "comment": "a unit: 0x47, then a byte of data",
        "fields": [{"name": "sync", "bits": 8, "default": 0x47}], "framed": True, "length": 16, "payload": "length - 8"}))
    config_layer(tmp_path)


def plain(bits):
    return np.asarray(rp.profile.load("test/plain").tx()(rp.Data(bits, Fs=1e3, sps=1, flush=True)).data)


def test_warm_up_data_and_tail_to_a_frame(profiles):
    """The output is what the plain chain makes of filler, the data and filler to a whole frame, less the warm-up's"""
    data = np.unpackbits(np.arange(1, 5, dtype=np.uint8)).astype(bool) # two units
    out = rp.profile.load("test/idle").tx()(rp.Data(np.arange(1, 5, dtype=np.uint8).tobytes(), Fs=1e3, sps=1, flush=True))
    # 3 warm + 2 data + 2 tail = 7 units, and 3 more to a frame of 5
    whole = plain(np.concatenate((np.tile(UNIT, 3), data, np.tile(UNIT, 5))))
    y = np.asarray(out.data)
    assert 0 < len(y) < len(whole) and np.allclose(y, whole[len(whole) - len(y):])
    assert out.meta.pos == 0


def test_any_block_cut(profiles):
    data = np.random.default_rng(1).integers(0, 2, 16*9).astype(bool)
    def run(cuts):
        tx, out, at = rp.profile.load("test/idle").tx(), [], 0
        for i, n in enumerate(cuts):
            o = tx(rp.Data(data[at:at + n], Fs=1e3, sps=1, flush=i == len(cuts) - 1))
            at += n
            out.append(np.asarray(o.data) if o is not None else np.zeros(0, np.complex64))
        return np.concatenate(out)
    whole = run([len(data)])
    for cuts in ([0, 16*9], [1, 15, 100, 28], [16*9 - 3, 3]):
        assert np.allclose(run(cuts), whole)


def test_idle_units_and_a_part_unit(profiles):
    tx = rp.profile.load("test/idle").tx()
    tx(rp.Data(np.zeros(16, bool), Fs=1e3, sps=1))
    assert len(tx.fill(4).data) > 0
    with pytest.raises(ValueError, match="part way through a unit"):
        tx(rp.Data(np.zeros(5, bool), Fs=1e3, sps=1, flush=True))


def test_a_profile_that_receives_only_says_why(profiles):
    with pytest.raises(ConfigError, match="receives only: no reason"):
        rp.profile.load("test/deaf").tx()
    r = rp.profile.check("test/deaf", loopback=True)
    assert "does not transmit" in r.loopback["error"] and "no reason" in r.loopback["error"]


def test_units_made_by_the_steps_from_at(profiles):
    """"at": the steps from that step on make the units of the data, the filler goes in after them"""
    data = bytes([1, 2, 3])
    def run(cuts):
        tx, out, at = rp.profile.load("test/units").tx(), [], 0
        for i, n in enumerate(cuts):
            o = tx(rp.Data(data[at:at + n], Fs=1e3, sps=1, flush=i == len(cuts) - 1))
            at += n
            out.append(np.asarray(o.data) if o is not None else np.zeros(0, np.complex64))
        return np.concatenate(out)
    units = np.unpackbits(np.array([v for b in data for v in (0x47, b)], np.uint8)).astype(bool)
    # 3 warm + 3 data + 2 tail = 8 units, and 2 more to a frame of 5
    whole = plain(np.concatenate((np.tile(UNIT, 3), units, np.tile(UNIT, 4))))
    y = run([len(data)])
    assert 0 < len(y) < len(whole) and np.allclose(y, whole[len(whole) - len(y):])
    for cuts in ([1, 2], [0, 3], [2, 1]):
        assert np.allclose(run(cuts), y)
    with pytest.raises(ConfigError, match="\"at\" 'v' is no step"):
        rp.profile.load("test/nowhere").tx()
