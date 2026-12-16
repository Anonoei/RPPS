"""A profile that holds more than the code a search can find (a line code, a link layer) is named by running it"""
import json

import numpy as np
import pytest

import rpps as rp

STEPS = [{"wave": "shape", "pulse": "rrc/0p35", "sps": 4}, {"sync": "timing"},
         {"sync": "carrier", "order": 2, "constellation": "bpsk"}, {"symbol": "constellation", "name": "bpsk"},
         {"sync": "puncture_phase", "conv": "k7_171_133/ccsds_1_2"}, {"code": "conv", "name": "k7_171_133/ccsds_1_2"},
         {"code": "line", "name": "nrzm"}]

def define(root, name, extra):
    d = root/"profile"/"own"
    d.mkdir(parents=True, exist_ok=True)
    (d/f"{name}.json").write_text(json.dumps({"requires": {"baud": None, "Fs": "baud*4", "bw": "1.35*baud"},
                                              "steps": STEPS + extra}))

def signal(extra_name, data, rng):
    x = np.asarray(rp.profile.load(extra_name).tx()(data).data)
    x = x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return rp.source.Memory(x.astype(np.complex64), Fs=1e6)

@pytest.mark.kernels
def test_a_check_past_the_code_names_the_profile(tmp_path, config_layer):
    define(tmp_path, "framed", [{"link": "framing", "id": "frame", "name": "hdlc"}])
    config_layer(tmp_path)
    rng = np.random.default_rng(0)
    frames = [bytes(rng.integers(0, 256, 100).astype(np.uint8)) for _ in range(400)]
    tx, stream, waves = rp.profile.load("own/framed").tx(), None, []
    for i, f in enumerate(frames):
        d = rp.Data(f, Fs=1e6, sps=1, stream=stream, flush=i == len(frames) - 1)
        stream = d.stream
        waves.append(np.asarray(tx(d).data))
    x = np.concatenate(waves)
    x = x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    p = rp.analysis.identify.signals(rp.source.Memory(x.astype(np.complex64), Fs=1e6), blind=False, seconds=len(x)/1e6)[0]
    assert p.profile_name == "own/framed", str(p)

@pytest.mark.kernels
def test_with_no_check_it_is_only_possible(tmp_path, config_layer):
    define(tmp_path, "unframed", [])
    config_layer(tmp_path)
    rng = np.random.default_rng(1)
    bits = rp.Data(rng.integers(0, 2, 60000).astype(bool), Fs=1e6, sps=1, flush=True)
    src = signal("own/unframed", bits, rng)
    p = rp.analysis.identify.signals(src, blind=False, seconds=len(src.samples)/1e6)[0]
    assert p.profile_name != "own/unframed"
    assert any("possible profiles" in s.what and "own/unframed" in s.what for s in p.steps), str(p)

def test_a_profile_whose_check_never_passed_is_not_listed_as_having_none():
    from rpps.analysis.identify.capture._codes import could_check as _could_check
    found = [{"sync": "timing"}, {"code": "conv", "name": "k7_171_133/ccsds_1_2"}]
    assert not _could_check(found + [{"code": "line", "name": "nrzm"}, {"code": "scramble", "name": "feedthrough/v35"}], found)
    for added in ({"link": "framing"}, {"code": "block", "name": "rs/204_188"}, {"sync": "find_period"}):
        assert _could_check(found + [added], found)
