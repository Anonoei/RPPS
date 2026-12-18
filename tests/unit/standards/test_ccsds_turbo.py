"""CCSDS turbo coded telemetry through its profile (ccsds/tm_turbo)"""
import numpy as np
import pytest

import rpps as rp
from support.ccsds import impair, receive


def send(rate="1/2", frames=12, seed=1, **params):
    rng = np.random.default_rng(seed)
    p = rp.profile.load("ccsds/tm_turbo", rate=rate, **params)
    k = params.get("k", 1784)
    data = rng.integers(0, 256, frames*(k//8 - 8)).astype(np.uint8) # each frame: k less the header and the FECF
    return p, data.reshape(frames, -1), p.tx()(rp.Data(data, Fs=4e6, sps=1, flush=True))

# Es/N0 1.5 dB above where every frame of three seeds came through (rates 1/2, 1/3, 1/4); 1/6: 1 dB above
@pytest.mark.parametrize("rate, esn0", [("1/2", 0.0)] + [pytest.param(*case, marks=pytest.mark.kernels) for case in
                                                    (("1/3", -1.0), ("1/4", -2.0), ("1/6", -5.0))])
def test_turbo_round_trip(rate, esn0):
    for seed in range(3):
        p, data, w = send(rate, seed=seed)
        x = impair(w.data, w.sps, esn0, cfo=0.002, phase=1.0 + 2*seed, tau=1.3 + seed, seed=seed)
        got = receive(rp.profile.load("ccsds/tm_turbo", rate=rate), x, w.Fs, w.sps)
        assert [m.crc_ok for m in got] == [True]*len(data), (rate, seed)
        assert [m.payload for m in got] == [d.tobytes() for d in data]

@pytest.mark.parametrize("params", [{"k": 3568}, {"k": 8920}, {"randomizer": "additive/ccsds_long"},
                                    {"header": "ccsds_aos_fecf"}])
def test_turbo_variants(params):
    p, data, w = send("1/3", **params)
    x = impair(w.data, w.sps, 2.0, phase=4.0, tau=0.6)
    got = receive(rp.profile.load("ccsds/tm_turbo", rate="1/3", **params), x, w.Fs, w.sps, cuts=None)
    assert [m.payload for m in got] == [d.tobytes() for d in data] and all(m.crc_ok for m in got)

def test_turbo_does_not_depend_on_the_blocks():
    p, data, w = send("1/2")
    x = impair(w.data, w.sps, 0.0, cfo=0.001, phase=0.5)
    whole = receive(p, x, w.Fs, w.sps, cuts=None)
    cut = receive(p, x, w.Fs, w.sps, cuts=(1, 7, 0, 4096, 50000))
    assert [(m.sample, m.payload) for m in cut] == [(m.sample, m.payload) for m in whole]
    assert len(whole) == len(data)

@pytest.mark.parametrize("name, first", [("ccsds_long", "0001110001110001101110010001101110101001"),
                                         ("ccsds", "1111111101001000000011101100000010011010"),
                                         ("ccsds_tc", "1111111100111001100111100101101001101000")])
def test_randomizers_start_as_the_standards_print_them(name, first):
    """CCSDS 131.0-B-5 10.4 (both telemetry randomizers) and 231.0-B-4 6.2 (telecommand)"""
    y = (rp.Data(np.zeros(40, bool)) * rp.code.scram.load(f"additive/{name}")).bits()
    assert "".join("1" if b else "0" for b in y) == first
