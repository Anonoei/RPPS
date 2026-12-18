"""A rate 1/2 code with its generators swapped is the same code under another map, and shipped profiles use both orders:
the one named has to be the one whose profile reads the signal"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis import identify
from rpps.analysis.identify import _core


@pytest.fixture(scope="module")
def dvbs():
    rng = np.random.default_rng(1)
    packets = rng.integers(0, 256, (600, 188)).astype(np.uint8)
    packets[:, 0] = 0x47
    steps = [s for s in rp.profile.load("dvbs/qpsk").obj["steps"]
             if s.get("wave") != "shape" and s.get("sync") not in ("timing", "carrier")]
    p = rp.profile.Profile("symbols", {"base": "profile", "steps": steps})
    bits = np.unpackbits(packets.ravel()).astype(bool)
    y = np.asarray(p.tx()(rp.Data(bits, Fs=1e6, sps=1, flush=True)).data)[:200000]
    return y + 0.1*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))


@pytest.mark.parametrize("degrees", [0, 90, 180, 270])
def test_named_at_any_turn(dvbs, degrees):
    found = identify.symbols(dvbs*np.exp(1j*np.radians(degrees)), "qpsk")
    assert (found.name, found.profile_name) == ("k7_171_133/1_2", "dvbs/qpsk")


def test_the_other_twin_is_read_when_the_first_names_no_profile(dvbs, monkeypatch):
    monkeypatch.setattr(_core, "_profile_codes", lambda: {"k7_133_171/1_2": 2, "k7_171_133/1_2": 1})
    first = _core._identify(dvbs, "qpsk", None, False, True, True, None, None, None)
    assert (first.name, first.profile_name) == ("k7_133_171/1_2", None)
    found = identify.symbols(dvbs, "qpsk")
    assert (found.name, found.profile_name) == ("k7_171_133/1_2", "dvbs/qpsk")
