"""A search builds a profile once, and running a reused profile gives what a fresh one does"""
import numpy as np

from rpps import code
from rpps.analysis.identify.capture import _framed


def test_load_is_once_a_search():
    a = _framed._load("ccsds/tm_rs")
    assert _framed._load("ccsds/tm_rs") is not a # outside a search: built each time
    with code.sharing():
        b = _framed._load("ccsds/tm_rs")
        assert _framed._load("ccsds/tm_rs") is b
    with code.sharing():
        assert _framed._load("ccsds/tm_rs") is not b # a new search, a new profile


def test_reused_profile_runs_alike():
    z = np.exp(1j*np.pi/2*np.random.default_rng(1).integers(0, 4, 20000))
    fresh = _framed._run(_framed._load("ccsds/tm_rs"), z)
    with code.sharing():
        prof = _framed._load("ccsds/tm_rs")
        first, second = _framed._run(prof, z), _framed._run(prof, z)
    assert first == second == fresh
