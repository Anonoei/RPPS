"""Codes built once and shared where a search loads many profiles (rpps.code.sharing)"""
import json

import numpy as np
import pytest

import rpps as rp

def _codes(profile):
    return [op.encoder for st in profile.steps for _, op in st.rx if getattr(op, "folder", None) == "block"]

def test_profiles_loaded_while_sharing_share_their_codes():
    with rp.code.sharing():
        a, b = rp.profile.load("ccsds/tm_rs"), rp.profile.load("ccsds/tm_rs")
    assert _codes(a) and all(x is y for x, y in zip(_codes(a), _codes(b)))
    ops = [[op for st in p.steps for _, op in st.rx] for p in (a, b)]
    assert all(x is not y for x, y in zip(*ops)) # (each its own operator: what a header changes stays in one profile)

def test_profiles_loaded_otherwise_build_their_own():
    a, b = rp.profile.load("ccsds/tm_rs"), rp.profile.load("ccsds/tm_rs")
    assert _codes(a) and all(x is not y for x, y in zip(_codes(a), _codes(b)))

def test_a_shared_code_is_built_again_when_its_definition_changes(tmp_path, config_layer):
    path = tmp_path/"fec"/"block"/"mine.json"
    path.parent.mkdir(parents=True)
    config_layer(tmp_path)
    path.write_text(json.dumps({"type": "repeat", "count": 2}))
    first = rp.code.shared("block/mine")
    assert rp.code.shared("block/mine") is first
    path.write_text(json.dumps({"type": "repeat", "count": 5}))
    assert rp.code.shared("block/mine").encoder.den == 5

def test_the_block_scans_build_their_codes_for_the_profiles_to_share(monkeypatch):
    from rpps.analysis.identify import _scans
    from rpps.code import serial
    _scans.config_blocks()
    monkeypatch.setattr(serial, "load", lambda *a, **kw: pytest.fail(f"built again: {a}"))
    rp.code.shared("block/rs/204_188")

def test_a_blind_profile_shares_the_codes_it_loads(rng):
    seen = []
    z = (rng.standard_normal(2**15) + 1j*rng.standard_normal(2**15)).astype(np.complex64)*0.01
    z += (np.repeat(rng.choice([1, 1j, -1, -1j], 2**13), 4)*np.exp(2j*np.pi*0.01*np.arange(2**15))).astype(np.complex64)
    def hint(signal): # (the first thing a profile asks: enough is seen, the rest is not run)
        seen.append(rp.code.coding.search_memo() is not None)
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        rp.analysis.profile(rp.source.Memory(z, Fs=1e6), blind=False, seconds=2*16384/1e6, hint=hint)
    assert seen == [True] and rp.code.coding.search_memo() is None

def test_a_search_resolves_the_shipped_profiles_once(monkeypatch):
    from rpps import _config
    from rpps.analysis.identify import _profiles
    with rp.code.sharing():
        first = list(_profiles._profiles(1e6))
        first[0][1]["steps"].clear() # (what a caller changes is its own)
        monkeypatch.setattr(_config, "resolve", lambda *a, **kw: pytest.fail("resolved again"))
        again = list(_profiles._profiles(1e6))
    assert [(n, p) for n, _, p in again] == [(n, p) for n, _, p in first] and again[0][1]["steps"]
