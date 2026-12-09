"""A search builds a profile once, and running a reused profile gives what a fresh one does"""
import numpy as np

from rpps import code
from rpps.analysis.identify.capture import _framed


def test_load_is_once_a_search_and_kept_while_unchanged():
    a = _framed._load("ccsds/tm_rs")
    assert _framed._load("ccsds/tm_rs") is not a # outside a search: built each time
    with code.sharing():
        b = _framed._load("ccsds/tm_rs")
        assert _framed._load("ccsds/tm_rs") is b
    with code.sharing():
        assert _framed._load("ccsds/tm_rs") is b # the next search: kept, its definitions unchanged


def test_a_kept_profile_is_built_again_when_a_definition_changes(tmp_path, config_layer):
    import json, os
    from rpps import _config
    src = _config.find("profile", "ccsds/tm_rs")
    mine = tmp_path/"profile"/"ccsds"/"tm_rs.json"
    mine.parent.mkdir(parents=True)
    mine.write_text(src.read_text() if hasattr(src, "read_text") else open(src).read())
    config_layer(tmp_path)
    with code.sharing():
        b = _framed._load("ccsds/tm_rs")
    st = mine.stat()
    os.utime(mine, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    with code.sharing():
        assert _framed._load("ccsds/tm_rs") is not b


def test_reused_profile_runs_alike():
    z = np.exp(1j*np.pi/2*np.random.default_rng(1).integers(0, 4, 20000))
    fresh = _framed._run(_framed._load("ccsds/tm_rs"), z)
    with code.sharing():
        prof = _framed._load("ccsds/tm_rs")
        first, second = _framed._run(prof, z), _framed._run(prof, z)
    assert first == second == fresh
