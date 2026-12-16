"""A find_word step among bits takes its word off and inserts it; "tune" groups a step's tuning settings"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError
from rpps.profile.steps import split_word
from rpps.base.types import Rep

WORD = {"word": "0x1acffc1d", "bits": 32}
FIND = {"sync": "find_word", **WORD, "length": 64}

def profile(*steps, **more):
    return rp.profile.Profile("t", {"steps": list(steps), **more})

def frames(n=6):
    return np.random.default_rng(3).integers(0, 2, 64*n).astype(bool)

def test_the_word_goes_in_on_transmit_and_comes_off_on_receive():
    p = profile(FIND)
    x = frames()
    sent = np.asarray(p.tx()(rp.Data(x, flush=True))).astype(bool)
    assert len(sent) == len(x) + 32*6
    got = np.asarray(p.rx()(rp.Data(sent, flush=True)).bits()).astype(bool)
    assert np.array_equal(got[:len(x)], x)

def test_it_is_the_search_and_the_insert_after_it():
    p = profile({**FIND, "id": "asm"})
    assert [st.id for st in p.steps] == ["asm", "asm.word"]
    assert [st.kind for st in p.steps] == ["find_word", "insert"]

@pytest.mark.parametrize("more", [{"keep": True}, {"insert": False}, {"header": "ieee80211b_plcp"}])
def test_the_search_alone(more):
    assert split_word({**FIND, **more}, Rep.DATA) is None

def test_among_symbols_it_is_not_split():
    assert split_word(FIND, Rep.SYMBOLS) is None
    assert split_word({**FIND, "threshold": 0.5}, None) is None

def test_a_word_of_no_fixed_length_is_taken_off_where_one_is_found():
    p = profile({"sync": "find_word", "id": "f", **WORD})
    assert p.controls["f"].drive == {"f.word": {"frame": "frame"}}

def test_a_frame_driven_into_the_step_reaches_the_insert():
    p = profile({"sync": "find_word", "id": "f", **WORD}, {"link": "header", "id": "h", "name": "ble_adv"},
                controls={"h": {"drive": {"f": {"frame": "frame"}}}})
    assert p.controls["h"].drive == {"f.word": {"frame": "frame"}}

def test_a_key_of_the_other_search_is_refused():
    with pytest.raises(ConfigError, match="among symbols"):
        profile({"symbol": "constellation", "name": "bpsk"}, {**FIND, "keep": True, "threshold": 0.5})

def test_tune_is_the_same_step():
    flat = profile({"sync": "carrier", "order": 4, "gate": 0.2, "misses": 3})
    grouped = profile({"sync": "carrier", "order": 4, "tune": {"gate": 0.2, "misses": 3}})
    assert vars(flat.steps[0].obj) == vars(grouped.steps[0].obj)

def test_tune_holds_only_tuning_settings():
    with pytest.raises(ConfigError, match="'order' is not a tuning setting"):
        profile({"sync": "carrier", "tune": {"order": 4}})

def test_a_setting_beside_tune_stands():
    p = profile({"sync": "carrier", "order": 4, "misses": 5, "tune": {"misses": 3}})
    assert p.steps[0].spec["misses"] == 5
