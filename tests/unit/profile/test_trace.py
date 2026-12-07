"""rp.profile.trace: a profile run to each of its steps; a try step that transmits; messages that would collapse are said"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps.profile._check import _layer


def test_trace_gives_each_step_and_where_nothing_came_out():
    t = rp.profile.trace("btbr/header", loopback=True, clk=5)
    assert [r["id"] for r in t.rows][:3] == ["lowpass", "burst", "fm"] and t.first_empty is None
    assert t.messages == {"clk5": (3, 3)} and all(r["items"] for r in t.rows if not r["note"])
    quiet = rp.profile.trace("btbr/header", np.zeros(40000, np.complex64), Fs=4e6, sps=4)
    assert quiet.first_empty == "burst" and "nothing came out of step 'burst'" in quiet.text()


def test_trace_until_keeps_what_the_step_gave():
    t = rp.profile.trace("btbr/header", loopback=True, clk=5, until="fm")
    assert [r["id"] for r in t.rows][-1] == "fm" and t.out is not None
    with pytest.raises(rp.errors.ConfigError, match="no step 'nope'"):
        rp.profile.trace("btbr/header", loopback=True, until="nope")


def test_a_try_step_transmits_by_its_first_hypothesis_and_a_header_comes_back():
    c = rp.profile.check("btbr/header", loopback=True, clk=9)
    assert c.ok and c.loopback["messages"] == {"clk9": (3, 3)}
    unknown = rp.profile.check("btbr/header", loopback=True) # (clk -1: the first of the 64, clk 0)
    assert unknown.ok and unknown.loopback["messages"].get("clk0") == (3, 3)


def test_two_readings_of_one_place_that_differ_are_said_not_dropped_silently(tmp_path, caplog):
    from rpps import _config
    obj = json.loads(_config.find("profile", "btbr/header").read_text())
    for st in obj["steps"]:
        for h in st.get("hypotheses", ()):
            h.pop("kind", None)
    d = tmp_path/"profile"/"btbrnk"
    d.mkdir(parents=True)
    (d/"header.json").write_text(json.dumps(obj))
    from support import bluetooth as bt
    x = bt.gfsk(bt.access_code(0x123456) + bt.header(3, 0, 1, 1, 0, 0x47, 37))
    with _layer(tmp_path), caplog.at_level("WARNING", logger="rpps"):
        rx = rp.profile.load("btbrnk/header", lap=0x123456, uap=0x47).rx()
        rx(rp.Data(x, Fs=4e6, sps=4, flush=True))
        rx.take_messages()
    assert "keeps one message a place and kind" in caplog.text
