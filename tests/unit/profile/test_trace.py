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


def test_expect_names_a_shift_an_inversion_or_a_bit_order():
    from support import bluetooth as bt
    from rpps.profile._trace import expected, align
    ac = "".join(map(str, bt.access_code(0x9E8B33)[4:]))
    def best(exp):
        return rp.profile.trace("btbr/header", loopback=True, clk=0, until="ac", expect=exp).match[0]
    assert best(ac)[:5] == (0, 68, 0, False, "as is")
    flipped = ac.translate(str.maketrans("01", "10"))
    assert best(flipped)[0] == 0 and best(flipped)[3] is True
    assert best(ac[1:])[0] == 0 and best(ac[1:])[2] == 1
    assert best(ac[::-1])[0] == 0 and best(ac[::-1])[4] == "reversed"
    assert list(expected("0xA5")) == [1, 0, 1, 0, 0, 1, 0, 1] and list(expected("10 01_1")) == [1, 0, 0, 1, 1]
    with pytest.raises(rp.errors.ConfigError, match="expected bits"):
        expected("012")
    assert align(np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1]), np.array([0, 1, 0, 0, 1, 1, 0, 1, 0, 0]))[0][3] is True


def test_try_hypotheses_by_range_and_calc():
    from rpps.profile.search import _hypotheses
    h = _hypotheses({"n": {"range": [0, 3]}, "k": [1, 2]}, [{"n": 9, "k": 0}], {"slice": "[0, 10 + 8*n]", "m": "n*k"})
    assert len(h) == 7 and h[0] == {"n": 0, "k": 1, "slice": [0, 10], "m": 0} and h[-1]["slice"] == [0, 82]
    with pytest.raises(rp.errors.ConfigError, match="range"):
        _hypotheses({"n": {"to": 3}})


def test_a_template_starts_a_working_profile(tmp_path):
    from rpps.cli import main
    assert rp.profile.check("template/gfsk_burst", loopback=True).loopback["messages"] == {"pdu": (3, 3)}
    assert main(["new", "profile/mine/pkt", "--template", "gfsk_burst", "--dir", str(tmp_path)]) == 0
    made = json.loads((tmp_path/"profile"/"mine"/"pkt.json").read_text())
    assert made["comment"][0].startswith("TODO") and "tags" not in made and made["steps"]
    assert main(["new", "header/link/x", "--template", "gfsk_burst", "--dir", str(tmp_path)]) == 1
