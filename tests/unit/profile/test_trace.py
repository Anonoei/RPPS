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
    from rpps.profile._trace import align, expected
    from support import bluetooth as bt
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
    for name, key in (("template/psk_burst", "pdu"), ("template/ofdm_burst", "pdu")):
        c = rp.profile.check(name, loopback=True)
        assert c.ok and c.loopback["messages"][key][0] == c.loopback["messages"][key][1] > 0
        assert main(["new", f"profile/mine/{name}", "--template", name.split("/")[1], "--dir", str(tmp_path)]) == 0
    assert main(["new", "header/link/x", "--template", "gfsk_burst", "--dir", str(tmp_path)]) == 1


def test_trace_runs_a_profiles_branches_step_by_step():
    """LTE's PBCH branch: each of its steps after the trunk's, as branch/step; the others run whole; an unknown id is refused"""
    from support.gridref import lte
    x = lte.tx.channel(lte.tx.downlink(pci=77, ports=2, n_rb=6, frames=10), cfo=3e3, fs=1.92e6, delay=1234, snr_db=25, seed=1)
    t = rp.profile.trace("lte/downlink", x, Fs=1.92e6, n_rb=6, until="pbch/pbch")
    ids = [r["id"] for r in t.rows]
    assert ids == ["cell", "ofdm", "est", "pbch/pbch_cells", "pbch/pbch"] and t.first_empty is None
    assert t.rows[-1]["items"] > 0 and t.out is not None and t.messages["pbch"][1] > 0
    with pytest.raises(rp.errors.ConfigError, match="no step 'nope'"):
        rp.profile.trace("lte/downlink", x, Fs=1.92e6, n_rb=6, until="nope")


def test_a_branch_cut_leaves_out_what_names_a_step_cut_away():
    from rpps.profile._trace import _cut_branch
    spec = {"steps": [{"sync": "x", "id": "a"}, {"branch": "channels", "branches": {"one": [{"code": "c", "id": "p"}, {"code": "c", "id": "q"}]},
                                                  "select": {"one": {"step": "q"}}}],
            }
    obj = {"controls": {"q": {"drive": {"p": {}}}, "p": {"drive": {"q": {}, "a": {}}}}, "capture": {"q": {}}}
    cut = _cut_branch(obj, spec["steps"], 2, "one", 1)
    assert [s["id"] for s in cut["steps"][1]["branches"]["one"]] == ["p"] and "select" in cut["steps"][1] and not cut["steps"][1]["select"]
    assert cut["controls"] == {"p": {"drive": {"a": {}}}} and "capture" not in cut


def test_trace_sets_a_step_key_for_one_run_and_shows_messages():
    from pathlib import Path
    path = Path(rp.__file__).parents[2] / "config/profile/btbr/acl.json"
    before = path.read_text()
    t = rp.profile.trace("btbr/acl", loopback=True, set={"ac_wave.gate": 0.2}, show=1, bytes=5)
    assert t.messages["acl"][0] > 0 and len(t.shown["acl"]) == 1 and "lt_addr" in t.shown["acl"][0] and "acl" in t.text()
    assert path.read_text() == before
    with pytest.raises(rp.errors.ConfigError, match="no step 'zz'"):
        rp.profile.trace("btbr/acl", loopback=True, set={"zz.gate": 1})


def test_the_capture_and_spec_table_tools(tmp_path):
    import sys
    import zipfile
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[3] / "tools"))
    import capture
    import spec_table
    out = tmp_path / "x.npy"
    assert capture.main(["support.bluetooth:acl", *[f"--arg={k}={v}" for k, v in dict(lt_addr=1, type_=4, flow=0, arqn=0, seqn=0, uap=0, clk=0, data="[1,2,3]").items()], "--out", str(out), "--snr", "30"]) == 0
    import numpy as np
    assert np.load(out).dtype == np.complex64
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    xml = (f'<w:document xmlns:w="{ns}"><w:body><w:p><w:r><w:t>Table 1-1</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>a</w:t></w:r></w:p></w:tc>'
           f'<w:tc><w:p><w:r><w:t>b</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>')
    d = tmp_path / "s.docx"
    with zipfile.ZipFile(d, "w") as z:
        z.writestr("word/document.xml", xml)
    assert spec_table.tables(d)[0][1:] == ("Table 1-1", [["a", "b"]])
    assert spec_table.main([str(d), "--table", "0", "--json"]) == 0

def test_the_ook_template_reads_pulse_width_and_pulse_distance():
    for words in (["100", "110"], ["10", "1000"]):
        r = rp.profile.check("template/ook_burst", loopback=True, words=words)
        assert r.loopback["messages"] == {"pdu": (3, 3)}, words

def test_trace_of_a_capture_takes_the_profiles_samples_a_symbol():
    """As `rpps rx` does: without it a profile at 4 samples a chip is traced as at 1, and the wrong step is blamed"""
    p = rp.profile.load("ieee80211b/long")
    o = p.tx()([rp.Data(np.zeros(800, bool), Fs=1e6, sps=1)], flush=True)
    quiet = np.zeros(20000, np.complex64)
    x = np.concatenate((quiet, np.asarray(o.data), quiet))
    t = rp.profile.trace("ieee80211b/long", x, Fs=o.Fs)
    assert t.first_empty is None and t.messages["plcp"] == (1, 1)

def test_trace_sends_a_payload_of_your_own():
    t = rp.profile.trace("ais/vhf", loopback={"payload": b"my own test bytes 123", "frames": 2}, show=2)
    assert t.messages["frame"] == (2, 2)
    assert [bytes.fromhex(m["payload"]) for m in t.kept["frame"]] == [b"my own test bytes 123"]*2
