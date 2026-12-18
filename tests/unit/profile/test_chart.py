"""rp.profile.chart and `python -m rpps graph`: what a definition does and needs"""
import json

import pytest

import rpps as rp
from rpps import cli
from rpps.errors import ConfigError


def steps(nodes):
    """Every step of a chart, a branch's after it"""
    for s in nodes:
        yield s
        for b in s.get("branches", ()):
            yield from steps(b["steps"])

def test_a_profile_with_branches_and_controls():
    c = rp.profile.chart("gsm/downlink")
    d = c.data
    assert d["ref"] == "profile/gsm/downlink" and d["requires"]["Fs"] == pytest.approx(4*1625e3/6)
    assert [p["name"] for p in d["params"]] == ["sps", "bcc", "ncc", "fn0"] and d["params"][0]["choices"] == [4, 8]
    branch = d["steps"][-1]
    assert [b["name"] for b in branch["branches"]] == ["sch", "ccch"] and branch["branches"][0]["select"] == "fs: since == 0"
    code = next(s for s in steps(d["steps"]) if s["id"] == "xcch")
    assert code["uses"] == ["fec/block/uep/gsm_xcch"] and code["does"].startswith("GSM control channels")
    assert {"from": "sch", "to": "ccch_eq", "param": "args.tsc", "value": "bcc", "may_load": []} in d["controls"]
    assert d["kinds"] == {"sch": "sch", "block": "block"}
    assert "header/link/gsm_sch" in d["definitions"] and "crc/crc10_gsm" in d["definitions"]["header/link/gsm_sch"]["uses"]
    text = c.text()
    for said in ("sample rate", "branch slots", "[ccch]", "sch -> ccch_eq.args.tsc = bcc", "Definitions used"):
        assert said in text

def test_the_page_draws_every_step_and_what_it_holds():
    c = rp.profile.chart("dvbs2/normal")
    every = list(steps(c.data["steps"]))
    assert c.data["memory"] == sum(s.get("bytes", 0) for s in every) > 2**16
    page = c.html()
    assert page.count('class="node"') == len(every) and "<svg class=\"flow nocontrols\"" in page and "of arrays as built" in page
    assert page.count('class="ctl"') and "of arrays as built" in c.text()
    assert "memory" not in rp.profile.chart("fec/block/rs/204_188").data

def test_the_graph_is_the_flow_chart_as_data():
    c = rp.profile.chart("gsm/downlink")
    g = c.graph()
    nodes = [p for p in g["parts"] if p["t"] == "node"]
    assert [n["i"] for n in nodes] == list(range(len(nodes))) and len(g["steps"]) == len(nodes)
    assert [n["id"] for n in nodes] == [s["id"] for s in g["steps"]]
    assert {"end", "edge", "frame", "text", "control"} <= {p["t"] for p in g["parts"]}
    assert all(0 <= n["x"] and n["x"] + n["w"] <= g["width"] and n["y"] + n["h"] <= g["height"] for n in nodes)
    assert any(n["branch"] for n in nodes) and any(p["t"] == "control" and p["from"] == "sch" for p in g["parts"])
    assert c.html().count('class="node"') == len(nodes) # (the exported page draws these)

def test_params_choose_the_variant():
    c = rp.profile.chart("dvbsh/ofdm", constellation="16qam")
    assert any(s["id"] == "demux" for s in steps(c.data["steps"]))
    plain = rp.profile.chart("dvbsh/ofdm")
    assert not any(s["id"] == "demux" for s in steps(plain.data["steps"]))
    assert {"step": "code interleave", "id": "demux", "when": "hierarchy == 'none' and constellation == '16qam'"} in plain.data["left_out"]
    with pytest.raises(ConfigError, match="no params"):
        rp.profile.chart("dvbsh/ofdm", constelation="16qam")

def test_tables_say_what_a_header_may_load():
    d = rp.profile.chart("dvbs2/normal").data
    names = next(c for c in d["controls"] if c["to"] == "map" and c["param"] == "name")
    assert "psk/8psk" in names["may_load"] and "table/dvbs2/modcod" in d["definitions"]

def test_any_definition_with_its_parents_and_users():
    d = rp.profile.chart("fec/block/rs/204_188").data
    assert "profile/dvbt/native" in d["named_by"]
    d = rp.profile.chart("profile/isdbt/auto").data
    assert d["parents"] == ["profile/isdbt/native"] and d["detect"]["found"][:2] == ["mode", "guard"]
    assert "profile/isdbt/auto" in rp.profile.chart("isdbt/native").data["children"]
    assert rp.profile.chart("dab/transmission").data["abstract"]
    with pytest.raises(FileNotFoundError):
        rp.profile.chart("no/such")

@pytest.mark.parametrize("name", [f"{f}/{m}" for f, modes in rp.profile.ls().items() for m in modes])
def test_every_profile_charts(name):
    c = rp.profile.chart(name)
    assert not c.data.get("error"), c.data["error"]
    assert c.data["steps"] and c.text() and c.mermaid().startswith("flowchart TD")
    assert c.html().rstrip().endswith("</html>") and json.loads(c.json())["ref"] == c.data["ref"]

def test_the_command(capsys, tmp_path):
    assert cli.main(["graph", "ble/adv"]) == 0
    assert "Steps (receive order)" in capsys.readouterr().out
    page = tmp_path / "ble.html"
    assert cli.main(["graph", "ble/adv", "--html", str(page)]) == 0 and "<h1>profile/ble/adv</h1>" in page.read_text()
    assert cli.main(["graph", "ble/adv", "--mermaid"]) == 0 and "flowchart TD" in capsys.readouterr().out
    assert cli.main(["graph", "no/such"]) == 1

def test_a_branch_is_under_the_one_its_select_reads():
    c = rp.profile.chart("p25/channel")
    split = c.data["steps"][-1]
    hung = {b["name"]: (b["under"], b["if"]) for b in split["branches"]}
    assert hung == {"nid": ("", ""), "tsbk": ("nid", "duid == 7"), "lc": ("nid", "duid == 5"), "ess": ("nid", "duid == 10"),
                    "voice": ("nid", "duid == 5 or duid == 10")}
    text = c.text()
    then = text.index("then, by what nid read")
    assert text.index("[nid]  always") < then < text.index("[tsbk]  if duid == 7")
    assert "then, by what nid read" in c.mermaid() and "then, by what nid read" in c.html()

def test_a_select_of_a_step_before_the_split_hangs_from_the_split():
    split = rp.profile.chart("dmr/burst").data["steps"][-1]
    hung = {b["name"]: (b["under"], b["if"]) for b in split["branches"]}
    assert hung["csbk"] == ("slot", "dt == 3")
    assert hung["data"][0] == "" and hung["data"][1].startswith("fs: word == ")
