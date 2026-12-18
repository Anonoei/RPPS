"""The Profiles view: what profiles there are, and what a definition of them does (rpps.ui.profiles)"""
import asyncio
import json

import pytest

from rpps import _config
from rpps.ui import profiles
from rpps.ui.workbench import profiles as names


def test_every_profile_is_listed_with_a_link_the_tree_can_place():
    said = profiles.listing()
    assert [p["name"] for p in said["profiles"]] == names()
    for p in said["profiles"]:
        assert "error" not in p, p
        for field, values in p["link"].items():
            if field != "pairs":
                assert set(values) <= set(said["link"][field]["values"]), p
        assert set(p["tags"]) <= set(said["tags"]), p
    json.dumps(said, allow_nan=False)

def test_a_profile_is_its_chart_and_its_file():
    said = profiles.shown("profile/adsb/mode_s")
    d = said["chart"]
    assert d["ref"] == "profile/adsb/mode_s" and d["link"]["access"] == ["random"]
    assert [s["id"] for s in d["steps"]][:3] == ["am", "shape", "preamble"]
    assert said["source"] == _config.find("profile", "adsb/mode_s").read_text(encoding="utf-8")

def test_a_profile_comes_with_its_graph_and_a_definition_without():
    said = profiles.shown("profile/p25/channel")
    g = said["graph"]
    nodes = [p for p in g["parts"] if p["t"] == "node"]
    assert nodes and "steps" not in g and g["width"] > 0 and any(n["branch"] for n in nodes)
    json.dumps(said, allow_nan=False)
    assert profiles.shown("crc/crc32_ieee")["graph"] is None

def test_a_definition_a_profile_uses():
    used = profiles.shown("profile/adsb/mode_s")["chart"]["uses"]
    word = next(r for r in used if r.startswith("sequence/"))
    said = profiles.shown(word)
    assert said["chart"]["ref"] == word and said["source"]

def test_a_branch_says_which_step_its_condition_reads():
    """What the page hangs a branch under the one that selects it by"""
    split = next(s for s in profiles.shown("profile/p25/channel")["chart"]["steps"] if s["category"] == "branch")
    by = {b["name"]: b for b in split["branches"]}
    assert by["nid"]["when"] == [] and by["nid"]["items"] == [[0, 64]]
    assert by["tsbk"]["when"] == [[{"step": "nid", "when": "duid == 7"}]]
    assert (by["tsbk"]["under"], by["tsbk"]["if"], by["nid"]["under"]) == ("nid", "duid == 7", "")

@pytest.mark.parametrize("ref", ["", "..", "../etc/passwd", "profile/../../pyproject", "/etc/passwd", "profile//adsb",
                                 "profile/adsb/..", "profile\\adsb", "profile/no/such"])
def test_what_is_no_definitions_name_is_refused(ref):
    with pytest.raises(ValueError):
        profiles.shown(ref)

def test_no_path_of_the_servers_is_said(tmp_path):
    (tmp_path/"profile"/"mine").mkdir(parents=True)
    (tmp_path/"profile"/"mine"/"one.json").write_text(json.dumps({"extends": "adsb/mode_s", "comment": "mine"}))
    _config.add_config_path(tmp_path)
    try:
        said = profiles.shown("profile/mine/one")
    finally:
        _config.remove_config_path(tmp_path)
    assert str(tmp_path) not in json.dumps(said)

def test_the_socket_answers(tmp_path):
    pytest.importorskip("websockets")
    from websockets.asyncio.client import connect

    from rpps.ui.server import Server
    async def read(ws, kind):
        async with asyncio.timeout(30):
            while (msg := json.loads(await ws.recv())).get("view") != "profiles" or msg["type"] != kind:
                pass
        return msg
    async def run():
        async with Server(port=0, work=tmp_path) as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws") as ws:
                await ws.send(json.dumps({"type": "profiles"}))
                assert len((await read(ws, "profiles"))["profiles"]) > 100
                await ws.send(json.dumps({"type": "definition", "ref": "profile/adsb/mode_s"}))
                assert (await read(ws, "definition"))["chart"]["standard"]
                await ws.send(json.dumps({"type": "definition", "ref": "profile/no/such"}))
                assert "no such" in (await read(ws, "error"))["text"]
    asyncio.run(run())

def test_the_sources_of_a_profile_are_its_files_and_where_each_key_is_from():
    uses = list(profiles.shown("profile/dvbs2/mpe")["chart"]["definitions"])
    said = profiles.sources("profile/dvbs2/mpe", uses)
    files = said["files"]
    assert [f["ref"] for f in files[:4]] == ["profile/dvbs2/mpe", "profile/dvbs2/sections", "profile/dvbs2/ts", "profile/dvbs2/normal"]
    assert [f["role"] for f in files[:4]] == ["this", "extends", "extends", "extends"] and {f["role"] for f in files[4:]} == {"uses"}
    assert [f["ref"] for f in files[4:]] == uses and all(f["text"] and f["resolved"] and not f["cut"] for f in files)
    origin = files[0]["origin"] # (what mpe has itself is its own, the rest is from what it extends)
    assert origin["steps"] == "profile/dvbs2/mpe" and origin["link"] == "profile/dvbs2/normal"
    assert files[0]["file"].endswith("dvbs2/mpe.json") and not files[0]["file"].startswith("/")
    json.dumps(said, allow_nan=False)

def test_sources_are_cut_where_the_limit_is_and_a_bad_reference_is_refused(monkeypatch):
    from rpps.ui import settings
    monkeypatch.setattr(settings.profiles, "SOURCE_BYTES", 300)
    files = profiles.sources("profile/dvbs2/mpe", ["table/dvbs2/modcod"])["files"]
    assert files[-1]["cut"] and sum(len(f["text"]) + len(f["resolved"]) for f in files) <= 300
    with pytest.raises(ValueError):
        profiles.sources("profile/dvbs2/mpe", ["../../etc/passwd"])
    with pytest.raises(ValueError):
        profiles.sources("profile/dvbs2/mpe", "crc/crc16_x25")

def test_the_other_definitions_are_listed_and_open():
    refs = profiles.definitions()["refs"]
    assert "crc/crc16_x25" in refs and not any(r.startswith("profile/") for r in refs)

@pytest.mark.parametrize("ref, show", [("constellation/psk/qpsk", "parts"), ("sequence/word/p25_fs", "word"),
                                       ("header/link/p25_nid", "parts"), ("crc/crc16_x25", "parts"), ("header/link/aero_su", "parts")])
def test_what_is_easier_seen_than_read_has_a_preview(ref, show):
    preview = profiles.shown(ref)["preview"]
    assert (preview and preview["show"]) == show
    json.dumps(preview, allow_nan=False)

def test_a_profile_is_tried_on_what_it_transmits():
    said = profiles.tried("profile/ais/vhf")
    assert said["first_empty"] is None and said["rows"][-1]["id"] == "frame" and said["messages"]["frame"][1] > 0

def test_only_a_profile_is_tried():
    with pytest.raises(ValueError, match="only a profile"):
        profiles.tried("crc/crc16_x25")

def test_a_signal_is_told_what_it_may_be_and_why_not_the_rest():
    said = profiles.near({"baud": 9600, "bw": 10e3, "cf": 161.975e6})
    assert "ais/vhf" in said["fits"]
    said = profiles.near({"baud": 4800, "bw": 10e3, "cf": 161.975e6})
    assert "rate" in dict(said["near"])["ais/vhf"]

def test_a_profile_of_your_own_from_one_there_is(tmp_path):
    try:
        assert profiles.created("profile/ais/vhf", "mine/boats", tmp_path) == {"name": "mine/boats"}
        assert "mine/boats" in names()
        assert profiles.shown("profile/mine/boats")["chart"]["parents"] == ["profile/ais/vhf"]
        with pytest.raises(ValueError, match="there already"):
            profiles.created("profile/ais/vhf", "mine/boats", tmp_path)
    finally:
        _config.remove_config_path(tmp_path)

@pytest.mark.parametrize("name", ["", "one", "../x", "a/b/c", "a/.."])
def test_a_name_that_is_not_family_mode_makes_nothing(tmp_path, name):
    with pytest.raises(ValueError, match="family/mode"):
        profiles.created("profile/ais/vhf", name, tmp_path)
    assert not list(tmp_path.iterdir())

def test_a_message_of_no_profile_has_no_fields():
    assert profiles.laid_out({"profile": "../nope", "kind": "x", "payload": "ff", "bits": 8})["fields"] == []

def test_a_profile_is_tried_on_data_of_your_own():
    said = profiles.tried("profile/ais/vhf", {"kind": "hex", "text": "de ad be ef " * 5 + "01", "frames": "2", "noise": "none"})
    assert said["sent"] == "deadbeef" * 5 + "01" and said["messages"]["frame"] == [2, 2]
    assert all(m["payload"] == said["sent"] for m in said["shown"]["frame"])

@pytest.mark.parametrize("msg, why", [({"kind": "hex", "text": "xyz"}, "hex"), ({"frames": "0"}, "frames"),
                                      ({"noise": "loud"}, "noise is one of"), ({"fields": [1]}, "header fields")])
def test_what_cannot_be_sent_is_said_before_anything_runs(msg, why):
    with pytest.raises(ValueError, match=why):
        profiles.tried("profile/ais/vhf", msg)
