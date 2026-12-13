import json
import os
import pytest
import rpps as rp
from rpps import _config
from rpps.errors import ConfigError

BIG = ("dvbs2_64800",) # Large definitions: only checked for a header, not built

def refs(domain):
    """(category, reference) of every definition of a domain"""
    for key, names in _config.ls(domain).items():
        cat, _, group = key.partition("/")
        for n in names:
            if domain == "profile": # profiles are grouped by family, no category folder
                yield None, f"{key}/{n}"
            else:
                yield cat, f"{group}/{n}" if group else n

def test_the_folder_says_the_base():
    for f in _config.PATH_CONFIG.glob("*/**/*.json"): # Definitions are in a resource folder; config/tags.json is the tag list
        assert "base" not in json.loads(f.read_text()), f
        domain = f.relative_to(_config.PATH_CONFIG).parts[0]
        assert _config.file_base(f) in _config.current._DOMAINS[domain].loaders, f
    assert _config.file_base(_config.find("fec", "rs/204_188", "block")) == "block"
    assert _config.file_base(_config.find("plan", "dvbrcs2/forward", "builder")) == "builder"
    assert _config.file_base(_config.find("plan", "demo/mftdma")) == "plan"
    assert _config.file_base(_config.find("profile", "dvbs2/normal")) == "profile"
    assert _config.base_of("filter", ("iir", "sos", "x")) == "iir"
    with pytest.raises(ConfigError, match="one of the folders"):
        _config.base_of("fec", ("ldpc", "x")) # fec has no loader of its own name: block/ or conv/

def test_a_file_that_says_its_base_is_refused(tmp_path, config_layer):
    d = tmp_path / "crc"
    d.mkdir()
    (d / "said.json").write_text(json.dumps({"base": "crc", "type": "crc", "comment": "x", "width": 8, "poly": "0x07",
                                             "init": "0x00", "refin": False, "refout": False, "xorout": "0x00"}))
    config_layer(tmp_path)
    with pytest.raises(ConfigError, match="folder the file is in"):
        rp.link.load("crc/said")

def test_save_leaves_base_to_the_folder(tmp_path, config_layer):
    obj = {"base": "constellation", "comment": "two points", "points": [[1, 0], [-1, 0]]}
    f = _config.save("constellation", "constellation", "mine/two", obj, dest=tmp_path)
    assert f == tmp_path / "constellation" / "mine" / "two.json" and "base" not in json.loads(f.read_text())
    with pytest.raises(ConfigError, match="not in a config folder"):
        _config.expand(f) # (outside every layer, nothing says it is a constellation)
    config_layer(tmp_path)
    assert _config.expand(f)["base"] == "constellation"
    assert len(rp.symbol.load("mine/two").points) == 2
    f = _config.save("filter", "fir", "taps/x0.5", {"base": "fir", "type": "taps", "taps": [1]}, dest=tmp_path)
    assert f.name == "x0.5.json"
    with pytest.raises(ConfigError, match="folder says 'fir'"):
        _config.save("filter", "fir", "taps/y", {"base": "iir", "type": "taps"}, dest=tmp_path)

def test_refs_unique():
    for domain in _config.domains():
        seen = {}
        for cat, ref in refs(domain):
            file = _config.find(domain, ref, cat)
            assert file is not None and file not in seen.values(), (domain, ref)
            seen[(cat, ref)] = file

def test_no_aliases():
    """Other names for a definition are gone: its tags say which standards use it"""
    for f in _config.PATH_CONFIG.glob("*/**/*.json"):
        assert "aliases" not in json.loads(f.read_text()), f

def test_every_file_loads():
    for domain in _config.domains():
        for cat, ref in refs(domain):
            if not any(b in ref for b in BIG):
                _config.load(domain, ref, cat, example=True)

def test_bare_names():
    assert _config.find("fec", "204_188", "block") == _config.find("fec", "rs/204_188", "block")
    assert _config.find("scramble", "dvb_energy") == _config.find("scramble", "additive/dvb_energy")
    with pytest.raises(ConfigError, match="ambiguous"):
        _config.find("fec", "1_2", "conv")

def test_tags_say_which_standard():
    assert "crc24_mode_s" in _config.tagged("adsb")["crc"]
    assert "conv/k7_171_133/3_4" in _config.tagged("dvb-s")["fec"] and "conv/k7_133_171/1_2" in _config.tagged("iess-308")["fec"]
    dvbs2 = _config.tagged("dvb-s2")
    assert {"constellation", "fec", "interleave", "header", "table", "profile"} <= set(dvbs2)
    assert "apsk/dvbs2_16apsk" in dvbs2["constellation"]
    assert _config.find("fec", "rs.204_188", "block") is None # no family.name guess

def test_a_loaded_code_is_named_by_its_ref():
    assert type(rp.code.load("block/rs/204_188")).__name__ == "rs/204_188"
    assert type(rp.code.load("block/204_188")).__name__ == "rs/204_188"
    assert rp.code.load("conv/k7_171_133/3_4").name != rp.code.load("conv/k7_171_133/1_2").name

def test_user_layer(tmp_path, config_layer):
    (tmp_path / "crc").mkdir(parents=True)
    (tmp_path / "fec" / "block" / "rs").mkdir(parents=True)
    arc = json.dumps({k: v for k, v in _config.read(_config.find("crc", "crc16_arc")).items() if k != "base"})
    (tmp_path / "crc" / "mycrc.json").write_text(arc)
    (tmp_path / "crc" / "crc16_arc.json").write_text(arc.replace("CRC-16/ARC", "mine"))
    rs = json.dumps({k: v for k, v in _config.read(_config.find("fec", "rs/204_188", "block")).items() if k != "base"})
    (tmp_path / "fec" / "block" / "rs" / "255_223.json").write_text(rs.replace("204", "255").replace("188", "223"))
    config_layer(tmp_path)
    assert "mycrc" in rp.link.ls()["crc"]
    assert _config.find("crc", "crc16_arc").parent == tmp_path / "crc"
    rp.link.load("crc/mycrc")
    assert "rs/255_223" in rp.code.names("block")
    assert "rs/204_188" in rp.code.names("block")

# ---- Choices and "when"
VARIANT = {"params": {"modulation": {"default": "qpsk", "choices": {"qpsk": {"shape": "QPSK", "bits": 2},
                                                                    "16qam": {"shape": "16QAM", "bits": 4}}},
                      "rolloff": {"default": 0.35, "choices": {"0.2": {"pulse": "rrc/0p20"}, "0.35": {"pulse": "rrc/0p35"}}},
                      "m": {"default": 2, "choices": [2, 4]}},
           "steps": [{"pulse": {"param": "rolloff.pulse"}},
                     {"agc": True, "when": "modulation == '16qam'"},
                     {"shape": {"param": "modulation.shape"}, "n": {"expr": "modulation.bits*m"}}],
           "bw": {"expr": "(1 + rolloff)*10"}}

def test_choice_bundles_fill_their_fields():
    out = _config.resolve(VARIANT)
    assert out["steps"] == [{"pulse": "rrc/0p35"}, {"shape": "QPSK", "n": 4}] and out["bw"] == pytest.approx(13.5)
    out = _config.resolve(VARIANT, {"modulation": "16qam", "rolloff": 0.2, "m": 4})
    assert out["steps"] == [{"pulse": "rrc/0p20"}, {"agc": True}, {"shape": "16QAM", "n": 16}]
    assert _config.declared(out) == {"modulation": "16qam", "rolloff": 0.2, "m": 4}

def test_a_value_not_a_choice_is_an_error():
    for bad in ({"modulation": "8psk"}, {"rolloff": 0.5}, {"m": 3}):
        with pytest.raises(ConfigError, match="not one of its choices"):
            _config.resolve(VARIANT, bad)
    with pytest.raises(ConfigError, match="not a choice's field"):
        _config.resolve({**VARIANT, "x": {"expr": "modulation.nope"}})
    with pytest.raises(ConfigError, match="not a parameter or a choice's field"):
        _config.resolve({**VARIANT, "x": {"param": "modulation.nope"}})

def test_when_without_params():
    obj = {"steps": [{"a": 1, "when": "1 > 2"}, {"b": 2, "when": "'x' == 'x'"}]}
    assert _config.resolve(obj)["steps"] == [{"b": 2}]

def test_a_child_narrows_the_choices():
    child = _config.merge(VARIANT, {"params": {"modulation": {"choices": {"qpsk": {"shape": "QPSK", "bits": 2}}}}})
    with pytest.raises(ConfigError, match="not one of its choices"):
        _config.resolve(child, {"modulation": "16qam"})

def test_param_types_and_ranges():
    obj = {"params": {"sps": {"default": 4, "type": "int", "min": 2, "max": 64}, "beta": {"default": 0.35, "type": "float"},
                      "name": {"default": "x", "type": "str"}}, "v": {"param": "sps"}}
    assert _config.resolve(obj, {"beta": 1})["v"] == 4 # an int is a float
    for bad, msg in (({"sps": "fast"}, "not an int"), ({"sps": 4.0}, "not an int"), ({"sps": True}, "not an int"),
                     ({"sps": 1}, "below its minimum"), ({"sps": 65}, "above its maximum"), ({"name": 3}, "not a str")):
        with pytest.raises(ConfigError, match=msg):
            _config.resolve(obj, bad)
    with pytest.raises(ConfigError, match="type is one of"):
        _config.resolve({"params": {"a": {"default": 1, "type": "integer"}}})

def test_expression_functions():
    v = {"n": 10, "k": 3}
    assert _config.evaluate("ceil(n/k)", v) == 4 and _config.evaluate("floor(n/k)", v) == 3
    assert _config.evaluate("round(n/4)", v) == 2 and _config.evaluate("log2(8)", v) == 3
    with pytest.raises(ConfigError):
        _config.evaluate("open('x')", v)

def test_expression_row_of_a_table_by_key():
    """row() is a table's row by its key (the key left out): LTE's TBS of I_TBS 6 over N_PRB 1, 2, ..., 110"""
    r = _config.evaluate("row('lte/tbs', 6)", {})
    assert len(r) == 110 and r[:3] == [88, 176, 256] and r[-1] == 11448
    assert _config.evaluate("row('lte/tbs', 26)[49]", {}) == 36696 # (I_TBS 26 over 50 RB: 36.213's table)
    with pytest.raises(_config.ConfigError):
        _config.evaluate("row('lte/tbs', 99)", {})

def test_expression_polynomial_helpers():
    """gf2mod is the remainder over GF(2) (x^5 by x^3 + x + 1), bitrev reverses the low n bits"""
    assert _config.evaluate("gf2mod(0b100000, 0b1011)", {}) == 0b111 # x^5 mod (x^3 + x + 1) = x^2 + x + 1
    assert _config.evaluate("gf2mod(0b1011, 0b1011)", {}) == 0 and _config.evaluate("gf2mod(5, 0b1011)", {}) == 5
    assert _config.evaluate("bitrev(0b0011, 4)", {}) == 0b1100 and _config.evaluate("bitrev(1, 8)", {}) == 128

@pytest.mark.parametrize("family", sorted(rp.profile.ls()))
def test_every_variant_of_every_profile_loads(family):
    """Each combination of a shipped profile's choices loads and builds its receiver, with no key nothing reads
    (rp.profile.check)"""
    for mode in rp.profile.ls()[family]:
        r = rp.profile.check(f"{family}/{mode}")
        assert r.ok and not r.warnings, r.text()

def test_format_is_stable_and_fits():
    for f in _config.PATH_CONFIG.rglob("*.json"):
        obj = json.loads(f.read_text())
        text = _config.format_json(obj) + "\n"
        assert text == f.read_text(), f"{f}: run python -m rpps fmt"
        assert _config.format_json(json.loads(text)) + "\n" == text, f
    obj = {"base": "x", "steps": [{"sync": "timing"}, {"wave": "shape", "sps": {"param": "sps"}}],
           "rows": [[1, 2], [3, 4]], "taps": list(range(100))}
    text = _config.format_json(obj)
    assert '  "steps": [{"sync": "timing"}, {"wave": "shape", "sps": {"param": "sps"}}],' in text
    assert '    [1, 2],\n    [3, 4]\n' in text # rows: one a line
    assert f'  "taps": {json.dumps(list(range(100)))}' in text # numbers: one line, however long

def test_format_puts_each_choice_on_its_own_line():
    wide = {f"field{i}": 1000 + i for i in range(10)}
    obj = {"params": {"m": {"default": "a", "choices": {"a": {"x": 1}, "b": {"x": 2}}},
                      "w": {"default": "a", "choices": {"a": wide}}, "n": {"default": 1, "choices": [1, 2]}}}
    text = _config.format_json(obj)
    assert '"choices": {\n        "a": {"x": 1},\n        "b": {"x": 2}\n      }' in text
    assert f'        "a": {json.dumps(wide)}\n' in text # however long, as a table's rows
    assert '"n": {"default": 1, "choices": [1, 2]}' in text # a list stays as it was
    assert json.loads(text) == obj

def test_comment_lines():
    long = "One clause about a thing; " * 12 + "the end"
    text = _config.format_json({"base": "x", "comment": long, "params": {"a": {"default": 1, "comment": long.upper()}}})
    obj = json.loads(text)
    assert isinstance(obj["comment"], list) and all(len(json.dumps(s)) <= _config.WIDTH for s in obj["comment"])
    assert obj["comment"][0].endswith(";") # cut where a clause ends
    assert _config.join_comments(obj) == {"base": "x", "comment": long,
                                          "params": {"a": {"default": 1, "comment": long.upper()}}}
    assert json.loads(_config.format_json({"comment": ["short", "one"]}))["comment"] == "short one" # fits: a string
    with pytest.raises(ConfigError, match="list of strings"):
        _config.join_comments({"comment": ["a", 1]})

def test_a_comment_list_loads_as_one_string(tmp_path, config_layer):
    d = tmp_path / "sequence" / "word"
    d.mkdir(parents=True)
    (d / "w.json").write_text(json.dumps({"type": "word", "comment": ["The word,", "MSB first"],
                                          "word": "0xF3A2", "bits": 16, "order": "msb"}))
    config_layer(tmp_path)
    assert _config.expand(d / "w.json")["comment"] == "The word, MSB first"

def test_loading_again_sees_a_changed_file(tmp_path, monkeypatch):
    """Loads are kept (resolved definitions, resource maps): a file changed or added is read again, and what one load
    gives can be changed without changing the next"""
    monkeypatch.setattr(_config.current, "_EXTRA", [tmp_path])
    file = tmp_path / "ofdm" / "mine.json"
    file.parent.mkdir()
    file.write_text(json.dumps({"params": {"cp": 4}, "n_fft": 16, "cp": {"param": "cp"}, "carriers": [-2, -1, 1, 2]}))
    first = rp.symbol.load_map("mine")
    assert rp.symbol.load_map("mine") is first and rp.symbol.load_map("mine", cp=2).cp == 2
    got = _config.resolve_file(file)
    got["carriers"].append(3)
    assert _config.resolve_file(file)["carriers"] == [-2, -1, 1, 2]
    file.write_text(json.dumps({"n_fft": 32, "cp": 8, "carriers": [-2, -1, 1, 2]}))
    os.utime(file, ns=(1, 1))
    assert rp.symbol.load_map("mine").n_fft == 32 and _config.resolve_file(file)["n_fft"] == 32

def test_define_and_use():
    """"define": values written once, put where "$use" says: merged into objects, spliced into lists, "{x}" filled"""
    obj = {"define": {"grid": {"map": "m", "args": {"$use": "args"}}, "args": {"cp": {"param": "cp"}},
                      "layer": [{"symbol": "carriers", "id": "cells_{x}", "$use": "grid"}, {"code": "conv", "id": "conv_{x}", "from": "{n}"}],
                      "drive{x}": {"unused": 0}, "drive": {"conv_{x}": {"on": {"calc": "{x}_mod == 0"}}}},
           "params": {"cp": 4},
           "steps": [{"$use": "grid", "wave": "ofdm", "args": None},
                     {"$use": "layer", "$with": {"x": "a", "n": 3}},
                     {"$use": "layer", "$with": {"x": "b", "n": [1]}, "when": "cp > 2"}],
           "controls": {"$use": [{"$use": "drive", "$with": {"x": "a"}}, {"$use": "drive", "$with": {"x": "b"}}]}}
    out = _config.resolve(obj)
    assert "define" not in out and out["steps"][0] == {"map": "m", "wave": "ofdm"}
    assert out["steps"][1] == {"symbol": "carriers", "id": "cells_a", "map": "m", "args": {"cp": 4}}
    assert [s.get("from") for s in out["steps"]] == [None, None, 3, None, [1]]
    assert list(out["controls"]) == ["conv_a", "conv_b"] and out["controls"]["conv_b"]["on"] == {"calc": "b_mod == 0"}
    assert [s["id"] for s in _config.resolve(obj, {"cp": 1})["steps"][1:]] == ["cells_a", "conv_a"]
    for bad, msg in (({"steps": [{"$use": "none"}]}, "not under"), ({"define": {"a": [{"$use": "a"}]}, "x": [{"$use": "a"}]}, "itself"),
                     ({"define": {"a": 1}, "x": {"$use": "a", "k": 2}}, "only objects")):
        with pytest.raises(ConfigError, match=msg):
            _config.resolve({"define": {}, **bad})

def test_children_use_and_replace_a_parents_define(tmp_path, monkeypatch):
    monkeypatch.setattr(_config.current, "_EXTRA", [tmp_path])
    d = tmp_path / "profile" / "mine"
    d.mkdir(parents=True)
    (d / "base.json").write_text(json.dumps({"define": {"low": {"signal": "lowpass", "cutoff": 1.0}}, "steps": [{"$use": "low", "id": "one"}]}))
    (d / "more.json").write_text(json.dumps({"extends": "base", "steps": {"+end": [{"$use": "low", "id": "two", "cutoff": 2.0}]}}))
    got = _config.read(_config.find("profile", "mine/more"))["steps"]
    assert [(s["id"], s["cutoff"]) for s in got] == [("one", 1.0), ("two", 2.0)]

def test_every_definition_says_what_it_is():
    """A shipped definition has a comment (a system its title), and one a standard uses (its tags) a reference, its own
    or a parent's; a row of a parent's "variants" is described by the parent, a made-up one ("example") by itself"""
    silent, unreferenced = [], []
    for d in sorted(p for p in _config.PATH_CONFIG.iterdir() if p.is_dir()):
        for f in _config._files(d):
            if _config._variant(f) is not None:
                continue
            chain = [_config.read_raw(f)]
            at = f
            while "extends" in chain[-1]:
                at = _config._parent(at, chain[-1]["extends"])
                chain.append(_config.read_raw(at))
            name = f.relative_to(_config.PATH_CONFIG).as_posix()
            if not (chain[0].get("comment") or chain[0].get("title")):
                silent.append(name)
            tags = _config.file_tags(f)
            if tags and _config.EXAMPLE not in tags and not any(c.get("ref") for c in chain):
                unreferenced.append(name)
    assert not silent and not unreferenced, (silent, unreferenced)


def test_expressions_take_a_tables_column_and_the_least_value_not_below_a_number():
    sizes = _config.evaluate("column('nr/tbs', 'tbs')", {})
    assert sizes[:3] == [24, 32, 40] and sizes == sorted(sizes)
    assert _config.evaluate("atleast(column('nr/tbs', 'tbs'), 201)", {}) == 208
    assert _config.evaluate("atleast([4, 8, 16], 8)", {}) == 8
