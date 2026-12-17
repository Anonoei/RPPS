"""Every kind of definition declares its keys: checked at load, printed, written as JSON Schemas"""
import json

import pytest

import rpps as rp
from rpps import _config
from rpps import _definitions_doc as D
from rpps.cli import main
from rpps.errors import ConfigError, ConfigWarning

BIG = "64800"


def shipped():
    for domain in _config.domains():
        if domain == "profile":
            continue
        for key, names in _config.ls(domain).items():
            for n in names:
                ref = n if key == domain else f"{key}/{n}"
                yield domain, ref, _config.find(domain, ref)

def test_every_shipped_kind_declares_its_keys():
    missing = set()
    for domain, ref, f in shipped():
        o = _config.read(f)
        kind = o.get("type", o.get("kind"))
        if _config.definition_keys(domain, o["base"], kind) is None:
            missing.add((domain, o["base"], kind))
    assert not missing

@pytest.fixture
def crc(tmp_path, config_layer):
    """Write crc/mine from CRC-16/ARC with keys changed"""
    base = {k: v for k, v in _config.read(_config.find("crc", "crc16_arc")).items() if k != "base"}
    (tmp_path / "crc").mkdir()
    config_layer(tmp_path)
    def put(drop=(), **more):
        o = {k: v for k, v in {**base, **more}.items() if k not in drop}
        (tmp_path / "crc" / "mine.json").write_text(json.dumps(o))
    return put

def test_a_value_of_the_wrong_type_names_the_definition(crc):
    crc(width="sixteen", refin="yes")
    with pytest.raises(ConfigError, match="crc/mine: .*'width' takes a whole number, not 'sixteen'.*'refin'"):
        rp.link.load("crc/mine")

def test_a_missing_key_and_a_misspelt_one(crc, tmp_path):
    f = tmp_path / "sequence" / "mine" / "w.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"type": "word", "comment": "x", "wrod": "0x47", "bits": 8}))
    with pytest.raises(ConfigError, match="needs 'word'; is 'wrod' meant to be 'word'"):
        rp.sequence.load("mine/w")
    crc(refni=True)
    with pytest.warns(ConfigWarning, match="did you mean 'refin'"):
        rp.link.load("crc/mine")

def test_your_own_kind_declares_too(monkeypatch):
    monkeypatch.setattr(_config.current, "DEFINITION_TYPES", dict(_config.current.DEFINITION_TYPES))
    monkeypatch.setattr(_config.current, "_DOMAINS", dict(_config.current._DOMAINS))
    _config.register_domain("gain", {"gain": lambda name, obj: obj["k"]})
    _config.declare_definition("gain", {"k": "float! the gain"})
    with pytest.raises(ConfigError, match="needs 'k'"):
        _config.load_obj("gain", "x", {"base": "gain"})
    assert _config.load_obj("gain", "x", {"base": "gain", "k": 2}) == 2

def test_the_commands(capsys, tmp_path):
    assert main(["keys", "fec/block", "rs"]) == 0
    out = capsys.readouterr().out
    assert "fcr" in out and "first root" in out
    assert main(["keys"]) == 0 and "fec/block" in capsys.readouterr().out
    assert main(["keys", "fec/blok"]) == 1 and "did you mean 'fec/block'" in capsys.readouterr().err
    assert main(["schema", "fec"]) == 1 # (two folders)
    capsys.readouterr()
    assert main(["schema", "--all", str(tmp_path)]) == 0
    assert (tmp_path / "profile.schema.json").is_file() and (tmp_path / "fec-block.schema.json").is_file()
    assert "## fec/block" in D.markdown()

def test_the_schemas_hold_every_shipped_definition():
    jsonschema = pytest.importorskip("jsonschema")
    made = {}
    for domain, ref, f in shipped():
        if BIG in ref or _config._variant(f) is not None:
            continue
        base = _config.file_base(f)
        name = domain if base == domain else f"{domain}/{base}"
        v = made.setdefault(name, jsonschema.Draft7Validator(D.schema(name)))
        errors = [f"{list(e.path)}: {e.message[:200]}" for e in v.iter_errors(json.loads(f.read_text()))]
        assert not errors, (f, errors[:3])
    crc = made["crc"]
    base = {"type": "crc", "comment": "x", "width": 8, "poly": "0x07"}
    assert crc.is_valid(base) and not crc.is_valid({**base, "width": "x"}) and not crc.is_valid({**base, "widht": 8})

def test_schema_vscode_writes_the_schemas_and_a_setting_that_gives_each_file_one(tmp_path, capsys):
    """`rpps schema --vscode`: every schema into .vscode/schemas, a settings.json that applies each to its folder, no file to two"""
    import re
    work = tmp_path/".vscode"/"schemas"
    assert main(["schema", "--vscode", str(work)]) == 0
    settings = json.loads((tmp_path/".vscode"/"settings.json").read_text())["json.schemas"]
    assert all((tmp_path/e["url"][2:]).is_file() for e in settings)
    def regex(glob):
        out, i = "", 0
        while i < len(glob):
            if glob.startswith("**/", i):
                out, i = out + "(?:.*/)?", i + 3
            elif glob[i] == "*":
                out, i = out + "[^/]*", i + 1
            else:
                out, i = out + re.escape(glob[i]), i + 1
        return re.compile(out + "$")
    patterns = [([regex(m) for m in e["fileMatch"] if m[0] != "!"], [regex(m[1:]) for m in e["fileMatch"] if m[0] == "!"], e["url"])
                for e in settings]
    root = _config.PATH_CONFIG.parent
    for f in sorted(_config.PATH_CONFIG.rglob("*.json")):
        if f.parent == _config.PATH_CONFIG:
            continue
        at = f.relative_to(root).as_posix()
        hits = [u for yes, no, u in patterns if any(r.match(at) for r in yes) and not any(r.match(at) for r in no)]
        assert len(hits) == 1, (f, hits)
    main(["schema", "--vscode", str(tmp_path/"other")])
    assert '"json.schemas"' in capsys.readouterr().out
