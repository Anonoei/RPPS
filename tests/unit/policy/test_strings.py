"""rpps._strings: the catalogs match the code that reads them, and user-facing strings stay in them"""
import ast
import runpy

import pytest

from rpps import _strings
from support.paths import ROOT

TOOL = runpy.run_path(str(ROOT / "tools" / "strings.py"), run_name="strings_tool")
SRC = ROOT / "src" / "rpps"
FILES = list(TOOL["files"]([]))


def calls(tree):
    """(line, key, names of the values) of a module's `_s.key(...)` calls"""
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and \
                n.func.value.id == "_s":
            yield n.lineno, n.func.attr, {kw.arg for kw in n.keywords}


def test_calls_and_catalogs_agree():
    common = TOOL["load"]("common")
    bad, used = [], {}
    for path in FILES:
        source = path.read_text()
        if "_strings.of(__name__)" not in source:
            continue
        area = TOOL["area_of"](path)
        catalog = {**common, **TOOL["load"](area)}
        for line, key, given in calls(ast.parse(source)):
            where = f"{path.relative_to(ROOT)}:{line}"
            if key not in catalog:
                bad.append(f"{where}: no string {key!r} in {area} or common")
            elif _strings.fields(catalog[key]) != given:
                bad.append(f"{where}: {key!r} takes {sorted(_strings.fields(catalog[key]))}, given {sorted(given)}")
            used.setdefault(area, set()).add(key)
    for f in sorted(TOOL["CATALOGS"].glob("*.py")):
        area = f.stem
        if area == "__init__":
            continue
        read = set().union(*used.values()) if area == "common" else used.get(area, set())
        bad += [f"{f.relative_to(ROOT)}: {k!r} is read by nothing" for k in sorted(set(TOOL["load"](area)) - read)]
    assert not bad, "\n".join(bad)


def test_a_string_is_in_one_place():
    """What a package's catalog says is not in `common` as well, nor twice in it"""
    common = TOOL["load"]("common")
    bad = []
    for f in sorted(TOOL["CATALOGS"].glob("*.py")):
        held = TOOL["load"](f.stem)
        seen = {} if f.stem == "common" else {v: f"common.{k}" for k, v in common.items()}
        if f.stem != "common":
            bad += [f"{f.stem}.{k} hides common.{k}: give it another name" for k in sorted(set(held) & set(common))]
        for k, v in held.items():
            if v in seen:
                bad.append(f"{f.stem}.{k} is {seen[v]}: {v!r}")
            seen[v] = f"{f.stem}.{k}"
    assert not bad, "\n".join(bad)


def test_no_user_facing_strings_in_the_code():
    bad = [f"{p.relative_to(ROOT)}:{f.node.lineno}: {f.kind}" for p in FILES for f in TOOL["find"](ast.parse(p.read_text()))
           if TOOL["template"](f.node) is not None]
    assert not bad, "move these to the module's catalog (python tools/strings.py move <file>):\n" + "\n".join(bad)


@pytest.mark.parametrize("locale", [x for x in _strings.locales() if x != "en"])
def test_a_translation_takes_what_the_english_does(locale):
    for path in (_strings.ROOT / locale).glob("[!_]*.py"):
        area = path.stem
        en = _strings.catalog(area)
        for key, text in _strings.catalog(area, locale).items():
            assert key in en, f"{locale}/{area}: {key!r} is not a string"
            assert _strings.fields(text) == _strings.fields(en[key]), f"{locale}/{area}: {key!r}"


@pytest.mark.parametrize("template,values,said", [
    ("{name}: not {value!r}", {"name": "a", "value": "b"}, "a: not 'b'"),
    ("{rate:.1f} kHz, {{braces}}", {"rate": 2.345}, "2.3 kHz, {braces}"),
    ("{n} {n:plural(frame|frames)}", {"n": 1}, "1 frame"),
    ("{n} {n:plural(frame|frames)}", {"n": 3}, "3 frames"),
    ("one of {names:or}", {"names": ["a", "b", "c"]}, "one of a, b or c"),
    ("{names:list}", {"names": ["a", "b"]}, "a and b"),
    ("{names:list}", {"names": ["a"]}, "a"),
    ("{x:choices}", {"x": ("msb", "lsb")}, '"msb" or "lsb"'),
    ("{x:choices}", {"x": [1, 2, 4]}, "1, 2 or 4"),
    ("{x:names}", {"x": ["order", "width"]}, '"order", "width"'),
])
def test_templates(template, values, said):
    assert _strings.render(template, values) == said


def test_a_field_is_a_name_alone():
    with pytest.raises(KeyError):
        _strings.render("{x.__class__}", {"x": 1})


def test_a_locale_falls_back_by_key(monkeypatch):
    held = {("en", "m"): {"a": "one {x}", "b": "two"}, ("en", "common"): {"c": "three"},
            ("xx", "m"): {"a": "eins {x}"}, ("xx", "common"): {}}
    monkeypatch.setattr(_strings, "_loaded", held)
    monkeypatch.setattr(_strings, "_locale", "xx")
    s = _strings.Strings("m")
    assert (s.a(x=1), s.b(), s.c()) == ("eins 1", "two", "three")
    with pytest.raises(KeyError):
        s.d()
    with pytest.raises(ValueError):
        _strings.use("nowhere")
