"""tools/check.py: what it picks for a change"""
import runpy

from support.paths import ROOT

CHECK = runpy.run_path(str(ROOT / "tools" / "check.py"))


def test_every_package_has_tests_to_run():
    for p in sorted((ROOT / "src" / "rpps").iterdir()):
        if (p / "__init__.py").exists():
            tests, _, _ = CHECK["plan"]([f"src/rpps/{p.name}/__init__.py"])
            assert tests and all((ROOT / t).exists() for t in tests), p.name


def test_every_analysis_part_has_a_row():
    parts = {p.name for p in (ROOT / "src" / "rpps" / "analysis").iterdir() if (p / "__init__.py").exists()}
    assert parts == set(CHECK["ANALYSIS"])
    assert all((ROOT / "tests" / "unit" / "analysis" / f).is_dir() for row in CHECK["ANALYSIS"].values() for f in row)


def test_a_change_picks_its_own():
    tests, accuracy, speed = CHECK["plan"](["src/rpps/analysis/survey/finder.py"])
    assert tests == [f"tests/unit/analysis/{p}" for p in ("identify", "spectrum")]
    assert "ident" in accuracy and not speed
    assert CHECK["plan"](["src/rpps/_config/paths.py", "src/rpps/sync/costas.py"])[0] == ["tests/unit"]


def test_narrow_follows_a_definition_to_its_profiles_tests():
    path = "config/plan/builder/tetra/uplink.json"
    texts = {path: "{}", "config/profile/tetra/uplink.json": '{"plan": "tetra/uplink"}',
             "config/profile/aprs/afsk1200.json": "{}", "config/sequence/other.json": "{}"}
    tests = {"tests/unit/a/test_a.py": 'load("tetra/uplink")', "tests/unit/a/test_b.py": "load('aprs/afsk1200')"}
    assert CHECK["profiles_using"](path, texts) == ["tetra/uplink"]
    assert CHECK["narrowed"](path, texts, tests) == ["tests/unit/a/test_a.py"]
    assert CHECK["narrowed"]("config/sequence/other.json", texts, tests) is None
