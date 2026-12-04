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
    tests, accuracy, speed = CHECK["plan"](["src/rpps/analysis/spectrum/boxes/finder.py"])
    assert tests == [f"tests/unit/analysis/{p}" for p in ("identify", "signal_profile", "spectrum")]
    assert "ident" in accuracy and not speed
    assert CHECK["plan"](["src/rpps/_config/paths.py", "src/rpps/sync/costas.py"])[0] == ["tests/unit"]
