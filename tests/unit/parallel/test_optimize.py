"""`rpps optimize`: what is saved is applied once, only on the machine it was measured on, and can be removed"""
import pytest

from rpps import _optimize, _optimized, cli
from rpps.parallel import settings

KEY = "rpps.parallel.settings.runner.BLOCK"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPPS_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("RPPS_OPTIMIZE", raising=False)
    monkeypatch.setattr(settings.runner, "BLOCK", settings.runner.BLOCK)
    _optimized.clear()
    yield tmp_path
    _optimized.clear()


def saved():
    return {"adapter": None, "settings": {KEY: 12345}, "defaults": {KEY: settings.runner.BLOCK}}


def test_saved_values_apply_and_clear(home, capsys):
    default = settings.runner.BLOCK
    assert _optimized.apply() is None and settings.runner.BLOCK == default
    _optimized.save(saved())
    assert _optimized.apply() and settings.runner.BLOCK == 12345
    assert cli.main(["optimize", "status"]) == 0 and "12345" in capsys.readouterr().out
    assert cli.main(["optimize", "clear"]) == 0
    assert cli.main(["optimize", "status"]) == 1


def test_off_another_machine_or_a_value_the_program_set(home, monkeypatch):
    default = settings.runner.BLOCK
    _optimized.save(saved())
    monkeypatch.setenv("RPPS_OPTIMIZE", "off")
    assert _optimized.apply() is None and settings.runner.BLOCK == default
    monkeypatch.delenv("RPPS_OPTIMIZE")
    _optimized.save(saved())
    settings.runner.BLOCK = 999 # (the program's own)
    assert _optimized.apply() and settings.runner.BLOCK == 999
    _optimized.save(saved())
    monkeypatch.setattr(_optimized, "machine", lambda: {"node": "another"})
    assert _optimized.load() is None


def test_crossover():
    assert _optimize.crossover((1, 2, 3, 4), (1, 1, 3, 4), (2, 2, 1, 1)) == 3
    assert _optimize.crossover((1, 2), (1, 1), (2, 2)) == _optimize.NEVER
    assert _optimize.crossover((1, 2, 3), (3, 1, 3), (1, 1, 1)) == 3 # (a lone fast size below a slow one does not count)


def test_precision_is_reported_for_both_types():
    said = []
    out = _optimize.precision(said.append, size=1 << 14)
    assert len(said) == len(out) == 3
    assert all(set(r) == {"complex64", "complex128"} and min(r.values()) > 0 for r in out.values())


def test_a_default_is_moved_only_where_a_measurement_is_clearly_better():
    sizes, flat = (1, 2, 3, 4), (10.0,)*4
    assert _optimize.choose(sizes, flat, (11, 9.5, 9, 11), default=3, clear=1.2) is None # (within the margin)
    assert _optimize.choose(sizes, flat, (20, 20, 5, 5), default=3, clear=1.2) is None # (the default is right)
    assert _optimize.choose(sizes, flat, (20, 5, 5, 5), default=4, clear=1.2) == 2 # (the device pays sooner)
    assert _optimize.choose(sizes, flat, (20, 20, 20, 20), default=2, clear=1.2) == _optimize.NEVER
