"""`rpps build`: the kernels are built from a source checkout only"""
from importlib.machinery import EXTENSION_SUFFIXES

import pytest

from rpps.cli import machine, parser


def test_build_is_a_command():
    assert parser().parse_args(["build"]).fn is machine.cmd_build

def test_build_refuses_without_the_sources(monkeypatch, tmp_path, capsys):
    where = tmp_path/"site"/"rpps"/"cli"
    where.mkdir(parents=True)
    monkeypatch.setattr(machine, "__file__", str(where/"machine.py"))
    assert machine.cmd_build(None) == 1
    assert "source checkout" in capsys.readouterr().out

@pytest.mark.parametrize("fails", [False, True])
def test_the_old_module_is_out_of_the_builds_way_and_back_if_it_fails(tmp_path, fails):
    module = tmp_path/f"_native{EXTENSION_SUFFIXES[0]}"
    module.write_text("old")
    with machine._set_aside(tmp_path) as built:
        assert not module.exists()
        if not fails:
            module.write_text("new")
            built()
    assert module.read_text() == ("old" if fails else "new")
    assert list(tmp_path.iterdir()) == [module]
