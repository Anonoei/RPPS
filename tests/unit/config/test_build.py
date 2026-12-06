"""`rpps build`: the kernels are built from a source checkout only"""
from rpps.cli import machine, parser

def test_build_is_a_command():
    assert parser().parse_args(["build"]).fn is machine.cmd_build

def test_build_refuses_without_the_sources(monkeypatch, tmp_path, capsys):
    where = tmp_path/"site"/"rpps"/"cli"
    where.mkdir(parents=True)
    monkeypatch.setattr(machine, "__file__", str(where/"machine.py"))
    assert machine.cmd_build(None) == 1
    assert "source checkout" in capsys.readouterr().out
