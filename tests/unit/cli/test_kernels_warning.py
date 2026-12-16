"""The command line says when it runs without the compiled kernels"""
from argparse import Namespace

import pytest

from rpps import _accel, cli


@pytest.mark.parametrize("native,off,fn,says", [
    (None, "", cli.analyze.cmd_identify, True),
    (None, "", cli.definitions.cmd_ls, False),
    (None, "1", cli.analyze.cmd_identify, False),
    (object(), "", cli.analyze.cmd_identify, False),
])
def test_says_without_kernels(monkeypatch, capsys, native, off, fn, says):
    monkeypatch.setattr(_accel, "native", native)
    monkeypatch.setenv("RPPS_NO_NATIVE", off)
    cli._say_without_kernels(Namespace(fn=fn, cmd="identify"))
    assert ("rpps build" in capsys.readouterr().err) == says
