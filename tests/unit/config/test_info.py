"""`rpps info`: what this installation is, nothing measured"""
import json

import rpps as rp
from rpps import _info
from rpps.cli import main


def test_info_has_each_section_and_the_version(capsys):
    d = _info.info()
    assert set(d) == {"rpps", "kernels", "machine", "gpu", "libraries", "config", "environment"}
    assert d["rpps"]["version"] == rp.__version__ and d["libraries"]["numpy"]
    assert d["kernels"]["loaded"] == rp._accel.available()
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert f"RPPS {rp.__version__}" in out and "C++ kernels:" in out and "CPU:" in out

def test_info_json_is_json(capsys):
    assert main(["info", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["rpps"]["version"] == rp.__version__

def test_info_says_when_the_kernels_are_off(monkeypatch):
    monkeypatch.setattr(rp._accel, "native", None)
    d = _info.info()
    assert d["kernels"]["loaded"] is False and "Python loops" in "\n".join(_info.text(d))
