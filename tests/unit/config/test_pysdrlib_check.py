"""An old or missing pysdrlib is refused when rpps is imported, with what to install"""
import subprocess
import sys

import pytest

import rpps
from rpps import _pysdrlib

def test_an_old_pysdrlib_is_named(monkeypatch):
    import pysdrlib
    monkeypatch.setattr(pysdrlib, "__version__", "0.6.0")
    monkeypatch.delattr(pysdrlib, "API_LEVEL") # (0.10.0 and older have none)
    with pytest.raises(ImportError, match=r"pysdrlib >= 0\.11, this is 0\.6\.0"):
        _pysdrlib.check()
    monkeypatch.setattr(pysdrlib, "API_LEVEL", _pysdrlib.API, raising=False)
    assert _pysdrlib.check() is pysdrlib

def test_a_missing_pysdrlib_is_named():
    code = ("import sys; sys.modules['pysdrlib'] = None\n"
            "try:\n import rpps\nexcept ImportError as e:\n print(e)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    assert "pysdrlib >= 0.11" in out and "not installed" in out
