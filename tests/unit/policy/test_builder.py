"""tools/builder.py is one file shared by pysdrlib, RPPS and pyspecan, as is this test. To change it: change it in one,
copy both files to the other two. What one project needs alone goes in its tools/builder_local.py"""
import hashlib
from pathlib import Path

SHA256 = "18b44a1b10d470dcd8474de232eae1cae3a4df299a3ccc1d5505abe815e7622b"


def test_builder_is_the_shared_file():
    root = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
    text = (root / "tools" / "builder.py").read_bytes().replace(b"\r\n", b"\n")   # (a Windows checkout)
    assert hashlib.sha256(text).hexdigest() == SHA256, "tools/builder.py is shared: see this file's docstring"
