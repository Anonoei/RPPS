"""`rpps bench`: what it reports; it saves and changes nothing"""
import pytest

from rpps import _bench


def test_precision_is_reported_for_both_types():
    said = []
    out = _bench.precision(said.append, size=1 << 14)
    assert len(said) == len(out) == 3
    assert all(set(r) == {"complex64", "complex128"} and min(r.values()) > 0 for r in out.values())


def test_formats_are_reported():
    pytest.importorskip("pysdrlib")
    said = []
    out = _bench.formats(said.append, size=1 << 12)
    assert list(out) == ["ci8t", "ci16t", "ci32t", "cf16", "cf32", "cf64"] and len(said) == len(out)
    assert out["ci16t"]["bytes"] == 4 and all(r["read"] > 0 and r["write"] > 0 for r in out.values())


def test_storage_leaves_no_file(tmp_path):
    out = _bench.storage(tmp_path, [].append, size=1 << 23)
    assert out["write"] > 0 and out["read"] > 0 and not list(tmp_path.iterdir())
