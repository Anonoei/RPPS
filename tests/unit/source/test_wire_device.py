"""Samples converted on a GPU from their own bytes: as pysdrlib reads and scales them"""
import io

import numpy as np
import pytest

from rpps.source import formats
from support.gpu import GPU, needs_gpu


def _described(name):
    """from_wire's arguments for a complex format of pysdrlib's"""
    body, big = (name[:-3], True) if name.endswith("_be") else (name, False)
    body = body[1:].rstrip("t")
    kind, bits = ("u", int(body[2:])) if body.startswith("ui") else (body[0], int(body[1:]))
    return kind, bits, big, formats.get(name).full_scale

@needs_gpu
@pytest.mark.parametrize("name", [n for n in formats.ls() if n.startswith("c")])
@pytest.mark.parametrize("rows,n", [(1, 1), (3, 1001), (2, 0)])
def test_as_pysdrlib_reads_them(name, rows, n):
    f, rng = formats.get(name), np.random.default_rng(rows*n)
    total = rows*n
    kind, bits, big, full = _described(name)
    if kind == "f":
        x = (rng.standard_normal(total) + 1j*rng.standard_normal(total))*0.3
    else:
        lo, hi = f.limits()
        x = rng.integers(lo, hi + 1, total) + 1j*rng.integers(lo, hi + 1, total)
        if total > 1:
            x[:2] = (lo + 1j*hi, hi + 1j*lo) # (both ends of the range)
    w = io.BytesIO()
    f.write(w, x)
    raw = np.frombuffer(w.getvalue(), np.uint8)
    got = GPU.from_wire(raw, rows, n, kind, bits, big, full).numpy()
    assert got.shape == (rows, n) and got.dtype == np.complex64
    want = np.asarray(f.scale(f.read(io.BytesIO(raw.tobytes()), total)) if total else x, np.complex64)
    np.testing.assert_allclose(got.reshape(-1), want, rtol=2e-7, atol=0)

@needs_gpu
def test_what_does_not_fit_is_refused():
    with pytest.raises(ValueError, match="bytes"):
        GPU.from_wire(np.zeros(7, np.uint8), 1, 2, "i", 16)
    with pytest.raises(ValueError, match="kind"):
        GPU.from_wire(np.zeros(2, np.uint8), 1, 1, "f", 8)
