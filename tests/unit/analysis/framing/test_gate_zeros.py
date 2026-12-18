"""Bursts gated out of a capture with exact zeros between them (a synthetic file, a squelched recording)"""
import warnings

import numpy as np

from rpps.analysis.framing.frames import gate


def test_exact_zeros_between_bursts(rng):
    x = np.zeros(200_000, np.complex64)
    for a in (20_000, 90_000, 150_000):
        x[a:a + 20_000] = np.exp(2j*np.pi*rng.integers(0, 4, 5_000)/4).repeat(4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spans = gate(x, 1e6)
        assert gate(np.zeros(10_000, np.complex64), 1e6) == []
    assert len(spans) == 3, spans
    assert all(abs(a - start) < 1000 and abs(b - start - 20_000) < 1000 for (a, b), start in zip(spans, (20_000, 90_000, 150_000))), spans
