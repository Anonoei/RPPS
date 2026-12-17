"""A retry as a larger constellation is refused where the symbols sit on as few of its points as the first reading had"""
from types import SimpleNamespace

import numpy as np
import pytest

from rpps.analysis.identify.capture._chain import _Chain
from rpps.sync.acquire import candidates


def _reading(sent, read):
    rng = np.random.default_rng(3)
    p = candidates([sent])[sent]
    p = p/np.sqrt(np.mean(np.abs(p)**2))
    y = p[rng.integers(0, len(p), 20000)]
    y = y + (rng.standard_normal(20000) + 1j*rng.standard_normal(20000))*np.sqrt(0.5*10**(-16/10))
    c = object.__new__(_Chain)
    c.stream = SimpleNamespace(det=SimpleNamespace(mod=read))
    c.syms = [y.astype(np.complex64)]
    return c


@pytest.mark.parametrize("sent,read,smaller,subset", [
    ("qam/8qam", "qam/16qam", "qam/8qam", True),
    ("qam/16qam", "qam/16qam", "qam/8qam", False),
    ("psk/8psk", "psk/8psk", "psk/qpsk", False),
    ("psk/qpsk", "psk/8psk", "psk/qpsk", True),
    ("psk/8psk", "psk/qpsk", "psk/8psk", False), # (fewer points than the first reading: no question of a subset)
])
def test_on_subset(sent, read, smaller, subset):
    assert _reading(sent, read).on_subset(smaller) == subset
