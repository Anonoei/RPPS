"""Which signal of a survey `--freq` means"""
from types import SimpleNamespace as S

import pytest

from rpps.analysis.identify.capture._reading import nearest

FLOOR = S(mid=248.3e3, width=306e3, holds=1)
CARRIER = S(mid=250.8e3, width=76e3, holds=0)
FAR = S(mid=-600e3, width=20e3, holds=0)


@pytest.mark.parametrize("freq,want", [
    (250e3, CARRIER),   # inside both: the carrier, not what it sits on
    (248.3e3, CARRIER), # the floor's own centre
    (120e3, FLOOR),     # inside the floor alone
    (-590e3, FAR),
    (-900e3, FAR),      # inside none: the nearest centre
])
def test_nearest(freq, want):
    assert [FLOOR, CARRIER, FAR][nearest([FLOOR, CARRIER, FAR], freq)] is want


def test_signals_without_holds():
    assert nearest([S(mid=0, width=10), S(mid=100, width=10)], 96) == 1
