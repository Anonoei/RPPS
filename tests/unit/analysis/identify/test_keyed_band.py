"""What switches on with a bursty box (rpps.analysis.identify.capture._verify.keyed_band): the width a keyed FSK signal
is asked about again at, where the survey's box is one tone of it or a line in it"""
from types import SimpleNamespace

import numpy as np
import pytest

from rpps.analysis.identify.capture._verify import keyed_band, keyed_lines

FS = 320e3
BURSTS = [(k*0.03 + 0.005, k*0.03 + 0.025) for k in range(16)]

def capture(carrier=60e3, apart=40e3):
    """2FSK at 10 kbaud, its tones `apart` Hz, on for BURSTS, in noise"""
    rng = np.random.default_rng(4)
    n = int(0.5*FS)
    f = carrier + apart*(np.repeat(rng.integers(0, 2, n//32 + 1), 32)[:n] - 0.5)
    t = np.arange(n)/FS
    on = np.zeros(n, bool)
    for a, b in BURSTS:
        on |= (t >= a) & (t < b)
    x = on*np.exp(2j*np.pi*np.cumsum(f)/FS)
    return (x + 0.2*(rng.standard_normal(n) + 1j*rng.standard_normal(n))).astype(np.complex64)

def box(mid, width, bursts=BURSTS):
    return SimpleNamespace(mid=mid, width=width, lo=mid - width/2, hi=mid + width/2, bursts=bursts, snr=10.0, line=False, id=0)

@pytest.mark.parametrize("mid", [40e3, 80e3], ids=["lower tone", "upper tone"])
def test_one_tone_gives_both(mid):
    centre, width = keyed_band(capture(), FS, box(mid, 9e3))
    assert abs(centre - 60e3) < 12e3 and width > 40e3

def test_bursts_back_to_back():
    centre, width = keyed_band(capture(), FS, box(40e3, 2e3, bursts=[(0.0, 0.5)]))
    assert centre - width/2 < 45e3 and centre + width/2 > 75e3

def test_a_steady_box_is_left_alone():
    assert keyed_band(capture(), FS, box(40e3, 9e3, bursts=None)) is None

def test_a_box_that_is_already_the_signal():
    assert keyed_band(capture(), FS, box(60e3, 100e3)) is None

def test_nothing_there():
    assert keyed_band(capture(), FS, box(-120e3, 2e3)) is None

def test_a_keyed_line_becomes_a_box():
    x = capture()
    source = SimpleNamespace(Fs=FS, peek=lambda n: x[:n])
    line = box(40e3, 900.0)
    line.line = True
    got = keyed_lines(source, [line, box(-120e3, 500.0, bursts=None)])
    assert len(got) == 1 and not got[0].line and got[0].width > 40e3 and line.line
