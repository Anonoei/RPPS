"""A short burst sent again and again is one signal: its spectrum's ripple is the packet's, the same every time, and more
bursts do not smooth it away"""
import numpy as np
import pytest

import rpps as rp
from rpps.signal.sample import resample_poly

FS = 8e6

def adverts(amp, seed, seconds=1.0):
    """One Bluetooth LE advertisement, repeated every 100 ms in noise of power 1e-4"""
    rng = np.random.default_rng(seed)
    body = bytes(rng.integers(0, 256, 6, dtype=np.uint8)) + bytes([2, 1, 6, 9, 9]) + b"sensor-1"
    bits = np.unpackbits(np.frombuffer(body, np.uint8), bitorder="little").astype(bool)
    o = rp.profile.load("ble/adv").tx()([rp.Data(bits, Fs=1e6, sps=1)], fields={"type": 0, "txadd": 1}, flush=True)
    packet = amp*resample_poly(np.asarray(o.data, np.complex64), int(FS//o.Fs), 1)
    n = int(seconds*FS)
    x = (rng.standard_normal(n) + 1j*rng.standard_normal(n))*np.sqrt(0.5)*0.01
    for at in range(int(0.01*FS), n - len(packet), int(0.1*FS)):
        x[at:at + len(packet)] += packet
    return x.astype(np.complex64)

@pytest.mark.parametrize("amp", [0.25, 0.05])
@pytest.mark.parametrize("seed", [1, 2, 7])
def test_a_repeated_packet_is_one_box(amp, seed):
    found = [b for b in rp.analysis.survey(adverts(amp, seed), Fs=FS) if abs(b.mid) < 400e3]
    assert len(found) == 1, [(b.lo, b.hi) for b in found]
    assert 0.7e6 < found[0].width < 1.5e6
