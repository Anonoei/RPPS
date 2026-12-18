"""The scene of tests/unit/ui: one system hopping over 8 channels, in a file"""
import numpy as np

FS, CHANNELS = 1e6, 8

def hopper(path):
    """A 2 ms burst every 10 ms, hopping over 8 channels 45 kHz apart from +100 kHz (away from the center, where a radio
    leaks) in the order 3k mod 8, for 1 s"""
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(int(FS)) + 1j*rng.standard_normal(int(FS)))*np.sqrt(0.5)*0.01
    n, sps = int(2e-3*FS), 50
    for k in range(99):
        at = int((0.003 + k*0.01)*FS)
        tone = np.repeat(rng.integers(0, 2, n//sps)*2 - 1, sps)*5e3 + 45e3*((3*k) % CHANNELS) + 100e3
        x[at:at + n] += 0.2*np.exp(2j*np.pi*np.cumsum(tone)/FS)
    x.astype(np.complex64).tofile(path)
    return path
