"""The workbench's search on an FM broadcast station says what it is, and adds nothing"""
import numpy as np

from rpps.ui.workbench import Workbench

FS = 960e3

def _station(seconds=1.0):
    rng = np.random.default_rng(1)
    n = int(seconds*FS)
    t = np.arange(n)/FS
    def audio(seed):
        spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
        spec[np.fft.rfftfreq(n, 1/FS) > 15e3] = 0
        a = np.fft.irfft(spec, n)
        return a/np.abs(a).max()
    multiplex = 0.4*audio(2) + 0.3*audio(3)*np.sin(2*np.pi*38e3*t) + 0.1*np.sin(2*np.pi*19e3*t)
    phase = 2*np.pi*np.cumsum(100e3 + 75e3*multiplex)/FS
    return (np.exp(1j*phase) + 0.01*(rng.standard_normal(n) + 1j*rng.standard_normal(n))).astype(np.complex64)

def test_build_names_the_station(tmp_path):
    path = tmp_path/"fm.cf32"
    _station().tofile(path)
    with Workbench(path, fs=FS) as w:
        said = w.build()
        assert not w.steps and "FM broadcast" in said and "No symbol rate" not in said, said
