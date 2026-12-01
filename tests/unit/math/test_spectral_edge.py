"""rpps.math.spectral.lines at the edge of the band searched"""
import numpy as np

from rpps.math import spectral

def test_a_slope_at_the_band_edge_stays_in_the_band():
    """The strongest bin in the band on the flank of a line outside it: the parabola through its neighbours has no vertex
    there, and once put the line far below the band"""
    t = np.arange(512)
    for f in np.linspace(0.080, 0.100, 41): # (a tone just under a band from 0.1)
        z = np.cos(2*np.pi*f*t) + 1e-3*np.random.default_rng(0).standard_normal(len(t))
        for l in spectral.lines(z, 1.0, 0.1, 0.4, top=2):
            assert 0.1 - 0.5/1024 <= l.freq <= 0.4 + 0.5/1024, (f, l.freq)
