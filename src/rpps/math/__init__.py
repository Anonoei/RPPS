"""Shared maths: finite fields, GF(2) linear algebra, cyclic-code decoding, AES with its CTR, CMAC and CCM modes (for keys a caller supplies), probability (binomial tails, the Gaussian mixture fit), interpolation, rolling percentiles, runs of a mask, least squares, bit tricks

Numpy only, no knowledge of the rest of rpps: anything two modules both need and that isn't about signals goes here.
"""
from . import bits
from . import aes
from . import gf
from . import gf2
from . import cyclic
from . import interp
from . import prob
from . import spectral
from . import fft
from . import rolling
from . import mask
from . import optimize
from .rolling import percentile_filter
from .mask import runs, runs_2d, held_runs, clusters
from .optimize import least_squares
from .gf import GF
