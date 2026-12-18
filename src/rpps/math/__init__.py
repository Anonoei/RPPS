"""Shared maths: finite fields, GF(2) linear algebra, cyclic-code decoding, AES with its CTR, CMAC and CCM modes (for keys a caller supplies), probability (binomial tails, the Gaussian mixture fit), interpolation, rolling percentiles, runs of a mask, least squares, bit tricks

Numpy only, no knowledge of the rest of rpps: anything two modules both need and that isn't about signals goes here.
"""
from . import aes, bits, cyclic, fft, gf, gf2, interp, mask, optimize, prob, rolling, spectral
from .gf import GF
from .mask import clusters, held_runs, runs, runs_2d
from .optimize import least_squares
from .rolling import percentile_filter
