"""Sample-rate changes as stages: `down` (decimation), `up` (interpolation) and `re` (rational resampling), `fractional` (any ratio, with a shift fused in); `resample_poly` and `fractional_resample` resample an array in one call
"""
from ... import _config
from . import down, re, up
from .fractional import FractionalPolyphase, fractional_resample
from .resample import resample_poly
