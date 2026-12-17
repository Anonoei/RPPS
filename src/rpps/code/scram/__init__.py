"""Scramblers, a step of the code transform: additive (a sequence of rpps.sequence XOR'd in) and self-synchronizing (feedthrough)"""

# Import helpers/globals
from ... import _config, base
from .scrambler import Additive, Feedthrough, Scram

# -----
from .serial import load, ls
