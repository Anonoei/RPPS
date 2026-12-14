"""Filters as stages: FIR/IIR design (`low_pass`, `band_pass`, `remez`...), pulse shaping, windows, frequency shifts and a polyphase channelizer: `samples + rp.signal.filters.low_pass(401, 3e6, 100e6)`
"""
from ... import _config

from .impl import designer

from .filter import Filter, FIR, FIRDecimate, ShiftDecimate

from .filters import low_pass, high_pass, band_pass, band_stop, low_pass_kaiser, high_pass_kaiser, kaiser_window, kaiser_params, remez
from .convolve import convolve, correlate, correlate_bank, CorrelationBank
from .pfb import Channelizer
from .shift import ShiftFreq, ShiftFreqIdx, ShiftTime
from .shaping import ShapingRect, ShapingRC, ShapingRRC, ShapingSinc
from .shaping import ShapingMatRRC, ShapingBiphase, rrc_pulse

from .window import Window
from . import iir
from .iir import IIR
from .serial import ls, load, Designed, DesignedIIR
from .convert import import_fir, import_iir, fir_def, sos_def, ba_def, zpk_def
