"""Filters as stages: FIR/IIR design (`low_pass`, `band_pass`, `remez`...), pulse shaping, windows, frequency shifts and a polyphase channelizer: `samples + rp.signal.filters.low_pass(401, 3e6, 100e6)`
"""
from ... import _config
from . import iir
from .convert import ba_def, fir_def, import_fir, import_iir, sos_def, zpk_def
from .convolve import CorrelationBank, convolve, correlate, correlate_bank
from .filter import FIR, Filter, FIRDecimate, ShiftDecimate
from .filters import band_pass, band_stop, high_pass, high_pass_kaiser, kaiser_params, kaiser_window, low_pass, low_pass_kaiser, remez
from .iir import IIR
from .impl import designer
from .pfb import Channelizer
from .serial import Designed, DesignedIIR, load, ls
from .shaping import ShapingBiphase, ShapingMatRRC, ShapingRC, ShapingRect, ShapingRRC, ShapingSinc, rrc_pulse
from .shift import ShiftFreq, ShiftFreqIdx, ShiftTime
from .window import Window
