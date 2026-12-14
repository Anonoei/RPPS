"""Conditioning: samples to samples, without knowing what signal they carry

    filters     FIR/IIR design, windows, frequency shifts, the polyphase channelizer, pulse shaping
    sample      sample-rate changes: decimation, interpolation, rational resampling
    channelize  bring one signal of a wider capture to baseband at a few times its width
    FFTBank     many signals of one capture to baseband at once, each at its own width, from one FFT per hop
    PFBank      the whole band in equal channels (polyphase), any run of them put together again: a signal's samples
    channel     the simulated medium between transmitter and receiver: AWGN, offsets, multipath, fading
    DCBlock, Deemphasis, Conjugate   conditioning: DC removal, FM de-emphasis, spectral inversion
    Level, Erase   a threshold made zero (and a gain); spans of the stream muted or deleted
    Subcarrier  phase modulation by a sine subcarrier (PCM/PSK/PM), a `signal subcarrier` step's transmit side
    loops       second class: DCBlock and Deemphasis as per-sample loops (the same output; C++ kernels)
"""
from . import filters
from . import sample
from . import channel
from .channelize import channelize, baseband, Channelize
from .fftbank import FFTBank
from .pfbank import PFBank
from .condition import DCBlock, Deemphasis, Conjugate, Subcarrier, Level, Erase
from . import loops
