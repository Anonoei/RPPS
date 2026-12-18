"""Visualization helpers. rpps' figures use `STYLE` (a matplotlib style, default "dark_background"; None: whatever
matplotlib is set to); importing this module no longer changes the style of anyone else's figures"""
from . import save
from .base import cla, figure, ioff, ion, pause, show, styled, subplot, subplots
from .plots import eye, freq, spectrogram, time
from .plots.bursts import burst_stack, burst_terminals, burst_timing, bursts, plan_evidence
from .plots.phasor import phasor
from .plots.survey import survey
