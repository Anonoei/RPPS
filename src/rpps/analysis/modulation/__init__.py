"""What carries the symbols (see rpps.analysis); `slicer` reads a demodulated signal as bits by hand (what the workbench's
slicer draws: a threshold, the samples a bit and where each is decided, estimated or said)

How low an Es/N0 `rpps.sync.cumulants.classify` (and rpps.sync.detect) names each constellation at: tools/bench_modclass.py, its
findings in its docstring, kept by tests/unit/analysis/modulation/test_modclass_threshold.py"""
from . import fsk, cpm, pm, quality, impairments, cancel, slicer
