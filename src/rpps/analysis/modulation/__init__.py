"""What carries the symbols (see rpps.analysis)

How low an Es/N0 `rpps.sync.cumulants.classify` (and rpps.sync.detect) names each constellation at: tools/bench_modclass.py, its
findings in its docstring, kept by tests/unit/analysis/modulation/test_modclass_threshold.py"""
from . import cumulants, fsk, cpm, pm, quality, impairments, cancel # (cumulants: its old name, one release)
