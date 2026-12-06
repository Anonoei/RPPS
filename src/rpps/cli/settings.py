"""Tuning values of rpps.cli, one class a module"""

class extcap_spectrum: # rpps.cli.extcap_spectrum: the spectrum of `rpps extcap`
    BINS = 4096 # Bins of the spectrum measured from a block (a multiple of OUT_BINS; a block of fewer samples gives none)
    EVERY = 0.25 # Seconds of the stream between the sweeps recorded in the capture (rpps:sweep)
    OUT_BINS = 4096 # Levels in a sweep (the strongest of each group of bins); the live spectrum window cuts them to its columns, or a span of them (zoom)
