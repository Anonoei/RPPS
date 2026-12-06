"""Tuning values of rpps.cli, one class a module"""

class extcap_spectrum: # rpps.cli.extcap_spectrum: the spectrum of `rpps extcap`
    BINS = 512 # Bins of the spectrum measured from a block (a multiple of OUT_BINS)
    EVERY = 0.25 # Seconds of the stream between the sweeps recorded in the capture (rpps:sweep)
    OUT_BINS = 128 # Levels in a sweep (the strongest of each group of bins): columns of the live spectrum
