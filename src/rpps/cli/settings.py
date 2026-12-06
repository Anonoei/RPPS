"""Tuning values of rpps.cli, one class a module"""

class extcap_spectrum: # rpps.cli.extcap_spectrum: the spectrum of `rpps extcap`
    BINS = 512 # Bins of the spectrum measured from a block (a multiple of SWEEP_BINS)
    EVERY = 0.25 # Seconds of the stream between the sweeps recorded in the capture (rpps:sweep)
    SWEEP_BINS = 128 # Packets of a sweep, a millisecond apart
