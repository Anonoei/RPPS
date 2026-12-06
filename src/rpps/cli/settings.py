"""Tuning values of rpps.cli, one class a module"""

class extcap_spectrum: # rpps.cli.extcap_spectrum: the spectrum of `rpps extcap`
    BINS = 512 # Bins of a spectrum row (a multiple of the 16 bands)
    EVERY = 0.25 # Seconds of the stream between the rows recorded in the capture (rpps:spectrum)
    SWEEP_EVERY = 2.0 # Seconds between sweeps recorded in the capture (rpps:sweep), 0: none
    SWEEP_BINS = 128 # Packets of a sweep, a millisecond apart
