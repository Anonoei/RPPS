r"""The signals in a capture, as boxes: find (one capture), Finder (a stream), survey (a source, with symbol rates)

A capture goes through these files, and each imports only those listed above it:

    types     Signal, Burst, Survey: what comes out
    frames    the statistics of a spectrogram's means (`rpps.math.spectral.spectrogram`, which every step reads)
    detect    step 3: occupied bins at a false-alarm rate
    floor     step 2: the noise floor (it detects what to leave out of the fit)
    timing    step 4: when a span is on
    read      steps 5 and 6: levels read into boxes, and kept from step to step (a Finder's)
    finder    find and Finder: the steps in order (how each works is there)
    capture   survey, measure_band
    fit       a survey's boxes fitted again on a finer spectrum
    join      boxes that are one signal, joined
    part      one box cut into the carriers it holds

Call path: `rp.analysis.survey` -> capture.survey -> finder.find -> math.spectral.spectrogram, floor.fit_floor,
finder._find_frames -> detect._Detector (occupied bins), read.boxes (which asks timing) -> a Survey.
A line (a tone, an unmodulated carrier, a spur) is seen and marked, not a signal: it is in Survey.lines, not among the
signals, so nothing after the survey processes it.

`rp.analysis.identify.signals` alone then runs join.join_boxes on what it is to profile (and reads a box's cyclic rate to
join or part it), so its boxes can differ from the survey's.
"""
from .region import Region
from .types import Signal, Burst, Survey, Channel
from ...math.spectral import spectrogram
from .floor import FloorFit, fit_floor
from .finder import find, Finder
from .capture import measure_band, survey, welch, noise_floor, reject_spur_bauds
from .fit import centre_band, refit_boxes
from .join import join_boxes
from .part import carriers_in, split_at_rate
