"""rp.analysis.identify.signals: every step it takes to process it, as far as analysis can tell, and what it might be where it can't

    profiles = rp.analysis.identify.signals(rp.source.File("ci16t", "capture.cs16", Fs=100e6))   # every signal the survey finds
    profiles = rp.analysis.identify.signals(src, signals=[0, 3])                                   # or some of them
    for p in profiles:
        print(p)                       # numbered steps; an unsolved one ends the list with its top candidates
    p.solved, p.to_dict(), p.rx()      # whether every step is known, a JSON-able form, the receiver (when solved)
    rp.analysis.identify.signals(src, progress=print)   # what is found and tried, as it goes (SignalEvent, rpps.events)

Each signal goes through the chain once: its channel (every signal's from one rp.signal.FFTBank: one FFT of the
capture a hop for all of them), Acquire (rate, modulation, offset), the
matrix matched filter and feed-forward carrier, then AcquireFEC (the code, its bit map and alignment, with the blind tools
when `blind`). When no code is found, shipped profiles that find their own frames (a preamble and a header: DVB-S2) are run
on the timed symbols, and named by what their own checks verify (`rank`: a step whose CRC or header code passes;
the most general profile when nothing past a shared header tells them apart). Readings that prove themselves come first:
the configured codes, then framed profiles and those of a fixed rate, and the blind tools only where none verified. A step is "found" (a definition covers it), "guess" (a blind find: a definition once saved, see
rpps.analysis.result.Guess) or "unsolved", which ends the profile with what it might be: hypotheses and their weight, a
softmax over their z-scores (a clear leader near 100%, close calls shared).

Where it is:

    _run        signals(): its arguments
    _reading    the driver: the capture read in blocks, each chosen signal's chain run on it, retries
    _jobs       the same in several processes
    _chain      one signal's chain over the blocks: channel, Acquire, timing, carrier, the code; other readings
    _codes      what the code found is, what builds on it, and the searches when nothing fits
    _frames     frame structure when no code fits
    _waveforms  what the linear chain does not take: telemetry, bursts, FSK
    _framed     shipped profiles run on a signal and judged by their own checks; _verify: those of a fixed rate
    _result, _events, _measures, _receive    what comes out, what is reported, the thresholds, the receiver

Boxes are found and changed in rpps.analysis.spectrum.boxes.
"""
from ._result import FOUND, GUESS, UNSOLVED, Step, SignalID, weights, _guess_steps
from ._framed import framed, preamble_offset, _header_ids
from ._measures import esn0_gap, carrier_share, _strong
from ._events import SignalEvent
from ._run import signals, config_path_name
