"""A capture surveyed: its signals found, measured and their symbol rates estimated"""
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ... import settings
from .finder import find
from .floor import fit_floor
from .frames import _nfft_for, spectrogram
from .types import Signal, _whole

def _segments(samps, nfft, overlap):
    """Windowed periodogram of each segment (rows)"""
    samps = np.asarray(samps)
    step = max(1, int(nfft*(1-overlap)))
    starts = np.arange(0, len(samps) - nfft + 1, step)
    if len(starts) == 0:
        raise ValueError(f"Need at least {nfft} samples")
    win = np.hanning(nfft)
    return np.stack([np.abs(np.fft.fft(samps[s:s+nfft]*win))**2 for s in starts]), np.sum(win**2)

def welch(samps, Fs: float = 1, nfft: int = 4096, overlap: float = 0.5):
    """Averaged periodogram (Hann window), fftshifted. Returns (power per bin, number of averages)"""
    seg, wp = _segments(samps, nfft, overlap)
    return np.fft.fftshift(seg.sum(axis=0)/(len(seg)*wp*Fs)), len(seg)

def noise_floor(db, iters=4, margin=3.0, start=None):
    """Robust noise floor [dB]: median, then median of what is within `margin` dB above it (signals drop out)

    start: where to begin instead of the median. A band mostly full of signal has a median inside the signals; starting
    from a low level makes the floor the quiet part, wherever the signals are
    """
    floor = np.median(db) if start is None else start
    for _ in range(iters):
        sel = db < floor + margin
        floor = np.median(db[sel])
    return floor

def measure_band(samps, Fs, freq, bw, cf=0.0, nfft=None, edge=0.005):
    """A band given by hand (a channel plan, a band a user typed) measured as find_signals measures what it finds: a
    Signal with power, SNR, height, peak and duty filled in, so typed and found signals compare alike

    freq: the band's centre [Hz, absolute: cf + offset], bw: its width [Hz], cf: the capture's centre frequency.
    The noise is the capture's floor (find's, per bin); the band is cut to the capture's edges (clipped)."""
    samps = np.asarray(samps)
    nfft = _nfft_for(len(samps)) if nfft is None else int(nfft)
    P, hop = spectrogram(samps, Fs, nfft, 0.5)
    fit = fit_floor(P, hop, edge)
    A = P.mean(axis=0, dtype=np.float64)
    bin_hz = Fs/nfft
    mid = freq - cf
    e0 = int(np.clip(np.floor((mid - bw/2)/bin_hz + nfft/2), 0, nfft - 1))
    e1 = int(np.clip(np.ceil((mid + bw/2)/bin_hz + nfft/2) - 1, e0, nfft - 1))
    clipped = mid - bw/2 < -Fs/2 or mid + bw/2 > Fs/2
    z = A[e0:e1+1]/fit.floor[e0:e1+1]
    n = e1 - e0 + 1
    snr = 10*np.log10(max(float(np.sum(z - 1.0)), 1e-30)/n)
    # Duty: the band's power frame by frame over the noise; halfway from the noise to its mean divides on from off. Too
    # weak or narrow to tell the swing from the estimate's own scatter: no answer
    on = (P[:, e0:e1+1]/fit.floor[None, e0:e1+1]).mean(axis=1)
    mean_p = float(on.mean())
    duty = float(np.mean(on > (1.0 + mean_p)/2)) if mean_p - 1.0 > 4*mean_p*np.sqrt(2/n) else None
    band = A[e0:e1+1]
    return Signal(((e0 + e1 + 1)/2 - nfft/2)*bin_hz, n*bin_hz, float(np.median(10*np.log10(fit.floor[e0:e1+1]))),
                  float(10*np.log10(max(float(z.max()), 1e-30))), float(snr), lo=(e0 - nfft/2)*bin_hz,
                  hi=(e1 + 1 - nfft/2)*bin_hz, power=float(10*np.log10(band.sum()*bin_hz + 1e-30)),
                  peak_freq=float((e0 + int(np.argmax(band)) - nfft/2)*bin_hz), duty=duty, resolved=n >= 8,
                  clipped=clipped, Fs=Fs, cf=cf, bin_hz=bin_hz)

_RETIRED = ("min_snr_db", "gap", "occupied", "min_band_snr_db", "edges", "edge_db", "split_db")

def find_signals(samps, Fs: float = 1, nfft=None, cf=0.0, pfa=1e-3, edge=0.005, drop_db=10.0, min_bins=1,
                 min_across=8, nested=True, **retired):
    """The signals in a capture: rpps.analysis.spectrum.boxes.find (how it works is there), as a Survey of Signal sorted
    by frequency, ids 0, 1... in that order

    pfa: expected false boxes in a capture of pure noise; nfft: FFT size [N/16, up to 65536]; cf: the capture's centre
    frequency [Hz], for Signal.freq; edge: fraction of the band at each end not looked at (the receiver's roll-off is
    also found); drop_db: a carrier's edges are this far under its level (or halfway to what is beside it); min_bins: narrowest signal; min_across: bins across under which its
    edges aren't trusted (Signal.resolved); nested: keep the boxes that hold other signals (a pedestal, a carrier a
    narrower one jams: Signal.holds). False: only what stands on them
    The thresholds of the rules this replaced (min_snr_db, gap, occupied, min_band_snr_db, edges, edge_db, split_db) are taken
    for one release with a DeprecationWarning, and do nothing: `pfa` sets what the detection lets through."""
    bad = [k for k in retired if k not in _RETIRED]
    if bad:
        raise TypeError(f"find_signals() got unexpected keyword arguments {bad}")
    if retired:
        warnings.warn(f"find_signals: {sorted(retired)} no longer do anything (the finder's thresholds come from pfa); "
                      "they go in the next release", DeprecationWarning, stacklevel=2)
    sv = find(samps, Fs, cf=cf, nfft=nfft, pfa=pfa, edge=edge, drop_db=drop_db, min_bins=min_bins, min_across=min_across)
    if not nested:
        kept = [s for s in sv if not s.holds]
        for t in kept:
            if t.over is not None and t.over.holds:
                t.over = None
        sv[:] = kept
        for i, s in enumerate(sv):
            s.id = i
    return sv

def survey(source, Fs=None, cf=None, samples=2**17, more=2**20, baud=True, **kw):
    """Look at a source (rp.source.File, Device) or an array, and find the signals in it

    samples: how many samples to read. More means a finer spectrum, so close neighbours stay apart and the edges
        are right, whatever block size the receive chain will use later
    more: if some signal is too narrow for its bins, read up to this many (once) and look again
    baud: also estimate each signal's symbol rate (Signal.baud_est)
    The rest (pfa, drop_db, ...) is for find_signals. Returns a Survey; Survey.head is what was read.
    """
    if hasattr(source, "peek"):
        Fs = source.Fs if Fs is None else Fs
        cf = source.cf if cf is None else cf
        head = source.peek(samples)
        Fs, cf = (source.Fs if Fs is None else Fs), (source.cf if cf is None else cf) # A device settles on its own
    else:
        if Fs is None:
            raise ValueError("An array needs Fs")
        head, cf = np.asarray(source), (0.0 if cf is None else cf)
    sv = find_signals(head, Fs, cf=cf, **kw)
    if more and hasattr(source, "peek") and len(head) < more and any(not s.resolved for s in sv):
        bigger = source.peek(more)
        if len(bigger) > len(head):
            head = bigger
            sv = find_signals(head, Fs, cf=cf, **kw)
    sv.head = head
    if baud:
        X = np.fft.fft(_whole(head)) if len(sv) else None
        def estimate(s):
            try:
                s.estimate_baud(head, spectrum=X)
            except Exception: # No estimate is not a failed survey
                pass
        n = min(settings.capture.THREADS, os.cpu_count() or 1, len(sv))
        if n > 1: # (the filtering and the FFTs release the GIL; each signal fills only its own fields)
            with ThreadPoolExecutor(n, thread_name_prefix="rpps-survey") as pool:
                list(pool.map(estimate, sv))
        else:
            for s in sv:
                estimate(s)
        reject_spur_bauds(sv)
    return sv

def reject_spur_bauds(signals, tol=0.005, min_count=3, spread=1.5):
    """Drop baud estimates that are really a line in the capture, not the signal's symbol rate

    A symbol rate above the signal's width can't be (width is at least the symbol rate). A rate found again and again
    on signals of different widths is a spur of the capture (a clock coupling into every signal's |x|^2); it, and
    its half multiples, are dropped from every signal of this capture. Signals sharing a rate and width are carriers
    of one service and keep it.
    """
    sigs = [s for s in signals if s.baud_est]
    for s in sigs:
        if s.baud_est > 1.1*s.width:
            s.baud_est = None
    sigs = [s for s in sigs if s.baud_est]
    spurs = []
    for s in sigs:
        like = [t for t in sigs if abs(t.baud_est - s.baud_est) <= tol*s.baud_est]
        if len(like) >= min_count and max(t.width for t in like)/min(t.width for t in like) > spread:
            spurs.append(s.baud_est)
    if spurs:
        base = float(np.median(spurs))
        for s in sigs:
            n = s.baud_est/(base/2)
            if abs(n - round(n)) <= 2*tol*n and round(n) >= 1:
                s.baud_est = None
    return signals
