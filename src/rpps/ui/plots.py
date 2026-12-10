"""What the page draws of a layer of samples or symbols: the numbers a plot takes, as float32 or bytes. Spectra are the
library's (rpps.analysis.spectrum.boxes); here they are only cut to what a screen can show"""
from enum import StrEnum

import numpy as np

from . import settings

class Plot(StrEnum):
    """The views a browser asks for (Workbench.view)"""
    FILE = "file"
    RASTER = "raster"
    HEX = "hex"
    SPECTRUM = "spectrum"
    WATERFALL = "waterfall"
    IQ = "iq"
    CONSTELLATION = "constellation"

def _nfft(n, most):
    return min(most, 1 << (max(n, 1).bit_length() - 1))

def spectrum(x, Fs):
    """-> ({"nfft", "count": values}, power in dB from -Fs/2 up, float32), empty when there are too few samples"""
    from ..analysis.spectrum.boxes.capture import welch
    nfft = _nfft(len(x), settings.plots.NFFT)
    if nfft < settings.plots.MIN_NFFT:
        return {"nfft": 0, "count": 0}, b""
    p, _ = welch(x.astype(np.complex64), Fs, nfft)
    db = (10*np.log10(p + 1e-20)).astype(np.float32)
    return {"nfft": nfft, "count": nfft}, db.tobytes()

def waterfall(x, Fs):
    """-> ({"rows", "bins", "lo", "hi", "count"}, a byte a cell from lo to hi dB, the earliest row first). Rows past what
    a screen holds are put together by their strongest value"""
    from ..analysis.spectrum.boxes.frames import spectrogram
    nfft = _nfft(len(x)//4, settings.plots.BINS)
    if nfft < settings.plots.MIN_NFFT:
        return {"rows": 0, "bins": 0, "count": 0}, b""
    P, _ = spectrogram(x, Fs, nfft)
    if len(P) > settings.plots.ROWS:
        P = np.maximum.reduceat(P, np.arange(settings.plots.ROWS)*len(P)//settings.plots.ROWS, axis=0)
    return _cells(P, nfft)

def _cells(P, nfft):
    """The rows' powers as bytes over the range a waterfall's colours span"""
    db = 10*np.log10(P + 1e-20)
    hi = float(db.max())
    lo = max(float(np.median(db)) - 3.0, hi - settings.plots.RANGE)
    cells = np.clip((db - lo)*(255/max(hi - lo, 1.0)), 0, 255).astype(np.uint8)
    return {"rows": len(P), "bins": nfft, "lo": lo, "hi": hi, "count": cells.size}, cells.tobytes()

def overview(at, total, Fs):
    """The waterfall of a whole file, however long: a row each from as many places spread along it (at(start, count)
    reads there) -> as `waterfall`"""
    from ..analysis.spectrum.boxes.frames import spectrogram
    nfft = _nfft(total//4, settings.plots.BINS)
    if nfft < settings.plots.MIN_NFFT:
        return {"rows": 0, "bins": 0, "count": 0}, b""
    span = nfft*settings.plots.LOOKS
    rows = min(settings.plots.ROWS, max(1, total//span))
    P = []
    for k in range(rows):
        p, _ = spectrogram(at(k*total//rows, span), Fs, nfft)
        P.append(p.max(axis=0))
    return _cells(np.array(P), nfft)

def values(x, start, count):
    """The values from `start` -> ({"start", "count", "total", "complex"}, float32, a complex one as I then Q)"""
    start = max(0, min(int(start), len(x)))
    y = x[start:start + max(0, min(int(count), settings.plots.POINTS))]
    cplx = np.iscomplexobj(x)
    y = np.asarray(y, np.complex64 if cplx else np.float32)
    return {"start": start, "count": int(len(y)), "total": int(len(x)), "complex": cplx}, y.tobytes()
