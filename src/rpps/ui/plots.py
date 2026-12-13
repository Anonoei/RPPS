"""What the page draws of a layer of samples or symbols: the numbers a plot takes, as float32 or bytes. Spectra are the
library's (rpps.analysis.survey); here they are only cut to what a screen can show"""
from enum import StrEnum

import numpy as np

from . import settings

class Plot(StrEnum):
    """The views a browser asks for (Workbench.view)"""
    FILE = "file"
    RASTER = "raster"
    HEX = "hex"
    TABLE = "table" # (bits as rows, `RASTER`'s data)
    SPECTRUM = "spectrum"
    WATERFALL = "waterfall"
    IQ = "iq"
    CONSTELLATION = "constellation"
    SLICER = "slicer"

def _nfft(n, most):
    return min(most, 1 << (max(n, 1).bit_length() - 1))

def _band(band):
    """A share (low, high) of the band, 0 to 1, no narrower than settings.plots.ZOOM; None: all of it"""
    lo, hi = (0.0, 1.0) if band is None else (float(band[0]), float(band[1]))
    lo, hi = max(0.0, min(lo, hi)), min(1.0, max(lo, hi))
    wide = max(hi - lo, settings.plots.ZOOM)
    lo = max(0.0, min((lo + hi - wide)/2, 1.0 - wide))
    return lo, min(1.0, lo + wide)

def _zoomed(most, width, limit):
    """The transform that leaves `most` bins across a share `width` of the band, `limit` at most"""
    return min(limit, 1 << int(np.ceil(np.log2(most/width))))

def _cut(n, lo, hi):
    """(first, stop) bins of n that hold the share lo to hi"""
    a = int(lo*n)
    return a, max(a + 1, int(np.ceil(hi*n)))

def spectrum(x, Fs, band=None):
    """-> ({"nfft", "count": values, "band": [low, high] shares of the band they span}, power in dB from the low edge up,
    float32), empty when there are too few samples. band: the share of the band zoomed to"""
    from ..analysis.survey.capture import welch
    lo, hi = _band(band)
    nfft = _nfft(len(x), _zoomed(settings.plots.NFFT, hi - lo, settings.plots.ZOOM_NFFT))
    if nfft < settings.plots.MIN_NFFT:
        return {"nfft": 0, "count": 0, "band": [0.0, 1.0]}, b""
    p, _ = welch(x.astype(np.complex64), Fs, nfft)
    a, b = _cut(nfft, lo, hi)
    db = (10*np.log10(p[a:b] + 1e-20)).astype(np.float32)
    return {"nfft": nfft, "count": b - a, "band": [a/nfft, b/nfft]}, db.tobytes()

def waterfall(x, Fs, band=None, count=0):
    """-> ({"rows", "bins", "lo", "hi", "count", "band", "span": samples shown}, a byte a cell from lo to hi dB, the
    earliest row first). Rows past what a screen holds are put together by their strongest value. band: the share of the
    band zoomed to; count: the samples shown, 0: all given"""
    from ..analysis.survey.frames import spectrogram
    x = x[:count] if count > 0 else x
    lo, hi = _band(band)
    nfft = _nfft(len(x)//4, _zoomed(settings.plots.BINS, hi - lo, settings.plots.ZOOM_BINS))
    if nfft < settings.plots.MIN_NFFT:
        return {"rows": 0, "bins": 0, "count": 0, "band": [0.0, 1.0], "span": 0}, b""
    P, _ = spectrogram(x, Fs, nfft)
    if len(P) > settings.plots.ROWS:
        P = np.maximum.reduceat(P, np.arange(settings.plots.ROWS)*len(P)//settings.plots.ROWS, axis=0)
    a, b = _cut(nfft, lo, hi)
    head, data = _cells(P[:, a:b], b - a)
    return {**head, "band": [a/nfft, b/nfft], "span": int(len(x))}, data

def overview(at, total, Fs):
    """The waterfall of a whole file, however long: a row each from as many places spread along it (at(start, count)
    reads there) -> as `waterfall`"""
    from ..analysis.survey.frames import spectrogram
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
    from ..analysis.survey.frames import spectrogram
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

def sliced(x, Fs, sps, start, count, mode=None, offset=None, level=None):
    """A window of samples read as bits by hand (rpps.analysis.modulation.slicer): -> ({"start", "count", "total", "mode",
    "modes", "sps", "offset" [samples from the layer's first, of the first bit decided in the window], "threshold",
    "opening", "bits"}, the trace as float32 then a byte a bit)"""
    from ..analysis.modulation import slicer
    start = max(0, min(int(start), len(x)))
    w = x[start:start + max(0, min(int(count), settings.plots.POINTS))]
    cplx = np.iscomplexobj(x)
    modes = list(slicer.MODES) if cplx else ["real"]
    sps = float(sps) if sps and sps >= 1 else float(settings.plots.SLICE_SPS)
    if mode not in modes:
        mode = slicer.best(w, sps, Fs) if cplx and len(w) > 2*sps else modes[0]
    y = slicer.trace(w, mode, Fs, sps)
    head = {"start": start, "count": int(len(y)), "total": int(len(x)), "mode": mode, "modes": modes, "sps": sps,
            "bits": 0, "offset": None, "threshold": None, "opening": None}
    if len(y) < 2*sps:
        return head, y.astype(np.float32).tobytes()
    inside = None if offset is None else (float(offset) - start) % sps
    s = slicer.slice(y, sps, inside, 0.0 if mode == "differential" and level is None else level)
    head.update(bits=int(len(s.bits)), offset=start + s.offset, threshold=s.threshold, opening=s.opening)
    return head, y.astype(np.float32).tobytes() + s.bits.tobytes()
