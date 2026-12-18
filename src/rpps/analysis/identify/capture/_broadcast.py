"""FM broadcast stations in a capture, by their stereo pilot (rpps.analysis.identify.capture)

The survey cuts a station into a box and pieces on it, and a piece read on its own looks digital: the pilot is a symbol
clock at 19 kBd, the stereo subcarrier one at 38. A box whose FM discriminator has a line at 19 kHz, far over the guard
bands the multiplex leaves empty on either side, is a station, and every box within the station's deviation is part of
it: analog, so no modulation or code is looked for. A mono station has no pilot and is not found."""
import numpy as np
from pysdrlib import units

from ... import settings
from ._result import FOUND, SignalID


def stations(source, boxes):
    """[(center [Hz from the capture's], pilot [Hz], dB of the pilot over its guard bands)] of the stations centered on
    one of `boxes`, strongest first"""
    S, Fs = settings.broadcast, float(source.Fs)
    boxes = [b for b in boxes if b.width and b.width <= S.WIDEST]
    if not boxes or Fs < S.MIN_RATE:
        return []
    return in_samples(_head(source, int(S.SECONDS*Fs)), Fs, boxes)

def in_samples(x, Fs, boxes):
    """`stations`, of the first settings.broadcast.SECONDS of the samples x (rate Fs) alone"""
    S = settings.broadcast
    x = np.asarray(x, np.complex64)[:int(S.SECONDS*Fs)]
    n = len(x)
    m = int(round(min(S.RATE, Fs)*n/Fs))
    if m < 2*S.NFFT:
        return []
    X, df = np.fft.fft(x), Fs/n
    rate = m*df
    f = np.fft.rfftfreq(S.NFFT, 1/rate)
    line = np.abs(f - S.PILOT) < S.PILOT_HZ
    guard = np.logical_or.reduce([(f > lo) & (f < hi) for lo, hi in S.GUARDS])
    window = np.hanning(S.NFFT).astype(np.float32)
    bins = np.fft.fftfreq(m, 1/m).astype(int)
    found = []
    for b in boxes:
        k = int(round(b.mid/df))
        y = np.fft.ifft(X[(k + bins) % n])
        d = np.angle(y[1:]*np.conj(y[:-1])).astype(np.float32)
        seg = np.lib.stride_tricks.sliding_window_view(d, S.NFFT)[::S.NFFT//2]
        p = np.mean(np.abs(np.fft.rfft((seg - seg.mean(1, keepdims=True))*window, axis=1))**2, axis=0)
        floor = np.median(p[guard])
        if not floor > 0:
            continue
        i = np.flatnonzero(line)[np.argmax(p[line])]
        db = 10*np.log10(p[i]/floor)
        if db >= S.PILOT_DB:
            found.append((k*df + float(np.median(d))*rate/(2*np.pi), float(f[i]), float(db)))
    out = []
    for s in sorted(found, key=lambda s: -s[2]):
        if all(abs(s[0] - o[0]) > S.REACH for o in out):
            out.append(s)
    return out

def on(sig, found):
    """The station of `found` (stations) that signal `sig` is all or part of, or None"""
    return next((s for s in found if abs(sig.mid - s[0]) + sig.width/2 <= settings.broadcast.REACH), None)

def result(sig, station, index, cf):
    """The SignalID of a signal on a station"""
    at = lambda hz, **kw: units.format(cf + hz, "Hz", precision=4, prefix="M", **kw)
    p = SignalID(f"signal {index if index is not None else '?'}: {at(sig.mid, sign=True)}, "
                 f"{units.format(sig.width, 'Hz', precision=0, prefix='k')} wide", sig)
    center, pilot, db = station
    p.add("waveform", f"FM broadcast at {at(center)}: stereo pilot at {pilot/1e3:.2f} kHz, {db:.0f} dB over its guard bands",
          FOUND, detail={"analog": "FM broadcast", "station": center, "pilot": pilot, "pilot_db": db})
    p.add("demodulate", "nothing: analog audio")
    return p

def _head(source, samples):
    start = getattr(source, "cur_samp", None)
    parts, have = [], 0
    for blk in source(65536):
        parts.append(np.asarray(blk.data, np.complex64))
        have += len(parts[-1])
        if have >= samples:
            break
    if start is not None and hasattr(source, "seek"):
        source.seek(start)
    return np.concatenate(parts)[:samples] if parts else np.zeros(0, np.complex64)
