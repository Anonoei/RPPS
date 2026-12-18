"""The channels of a wide stream's signals, cut out of the backlog once for all that are asked at a time"""
import numpy as np

from .. import settings


def narrow(Fs, blocks, picks, most=None):
    """{key: (Fs_out, samples)} of `blocks` (the samples, in order, in pieces), for `picks` {key: (offset, width)} [Hz
    from the center]: each signal at baseband, at its own rate (a power of two below Fs; the signal is where offset 0 is). A
    One pass of one FFT bank serves them all (a signal as wide as the stream gets the stream, at its center).
    most: each one's newest `most` samples alone, older ones let go as it is cut"""
    from ...signal import FFTBank
    s = settings.monitor
    if not picks:
        return {}
    bank = FFTBank(Fs, [], n=length(Fs, min(w for _, w in picks.values())))
    widths = {k: min(max(w*s.CHANNEL, bank.narrowest), Fs) for k, (o, w) in picks.items()}
    ch = {k: bank.add(o, widths[k]) for k, (o, w) in picks.items()}
    out, held = {k: [] for k in ch}, dict.fromkeys(ch, 0)
    def take(got):
        for k, i in ch.items():
            if len(got[i]):
                out[k].append(got[i])
                held[k] += len(got[i])
                while most is not None and held[k] - len(out[k][0]) >= most:
                    held[k] -= len(out[k].pop(0))
    for x in blocks:
        take(bank.step(x, active=list(ch.values())))
    take(bank.flush(active=list(ch.values())))
    def joined(v):
        if not v:
            return np.zeros(0, np.complex64)
        if most is not None and (over := sum(map(len, v)) - most) > 0:
            v = [v[0][over:], *v[1:]]
        return np.concatenate(v)
    return {k: (bank.Fs_out[ch[k]], joined(v)) for k, v in out.items()}

def channel_bytes(Fs, width, n, samples, most=None):
    """About the bytes `narrow` gives a signal `width` [Hz] wide of `samples` of the stream, with transforms of n"""
    from ...signal import FFTBank
    bank = FFTBank(Fs, [], n=n)
    k = bank.add(0.0, min(max(width*settings.monitor.CHANNEL, bank.narrowest), Fs))
    got = samples//bank.D[k]
    return np.dtype(np.complex64).itemsize*(got if most is None else min(got, most))

def length(Fs, width):
    """The bank's transform length for channels from `width` [Hz] up: its skirt must fit (rp.signal.FFTBank.narrowest)"""
    from ...signal import FFTBank
    n = 1 << 12
    while n < settings.monitor.MAX_BANK and FFTBank(Fs, [], n=n).narrowest > width*settings.monitor.CHANNEL:
        n <<= 1
    return n


def trimmed(y, Fs):
    """`y` (a signal's channel, at Fs) without its quiet: where it is on (windows of power TRIM_RISE times the median's), a
    margin each side, and the stretches between bursts that are longer than two margins cut to that. A signal that comes and goes
    is a few bursts in a second of noise, and identify takes time by the samples, not by what is in them. Whole when it is on
    most of the time"""
    s = settings.monitor
    n = max(int(s.TRIM_WINDOW*Fs), s.TRIM_LEAST)
    count = len(y)//n
    if count < 8:
        return y
    power = y[:count*n].real**2 + y[:count*n].imag**2
    power = power.reshape(count, n).mean(axis=1)
    on = np.flatnonzero(power > s.TRIM_RISE*np.median(power))
    if not len(on):
        return y
    margin = max(int(s.TRIM_MARGIN*Fs), n)
    runs = np.split(on, np.flatnonzero(np.diff(on)*n > 2*margin) + 1) # (windows on, apart by more than two margins: one burst)
    keep = [(max(r[0]*n - margin, 0), min((r[-1] + 1)*n + margin, len(y))) for r in runs]
    if sum(b - a for a, b in keep) >= 0.8*len(y):
        return y
    return np.concatenate([y[a:b] for a, b in keep])
