"""The channels of a wide stream's signals, cut out of the backlog once for all that are asked at a time"""
import numpy as np

from .. import settings

def narrow(Fs, blocks, picks):
    """{key: (Fs_out, samples)} of `blocks` (the samples, in order, in pieces), for `picks` {key: (offset, width)} [Hz
    from the centre]: each signal at baseband, at its own rate (a power of two below Fs; the signal is where offset 0 is). A
    One pass of one FFT bank serves them all (a signal as wide as the stream gets the stream, at its centre)"""
    from ...signal import FFTBank
    s = settings.monitor
    if not picks:
        return {}
    bank = FFTBank(Fs, [], n=_length(Fs, min(w for _, w in picks.values())))
    widths = {k: min(max(w*s.CHANNEL, bank.narrowest), Fs) for k, (o, w) in picks.items()}
    ch = {k: bank.add(o, widths[k]) for k, (o, w) in picks.items()}
    out = {k: [] for k in ch}
    for x in blocks:
        got = bank.step(x, active=list(ch.values()))
        for k, i in ch.items():
            if len(got[i]):
                out[k].append(got[i])
    got = bank.flush(active=list(ch.values()))
    for k, i in ch.items():
        if len(got[i]):
            out[k].append(got[i])
    return {k: (bank.Fs_out[ch[k]], np.concatenate(v) if v else np.zeros(0, np.complex64)) for k, v in out.items()}

def _length(Fs, width):
    """The bank's transform length for channels from `width` [Hz] up: its skirt must fit (rp.signal.FFTBank.narrowest)"""
    from ...signal import FFTBank
    n = 1 << 12
    while n < settings.monitor.MAX_BANK and FFTBank(Fs, [], n=n).narrowest > width*settings.monitor.CHANNEL:
        n <<= 1
    return n
