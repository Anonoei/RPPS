from types import SimpleNamespace

import numpy as np

from .. import _accel
from ..base import Meta, Stage
from ..base.types import Category
from ..sequence.waveforms import Waveforms
from .. import _strings
_s = _strings.of(__name__)

def correlate(x, code: Waveforms, sps=1, method=None):
    """Correlate whole code periods of x (len a multiple of code.length*sps) with every waveform of the set (a chip Code or
    any Waveforms): (periods, code.count). Each correlation is normalized by the waveform's energy, so a signal that is the
    waveform times a symbol gives that symbol. method: the set's backend, "matrix" or "fft" (None: the cheaper)"""
    x = np.asarray(x)
    if x.dtype not in (np.complex64, np.complex128):
        x = x.astype(np.complex128)
    sps = int(sps)
    if len(x) % (code.length*sps):
        raise ValueError(_s.samples_is_not_a_whole_number(len_x=len(x), code_length=code.length, sps=sps))
    if _accel.native is not None and method is None and not np.iscomplexobj(code.waveforms) and np.all(np.abs(code.waveforms) == 1):
        return _accel.native.despread(x, np.ascontiguousarray(code.waveforms), sps) # (+-1 chips: the energy is the length)
    chip = x if sps == 1 else x.reshape(-1, sps).sum(axis=1) # Samples of each chip, summed
    return (code.correlate(chip, method) / (code.energy*sps)).astype(x.dtype)

class Despread(Stage):
    """Despread a direct-sequence signal: one value per code period, the correlation with the code

    The input is at `sps` samples per chip (from the stream's sps, or the argument), aligned to the code: the first
    `offset` samples (a code phase from acquisition) are skipped, then every N chips are one period. Output rates:
    Fs / (N*sps), 1 sample per symbol.

    code: a Code, or any Waveforms. index: which of its waveforms to correlate with (a set has more than one; a symbol
    that picks one of a set is rp.symbol.Keying's). offset: samples to skip at the start of the stream. sps: samples per
    chip
    """
    CATEGORY = Category.SYMBOL # The stage form of Spread.decode

    def __init__(self, code: Waveforms, index=0, offset=0, sps=None):
        if not 0 <= int(index) < code.count:
            raise ValueError(_s.index_the_code_has_sequences(index=index, code_count=code.count))
        self.code = code
        self.index = int(index)
        self.offset = int(offset)
        self.sps = None if sps is None else int(sps)
        self._one = Waveforms(code.name, code[self.index], code.rate)

    def new_state(self, meta: Meta):
        return SimpleNamespace(skip=self.offset, buf=None)

    def step(self, samples, st, meta: Meta):
        sps = self.sps if self.sps is not None else meta.isps
        if sps < 1:
            raise ValueError(_s.despread_needs_samples_per_chip(sps=sps))
        N = self._one.length * sps
        x = np.asarray(samples)
        if st.skip:
            cut = min(st.skip, len(x))
            x, st.skip = x[cut:], st.skip - cut
        if st.buf is not None and len(st.buf):
            x = np.concatenate((st.buf, x))
        n = len(x)//N*N
        st.buf = x[n:].copy()
        meta.op.Fs = meta.Fs / N
        meta.op.sps = 1
        if n == 0:
            return x[:0].astype(np.complex64 if x.dtype != np.complex128 else np.complex128)
        return correlate(x[:n], self._one, sps)[:, 0]
