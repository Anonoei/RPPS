"""Pulse shaping and its matched filter: the wave pair of a symbol pulse (rpps.wave, Wave pairs)

The pulses themselves are definitions (config/pulse, built by rp.signal.filters.load("pulse/...")); these apply them:

    Shape(sps, pulse)   transmit: `sps` samples a symbol, each symbol carrying the pulse (zero stuffing and the pulse, in
                        polyphase form, so the zeros are never multiplied: the same output as `Zeros(sps) + pulse`)
    Matched(pulse)      receive: the pulse time-reversed and conjugated, scaled so that pulse and matched filter give a
                        symbol back at the amplitude it was sent (unit=False: the taps as they are, an integrate-and-dump).
                        Its ends that hold next to none of its energy (settings.shape.TAIL) are zero, and not multiplied

It does not choose the sampling instant: that is timing recovery (rpps.sync.time).
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ..base.data import Data
from ..base.device import DeviceForm
from ..base.meta import Meta
from ..base.rows import Rows
from ..signal.filters.filter import FIR
from ..signal.sample.up import Interpolate
from . import settings


class Shape(Interpolate):
    """Symbols to `sps` samples a symbol, each carrying `pulse` (an FIR stage, a pulse definition)

    held: the pulse scaled so that a level held for symbols comes out as it is (its taps summing to sps), as a frequency
    pulse is: a symbol pulse (root-raised-cosine) that filters an FSK's levels before FM (M17, C4FM), where the level is
    the deviation sent. Otherwise a symbol pulse keeps its unit energy"""
    __slots__ = ("held",)
    def __init__(self, sps, pulse, held=False):
        super().__init__(int(sps), pulse)
        self.held = bool(held)

    def __str__(self):
        return f"Shape({self.ratio}, {self.filt}{', held' if self.held else ''})"

    def new_state(self, meta):
        st = super().new_state(meta)
        if self.held:
            st.phases = st.phases*(self.ratio/st.phases.sum())
        return st

class Matched(FIR):
    """The matched filter of `pulse` (an FIR stage): its taps reversed and conjugated, divided by sum |h|^2 when `unit`
    (the peak of pulse * matched filter), so a symbol of 1 comes back as 1. At the stream's end it gives its delay too
    (half its taps, of the input's zeros): Shape sends the pulse's tail, so a stream that ends with the signal still
    has its last symbols' peaks"""
    __slots__ = ("pulse", "unit", "sps")
    def __init__(self, pulse, unit=True, sps=None):
        self.pulse, self.unit = pulse, bool(unit)
        self.sps = sps # For a stream that carries none (a burst cutter given no symbol rate)

    def __str__(self):
        return f"Matched({self.pulse})"

    def make_taps(self, meta):
        if self.sps and not meta.sps:
            meta = Meta(meta.Fs, self.sps, meta.cf)
        taps = np.conj(np.asarray(self.pulse.new_state(meta).taps)[::-1])
        # As many from each end as together hold no more than TAIL of the energy: a root-raised-cosine of 25 symbols
        # keeps 11 of them at a roll-off of 0.35, nearly all at 0.05
        power = np.abs(taps)**2
        ends = np.cumsum(power[:len(taps)//2] + power[::-1][:len(taps)//2])
        cut = int(np.searchsorted(ends, settings.shape.TAIL*power.sum(), side="right"))
        # (zeroed, not cut off: the filter's delay, which says where a burst's symbols fall, stays the pulse's)
        taps[:cut] = 0
        taps[len(taps) - cut:] = 0
        return taps

    def new_state(self, meta):
        taps = np.asarray(self.make_taps(meta))
        if self.unit:
            taps = taps/np.sum(np.abs(taps)**2)
        if taps.dtype.kind == "c" and not np.any(taps.imag):
            taps = taps.real
        return SimpleNamespace(taps=taps, hist=None)

    def step(self, samples, st, meta):
        if meta.flush:
            samples = np.concatenate((samples, np.zeros(self._tail(st), np.asarray(samples).dtype)))
        return super().step(samples, st, meta)

    def rows_form(self, i, rows, gpu=None):
        """rpps.base.rows: the streams filtered together, the delay's zeros after them at the end, as `step`"""
        form = self._filtering(i, rows, gpu)
        if form is None:
            return None
        meta = Data(np.zeros(1, np.complex64), Fs=i.Fs, sps=i.sps).meta
        tail = self._tail(self.new_state(meta))

        def push(x, flush):
            if not flush or not tail:
                return form.push(x, flush)
            # (the stream's end, once: the delay's zeros after what came, on the host)
            if gpu is None:
                items = [np.zeros(0, np.complex64) if x is None else x.row(r) for r in range(rows)]
                return form.push(Rows.of([np.concatenate((a, np.zeros(tail, a.dtype))) for a in items]), flush)
            x = np.zeros((rows, 0), np.complex64) if x is None else x if isinstance(x, np.ndarray) else x.numpy()
            return form.push(np.concatenate((x, np.zeros((rows, tail), x.dtype)), axis=1), flush)
        return DeviceForm(push, replace(form.out, cap=form.out.cap + tail), stage=form.stage) # (a last push: the tail more)

    @staticmethod
    def _tail(st):
        return (len(st.taps) - 1)//2
