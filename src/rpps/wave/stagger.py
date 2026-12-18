from types import SimpleNamespace

import numpy as np

from .. import _strings
from ..base import Stage
from ..base.device import SAMPLES, DeviceForm
from ..base.rows import Rows
from . import settings

_s = _strings.of(__name__)

class Stagger(Stage):
    """Offset one rail of a complex signal by a part of a symbol: the stagger of O-QPSK

        tx = symbols + Zeros(sps) + halfsine + Stagger()             # Q half a symbol after I
        rx = samples + Stagger(rail="i") + ...                       # I delayed to line up with Q again

    A carrier phase offset mixes I into Q while Q is still late, so take it off the staggered signal *before* `Stagger(rail="i")`
    (a loop that works on the aligned symbols is too late).

    rail: which of "q" (imaginary part) or "i" (real part) is delayed. delay: symbols, 0.5 for O-QPSK; delay * samples per
    symbol must be within settings.stagger.ERROR symbols of a whole number, and is rounded to it. The delayed rail is zero for the first samples and its last ones stay held in the
    stage: a stream that ends has them still inside (a receiver delaying I loses nothing it needs)
    """
    def __init__(self, rail="q", delay=0.5):
        if rail not in ("i", "q"):
            raise ValueError(_s.one_of(what="rail", choices=('i', 'q'), got=rail))
        self.rail, self.delay = rail, float(delay)

    def __str__(self):
        return f"Stagger({self.rail})"

    def _samples(self, meta):
        n = self.delay*meta.sps
        if meta.sps < 1 or abs(n - round(n)) > max(1e-6, settings.stagger.ERROR*meta.sps):
            raise ValueError(_s.stagger_of_symbol_s_needs_close(delay=self.delay, settings_stagger_error=settings.stagger.ERROR, n=n, meta_sps=meta.sps))
        return int(round(n))

    def new_state(self, meta):
        return SimpleNamespace(held=np.zeros(self._samples(meta), dtype=np.float32))

    def step(self, samples, st, meta):
        x = np.asarray(samples)
        if x.dtype.kind != "c":
            raise ValueError(_s.stagger_needs_a_complex_signal_i())
        rail = x.imag if self.rail == "q" else x.real
        joined = np.concatenate((st.held, rail.astype(np.float32)))
        late, st.held = joined[:len(x)], joined[len(x):].copy()
        if self.rail == "i": # Realigning the rails: the data now comes out `delay` symbols later (transmit timing follows I)
            meta.delay += len(st.held)/meta.Fs
        keep = x.real if self.rail == "q" else x.imag
        out = np.empty(len(x), dtype=np.complex64)
        if self.rail == "q":
            out.real, out.imag = keep, late
        else:
            out.real, out.imag = late, keep
        return out

    def rows_form(self, i, rows, gpu=None):
        """rpps.base.rows: the streams' rails together. gpu: on that backend"""
        if gpu is None:
            if type(self).step is not Stagger.step:
                return super().rows_form(i, rows)
            stage = _StaggerRows(self.rail, self._samples(i), rows)
            return DeviceForm(stage.push, i, stage=stage)
        if i.kind != SAMPLES or i.real or type(self).step is not Stagger.step or not (n := self._samples(i)):
            return None
        stage = gpu.lag_stream(rows, n, how="delay_re" if self.rail == "i" else "delay_im")
        return DeviceForm(lambda x, flush: None if x is None else stage.push(x), i, stage=stage)

class _StaggerRows:
    """Stagger over rows: each one's late rail beside it"""
    def __init__(self, rail, n, rows):
        self.rail, self.held = rail, np.zeros((rows, n), np.float32)

    def restart(self, r):
        self.held[r] = 0

    def push(self, x, flush):
        if x is None or not x.x.shape[1]:
            return Rows(np.zeros((len(self.held), 0), np.complex64))
        if x.x.dtype.kind != "c":
            raise ValueError(_s.stagger_needs_a_complex_signal_i())
        joined = np.concatenate((self.held, (x.x.imag if self.rail == "q" else x.x.real).astype(np.float32)), axis=1)
        late, d = joined[:, :x.x.shape[1]], self.held.shape[1]
        self.held = np.take_along_axis(joined, x.n[:, None] + np.arange(d), axis=1)
        out = np.empty(x.x.shape, np.complex64)
        out.real, out.imag = (x.x.real, late) if self.rail == "q" else (late, x.x.imag)
        return Rows(out, x.n.copy())
