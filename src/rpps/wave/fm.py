from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ..base import Stage
from ..base import settings
from ..base.device import DeviceForm, DeviceIn, SAMPLES
from ..base.pieces import in_pieces
from ..base.rows import Rows

class FM(Stage):
    """Frequency modulator: a shaped level signal becomes a constant-envelope signal whose frequency follows it. The phase is
    continuous across samples and blocks, so FSK, GFSK, GMSK, 4FSK and C4FM are this and a pulse

        levels + Zeros(sps) + pulse + FM(h)          # a held level a is a tone of a*h/step cycles per symbol

    h: modulation index, the frequency spacing of neighbouring levels in cycles per symbol (0.5: MSK; BLE 0.5; 4FSK C4FM 1/3...).
    step: the distance between neighbouring levels of the signal (2 for levels -1 +1 or -3 -1 +1 +3). The signal must be at
    meta.sps >= 1 samples per symbol, and real; its pulse should leave a held level at unit gain (rp.signal.filters shaping `rect`,
    `gaussian`).
    deviation: analog FM instead (broadcast, voice): a level of 1.0 is this many Hz off the carrier, whatever the symbol rate
    (`FM(deviation=75e3)`; the matching `FMDemod(deviation=75e3)` gives the levels back).
    """
    def __init__(self, h=0.5, step=2.0, deviation=None):
        self.h, self.level_step = float(h), float(step) # not `step`: that is the Stage method
        self.deviation = None if deviation is None else float(deviation)

    def new_state(self, meta):
        return SimpleNamespace(phase=0.0)

    def step(self, samples, st, meta):
        x = np.asarray(samples)
        if x.dtype.kind == "c":
            x = x.real
        if self.deviation is not None:
            inc = 2*np.pi*self.deviation/meta.Fs*x.astype(np.float64)
        else:
            if meta.sps < 1:
                raise ValueError(f"FM needs samples per symbol >= 1, got {meta.sps}: set sps on the stream or upsample first")
            inc = 2*np.pi*self.h/(self.level_step*meta.sps)*x.astype(np.float64)
        ph = st.phase + np.cumsum(inc)
        if len(ph):
            st.phase = float(ph[-1] % (2*np.pi))
        return np.exp(1j*ph).astype(np.complex64)

def discriminate(x, Fs=None):
    """Instantaneous frequency between samples, arg(x[n] conj(x[n-1])): radians a sample, or Hz given the sample rate Fs.
    len(x) - 1 values (`FMDemod` carries the last sample across blocks)"""
    x = np.asarray(x)
    w = np.angle(x[1:]*np.conj(x[:-1]))
    return w if Fs is None else w*Fs/(2*np.pi)

def fm_gain(h, sps, step=2.0):
    """The `FMDemod` gain that gives back the levels `FM(h, step)` was fed at `sps` samples per symbol"""
    return -step*sps/(2*np.pi*h)

class FMDemod(Stage):
    """Quadrature FM demodulator as a stream stage: the last sample carries across blocks

    gain: what one radian per sample becomes (`fm_gain` gives the one that returns FM's levels); or deviation: Hz that become
    a level of 1.0 (analog FM: `FMDemod(deviation=75e3)`), worked out from the sample rate when it runs"""
    __slots__ = ("gain", "deviation")
    def __init__(self, gain=0.5, deviation=None):
        self.gain = gain
        self.deviation = None if deviation is None else float(deviation)

    def new_state(self, meta):
        return SimpleNamespace(last=None)

    def step(self, samples, st, meta):
        if len(samples) == 0:
            return np.zeros(0, dtype=np.float32)
        last = samples[0] if st.last is None else st.last
        st.last = samples[-1]
        z = np.concatenate(([last], samples))
        gain = self.gain if self.deviation is None else -meta.Fs/(2*np.pi*self.deviation)
        dtype = np.float32 if z.dtype in (np.float32, np.complex64) else np.float64
        return in_pieces(lambda v: -gain*discriminate(v), z, len(samples), 1, dtype)

    def _gain(self, Fs):
        return self.gain if self.deviation is None else -Fs/(2*np.pi*self.deviation)

    def rows_form(self, i, rows, gpu=None):
        """rpps.base.rows: the streams demodulated together. gpu: the levels as samples of no imaginary part"""
        if gpu is None:
            if type(self).step is not FMDemod.step:
                return super().rows_form(i, rows)
            stage = _FMRows(self._gain(i.Fs), rows)
            return DeviceForm(stage.push, i, stage=stage)
        if i.kind != SAMPLES or i.real or type(self).step is not FMDemod.step:
            return None
        stage = gpu.lag_stream(rows, gain=self._gain(i.Fs), how="discriminate")
        return DeviceForm(lambda x, flush: None if x is None else stage.push(x), replace(i, real=True), stage=stage)

class _FMRows:
    """FMDemod over rows: each one's last sample beside it"""
    def __init__(self, gain, rows):
        self.gain = gain
        self.last = np.zeros(rows, np.complex128)
        self.started = np.zeros(rows, bool)

    def restart(self, r):
        self.started[r] = False

    def push(self, x, flush):
        rows = len(self.last)
        if x is None or not x.x.shape[1]:
            return Rows(np.zeros((rows, 0), np.float32))
        kind = x.x.dtype
        out = np.empty(x.x.shape, np.float32 if kind in (np.float32, np.complex64) else np.float64)
        given = x.n > 0
        first = np.where(self.started, self.last, x.x[:, 0]).astype(kind)
        last = first
        step = max(settings.memory.CHUNK//rows, 1) # (a piece of each row at a time: the temporaries stay a chunk)
        for a in range(0, x.x.shape[1], step):
            v = x.x[:, a:a + step]
            z = np.concatenate((last[:, None], v), axis=1)
            out[:, a:a + step] = -self.gain*np.angle(z[:, 1:]*np.conj(z[:, :-1]))
            last = v[:, -1]
        self.last = np.where(given, x.x[np.arange(rows), np.maximum(x.n - 1, 0)], self.last)
        self.started |= given
        return Rows(out, x.n.copy())
