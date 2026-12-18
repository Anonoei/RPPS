from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ... import _accel
from ...base import Meta, Stage
from ...base.data import Data
from ...base.device import SAMPLES, DeviceForm
from ...base.pieces import in_pieces
from ...base.rows import Rows
from ...math.fft import fft, ifft, padded_length
from .. import settings
from .convolve import convolve, fft_pays


class Filter(Stage):
    pass

class FIR(Filter):
    """Causal FIR that carries its history across blocks: len(out) == len(in). Zeros at the ends of its taps are not
    multiplied (they still delay)"""
    def make_taps(self, meta: Meta):
        raise NotImplementedError()

    def new_state(self, meta: Meta):
        taps = np.asarray(self.make_taps(meta))
        return SimpleNamespace(taps=taps, hist=None)

    @staticmethod
    def stream(samples, taps, hist, dtype=None):
        """Filter a block. Returns (output, new history). dtype: what a long block's output may be kept as: its direct
        sums are then made in pieces (rpps.base.pieces), the same values, without a double copy of the whole block"""
        keep = len(taps) - 1
        if hist is None:
            hist = np.zeros(keep, dtype=samples.dtype)
        if len(samples) == 0:
            return samples, hist
        buf = np.concatenate((hist, samples))
        kept = buf[len(buf)-keep:]
        taps = np.asarray(taps)
        reach, taps = _live(taps, len(buf))
        buf = buf[reach]
        if _direct(buf, taps):
            # The C++ dot products (vectorized, on several threads) beat FFT blocks up to a few hundred taps, and
            # np.convolve (neither) wherever that would run
            out = _accel.native.fir_decimate(buf, np.ascontiguousarray(taps, dtype=np.float64), len(taps) - 1, 1, len(samples))
        elif dtype is not None and not fft_pays(len(buf), len(taps)):
            out = in_pieces(lambda v: np.convolve(v, taps, "valid"), buf, len(samples), len(taps) - 1, dtype)
        else:
            out = convolve(buf, taps, "valid") # FFT blocks for a long filter on a long block, else np.convolve
        return out, kept

    def step(self, samples, st, meta: Meta):
        single = samples.dtype in (np.float32, np.complex64) # (a stage's output is single precision: `Data.apply`)
        dtype = np.result_type(samples.dtype, np.complex64 if np.iscomplexobj(st.taps) else np.float32) if single else None
        out, st.hist = self.stream(samples, st.taps, st.hist, dtype)
        meta.delay += (len(st.taps)-1) / 2 / meta.Fs
        return out

    def rows_form(self, i, rows, gpu=None):
        """rpps.base.rows: the streams filtered together. gpu: on that backend"""
        if gpu is None and (type(self).step is not FIR.step or type(self).new_state is not FIR.new_state):
            return super().rows_form(i, rows) # (a filter that does more than FIR does)
        return self._filtering(i, rows, gpu)

    def _filtering(self, i, rows, gpu):
        """`rows_form` of the taps alone, for a subclass that knows the rest of its step"""
        if gpu is None:
            taps = np.asarray(self.new_state(Data(np.zeros(1, np.complex64), Fs=i.Fs, sps=i.sps).meta).taps)
            stage = _FIRRows(taps, rows)
            def push(x, flush):
                y = stage.push(x, flush)
                # (real samples through real taps stay real, as `step` gives them)
                if x is not None and not np.iscomplexobj(x.x) and not np.iscomplexobj(taps) and np.iscomplexobj(y.x):
                    return Rows(y.x.real.copy(), y.n)
                return y
            return DeviceForm(push, i, stage=stage)
        if i.kind != SAMPLES:
            return None
        taps = np.asarray(self.new_state(Data(np.zeros(1, np.complex64), Fs=i.Fs, sps=i.sps).meta).taps)
        if not 1 < len(taps) <= gpu.max_fir_taps:
            return None
        stage = gpu.fir_stream(rows, taps)
        return DeviceForm(lambda x, flush: None if x is None else stage.push(x),
                          replace(i, real=i.real and not np.iscomplexobj(taps)), stage=stage)

def _live(taps, n):
    """(the part of a buffer of history and n - len(taps) + 1 samples that the taps reach, the taps between the first and
    the last that are not zero)"""
    live = np.flatnonzero(taps)
    if not len(live) or len(live) == len(taps):
        return slice(None), taps
    first, last = live[0], live[-1]
    return slice(len(taps) - 1 - last, n - first), taps[first:last + 1]

def _direct(buf, taps):
    """Whether the C++ dot products (vectorized, on several threads) filter `buf`: they beat FFT blocks up to a few hundred
    taps, and np.convolve (neither) wherever that would run"""
    return (_accel.native is not None and buf.dtype == np.complex64 and taps.dtype.kind == "f"
            and (len(taps) <= settings.filter.NATIVE_TAPS or not fft_pays(buf.shape[-1], len(taps))))

def _end_to_end(buf, taps, start, n):
    """The C++ dot products of rows of buf (rows, L), each row's `n` outputs from `start`, all rows in one call (what
    straddles two rows is left out): for short rows, where a call a row costs more than its work"""
    rows, L = buf.shape
    taps, m = np.ascontiguousarray(taps, np.float64), len(taps) - 1
    flat = buf.reshape(-1)
    out = _accel.native.fir_decimate(flat, taps, m, 1, len(flat) - m)
    return np.lib.stride_tricks.as_strided(out[start:], (rows, n), (L*out.itemsize, out.itemsize)).copy()

class _FIRRows:
    """A FIR over rows: their histories side by side, and one block method for all of them"""
    def __init__(self, taps, rows):
        self.taps = taps
        self.hist = np.zeros((rows, len(taps) - 1), np.complex64)

    def restart(self, r):
        self.hist[r] = 0

    def push(self, x, flush):
        if x is None:
            return Rows(np.zeros((len(self.hist), 0), np.complex64))
        keep, n = len(self.taps) - 1, x.x.shape[1]
        if not x.full or n >= settings.filter.ROWS_ALONE: # (streams out of step, or long blocks: each its own)
            out = []
            for r in range(len(x)):
                y, hist = FIR.stream(x.row(r), self.taps, self.hist[r])
                if len(x.row(r)):
                    self.hist[r] = hist
                out.append(y)
            return Rows.of(out)
        if not n:
            return x
        buf = np.concatenate((self.hist, x.x), axis=1).astype(np.complex64, copy=False)
        self.hist = buf[:, buf.shape[1] - keep:].copy()
        reach, taps = _live(self.taps, buf.shape[1])
        if _direct(buf, taps):
            return Rows(_end_to_end(buf, taps, reach.start or 0, n), x.n)
        if fft_pays(buf.shape[1], len(self.taps)):
            size = padded_length(buf.shape[1])
            X = fft(buf, size, axis=-1)
            X *= fft(self.taps.astype(np.complex64), size)
            return Rows(ifft(X, axis=-1)[:, keep:keep + n].copy(), x.n)
        return Rows(np.stack([FIR.stream(row[keep:], self.taps, row[:keep])[0] for row in buf]), x.n)

class ShiftDecimate(Stage):
    """The spectrum shifted by `fo` Hz, then FIRDecimate(filt, ratio): what rp.signal.filters.ShiftFreq(fo) and that give,
    without a shifted copy of the whole block (the front of a channelizer, whose blocks are the largest)"""
    def __init__(self, fo, filt, ratio):
        self.fo, self.filt, self.ratio = float(fo), filt, int(ratio)

    def __str__(self):
        return f"ShiftDecimate({self.fo:g}, {self.filt}, {self.ratio})"

    def new_state(self, meta: Meta):
        return SimpleNamespace(taps=np.asarray(self.filt.new_state(meta).taps), hist=None, off=0, phase=0.0)

    def step(self, samples, st, meta: Meta):
        inc = 2*np.pi*self.fo/meta.Fs
        meta.delay += (len(st.taps)-1) / 2 / meta.Fs
        meta.op.cf += self.fo
        meta.op.Fs /= self.ratio
        meta.op.sps /= self.ratio
        n, D, keep = len(samples), self.ratio, len(st.taps) - 1
        if not n:
            return samples
        if st.hist is None:
            st.hist = np.zeros(keep, dtype=samples.dtype)
        buf = np.concatenate((st.hist, samples)) # (unshifted: the history is turned with the block it goes into)
        st.hist = buf[len(buf)-keep:]
        phase = st.phase - inc*keep # (of buf[0])
        st.phase = (st.phase + inc*n) % (2*np.pi)
        off, count = st.off, len(range(st.off, n, D)) # (the next to keep, in this block)
        st.off = off + count*D - n
        if not count:
            return np.zeros(0, np.result_type(buf.dtype, np.complex64))
        if _accel.native is not None and buf.dtype == np.complex64 and st.taps.dtype.kind == "f":
            return _accel.native.shift_decimate(buf, np.ascontiguousarray(st.taps, dtype=np.float64), phase, inc,
                                                keep + off, D, count)
        turned = (buf*np.exp(1j*(phase + inc*np.arange(len(buf))))).astype(np.result_type(buf.dtype, np.complex64))
        return convolve(turned, st.taps, "valid")[off::D].astype(turned.dtype)

class FIRDecimate(Stage):
    """A FIR filter and every `ratio`th of its output from the first, only those worked out: what `filt` and then
    rp.signal.Decimate(ratio) give, at a `ratio`th of the filtering. filt: a FIR (its taps, designed for the stream)"""
    def __init__(self, filt, ratio):
        self.filt, self.ratio = filt, int(ratio)

    def __str__(self):
        return f"FIRDecimate({self.filt}, {self.ratio})"

    def new_state(self, meta: Meta):
        return SimpleNamespace(taps=np.asarray(self.filt.new_state(meta).taps), hist=None, off=0)

    def step(self, samples, st, meta: Meta):
        meta.delay += (len(st.taps)-1) / 2 / meta.Fs
        meta.op.Fs /= self.ratio
        meta.op.sps /= self.ratio
        n, D, keep = len(samples), self.ratio, len(st.taps) - 1
        if not n:
            return samples
        if st.hist is None:
            st.hist = np.zeros(keep, dtype=samples.dtype)
        buf = np.concatenate((st.hist, samples))
        st.hist = buf[len(buf)-keep:]
        off, count = st.off, len(range(st.off, n, D)) # (the next to keep, in this block)
        st.off = off + count*D - n
        if not count:
            return buf[:0].astype(np.result_type(buf, st.taps))
        if (_accel.native is not None and buf.dtype == np.complex64 and st.taps.dtype.kind == "f"
                and (len(st.taps) <= D*settings.filter.NATIVE_TAPS or not fft_pays(len(buf), len(st.taps)))):
            return _accel.native.fir_decimate(buf, np.ascontiguousarray(st.taps, dtype=np.float64), keep + off, D, count)
        return convolve(buf, st.taps, "valid")[off::D]
