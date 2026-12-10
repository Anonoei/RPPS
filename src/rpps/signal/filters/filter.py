from types import SimpleNamespace

import numpy as np

from ...base import Meta, Stage
from ...base.data import Data
from ...base.device import DeviceForm, SAMPLES
from ... import _accel
from .convolve import convolve, fft_pays
from .. import settings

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
    def stream(samples, taps, hist):
        """Filter a block. Returns (output, new history)"""
        keep = len(taps) - 1
        if hist is None:
            hist = np.zeros(keep, dtype=samples.dtype)
        if len(samples) == 0:
            return samples, hist
        buf = np.concatenate((hist, samples))
        kept = buf[len(buf)-keep:]
        taps = np.asarray(taps)
        live = np.flatnonzero(taps)
        if len(live) and len(live) < len(taps): # (the taps between the first and last that are not zero, on the part of
            first, last = live[0], live[-1]     # the buffer they reach)
            buf, taps = buf[keep - last:len(buf) - first], taps[first:last + 1]
        if (_accel.native is not None and buf.dtype == np.complex64 and taps.dtype.kind == "f"
                and (len(taps) <= settings.filter.NATIVE_TAPS or not fft_pays(len(buf), len(taps)))):
            # The C++ dot products (vectorised, on several threads) beat FFT blocks up to a few hundred taps, and
            # np.convolve (neither) wherever that would run
            out = _accel.native.fir_decimate(buf, np.ascontiguousarray(taps, dtype=np.float64), len(taps) - 1, 1, len(samples))
        else:
            out = convolve(buf, taps, "valid") # FFT blocks for a long filter on a long block, else np.convolve
        return out, kept

    def step(self, samples, st, meta: Meta):
        out, st.hist = self.stream(samples, st.taps, st.hist)
        meta.delay += (len(st.taps)-1) / 2 / meta.Fs
        return out

    def device_form(self, i, gpu, rows):
        """rpps.base.device"""
        if i.kind != SAMPLES:
            return None
        taps = np.asarray(self.new_state(Data(np.zeros(1, np.complex64), Fs=i.Fs, sps=i.sps).meta).taps)
        if not 1 < len(taps) <= gpu.max_fir_taps:
            return None
        stage = gpu.fir_stream(rows, taps)
        return DeviceForm(lambda x, flush: None if x is None else stage.push(x), i, stage=stage)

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
