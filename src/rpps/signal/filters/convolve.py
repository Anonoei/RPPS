"""FFT convolution for long filters"""
import numpy as np

from ... import _strings
from ..._sentinel import SENTINEL
from ...math.fft import fft, ifft, rfft
from .. import settings

_s = _strings.of(__name__)

def fft_pays(nx, nh):
    """Is convolving nx samples with nh taps cheaper by FFT blocks than directly"""
    return not (nh < settings.convolve.DIRECT or nx < settings.convolve.MIN_SIGNAL or nh*8 > nx)

def convolve(x, h, mode="full"):
    """Convolution of the signal `x` with the filter `h` by overlap-add FFT blocks when that is cheaper than `np.convolve`

    mode: "full" (len(x) + len(h) - 1 samples), "same" (len(x), centered on the full output) or "valid" (len(x) - len(h) + 1, no edges)
    Real and complex inputs; the result is float32 / complex64 when both inputs are single precision, else double.
    """
    if mode not in ("full", "same", "valid"):
        raise ValueError(_s.one_of(what="mode", choices=('full', 'same', 'valid'), got=mode))
    x = np.asarray(x); h = np.asarray(h)
    if x.ndim != 1 or h.ndim != 1:
        raise ValueError(_s.convolve_takes_1_d_signals())
    if len(x) < len(h) and mode == "valid": # Same as np.convolve: the shorter one is the filter
        x, h = h, x
    nx, nh = len(x), len(h)
    single = x.dtype in (np.float32, np.complex64) and h.dtype in (np.float32, np.complex64, np.float16)
    if not fft_pays(nx, nh):
        out = np.convolve(x, h, "full")
    else:
        cplx = np.iscomplexobj(x) or np.iscomplexobj(h)
        n = 1 << int(np.ceil(np.log2(8*nh)))        # FFT size: each block gives n - nh + 1 new samples
        step = n - nh + 1
        fwd = fft if cplx else rfft
        dt = (np.complex64 if single else np.complex128) if cplx else (np.float32 if single else np.float64) # (numpy 2 keeps single precision through the FFT)
        H = fwd(h.astype(dt), n)
        nout = nx + nh - 1
        nb = -(-nout//step)
        # Overlap-save: the blocks are overlapping windows of the zero-padded signal (rows of a strided view, no copy), each
        # row's valid part (its last `step` samples) is the output of one stretch, so the output is the rows end to end
        xp = np.zeros((nb - 1)*step + n, dtype=dt)
        xp[nh - 1:nh - 1 + nx] = x
        win = np.lib.stride_tricks.sliding_window_view(xp, n)[::step][:nb]
        out = np.empty(nb*step, dtype=dt)
        group = max(1, settings.convolve.GROUP//n) # rows per FFT call: bounded memory
        a = b = None
        if cplx: # (two arrays for every group: the blocks and their result in one, their transforms in the other)
            a, b = (np.empty((min(group, nb), n), dt) for _ in range(2))
        for g in range(0, nb, group):
            if cplx:
                m = min(group, nb - g)
                a[:m] = win[g:g + m]
                fft(a[:m], out=b[:m])
                b[:m] *= H
                y = ifft(b[:m], out=a[:m])
            else:
                y = np.fft.irfft(fwd(win[g:g + group], n, axis=1)*H, n, axis=1)
            out[g*step:(g + len(y))*step] = y[:, nh - 1:].reshape(-1)
        out = out[:nout]
    if mode == "same":
        s = (nh - 1)//2
        out = out[s:s + nx]
    elif mode == "valid":
        out = out[nh - 1:nx]
    dtype = (np.complex64 if np.iscomplexobj(out) else np.float32) if single else None
    return out.astype(dtype, copy=False) if dtype else out

def correlate(x, t):
    """sum_i x[n + i] conj(t[i]) at every n where the template t fits in x (len(x) - len(t) + 1 values, as
    np.correlate(x, t, "valid")), by FFT blocks when that is cheaper"""
    return convolve(x, np.conj(np.asarray(t)[::-1]), "valid")

class CorrelationBank:
    """Many short templates, each at its own offset, correlated with one signal: c_j[n] = sum_i x[n + offsets[j] + i]
    conj(`templates[j][i]`) (a long word correlated in segments: template j its segment j, offset j where that starts)

        bank = CorrelationBank([t0, t1, ...], [0, 85, ...])
        for start, C in bank.correlate(x, count):   # C: (templates, m) complex64, the outputs start .. start + m - 1
            ...

    Overlap-save: the signal's blocks are transformed once for every template (a matrix of blocks x bins), each template's
    spectrum is kept from when the bank is made, and each chunk of outputs takes one inverse FFT over the templates x
    blocks products. A template whose offset is q blocks and r samples in reads the blocks q on: the templates sorted by
    q, those of one q multiply one slice of the blocks (no gather); each one's outputs go to its row through a strided view
    of the row shifted back by r (no copy of the inverse's valid parts, no reordering). Templates shorter than the
    longest are padded at their end (the same sums). complex64."""
    def __init__(self, templates, offsets=None, block=SENTINEL):
        temps = [np.asarray(t).reshape(-1) for t in templates]
        if not temps or min(len(t) for t in temps) == 0:
            raise ValueError(_s.correlationbank_one_template_at_least_none())
        off = np.zeros(len(temps), int) if offsets is None else np.asarray(offsets, int).reshape(-1)
        if len(off) != len(temps) or (off < 0).any():
            raise ValueError(_s.correlationbank_an_offset_0_for_each())
        block = settings.convolve.BANK_BLOCK if block is SENTINEL else block
        self.l = l = max(len(t) for t in temps)
        self.n = n = 1 << int(np.ceil(np.log2(max(2, block*l))))
        self.step = s = n - l + 1
        self.offsets = off
        q, r = off//s, off % s
        self._order = order = np.argsort(q, kind="stable")
        self._r = [int(v) for v in r[order]]
        self._row = [int(v) for v in order]
        qs = q[order]
        edges = np.flatnonzero(np.diff(qs)) + 1
        self._groups = [(int(qs[a]), int(a), int(b)) for a, b in zip(np.r_[0, edges], np.r_[edges, len(qs)])]
        self._qmax = int(qs[-1])
        H = np.zeros((len(temps), n), np.complex64)
        for row, j in zip(H, self._order):
            t = temps[j]
            row[l - len(t):l] = np.conj(t[::-1]) # (the filter of template j padded at its end: zeros ahead of it, reversed)
        self._H = fft(H)

    def __len__(self):
        return len(self._H)

    def correlate(self, x, count):
        """(start, C) chunks of the outputs 0 .. count - 1: C (templates, m) in the templates' order, a view of an array
        the next chunk writes over (use it, or copy it, before asking for the next). x past its end reads as zeros (an
        output whose sums reach past it is partial)"""
        x = np.asarray(x)
        S, n, s, l = len(self._H), self.n, self.step, self.l
        if count <= 0:
            return
        k = max(1, min(64, settings.convolve.BANK_CHUNK//(S*n) - 1)) # output blocks a chunk
        out_blocks = -(-count//s)
        nb = out_blocks + self._qmax + k + 1 # (the last chunk's blocks, the furthest template's included)
        xp = np.zeros((nb - 1)*s + n, np.complex64)
        m = min(len(x), len(xp))
        xp[:m] = x[:m]
        X = fft(np.lib.stride_tricks.sliding_window_view(xp, n)[::s][:nb]) # (blocks, bins): once for every template
        P = np.empty((S, k + 1, n), np.complex64) # (the products, then their inverse in place)
        buf = np.empty((S, s + (k + 1)*s), np.complex64) # (a block's width ahead: a row shifted back by r < s starts there)
        it = buf.itemsize
        for b in range(0, out_blocks, k):
            for q, a, z in self._groups: # (templates sorted by q: each group one slice of the blocks)
                np.multiply(X[None, q + b:q + b + k + 1], self._H[a:z, None, :], out=P[a:z])
            Y = ifft(P, out=P)
            for i, (j, r) in enumerate(zip(self._row, self._r)): # output p of template j is its correlation's sample p + r
                view = np.lib.stride_tricks.as_strided(buf[j, s - r:], shape=(k + 1, s), strides=(s*it, it))
                view[...] = Y[i, :, l - 1:]
            e = min(count - b*s, k*s)
            yield b*s, buf[:, s:s + e]

def correlate_bank(x, templates):
    """`correlate(x, t)` for each row of `templates` (K, n), one at a time: complex64. The samples are transformed once for
    all of them, so many templates of one length cost about half what correlating each alone does"""
    x, t = np.asarray(x), np.asarray(templates)
    nx, nh = len(x), t.shape[1]
    if not fft_pays(nx, nh):
        for row in t:
            yield correlate(x, row).astype(np.complex64)
        return
    n = 1 << int(np.ceil(np.log2(8*nh))) # (overlap-save, as `convolve`)
    step = n - nh + 1
    nb = -(-(nx + nh - 1)//step)
    xp = np.zeros((nb - 1)*step + n, np.complex64)
    xp[nh - 1:nh - 1 + nx] = x
    X = fft(np.lib.stride_tricks.sliding_window_view(xp, n)[::step][:nb])
    group = max(1, settings.convolve.GROUP//n)
    a, b = (np.empty((min(group, nb), n), np.complex64) for _ in range(2))
    for row in t:
        H = fft(np.conj(row[::-1]).astype(np.complex64), n)
        out = np.empty(nb*step, np.complex64)
        for g in range(0, nb, group):
            m = min(group, nb - g)
            np.multiply(X[g:g + m], H, out=a[:m])
            y = ifft(a[:m], out=b[:m])
            out[g*step:(g + len(y))*step] = y[:, nh - 1:].reshape(-1)
        yield out[nh - 1:nx]
