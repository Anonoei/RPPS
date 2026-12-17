"""A preamble at the start of a burst: where it is, and the carrier offset its repetition gives

    bursts = src(65536) + rp.sync.Burst(win=100, min_s=30e-6)
    for b in bursts + rp.sync.Preamble(ltf_symbol, repeat=64, offset=-192, correct=True):  # 802.11a/g: STF start, CFO off
        ...

Found once per stream: a stream is one burst after `rp.sync.Burst`. Until it is found the samples are held (up to `search`
samples of candidate starts, or the stream's end); then the output starts at the preamble (plus `offset`), placed at its
absolute position, and the rest of the stream passes. Not found: nothing comes out, and `est[name]["found"]` is False.
"""
from types import SimpleNamespace

import numpy as np

from .. import _strings
from ..base.control import anchor
from ..base.data import Data
from ..base.device import DeviceForm
from ..base.rows import Rows
from ..base.rpps import Stage
from ..math.fft import fft, ifft, padded_length
from ..signal.filters.convolve import correlate, fft_pays

_s = _strings.of(__name__)


class Preamble(Stage):
    """Find a burst's preamble: a known waveform, or a repeated one (Schmidl & Cox)

    template: the preamble's samples at the stream's rate (an 802.11 LTF symbol, an LTE PSS); its start is where the
        normalized correlation |sum x t*| / sqrt(sum |x|^2 sum |t|^2) (1: the template exactly, scaled and turned) is
        highest, if at least `gate`. A template that repeats in the preamble matches each copy: give all the copies
        (802.11's two LTF symbols). A carrier offset turns the preamble over its length and lowers the metric: about
        sinc(offset x length / Fs) (40 kHz over 128 samples at 20 MS/s: 0.89). None: the repetition alone finds it, Schmidl & Cox's C over `window` samples at lag
        `repeat`: among the starts where |C|/P reaches `gate`, the first where |C| is at its plateau (97% of its peak;
        |C|/P alone rises before the window is all in the preamble)
    repeat: the preamble repeats after this many samples (802.11 STF 16, LTF 64): the carrier offset is the angle of the
        repetition, -angle(sum x[n] x*[n + repeat]) Fs / (2 pi repeat), over `window` samples from the start found
        (default: the template's length). correct: take that offset off the output. unwrap: the repetition gives the offset only to
        within Fs/repeat; which of those it is comes from the samples' mean frequency over the window (an FM or FSK preamble
        whose own mean frequency is 0: AIS's training sequence)
    search: candidate starts examined (None: the whole stream, which then waits for its end). offset: the output starts
        this many samples after the preamble's start (negative: before it; 802.11 STF before the LTF)
    A block of several channels (n, C) (receive antennas, one oscillator and clock) gives one start and carrier offset: the
    template's correlation powers and the energies summed over the channels, the repetition's sums too.
    A real stream (an FSK discriminator's output) is matched by the correlation coefficient: the template and the stream's
    window with their means taken off (a carrier offset there is a constant), positive only. The offset, the level b of
    the fit x = a template + b over the match, is est["level"]; `correct` takes it off the output.
    first: the template's sample at its first symbol's peak; span: its samples up to the tail its pulses leave (its symbols
    times the samples a symbol; None: all of it); pending: the template comes later (`set_template`: a profile makes it
    from its own transmit side). `attach_tx()`: the transmit side, which sends this template (PreambleTx).
    Estimates in stream.est[name]: found, pos (absolute), start (where the output begins), metric, cfo [Hz] (with repeat), and where the symbols are:
    phase [rad] (a complex template, with `correct`: the carrier's phase at the match, taken off too), first (the absolute sample of the first symbol's peak), delay and Fs (the group delay and rate there; known timing
    with an `anchor` places its grid by them)."""
    CONTROLS = {}

    def __init__(self, template=None, repeat=None, window=None, search=None, gate=0.5, offset=0, correct=False, name="preamble",
                 first=0, pending=False, span=None, unwrap=False):
        self.unwrap = bool(unwrap)
        if template is None and not pending and (repeat is None or window is None):
            raise ValueError(_s.preamble_a_template_or_a_repetition())
        self.repeat, self.search, self.gate, self.offset = repeat, search, float(gate), int(offset)
        self._window = window
        self.correct, self.name = correct, name
        self.template, self.first, self.window, self.span = None, 0, None, None
        if template is not None:
            self.set_template(template, first, span)
        else:
            self.window = None if window is None else int(window)

    def set_template(self, template, first=0, span=None):
        """The waveform to find, its sample at the first symbol's peak, and its samples up to its pulses' tail"""
        t = np.asarray(template)
        if t.dtype.kind == "c" and np.max(np.abs(t.imag), initial=0.0) <= 1e-6*np.max(np.abs(t), initial=1.0):
            t = t.real # (real levels made from complex points: BPSK)
        self.template = t.astype(np.complex128) if t.dtype.kind == "c" else t.astype(np.float64)
        self.first = int(first)
        self.span = len(self.template) if span is None else int(span)
        if not 0 <= self.span <= len(self.template):
            raise ValueError(_s.preamble_span_is_within_the_template())
        self.window = int(self._window) if self._window is not None else len(self.template)

    def attach_tx(self):
        """The transmit side: a PreambleTx that sends this preamble's template (the one set now or later)"""
        return PreambleTx(self)

    def __str__(self):
        return f"Preamble({'template' if self.template is not None else f'repeat {self.repeat}'})"

    def new_state(self, meta):
        return SimpleNamespace(buf=None, base=None, found=None, start=None, w=0.0, est={"found": False}, ahead=None)

    def _need(self):
        """Samples after the last candidate start a decision needs"""
        n = len(self.template) if self.template is not None else self.window + self.repeat
        if self.repeat is not None:
            n = max(n, self.window + self.repeat)
        return n

    def _lead(self, x):
        """Samples of the template that may lie before the stream's first: the tail a complex template's pulses leave
        ahead of its first symbol (`first`, the symbol's peak), which holds next to no energy. A burst cut where the
        power rises starts inside it"""
        if self.template is None or self.template.dtype.kind != "c" or x.dtype.kind != "c":
            return 0
        return self.first

    def _locate(self, x):
        """(index, metric) of the preamble in x, or None"""
        if self.template is None and self.repeat is None:
            raise ValueError(_s.no_template_yet_a_profile_makes(value=self))
        real, x, before = self._prepared(x)
        if self.template is not None:
            t = self.template
            if len(x) < len(t):
                return None
            if real: # Correlation coefficient: the means off (a carrier offset in a discriminator's output is one)
                t = t - t.mean()
                c = correlate(x, t)
            elif x.ndim == 2:
                c = np.sqrt(sum(np.abs(correlate(col, t))**2 for col in x.T))
            else:
                c = np.abs(correlate(x, t)) # sum x[n+i] t*[i]
            return self._best(x, c, real, before)
        lag, W = self.repeat, self.window
        if len(x) < W + lag:
            return None
        prod = x[:-lag]*np.conj(x[lag:])
        later = np.abs(x[lag:])**2
        if x.ndim == 2:
            prod, later = prod.sum(axis=1), later.sum(axis=1)
        cs = np.cumsum(np.r_[0, prod])
        cp = np.cumsum(np.r_[0.0, later])
        C, P = cs[W:] - cs[:-W], cp[W:] - cp[:-W]
        m = np.abs(C)/np.maximum(P, 1e-30)
        if self.search is not None:
            m, C = m[:self.search], C[:self.search]
        ok = m >= self.gate
        if not ok.any():
            return None
        a = np.abs(C)
        hit = np.nonzero(ok & (a >= 0.97*a[ok].max()))[0]
        return int(hit[0]), float(m[hit[0]])

    def _prepared(self, x):
        """(whether it is matched as real, the samples as searched, how many zeros were put before them)"""
        real = x.dtype.kind != "c" and (self.template is None or self.template.dtype.kind != "c")
        x = x.astype(np.float64 if real else np.complex128)
        before = self._lead(x) if self.template is not None else 0
        if before:
            x = np.concatenate((np.zeros((before, *x.shape[1:]), x.dtype), x))
        return real, x, before

    def _best(self, x, c, real, before):
        """(index, metric) of the best start given the template's correlation `c` with x, or None under the gate"""
        t = self.template
        L = len(t)
        power = np.abs(x)**2 if x.ndim == 1 else np.sum(np.abs(x)**2, axis=1)
        e = np.cumsum(np.r_[0.0, power])
        ex = e[L:] - e[:-L]
        if real:
            t = t - t.mean()
            s1 = np.cumsum(np.r_[0.0, x])
            ex = ex - (s1[L:] - s1[:-L])**2/L
        m = c/np.sqrt(np.maximum(ex, 1e-30)*np.sum(np.abs(t)**2))
        if self.search is not None:
            m = m[:self.search + before]
        i = int(np.argmax(m))
        return (i - before, float(m[i])) if m[i] >= self.gate else None

    def _locate_rows(self, xs):
        """`_locate` of each of `xs`: the template's correlations of all of them by one FFT where that pays"""
        t = self.template
        if t is None or len(xs) < 2 or any(x.ndim != 1 for x in xs):
            return [self._locate(x) for x in xs]
        hits = [None]*len(xs)
        ready = [self._prepared(x) for x in xs]
        for kind in (False, True):
            at = [k for k, (real, x, _) in enumerate(ready) if real == kind and len(x) >= len(t)]
            n = max((len(ready[k][1]) for k in at), default=0)
            if len(at) < 2 or not fft_pays(n, len(t)):
                for k in at:
                    hits[k] = self._locate(xs[k])
                continue
            a = np.zeros((len(at), n), np.complex128)
            for row, k in zip(a, at):
                row[:len(ready[k][1])] = ready[k][1]
            u = t - t.mean() if kind else t
            size = padded_length(n) # (the starts 0 .. n - L of a circular correlation this long wrap nothing)
            c = ifft(fft(a, size, axis=-1)*np.conj(fft(u.astype(np.complex128), size)), axis=-1)
            for row, k in zip(c, at):
                _, x, before = ready[k]
                c_ = row[:len(x) - len(t) + 1]
                hits[k] = self._best(x, c_.real if kind else np.abs(c_), kind, before)
        return hits

    def rows_form(self, i, rows, gpu=None):
        """rpps.base.rows: the rows' searches made together, what follows each one's find as `step` does it. gpu: none yet"""
        if gpu is not None:
            return None
        if type(self).step is not Preamble.step:
            return super().rows_form(i, rows)
        stage = _PreambleRows(self, i, rows)
        return DeviceForm(stage.push, i, stage=stage)

    def _cfo(self, x, i, Fs):
        lag, W = self.repeat, self.window
        seg = x[i:i + W + lag].astype(np.complex128)
        if len(seg) < lag + 1:
            return 0.0
        acc = np.sum(seg[:-lag]*np.conj(seg[lag:]))
        f = float(-np.angle(acc)*Fs/(2*np.pi*lag))
        if self.unwrap: # The alias nearest the mean frequency
            coarse = np.angle(np.sum(seg[1:]*np.conj(seg[:-1])))*Fs/(2*np.pi)
            f += round((coarse - f)*lag/Fs)*Fs/lag
        return float(f)

    def _due(self, held, flush):
        """Whether the search is made now, with `held` samples"""
        return flush or (self.search is not None and held >= self.search + self._need())

    def step(self, x, st, meta):
        x = np.asarray(x)
        if st.found is False: # Given up on: this stream has no preamble
            return x[:0]
        if st.found:
            return self._out(x, meta.pos, st, meta)
        if st.buf is None:
            st.buf, st.base = x[:0], meta.pos
        st.buf = np.concatenate((st.buf, x))
        if not self._due(len(st.buf), meta.flush):
            return x[:0]
        hit = self._locate(st.buf) if st.ahead is None else st.ahead[0]
        st.ahead = None
        if hit is None:
            st.found, st.buf = False, None
            st.est = {"found": False}
            meta.stream.est[self.name] = dict(st.est)
            return x[:0]
        i, metric = hit
        if i < 0: # The template's leading tail is before the stream: as zeros there
            st.buf = np.concatenate((np.zeros((-i, *st.buf.shape[1:]), st.buf.dtype), st.buf))
            st.base, i = st.base + i, 0
            first_held = -hit[0]
        else:
            first_held = 0
        st.found = True
        st.est = {"found": True, "pos": st.base + i, "metric": metric, "first": st.base + i + self.first, "delay": meta.delay,
                  "Fs": meta.Fs}
        if self.repeat is not None:
            st.est["cfo"] = self._cfo(st.buf, i, meta.Fs)
        st.level = 0.0
        if self.template is not None and self.template.dtype.kind != "c" and st.buf.dtype.kind != "c":
            t = self.template
            w = st.buf[i:i + len(t)].astype(np.float64)
            a = np.dot(w - w.mean(), t - t.mean())/max(np.sum((t - t.mean())**2), 1e-30)
            st.est["level"] = float(w.mean() - a*t.mean())
            st.level = st.est["level"] if self.correct else 0.0
        st.phase = 0.0
        if self.correct and self.template is not None and self.template.dtype.kind == "c" and st.buf.ndim == 1:
            t = self.template
            seg = st.buf[i:i + len(t)].astype(np.complex128)
            if "cfo" not in st.est and len(seg) == len(t) and len(t) >= 8: # Data-aided: the turn between the template's halves
                z, lag = seg*np.conj(t), max(len(t)//8, 1) # (the lagged product weighs by power: the template's weak stretches count little)
                st.est["cfo"] = float(np.angle(np.sum(z[lag:]*np.conj(z[:-lag])))*meta.Fs/(2*np.pi*lag))
                st.w = 2*np.pi*st.est["cfo"]/meta.Fs
            if "cfo" in st.est:
                seg = seg*np.exp(-2j*np.pi*st.est["cfo"]/meta.Fs*np.arange(len(seg)))
            st.phase = float(np.angle(np.sum(seg[:len(t)]*np.conj(t[:len(seg)]))))
            st.est["phase"] = st.phase
        st.start = st.base + max(i + self.offset, first_held) # (a start before the stream's first sample is clamped)
        st.w = 2*np.pi*st.est.get("cfo", 0.0)/meta.Fs if self.correct else 0.0
        st.est["start"] = st.start # (where the output begins: before the template's match with a negative `offset`)
        meta.stream.est[self.name] = dict(st.est)
        buf, st.buf = st.buf[st.start - st.base:], None
        meta.stream.out_pos[self] = st.start # Data.apply places the output at the preamble, not at the block
        anchor(meta, self, st.start, 0) # The samples before it were dropped: a profile's positions map past them
        return self._out(buf, st.start, st, meta)

    def _out(self, x, pos, st, meta):
        if getattr(st, "level", 0.0) and len(x):
            return (x - st.level).astype(x.dtype)
        if not (st.w or st.phase) or not len(x):
            return x
        n = pos - st.start + np.arange(len(x)) # Samples since the output's start: the correction's phase is continuous
        turn = np.exp(-1j*(st.w*n + st.phase))
        return x*(turn if x.ndim == 1 else turn[:, None])


class _PreambleRows:
    """Preamble over rows, each a stream: those that have enough in the same push are searched together"""
    def __init__(self, op, i, rows):
        self.op, self.i = op, i
        self.streams = [None]*rows

    def restart(self, r):
        self.streams[r] = None

    def est(self, r):
        """What was found in row r's stream (the operator's est), None before it was looked for"""
        return None if self.streams[r] is None else self.streams[r].est.get(self.op.name)

    def push(self, x, flush):
        op, data, due = self.op, [], []
        for r in range(len(self.streams)):
            y = np.zeros(0, np.complex64) if x is None else x.row(r)
            d = Data(y, Fs=self.i.Fs, sps=self.i.sps or None, stream=self.streams[r], flush=flush)
            self.streams[r] = d.stream
            data.append(d)
            st = d.meta.fork().state_of(op)
            if st.found is None:
                held = y if st.buf is None else np.concatenate((st.buf, y))
                if op._due(len(held), flush):
                    due.append((st, held))
        for (st, _), hit in zip(due, op._locate_rows([held for _, held in due])):
            st.ahead = (hit,)
        return Rows.of([np.asarray(d + op) for d in data])

class PreambleTx(Stage):
    """The transmit side of a Preamble (`Preamble.attach_tx()`): its template put before a stream

    The stream starts with the template, the stream's own samples from its `span` on (the preamble's symbols), the tail its
    pulses leave added to them: for linear steps (pulse shaping) exactly the waveform of the preamble's symbols and the
    stream's sent as one. The template is the Preamble's when the stream starts (a profile sets it after building)."""
    CONTROLS = {}

    def __init__(self, preamble):
        self.preamble = preamble

    def __str__(self):
        return "PreambleTx"

    def new_state(self, meta):
        return SimpleNamespace(rest=None)

    def step(self, x, st, meta):
        t, span = self.preamble.template, self.preamble.span
        if t is None:
            raise ValueError(_s.its_preamble_has_no_template_yet(value=self))
        x = np.asarray(x)
        dt = np.result_type(x.dtype, t.dtype)
        if st.rest is None: # The stream's first block: the preamble before it
            x = np.concatenate((t[:span].astype(dt), x.astype(dt)))
            st.rest, at = t[span:].astype(dt), span
        else:
            x, at = x.astype(dt), 0
        n = min(len(st.rest), len(x) - at)
        if n > 0:
            x = x.copy()
            x[at:at + n] += st.rest[:n]
            st.rest = st.rest[n:]
        if meta.flush and len(st.rest):
            x, st.rest = np.concatenate((x, st.rest)), st.rest[:0]
        return x
