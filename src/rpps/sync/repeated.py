"""Frames found by a preamble of frequency-shifted repetitions that carries signalling (rpps.sequence.repeated)"""
from types import SimpleNamespace

import numpy as np

from ..base import Stage
from ..base.control import anchor, publish, emit
from ..math.fft import fft
from .. import _strings
_s = _strings.of(__name__)

class RepeatedPreambleSync(Stage):
    """Frames that begin with a preamble of frequency-shifted repetitions: samples in, whole frames out, from each
    preamble's first sample, the carrier offset taken off. `rp.wave.OFDMRx` with a map whose "gap" is the preamble follows

        m = rp.symbol.load_map("my/frame")                                      # "gap": {"preamble": "preamble/..."}
        grid = samples + rp.sync.RepeatedPreambleSync(m) + rp.wave.OFDMRx(**m.timing())

    Searching, a frame's length of samples is looked through: at every start each copy of the preamble is correlated
    against its source (turned back by its shift), and the metric is the geometric mean of the copies' normalized
    correlations (1 clean). Each start of `gate` or more, the earliest peak first, is checked by its signalling: the
    copies' phases give the offset's fraction of a carrier of the preamble's symbol, its carriers every whole carrier of
    -`shifts` .. `shifts` and the fields' words; accepted when the words agree from `match` (1 clean) and the fields hold
    `select` ({field: value}). The cyclic prefixes of the frame's symbols (`prefix`) then refine the offset to a finer
    spacing's. Following, the next preamble is looked for `track` samples either side of one frame on; a frame whose
    preamble does not show is taken where it is expected, and after `misses` such frames in a row the search begins
    again. All of it from absolute positions: the output does not depend on how the stream is cut.

    preamble: a resource map with a preamble "gap" (it gives `length` and `prefix`), or a preamble definition
    ("preamble/..", or the object) with `length`, samples a frame, preamble included; prefix: (positions in a frame of
    samples that repeat `period` samples on, period). Each frame's fields, with "frame" (their count) are published from
    its first sample, and each is a message (the step's name) with "cfo" (cycles a sample) and "metric".
    Estimates in stream.est[name]: found, start, cfo, metric, match, and the fields.
    """
    CONTROLS = {}
    EMITS = True

    def __init__(self, preamble, length=None, prefix=None, shifts=8, gate=0.3, match=0.35, track=64, misses=3, select=None,
                 name="preamble", **params):
        from .. import sequence
        from ..symbol.resource import ResourceMap, load_map
        m = None
        if isinstance(preamble, ResourceMap) or (isinstance(preamble, str) and not preamble.startswith("preamble/")):
            m = load_map(preamble, **params)
            if m.preamble is None or not m.frame:
                raise ValueError(_s.repeatedpreamblesync_has_no_frames_behind_a(m_name=m.name))
            preamble, length = m.preamble, length or m.frame_samples
            if prefix is None:
                prefix = (np.concatenate([m.offset(l) + np.arange(m.cp_of(l)) for l in range(m.frame)]), m.n_fft)
        elif isinstance(preamble, str):
            preamble = sequence.load(preamble, **params)
        self.preamble, self.name = preamble, name
        if length is None or int(length) < preamble.length:
            raise ValueError(_s.repeatedpreamblesync_a_frame_s_length_the(preamble_length=preamble.length))
        self.F = int(length)
        self.prefix = None if prefix is None or not len(prefix[0]) else (np.asarray(prefix[0], np.int64), int(prefix[1]))
        self.shifts, self.gate, self.match = int(shifts), float(gate), float(match)
        self.track, self.misses = int(track), int(misses)
        self.select = dict(select or {})
        self.lags = [preamble.main + of - at for at, of, _, _ in preamble.copies] # copy sample -> its source's

    def __str__(self):
        return f"RepeatedPreambleSync({self.preamble.name})"

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex64), base=None, next=None, f=0.0, phase=0.0, missed=0, count=0,
                               est={"found": False})

    # ---- detection

    def _correlate(self, seg, base):
        """(metric at every start of a preamble within seg, [each copy's correlation sums there]); base: seg's first
        sample's absolute position"""
        p = self.preamble
        count = len(seg) - p.length + 1
        metric, sums = np.ones(count), []
        power = np.r_[0.0, np.cumsum(np.abs(seg)**2)]
        t = base + np.arange(len(seg))
        floor = 1e-12*max(power[-1], 1e-30)
        for (at, _, n, shift), d in zip(p.copies, self.lags):
            a, e = max(0, -d), len(seg) - max(0, d) # samples with their source inside seg
            z = np.zeros(len(seg), np.complex128)
            z[a:e] = seg[a:e]*np.conj(seg[a + d:e + d])*np.exp(-2j*np.pi*shift*t[a:e]/p.n_fft)
            c = np.r_[0.0, np.cumsum(z)]
            i = np.arange(count) + at
            P = c[i + n] - c[i]
            energy = (power[i + n] - power[i])*(power[i + d + n] - power[i + d])
            metric *= np.abs(P)/np.sqrt(np.maximum(energy, floor**2))
            sums.append(P*np.exp(2j*np.pi*shift*(base + np.arange(count))/p.n_fft)) # (phases from each start)
        return metric**(1/len(p.copies)), sums

    def _signalled(self, seg, i, sums):
        """(fields, cycles a sample, match) of the preamble at seg[i]"""
        p = self.preamble
        d = np.array(self.lags, float)
        if len(d) > 1: # The two sources furthest apart: their phases' difference is unambiguous to half a carrier or so
            a, b = int(np.argmin(d)), int(np.argmax(d))
            nu = -np.angle(sums[b][i]*np.conj(sums[a][i]))/(2*np.pi*(d[b] - d[a]))
        else:
            nu = -np.angle(sums[0][i])/(2*np.pi*d[0])
        A = seg[i + p.main:i + p.main + p.n_fft]
        Y = fft(A*np.exp(-2j*np.pi*nu*np.arange(p.n_fft)))
        best = None
        for s in range(-self.shifts, self.shifts + 1):
            fields, match = p.decode(Y, s)
            if best is None or match > best[2]:
                best = (fields, nu + s/p.n_fft, match)
        return best

    def _find(self, seg, base, first, last):
        """(start in seg, fields, cycles a sample, metric, match) of the first preamble starting in first..last - 1 whose
        signalling reads, or None"""
        metric, sums = self._correlate(seg, base)
        m = metric[:last].copy()
        m[:first] = 0
        for _ in range(8): # (peaks that don't read, set aside)
            if not len(m) or m.max() < self.gate:
                return None
            i = int(np.argmax(m >= max(self.gate, 0.7*m.max())))
            span = self.preamble.length//4
            i += int(np.argmax(metric[i:min(i + span, len(m))]))
            fields, nu, match = self._signalled(seg, i, sums)
            if match >= self.match and all(fields.get(k) == v for k, v in self.select.items()):
                return i, fields, nu, float(metric[i]), float(match)
            m[max(i - span, 0):i + span] = 0
        return None

    # ---- stream

    def _correct(self, st, frame, nu):
        """The frame with the offset taken off, the finer part of it read from its prefixes"""
        y = frame.astype(np.complex128)*np.exp(-2j*np.pi*nu*np.arange(len(frame)))
        if self.prefix is not None:
            at, period = self.prefix
            at = at[at + period < len(y)]
            c = np.sum(y[at]*np.conj(y[at + period]))
            if c != 0:
                fine = -np.angle(c)/(2*np.pi*period)
                y *= np.exp(-2j*np.pi*fine*np.arange(len(y)))
                nu += fine
        y *= np.exp(-1j*st.phase)
        st.phase = float((st.phase + 2*np.pi*nu*len(frame)) % (2*np.pi))
        return y, nu

    def step(self, x, st, meta):
        F, P = self.F, self.preamble.length
        if st.base is None:
            st.base = meta.pos
        st.buf = np.concatenate((st.buf, np.asarray(x, np.complex64)))
        out, n_out = [], 0
        while True:
            have = len(st.buf)
            if st.next is None: # Searching, from the buffer's start
                if not (have >= F + P or (meta.flush and have >= F)):
                    break
                hit = self._find(st.buf[:F + P], st.base, 0, F)
                if hit is None:
                    st.est = {"found": False}
                    drop = min(F, have)
                    st.buf, st.base = st.buf[drop:], st.base + drop
                    continue
                st.next, st.missed = st.base + hit[0], 0
            else:
                hit = None
            at = st.next - st.base
            if not (have >= at + F + self.track or (meta.flush and have >= at + F)):
                break
            if hit is None: # Where the last frame says, give or take
                a = max(at - self.track, 0)
                hit = self._find(st.buf[a:at + self.track + P], st.base + a, 0, 2*self.track + 1)
                if hit is not None:
                    move = a + hit[0] - at
                    if at + move >= 0 and at + move + F <= have:
                        at += move
                        st.missed = 0
                    else:
                        hit = None
            if hit is not None:
                _, fields, nu, metric, match = hit
                st.f = nu
            else:
                st.missed += 1
                if st.missed >= self.misses:
                    st.next, st.est = None, {"found": False}
                    st.buf, st.base = st.buf[at:], st.base + at
                    continue
                fields, nu, metric, match = None, st.f, 0.0, 0.0
            y, used = self._correct(st, st.buf[at:at + F], nu)
            pos = st.base + at
            anchor(meta, self, pos, n_out)
            if fields is not None:
                publish(meta, self, {**fields, "frame": st.count}, at=pos, out=n_out, group=pos)
                emit(meta, self, None, {**fields, "frame": st.count, "cfo": used, "metric": metric}, None, True, pos)
                st.est = {"found": True, "start": pos, "cfo": used, "metric": metric, "match": match, **fields}
            else:
                st.est = {**st.est, "start": pos, "metric": 0.0}
            st.count += 1
            out.append(y)
            n_out += F
            st.next = pos + F
            drop = max(st.next - st.base - self.track, 0) # (what the next frame may reach back to)
            st.buf, st.base = st.buf[drop:], st.base + drop
        meta.stream.est[self.name] = dict(st.est)
        return np.concatenate(out).astype(np.complex64) if out else np.zeros(0, np.complex64)
