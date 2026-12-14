"""Asynchronous start-stop characters (a teleprinter's): found in soft samples on their own bit clock, and made

    bits_out = levels + rp.sync.StartStop(sps=32, data=5, stop=1.5)    # one soft value per data bit
    levels = symbols + rp.sync.StartStopTx(sps=32, data=5, stop=1.5)   # and back: start, data, stop, idle

A character is a start bit (space), `data` bits, an optional parity bit and a stop of at least `stop` bit times
(mark), the line resting at mark between characters for any length of time. Nothing runs on from one character to the
next, so there is no symbol grid to recover: each character's clock starts at its own start edge, which is what takes
the transmitter's clock error, 1.5 bit stops and idle gaps that are no whole number of bits.
"""
from types import SimpleNamespace

import numpy as np

from ..base import Stage
from ..base.types import Rep
from ..base.control import anchor

PARITY = (None, "even", "odd", "mark", "space")
_SCALE = 2**20 # levels in fixed point: their running sums are exact, so a decision does not depend on the block cut

def _settings(data, parity, stop, mark):
    if parity not in PARITY:
        raise ValueError(f"parity is one of {PARITY}, not {parity!r}")
    if int(data) < 1 or stop < 0.5 or mark not in (-1, 1):
        raise ValueError("data bits are 1 or more, stop 0.5 bit times or more, mark +1 or -1 (the level of a 1)")
    return int(data), parity, float(stop), int(mark)

# The parity bit by kind, from the count of ones
_PARITY = {"even": lambda ones: ones & 1, "odd": lambda ones: (ones & 1) ^ 1, "mark": lambda ones: 1, "space": lambda ones: 0}

def _parity_bit(ones, parity):
    return _PARITY[parity](ones)

class StartStop(Stage):
    """Real levels (a discriminator's output) at `sps` samples a bit to the data bits of start-stop characters

    Gives one soft value per data bit, in the order sent, in the sense of a BPSK symbol (positive is a 0, negative a 1;
    its size the level's mean over the bit's middle), so a constellation or a demapper follows. Start, parity and stop
    bits are taken off.

    sps: samples per bit, not necessarily whole (None: the stream's). data: data bits. parity: None, "even", "odd",
    "mark" or "space". stop: the shortest stop, in bit times (1, 1.5, 2). mark: the level of a 1 and of the idle line,
    -1 (as a BPSK symbol) or +1 (a discriminator of a signal whose mark is the higher frequency).

    The start edge is where the mean over the next bit time turns from mark to space, then refined within a quarter bit
    to the best step from the mark before it (a bit, or the shorter stop) to the start bit's space. A character whose start bit is not space or
    stop not mark (half a stop bit is looked at) is a framing error: the search goes on from the next edge. A parity
    error drops the character. Counts are in `stream.est[name]`: "characters", "framing", "parity". A character comes
    out once its stop bit is in (at a flush, as far as half of it). Levels are limited to +-64.
    """
    def __init__(self, sps=None, data=5, parity=None, stop=1.0, mark=-1, name="startstop"):
        self.data, self.parity, self.stop, self.mark = _settings(data, parity, stop, mark)
        self.sps, self.name = None if sps is None else float(sps), name

    def __str__(self):
        return f"StartStop({self.data}, {self.parity}, {self.stop:g})"

    def takes(self, encode=True):
        return {Rep.SAMPLES}

    def new_state(self, meta):
        return SimpleNamespace(held=np.zeros(0, np.int64), base=0, frm=1, origin=None, out=0, characters=0, framing=0,
                               parity=0)

    def step(self, samples, st, meta):
        T = self.sps or float(meta.sps)
        if not T >= 4:
            raise ValueError(f"start-stop framing needs 4 or more samples a bit, not {T:g}")
        x = np.asarray(samples)
        x = x.real if x.dtype.kind == "c" else x
        if st.origin is None:
            st.origin = meta.pos
        z = np.rint(np.clip(x.astype(np.float64)*self.mark, -64, 64)*_SCALE).astype(np.int64) # positive: mark
        z = np.concatenate((st.held, z))
        C = np.concatenate(([0], np.cumsum(z)))
        N = len(z)
        end = float(N)

        def total(a, b):
            """The sum of the levels over [a, b), samples taken as steps"""
            a, b = np.clip(a, 0.0, end), np.clip(b, 0.0, end)
            ia, ib = np.minimum(a.astype(np.int64), N - 1), np.minimum(b.astype(np.int64), N - 1)
            return (C[ib] - C[ia]) + (b - ib)*z[ib] - (a - ia)*z[ia]

        mean = lambda a, b: total(a, b)/np.maximum(np.clip(b, 0, end) - np.clip(a, 0, end), 1e-9)/_SCALE
        out = []
        w = int(round(T))
        parity_bits = 0 if self.parity is None else 1
        body = 1 + self.data + parity_bits # bit times before the stop
        final = bool(meta.flush)
        s = st.frm # the next start of a window of one bit that may cross
        if N > w:
            b = C[w:] - C[:-w]
            crossings = np.flatnonzero((b[:-1] >= 0) & (b[1:] < 0)) + 1
            quarter = np.arange(-int(T/4), int(T/4) + 1, dtype=np.float64)
            while True:
                i = np.searchsorted(crossings, s)
                if i == len(crossings):
                    s = max(s, len(b))
                    break
                k = int(crossings[i])
                frac = b[k - 1]/(b[k - 1] - b[k])
                edge = k - 1 + frac + w/2
                need = edge + T/4 + (body + min(self.stop, 1.0))*T
                if need + 1 > N and not (final and edge + (body + 0.5)*T <= N + T/4):
                    s = k
                    break
                t = edge + quarter
                step = mean(t - min(self.stop, 1.0)*T, t) - mean(t, t + T) # the stop before it, then the start bit
                t0 = float(t[np.argmax(step)])
                bit = t0 + T*(np.arange(body, dtype=np.float64))
                v = mean(bit + 0.1*T, bit + 0.9*T)
                stop = t0 + body*T
                halt = mean(np.array(stop + 0.1*T), np.array(stop + min(self.stop, 1.0)*T - 0.1*T))
                if not (v[0] < 0 and halt > 0):
                    st.framing += 1 if v[0] < 0 else 0
                    s = k + 1
                    continue
                ones = int(np.count_nonzero(v[1:1 + self.data] > 0))
                if parity_bits and int(v[-1] > 0) != _parity_bit(ones, self.parity):
                    st.parity += 1
                else:
                    anchor(meta, self, st.origin + st.base + int(t0), len(out)*self.data)
                    out.append(-v[1:1 + self.data])
                    st.characters += 1
                s = max(k + 1, int(t0 + body*T)) # the window over the stop bit: the next edge comes after it
        keep = min(max(int(s - T - 2), 0), N)
        st.held, st.base, st.frm = z[keep:], st.base + keep, max(int(s) - keep, 1)
        meta.op.Fs, meta.op.sps = meta.Fs/T, 1
        meta.stream.est[self.name] = dict(characters=st.characters, framing=st.framing, parity=st.parity)
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)

class StartStopTx(Stage):
    """The data bits (as BPSK symbols: negative is a 1) as start-stop characters, levels at `sps` samples a bit

    Settings as `StartStop`; lead: bit times of idle mark before the first character; tail: after the last, at a flush.
    The characters follow one another with `stop` bit times of mark. The output's sample rate is the data's rate (its
    Fs: the bit rate) times `sps`."""
    def __init__(self, sps=None, data=5, parity=None, stop=1.0, mark=-1, lead=2.0, tail=2.0):
        self.data, self.parity, self.stop, self.mark = _settings(data, parity, stop, mark)
        self.sps = None if sps is None else float(sps)
        self.lead, self.tail = float(lead), float(tail)

    def __str__(self):
        return f"StartStopTx({self.data}, {self.parity}, {self.stop:g})"

    def takes(self, encode=True):
        return {Rep.SYMBOLS}

    def new_state(self, meta):
        return SimpleNamespace(held=np.zeros(0, bool), t=0.0, sent=0, started=False)

    def step(self, samples, st, meta):
        if self.sps is None:
            raise ValueError("start-stop transmit needs sps, samples a bit")
        T = self.sps
        x = np.real(np.asarray(samples)) < 0
        d = np.concatenate((st.held, x))
        n = len(d)//self.data
        st.held = d[n*self.data:]
        d = d[:n*self.data].reshape(n, self.data)
        levels, lengths = [], [] # in bit times
        if not st.started:
            st.started = True
            levels.append(1)
            lengths.append(self.lead)
        for row in d:
            bits = [0, *row.astype(int)]
            if self.parity is not None:
                bits.append(_parity_bit(int(row.sum()), self.parity))
            levels += [*bits, 1]
            lengths += [1.0]*len(bits) + [self.stop]
        if meta.flush:
            levels.append(1)
            lengths.append(self.tail)
        edges = st.t + np.cumsum(lengths) if lengths else np.zeros(0)
        out = np.zeros(0, np.float32)
        if len(edges):
            at = np.rint(edges*T).astype(np.int64)
            counts = np.diff(np.concatenate(([st.sent], at)))
            out = np.repeat(np.where(np.asarray(levels) > 0, self.mark, -self.mark).astype(np.float32), counts)
            st.t, st.sent = float(edges[-1]), int(at[-1])
        meta.op.Fs, meta.op.sps = meta.Fs*T, T
        return out
