"""A phase-locked tone: the oscillator a pilot sets (FM stereo's 19 kHz, ATSC's pilot), and the signal mixed with it"""
from collections import deque
from types import SimpleNamespace

import numpy as np

from .. import events
from ..base.rpps import Stage
from ..math.interp import parabolic_offset
from .track import line_phasor
from ..math.fft import fft
from .. import _strings
_s = _strings.of(__name__)


class ToneLock(Stage):
    """Lock an oscillator to a steady tone near `f0` Hz, and mix the stream with its `harmonic`

    A block-rate PLL: every `win` samples (windows at absolute positions, so the block cut does not matter) the tone's phase
    is measured against the oscillator, which then corrects its phase (kp) and frequency (ki). Output, from the oscillator
    as it was over each window:
        complex input: x exp(-j h phase), the tone (h = 1) moved to DC (ATSC: the pilot locks the carrier)
        real input:    2 x cos(h phase), a product detector at the harmonic (FM stereo: h = 2, the L-R subcarrier at 38 kHz)

    unit "baud": f0 (and `search`) are in cycles per symbol, scaled by the stream's symbol rate (Fs / sps): a pilot at
    -1/4 is a vestigial sideband carrier below the channel's centre (rpps.wave.VSB).
    search: how far either side of f0 the tone may be at the start (None: the loop pulls in by itself, within about
    Fs / (2 win)). Stretches of `acquire` samples (from the stream's start) are held and searched: the strongest line
    within the span (a zero-padded FFT), `found` times the median power there or more, sets the oscillator's frequency
    and phase (measured again on the stretch after, if it shows the line too: the signal may have begun part way
    through the first), and the loop takes over from the first stretch's first sample. A stretch with no such line (nothing on the air
    yet) goes out as the loop has it, and the next is searched.

    min_level: below this tone level the loop holds (a station with no pilot leaves noise there); lock_level and lock_err
    [rad] decide `locked`. min_part: at the stream's end, a last window this full still corrects. The state: `level` (the
    tone's amplitude: 2|z| for a real input, |z| for complex), `err` [rad], `locked`, and the last `history` windows'
    `errs` and `levels`.
    """
    def __init__(self, f0, win=16384, kp=0.4, ki=0.05, harmonic=1, min_level=0.0, lock_level=0.0, lock_err=0.5,
                 min_part=0.25, history=4096, unit="Hz", search=None, acquire=65536, found=30.0):
        if win < 1:
            raise ValueError(_s.at_least(what="ToneLock: win", least=1, got=win))
        if unit not in ("Hz", "baud"):
            raise ValueError(_s.tonelock_unit_is_hz_or_baud(unit=unit))
        if search is not None and (search <= 0 or acquire < 16):
            raise ValueError(_s.tonelock_search_is_a_span_above())
        self.unit, self.search, self.acquire = unit, None if search is None else float(search), int(acquire)
        self.found = float(found)
        self.f0, self.win, self.kp, self.ki, self.harmonic = float(f0), int(win), kp, ki, harmonic
        self.min_level, self.lock_level, self.lock_err, self.min_part, self.history = min_level, lock_level, lock_err, min_part, history

    def __str__(self):
        return f"ToneLock({self.f0:g} {'Hz' if self.unit == 'Hz' else 'cycles/symbol'} x{self.harmonic})"

    def new_state(self, meta):
        scale = 1.0 if self.unit == "Hz" else meta.Fs/meta.sps
        nominal = 2*np.pi*self.f0*scale/meta.Fs
        return SimpleNamespace(phase=0.0, freq=nominal, nominal=nominal, k=0, acc=0j, level=0.0, err=0.0, locked=False,
                               errs=deque(maxlen=self.history), levels=deque(maxlen=self.history),
                               held=None if self.search is None else np.zeros(0, np.complex64),
                               span=None if self.search is None else 2*np.pi*self.search*scale/meta.Fs)

    def _find(self, x, st):
        """The strongest line within the search span in x, if it stands out: the oscillator's frequency and phase set to
        it, True"""
        n = len(x)
        size = 4 << int(np.ceil(np.log2(max(n, 2))))
        X = fft(x*np.hanning(n), size)
        f = 2*np.pi*np.fft.fftfreq(size)
        nominal = st.nominal
        near = np.flatnonzero(np.abs((f - nominal + np.pi) % (2*np.pi) - np.pi) <= st.span)
        if not len(near):
            return False
        power = np.abs(X[near])**2
        if not power.max() > self.found*np.median(power):
            return False
        k = int(near[np.argmax(power)])
        a, b, c = np.log(np.abs(X[[(k - 1) % size, k, (k + 1) % size]]) + 1e-30)
        st.freq = float(f[k] + 2*np.pi*parabolic_offset(a, b, c)/size)
        head = x[:self.win]
        st.phase = float(np.angle(np.sum(head*np.exp(-1j*st.freq*np.arange(len(head))))))
        st.k, st.acc = 0, 0j
        return True

    def step(self, x, st, meta):
        x = np.asarray(x)
        if st.held is None:
            return self._run(x, st, meta.flush)
        # Searching: whole stretches from the stream's start, until one holds the tone
        buf = x if not len(st.held) else np.concatenate((st.held, x))
        out = []
        while len(buf) >= self.acquire or (meta.flush and len(buf) >= 16):
            part = buf[:self.acquire]
            if self._find(part, st):
                if len(buf) < 2*self.acquire and not meta.flush:
                    st.held = buf
                    break
                # The signal may have begun part way through this stretch: the next one, whole, says better where
                if len(buf) >= 2*self.acquire and self._find(buf[self.acquire:2*self.acquire], st):
                    st.phase -= st.freq*self.acquire
                st.held = None
                out.append(self._run(buf, st, meta.flush))
                break
            out.append(self._run(part, st, meta.flush and len(buf) <= self.acquire))
            buf = buf[len(part):]
        else:
            st.held = buf
            if meta.flush: # Too little to search
                out.append(self._run(buf, st, True))
                st.held = buf[:0]
        if not out:
            return self._run(x[:0], st, False)
        return np.concatenate(out)

    def _run(self, x, st, flush):
        real = x.dtype.kind != "c"
        out = np.empty(len(x), np.float32 if real else np.complex64)
        i, win = 0, self.win
        while i < len(x):
            n = min(len(x) - i, win - st.k)
            c = x[i:i + n]
            at = st.phase + st.freq*st.k # st.phase: at the window's start
            rot = line_phasor(at, st.freq, n)
            if real:
                ph = at + st.freq*np.arange(n)
                st.acc += np.sum(c*rot)
                out[i:i + n] = 2*c*np.cos(self.harmonic*ph)
            elif self.harmonic == 1:
                d = c*rot
                st.acc += np.sum(d)
                out[i:i + n] = d
            else:
                st.acc += np.sum(c*rot)
                out[i:i + n] = c*line_phasor(self.harmonic*at, self.harmonic*st.freq, n)
            st.k += n
            i += n
            if st.k == win:
                self._correct(st, real)
        if flush and st.k and st.k >= self.min_part*win:
            self._correct(st, real)
        return out

    def _correct(self, st, real):
        """End of a window of st.k samples: measure, correct, and move the oscillator to the next window's start"""
        n = st.k
        z = st.acc/n
        st.level = float((2 if real else 1)*abs(z))
        st.err = float(np.angle(z))
        st.errs.append(st.err)
        st.levels.append(st.level)
        if st.level > self.min_level:
            st.freq += self.ki*st.err/n
            st.phase += self.kp*st.err
        locked = bool(st.level > self.lock_level and abs(st.err) < self.lock_err)
        if locked != st.locked:
            events.report("locked" if locked else "lost", "the tone", step=type(self).__name__)
        st.locked = locked
        st.phase = (st.phase + st.freq*n) % (2*np.pi)
        st.k, st.acc = 0, 0j
