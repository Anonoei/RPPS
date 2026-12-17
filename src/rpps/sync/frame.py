"""Frame sync: where frames start (rpps.sync)

    FrameSync   symbols: correlate a known preamble (DVB-S2 SOF), give each frame from its preamble to the next one,
                with the carrier phase the preambles measured taken off
    Delimiter   bits: find the word that comes before each frame (802.11b SFD, a CCSDS ASM), give the bits after it (or
                the frame from its word on), for a fixed or a controlled length, with the polarity put right

Both publish {"frame": k} at each frame start (rp.base.control.publish), so a profile can drive the steps after them frame by
frame (a header that reads the frame's start), and say where each frame came from (rp.base.control.anchor).
"""
from types import SimpleNamespace

import numpy as np

from .. import _accel
from ..base import Stage, BitStage
from ..base.device import after_hard, bits_of, BITS, SOFT
from ..math import bits as bitops
from ..signal.filters.convolve import convolve, correlate, fft_pays, CorrelationBank
from ..base.control import publish, anchor
from . import track
from . import settings
from ..math.fft import fft
from ..base.device import gpu_only
from ..math.interp import parabolic_offset
from .. import _strings
_s = _strings.of(__name__)

def word_errors(n_bits, false_alarm=1e-6, positions=1, polarity=False):
    """The most bit errors a match of an `n_bits` word may have while random bits stay under `false_alarm` matches over
    `positions` places searched (a frame's bits, when the search restarts every frame): the largest e with
    positions * P(Binomial(n_bits, 1/2) <= e) (twice that with `polarity`, the inverted word matched too) under it.
    -1 when even an exact match is too likely (a short word over many places). A 32-bit ASM searched over a CCSDS frame
    (8160 places) allows 1 at 1e-3; an 800-bit word (100 bytes) 314 at 1e-9, so its own channel errors hardly ever matter"""
    from math import log
    from ..math.prob import log_binom_half_cdf
    n = int(n_bits)
    budget = log(false_alarm) - log(max(1, int(positions))) - (log(2) if polarity else 0.0)
    ok = np.nonzero(np.atleast_1d(log_binom_half_cdf(n, np.arange(n + 1))) <= budget)[0]
    return int(ok[-1]) if len(ok) else -1

class FrameSync(Stage):
    """Find frames by a known preamble among timed symbols, and give them whole and the right way round

        frames = symbols + rp.sync.FrameSync(preamble)          # preamble: the known symbols, complex
        frames = symbols + rp.sync.FrameSync(sof, words)        # then one of a set of known continuations (DVB-S2 PLS)
        frames = levels + rp.sync.FrameSync({"bs_voice": a, "bs_data": b}, before=54, length=132, scale=True)  # DMR

    Block estimation: the normalised correlation with the preamble, |c| / sqrt(E_window E_preamble) (1 for a perfect
    match), peaks above `threshold` and the largest within a preamble's length. With `words` (M, n): the n symbols after
    the preamble are one of M known words (a short header code), and the metric takes the best of them, in phase with the
    preamble, over the whole L + n symbols: random data then hardly ever passes, where a short preamble alone would every
    few frames (DVB-S2: 26 SOF symbols, then 64 PLS symbols from 128 words: random 8PSK data stays under 0.41, a header at
    -2 dB Es/N0 is over 0.5 99 times in 100; threshold 0.5 by default with words, 0.6 without). Each frame goes out when the next
    preamble is found (or the stream is flushed), from its preamble to the next, turned back by the carrier phase: a line
    from the phase its preamble measured to the next one's (block-rate tracking of a slowly turning carrier; a residual
    frequency is for the pilots to take off). A frame longer than `max_length` symbols is cut there.
    A unique word known as bits (a long one after demodulation, before the FEC) is found here rather than among bits when
    the carrier leaves an M-fold ambiguity: its phase is measured, so a frame turned by 90 degrees is put right too (a
    bit search only corrects an inversion). pending: the preamble comes later (`set_template`), as a profile makes it
    from such a word. Over L symbols random data correlates about 1/sqrt(L) (0.05 for a 400-symbol word), so a long word
    may use a threshold well under the default.

    preamble: the symbols, or alternatives of one length: {name: symbols} or {name: (symbols, {field: value})} (sync
        words that say what follows: DMR's voice / data, base / mobile; Zadoff-Chu roots and shifts). Each is
        correlated; the best names the frame, published as `word` with its fields, for controls to drive steps by.
    before, length: the frame starts `before` symbols ahead of its preamble (a sync word mid-burst) and is `length`
        symbols long (a controlled parameter too: a header says it); without a length a frame runs to the next one. `before`
        may be {alternative's name: symbols}, for words that sit at different places of the frame.
    segments: the preamble correlated in that many parts, added without their phases: a carrier offset turns a long
        word (a Zadoff-Chu sequence moves its peak with it) and a coherent sum over the whole word loses it (a burst's
        own offset, 3 kHz at 512 kBd, turns a 64-symbol word by 145 degrees). "auto": one part a 16 symbols, at most 4
        (1 with header words): what a profile's frame step on a word takes unless it says. Or the cut points between the
        parts ([92, 148, ...]): parts that alternatives share up to a sign (a header whose rows are sent upright or
        inverted) are then correlated once.
    search: a long preamble far under the noise (a 900-symbol header at -10 dB Es/N0), with a carrier offset of up to
        `search` cycles a symbol: the parts' magnitudes (short enough that the offset leaves them whole: `segments`)
        find the places, over `threshold`; at each, every alternative is correlated whole at the offsets within `search`
        (an FFT), and the best names the frame, its offset and phase (the maximum likelihood estimate; taken off, as
        with `cfo`) if its coherent metric is over `confirm` (default 5/sqrt(L); noise stays near 3/sqrt(L)). The
        default `threshold` is the noise's mean magnitude metric and 3.5 of its standard deviations. Complex symbols.
    overlap: with a fixed `length`, keep finding preambles inside a frame: each starts a frame of its own, `length`
        long, so frames may share symbols (a two-slot TDMA whose frame, from one slot's sync, spans the other slot's: its
        sync gives that slot's frame). The frames come out whole, one after another in order of their starts, a shared
        symbol in each; positions stay each frame's own (its anchor), so the output can be longer than the input. Each
        publishes as any frame does, `word` and its fields saying which sync it started from. A preamble matched in the
        data of a frame now starts one too: mind the threshold. False: a preamble inside a frame is passed over.
    period, slack: a grid of frames of `period` symbols that follows each match (a slot or frame structure whose known
        word comes only every so often: a TDMA synchronization burst): the match's frame, then one every `period`
        symbols whether or not a word is there, until the next match starts the grid again where it is. Each is
        published with `since` (frames since the match, 0: the match's own), the match's measurements, and `frame`
        counting them all; the output is the stream from the first match on, nothing left out. A match up to `slack`
        symbols after a grid frame's end moves that end to it (a clock a little slow; a match before the end always
        cuts the frame there). `length` and `overlap` do not go with it.
    first: the number the first frame is published with (`frame`), for a numbering known to start elsewhere (where in a
        multiframe a recording begins).
    best: one frame, the strongest match of the whole stream (its metric times the gain it measures; with a `length`,
        of those whose frame is all there), given when the stream ends: a burst cut out as a stream of
        its own with a word too short for a threshold to tell its first match in the noise ahead of the burst from the one
        in it. The stream is held until then. Not with `period`, `count`, `overlap` or cfo "track".
    count: frames to find in a stream, then no more searching (None: all; a burst's runner: 1, as data later in the burst
        can pass for the word).
    cfo: take the carrier frequency its preamble measured off each frame too (within +-1/L cycles a symbol: a larger
        offset is for a carrier step before), not only its phase. "track": the frequency tracked over the frames instead,
        data-aided (Luise and Reggiannini over each frame's known symbols, the preamble and the word it matched, summed
        over the last `memory` frames or so, weighted down by age, started again when a frame's own estimate is over
        4 of its standard deviations off: an offset taken off upstream mid-stream; unambiguous within +-2/(L + n)
        cycles a symbol), and refined by the phase from one preamble to the next (the turns between them from the
        tracked frequency once it is 3 standard deviations off 0, else none, as without it; what that leaves of the
        tracked frequency is published as `cfo_left`, for pilots closer together to take off: rpps.sync.PilotPhase): below an M-th power's SNR gate the offset is not taken
        off before, and a frame's own known symbols measure it too poorly to resolve pilots far apart (DVB-S2 at
        6 dB Es/N0: 90 known symbols a frame, pilot blocks 1476 apart). Published as `cfo` (cycles a symbol).
    scale: divide each frame by the gain its preamble measured, so levels come out as the preamble's (4FSK +-1, +-3).
    Real levels (a discriminator's output) stay real: the phase is a polarity, a frame upside down is turned over.
    dc: the levels may sit on a constant (an FM discriminator's output of a carrier off frequency): the preamble is matched
    without its mean and the window's, the constant fitted with the gain and taken off the frame. Real levels, one segment.
    polarity: an inverted (turned) match counts (an unknown carrier phase, a discriminator of unknown sense); False:
        only matches in phase, where the sense is known and alternatives are each other inverted (DMR voice / data).
    classify: constellation names; each frame's symbols after its preamble are scored against them (rpps.sync.acquire)
        at the Es/N0 the preamble measured, and the best published as `modulation` (when it leads by `margin` nats a
        symbol over at least `min_symbols`; otherwise the last one stays, reported), with `mapping`: the name of the map
        whose turned points fit (the preamble set the phase: DVB-S2 8PSK is told from 8PSK), None for the points as defined.

    Each frame start publishes {"frame": k, "metric", "phase", "scale", "esn0" (dB: the frame's power less the noise
    the residual after its preamble measured, over that noise), "cfo" (cycles a symbol, from the phase between the preamble's halves; complex input), "word" and its fields
    (alternatives), "modulation" and "mapping" (classify), "since" (period)}. Estimates in stream.est[name]: the same of the last frame.
    """
    CONTROLS = {"length": "live"}

    def __init__(self, preamble, words=None, threshold=None, max_length=None, name="frame", pending=False, gpu=False,
                 before=0, length=None, segments=1, scale=False, classify=None, margin=0.1, min_symbols=64, polarity=True,
                 cfo=False, count=None, memory=32, overlap=False, period=None, slack=0, first=0, best=False, search=None,
                 confirm=None, dc=False):
        self.dc = bool(dc)
        if preamble is None and not pending:
            raise ValueError(_s.framesync_a_preamble_or_pending_true())
        if pending and words is not None:
            raise ValueError(_s.framesync_words_follow_a_preamble_given())
        self.preamble, self.L, self._ep = None, 0, 0.0
        self.pres, self.names, self.fields = None, None, None
        self._auto = segments == "auto" # (resolved when the preamble is known: its length says)
        self._cuts = None
        if isinstance(segments, (list, tuple)):
            self._cuts = [int(c) for c in segments]
            if self._cuts != sorted(set(self._cuts)) or (self._cuts and self._cuts[0] <= 0):
                raise ValueError(_s.framesync_segment_cuts_rise_from_over(segments=segments))
            segments = len(self._cuts) + 1
        self.segments = 1 if self._auto else int(segments)
        if self.segments < 1:
            raise ValueError(_s.framesync_segments())
        self.search = None if search is None else float(search)
        self.confirm = None if confirm is None else float(confirm)
        if self.search is not None and (not 0 < self.search < 0.5 or words is not None or cfo == "track" or gpu):
            raise ValueError(_s.framesync_search_in_0_0())
        if preamble is not None:
            self.set_template(preamble)
        self.words = None if words is None else np.conj(np.asarray(words, dtype=np.complex128)) # (M, n), conjugated
        self.n = 0 if words is None else self.words.shape[1]
        self._words_ri = None if words is None else np.stack((self.words.real.T, -self.words.imag.T), axis=1).reshape(2*self.n, -1).astype(np.float32) # (re, -im) pairs
        self._words_t = None if words is None else np.ascontiguousarray(self._words_ri.T) # (words, 2n) for the C++ kernel
        self._threshold = None if threshold is None else float(threshold)
        self.threshold = float(threshold if threshold is not None else (0.6 if words is None else 0.5))
        self._search_threshold()
        self.name = name
        self.max_length = None if max_length is None else int(max_length)
        self.use_gpu = bool(gpu) # gpu: the metric on the GPU of rpps._accel.gpu() (the host without one)
        self._befores = {k: int(v) for k, v in before.items()} if isinstance(before, dict) else None
        self.before = int(before) if self._befores is None else max(self._befores.values(), default=0)
        if self.before < 0 or (self._befores and min(self._befores.values()) < 0):
            raise ValueError(_s.framesync_before_0_symbols_of_the())
        self.period = None if period is None else int(period)
        self.slack = int(slack)
        if self.period is not None and (self.period <= 0 or not 0 <= self.slack < self.period or length is not None or overlap):
            raise ValueError(_s.framesync_period_0_with_0_slack())
        self.first, self.best = int(first), bool(best)
        if self.best and (period is not None or count is not None or overlap or cfo == "track"):
            raise ValueError(_s.framesync_best_takes_no_period_count())
        self.length, self.overlap = None, bool(overlap)
        self.control(length=length)
        self.scale = bool(scale)
        self.classify = None if not classify else list(classify)
        self.margin, self.min_symbols = float(margin), int(min_symbols)
        self.polarity = bool(polarity)
        if cfo not in (True, False, "track"):
            raise ValueError(_s.framesync_cfo_true_false_or_track(cfo=cfo))
        self.cfo = cfo if cfo == "track" else bool(cfo) or self.search is not None
        self.memory = float(memory)
        self.count = None if count is None else int(count)
        self._check()

    def _check(self):
        plain = self.pres is None or self._plain
        if self.words is not None and not plain:
            raise ValueError(_s.framesync_header_words_follow_one_preamble())
        if self.dc and (self.words is not None or self.segments != 1 or self.search is not None or self.cfo):
            raise ValueError(_s.framesync_dc_is_for_real_levels())
        if self.pres is not None and (self.segments > self.L or (self._cuts and self._cuts[-1] >= self.L)):
            raise ValueError(_s.framesync_segments_of_a_symbol_preamble(segments=self.segments, l=self.L))

    def control(self, length=None):
        self.length = None if length is None else int(length)
        if self.length is not None and self.period is not None:
            raise ValueError(_s.framesync_frames_of_a_period_take())
        if self.overlap and self.length is None:
            raise ValueError(_s.framesync_frames_overlap_only_with_a())
        if getattr(self, "_befores", None) and getattr(self, "pres", None) is not None and set(self.names) != set(self._befores):
            raise ValueError(_s.framesync_before_names_the_alternatives_not(sorted_map_str=sorted(map(str, self.names)), sorted_befores=sorted(self._befores)))
        if self.length is not None and self.length <= self.before:
            raise ValueError(_s.framesync_a_frame_of_symbols_does(length=self.length, before=self.before))

    def set_template(self, preamble, first=0, span=None):
        """The known symbols that start each frame, or {name: symbols or (symbols, fields)} of one length (a profile makes
        them from words, through its own transmit side down to the symbol mapping: rpps.profile.Profile._template; first
        and span are unused, the symbols being one a sample)"""
        if isinstance(preamble, dict):
            items = list(preamble.items())
        else:
            items = [(None, preamble)]
        names, pres, fields = [], [], []
        for k, v in items:
            f = {}
            if isinstance(v, tuple):
                v, f = v
            names.append(k)
            pres.append(np.asarray(v, dtype=np.complex128).reshape(-1))
            fields.append(dict(f))
        if not pres or not len(pres[0]):
            raise ValueError(_s.framesync_an_empty_preamble())
        if len({len(p) for p in pres}) != 1:
            raise ValueError(_s.framesync_alternatives_of_one_length_not(sorted_len_p=sorted({len(p) for p in pres})))
        self.pres, self.names, self.fields = np.stack(pres), names, fields
        self._sent = self.pres # (the symbols as given: what is correlated loses its mean with `dc`)
        if self.dc:
            self.pres = self.pres - self.pres.mean(axis=1, keepdims=True)
            pres = list(self.pres)
        if getattr(self, "_auto", False):
            words = getattr(self, "words", None) is not None
            self.segments = 1 if words else min(4, max(1, len(pres[0])//16))
        self.preamble = self.pres[0]
        self.L = len(self.preamble)
        self._eps = np.sum(np.abs(self.pres)**2, axis=1)
        self._ep = float(self._eps[0])
        if getattr(self, "_cuts", None) is not None:
            bounds = np.array([0, *self._cuts, self.L])
        else:
            bounds = np.linspace(0, self.L, min(self.segments, self.L) + 1).round().astype(int)
        self._segs = [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]
        if hasattr(self, "words"):
            self._check()
        # Per segment, the distinct patterns among the alternatives (up to a sign), and which each alternative takes
        self._parts = []
        for s0, s1 in self._segs:
            kinds, take = [], []
            for p in self.pres:
                v = p[max(s0, 0):max(s1, 0)]
                for u, k in enumerate(kinds):
                    sign = next((g for g in (1.0, -1.0) if (np.abs(v - g*k) <= 1e-9).all()), None) # (allclose is slow on short ones)
                    if sign is not None:
                        take.append((u, sign))
                        break
                else:
                    kinds.append(v)
                    take.append((len(kinds) - 1, 1.0))
            self._parts.append((kinds, take))
        # Every segment's distinct patterns as one bank (each at the segment's start), for streams long enough that FFT
        # blocks pay; per alternative, the bank's rows it adds with their signs
        temps, offs, rows = [], [], np.zeros((len(self.pres), sum(len(k) for k, _ in self._parts)))
        for (s0, _), (kinds, take) in zip(self._segs, self._parts):
            for k, (u, sign) in enumerate(take):
                rows[k, len(temps) + u] += sign
            temps += kinds
            offs += [max(s0, 0)]*len(kinds)
        self._bank = CorrelationBank(temps, offs)
        self._rows = rows.astype(np.float32)
        self._search_threshold()

    def _search_threshold(self):
        """`search`'s default threshold: the noise's magnitude metric over `segments` parts, mean and 3.5 deviations"""
        if self.search is not None and self.L and getattr(self, "_threshold", False) is None:
            n = len(self._segs)
            self.threshold = float(np.sqrt(np.pi*n/(4*self.L))*(1 + 3.5*0.523/np.sqrt(n)))

    def __str__(self):
        return f"FrameSync({self.name})"

    def pos_rate(self, decode):
        return 1.0

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex128), base=None, searched=None, start=None, phase=0.0, k=0,
                               metric=0.0, p=None, info=None, queue=[], floor=None, last=None, real=None, modulation=None,
                               est={}, found=0, R=0j, w=None, n=0, sig=None, since=0, top=[], loudest=0.0)

    @property
    def _plain(self):
        return len(self.pres) == 1 and self.segments == 1 and self.polarity and self.search is None and not self.dc

    def _audible(self, st, peaks, lo, hi):
        """The peaks whose preamble holds more than `settings.frame.DUST` of the energy of the loudest preamble-long stretch
        the stream has had (as far as searched): the match is scale-free, so a squelch's zeros, with a filter's rounding
        in them, would otherwise match as well as a signal"""
        L, y = self.L, st.buf
        a, b = max(lo, 0), min(max(hi, lo) + L - 1, len(y))
        energy = None
        if b - a >= L:
            energy = self._energies(y[a:b]) # (of the stretch from each index a + j: the peaks' too)
            st.loudest = max(st.loudest, float(np.max(energy)))
        floor = settings.frame.DUST*st.loudest
        def held(i):
            if energy is not None and 0 <= i - a < len(energy):
                return float(energy[i - a])
            return float(self._energies(y[i:i + L])[0])
        return [pk for pk in peaks if held(pk[0]) > floor]

    def _energies(self, y):
        """The energy of every preamble-long stretch of y; with `dc`, about the stretch's own mean"""
        L = self.L
        cs = np.concatenate(([0.0], np.cumsum(y.real**2 + y.imag**2)))
        e = cs[L:] - cs[:-L]
        if self.dc:
            s = np.concatenate(([0.0], np.cumsum(y.real)))
            e = np.maximum(e - (s[L:] - s[:-L])**2/L, 0.0)
        return e

    def _peaks(self, y, lo, hi):
        """Preamble starts in y[lo:hi) (indices into y): above threshold and the largest within L, as (index, phase,
        metric, alternative)"""
        L = self.L
        if hi - lo <= 0 or len(y) < L:
            return [], None
        if not self._plain:
            return self._peaks_alt(y, lo, hi), None
        a, b = max(lo - L, 0), min(hi + L, len(y) - L + 1)
        seg = y[a:b + L - 1]
        rest = y[a:]
        direct = _accel.native is not None and L <= settings.frame.NATIVE_CORRELATION
        gpu = _accel.gpu() if self.use_gpu and not direct and b - a >= settings.frame.GPU_MIN else None
        if gpu is not None: # (in float32; the words and the peaks as on the host)
            c, m = gpu.preamble_metric(seg, self.preamble, self._ep)
            cs = None
        elif direct: # C++: direct, normalised, threaded
            c, m = _accel.native.preamble_metric(np.ascontiguousarray(seg, dtype=np.complex64), self.preamble, self._ep)
            cs = None
        else:
            c = correlate(seg, self.preamble)
            cs = np.concatenate(([0.0], np.cumsum(rest.real**2 + rest.imag**2))) # energy so far, from index a on
            e = cs[L:L + len(c)] - cs[:len(c)] # the energy of every window of L
            m = np.abs(c)/np.sqrt(np.maximum(e, 1e-30)*self._ep)
        if self.words is not None:
            m = self._with_words(rest, c, m, cs)
        out = []
        for j in np.nonzero(m > self.threshold)[0]:
            i = a + j
            if not lo <= i < hi:
                continue
            w = m[max(j - L + 1, 0):j + L]
            if m[j] >= w.max():
                out.append((i, float(np.angle(c[j])), float(m[j]), 0))
        return out, (c, a)

    def _peaks_alt(self, y, lo, hi):
        """`_peaks` over alternatives and segments: per alternative the segments' correlations, their magnitudes added
        (their sum's phase is the frame's), normalised by the window's energy; the best alternative at each position"""
        L = self.L
        a, b = max(lo - L, 0), min(hi + L, len(y) - L + 1)
        npos = b - a
        if npos <= 0:
            return []
        seg = y[a:b + L - 1]
        e = np.maximum(self._energies(seg)[:npos], 1e-30)
        mags = np.zeros((len(self.pres), npos))
        tots = np.zeros((len(self.pres), npos), np.complex128)
        if fft_pays(npos, self._bank.l):
            self._bank_sums(seg, npos, mags, tots)
        else:
            self._direct_sums(seg, npos, mags, tots)
        mags /= np.sqrt(e*self._eps[:len(self.pres), None])
        best_a = np.argmax(mags, axis=0)
        best_m = mags[best_a, np.arange(npos)]
        best_c = tots[best_a, np.arange(npos)]
        out = []
        for j in np.nonzero(best_m > self.threshold)[0]:
            i = a + j
            if not lo <= i < hi:
                continue
            if best_m[j] >= best_m[max(j - L + 1, 0):j + L].max():
                if self.search is None:
                    out.append((i, float(np.angle(best_c[j])), float(best_m[j]), int(best_a[j])))
                else:
                    found = self._whole(y[i:i + L])
                    if found is not None:
                        out.append((i, *found))
        return out

    def _bank_sums(self, seg, npos, mags, tots):
        """`_peaks_alt`'s sums from the segments' CorrelationBank: one transform of the stream for all of them"""
        W = self._rows
        for at, C in self._bank.correlate(seg, npos):
            m = C.shape[1]
            if self.polarity:
                mags[:, at:at + m] = np.abs(W) @ np.abs(C)
            else: # (in phase only: a row taken inverted adds its negative real part)
                re = C.real
                mags[:, at:at + m] = np.maximum(W, 0) @ np.maximum(re, 0) + np.maximum(-W, 0) @ np.maximum(-re, 0)
            if self.search is None: # (the phase of the frame; `search` measures it again, whole)
                tots[:, at:at + m] = W @ C

    def _direct_sums(self, seg, npos, mags, tots):
        """`_peaks_alt`'s sums segment by segment (short streams: `correlate` directly)"""
        for (s0, s1), (kinds, take) in zip(self._segs, self._parts):
            part = seg[s0:s0 + npos + (s1 - s0) - 1]
            cseg = [correlate(part, v)[:npos] for v in kinds]
            for k, (u, sign) in enumerate(take):
                c = cseg[u] if sign > 0 else -cseg[u]
                mags[k] += np.abs(c) if self.polarity else np.maximum(c.real, 0.0) # (the phase known: in phase only)
                tots[k] += c

    def _whole(self, y):
        """`search`: (phase, metric, alternative, frequency in radians a symbol) of the preamble that starts y: the
        alternative and offset whose coherent correlation is largest; None under `confirm`"""
        L = self.L
        n = 1 << int(np.ceil(np.log2(4*L)))
        z = y[None, :]*np.conj(self.pres)
        Z = np.abs(fft(z, n, axis=1))/np.sqrt(self._eps[:, None])
        m = int(np.ceil(self.search*n))
        bins = np.arange(-m, m + 1) % n
        k, j = np.unravel_index(int(np.argmax(Z[:, bins])), (len(self.pres), len(bins)))
        at = j - m
        l, c, r = (Z[k, (at + d) % n] for d in (-1, 0, 1))
        f = (at + parabolic_offset(l, c, r, peak_only=True))/n
        g = np.sum(z[k]*np.exp(-2j*np.pi*f*(np.arange(L) - (L - 1)/2)))
        metric = float(abs(g)/np.sqrt(max(float(np.sum(np.abs(y)**2)), 1e-30)*self._eps[k]))
        if metric <= (5/np.sqrt(L) if self.confirm is None else self.confirm):
            return None
        return float(np.angle(g)), metric, int(k), float(2*np.pi*f)

    def _with_words(self, y, c, m, cs):
        """The metric over the preamble and its best continuation, where the preamble alone is promising (> 0.3: random
        data passes that one time in ten, a DVB-S2 SOF at -4 dB Es/N0 nearly always). y: the samples from where c starts;
        cs: their cumulative energy (with a leading 0), for the numpy version (the C++ one needs none)"""
        L, n = self.L, self.n
        if _accel.native is not None: # C++: select the candidates, rank the words and normalise, in one call
            return _accel.native.header_word_metric(np.ascontiguousarray(y, dtype=np.complex128), np.ascontiguousarray(c, dtype=np.complex128),
                                              np.ascontiguousarray(m, dtype=np.float64), L, self._words_t, 0.3)
        if cs is None:
            cs = np.concatenate(([0.0], np.cumsum(y.real**2 + y.imag**2)))
        out = np.zeros_like(m)
        js = np.nonzero(m > 0.3)[0]
        js = js[js + L + n <= len(y)] # (a continuation that is all there)
        if not len(js):
            return out
        ph = c[js]/np.maximum(np.abs(c[js]), 1e-30)
        best = np.empty(len(js))
        y32, ph32 = y.astype(np.complex64), np.conj(ph).astype(np.complex64)
        cols = np.arange(n)[None, :]
        for k in range(0, len(js), 4096): # the candidates in blocks that stay in cache
            sl = slice(k, k + 4096)
            tail = y32[js[sl][:, None] + L + cols]*ph32[sl, None] # (candidates, n), phase taken off
            # Re(tail . word) for every word: the (re, im) pairs of the tail are float32 rows, one real product ranks the words
            best[sl] = (tail.view(np.float32) @ self._words_ri).max(axis=1)
        e = cs[js + L + n] - cs[js]
        out[js] = (np.abs(c[js]) + best)/np.sqrt(np.maximum(e, 1e-30)*(L + n))
        return out

    def step(self, x, st, meta):
        if self.preamble is None:
            raise ValueError(_s.no_preamble_yet_a_profile_makes(value=self))
        x = np.asarray(x)
        if self.search is not None and x.dtype.kind != "c":
            raise ValueError(_s.search_takes_complex_symbols(value=self))
        if st.real is None:
            st.real = x.dtype.kind != "c" # Levels (a discriminator's): frames stay real, their phase a polarity
        if st.base is None:
            if not len(x) and not meta.flush: # (a step before is still searching: where the symbols start is not known yet)
                return np.zeros(0, np.float32 if st.real else np.complex64)
            st.base = st.searched = st.floor = meta.pos
        st.buf = np.concatenate((st.buf, x.astype(np.complex128)))
        end = st.base + len(st.buf)
        flush = meta.flush
        L, before = self.L, self.before
        # Search the positions not searched yet whose neighbourhood is all in
        lo = st.searched - st.base
        hi = len(st.buf) - (L if flush else 2*L) - self.n + 1
        peaks, _ = self._peaks(st.buf, lo, hi)
        peaks = self._audible(st, peaks, lo, hi)
        st.searched = max(st.searched, st.base + max(hi, lo))
        out, n_out = [], 0
        for i, ph, m, alt, *w in peaks:
            p = st.base + i
            w = w[0] if w else None # (`search`'s frequency, radians a symbol)
            if st.last is not None and p - st.last < L:
                continue
            if self.best: # Held until the stream ends: the strongest so far
                if p - self._before(alt) >= st.floor:
                    info = self._measure(st.buf[i:i + L], alt, ph, m, st.real, w)
                    score = m*info["scale"] # (a match in the noise or a pulse's tail beside the burst is weak in both)
                    st.top = st.top + [(p - self._before(alt), score, p, info)]
                continue
            if self.count is not None and st.found >= self.count: # (a burst's one frame: no more searching in it)
                break
            st.found += 1
            f = p - self._before(alt)
            if f < st.floor: # Its start is gone: before the stream, or inside the last frame of a fixed length (no overlap)
                continue
            st.last = p
            if self.cfo == "track" and not st.real:
                self._track(st, st.buf, i, alt, ph)
            info = self._measure(st.buf[i:i + L], alt, ph, m, st.real, st.w if self.cfo == "track" else w)
            if self.cfo == "track" and st.sig is not None:
                info["_sig"] = st.sig
            if self.period is not None:
                st.queue.append((f, None, p, info))
                st.floor = f
            elif self.length is None:
                if st.start is not None:
                    n_out += self._emit(st, f, info["phase"], out, meta, n_out)
                st.start, st.p, st.info = f, p, info
                st.floor = f
            else:
                st.queue.append((f, f + self.length, p, info))
                st.floor = f if self.overlap else f + self.length
        if self.best and flush and st.top:
            # (of a fixed length: only matches whose frame is all there, so a postamble equal to the preamble is not taken)
            whole = [c for c in st.top if self.length is None or c[0] + self.length <= end + L//2]
            f, _, p, info = max(whole or st.top, key=lambda c: c[1])
            st.top = []
            if self.length is None:
                st.start, st.p, st.info = f, p, info
            else:
                st.queue.append((f, f + self.length, p, info))
        if self.period is not None:
            n_out = self._grid(st, end, flush, out, meta, n_out)
        while self.period is None and st.queue and (st.queue[0][1] <= end or flush): # Frames of a fixed length that are all in (or all there is)
            f, g, p, info = st.queue.pop(0)
            st.start, st.p, st.info = f, p, info
            n_out += self._emit(st, min(g, end), None, out, meta, n_out)
            st.start = None
        if st.start is not None and self.max_length and end - st.start > self.max_length + L + before:
            n_out += self._emit(st, st.start + self.max_length, None, out, meta, n_out)
            st.start = None
        if flush and st.start is not None and self.period is None:
            n_out += self._emit(st, end, None, out, meta, n_out)
            st.start = None
        # Keep what may still hold a frame or a preamble (and the symbols ahead of one)
        held = [st.start] if st.start is not None else []
        held += [q[0] for q in st.queue]
        held += [c[0] for c in st.top]
        keep_from = max(min(held + [st.searched - L - before]), st.base)
        cut = keep_from - st.base
        st.buf, st.base = st.buf[cut:], st.base + cut
        meta.stream.est[self.name] = dict(st.est, frames=st.k, delay=meta.delay) # (delay: its input's, for a time of its positions)
        if not out:
            return np.zeros(0, np.float32 if st.real else np.complex64)
        return np.concatenate(out).astype(np.float32 if st.real else np.complex64)

    def _before(self, alt):
        """Symbols of a frame ahead of its preamble, the alternative `alt`'s"""
        return self.before if self._befores is None else self._befores[self.names[alt]]

    def _grid(self, st, end, flush, out, meta, n_out):
        """The frames of `period` that can go out: each ends a period after its start, or where the next match (queued)
        starts a new one"""
        known = st.searched - self.before # every match that starts before this is queued
        while True:
            if st.start is None:
                if not st.queue:
                    return n_out
                st.start, _, st.p, st.info = st.queue.pop(0)
                st.since = 0
            g = st.start + self.period
            found = bool(st.queue) and st.queue[0][0] <= g + self.slack
            if found:
                g = st.queue[0][0]
            elif not flush and not (known > g + self.slack and g <= end):
                return n_out
            if not found and flush and g >= end: # The stream's last frame
                if end > st.start:
                    n_out += self._emit(st, end, None, out, meta, n_out)
                st.start = None
                if not st.queue:
                    return n_out
                continue
            if g > end:
                return n_out
            n_out += self._emit(st, g, None, out, meta, n_out)
            if found:
                st.start = None
            else:
                st.start, st.since = g, st.since + 1

    def _track(self, st, y, i, alt, ph):
        """The tracked frequency (st.w, radians a symbol) with the known symbols at y[i:]: the preamble, and the word
        after it that matches best"""
        known = self.pres[alt]
        if self.words is not None and i + self.L + self.n <= len(y):
            tail = y[i + self.L:i + self.L + self.n]*np.exp(-1j*ph)
            # (einsum, not @: a BLAS product this small spins every BLAS thread and slows everything beside it)
            best = int(np.argmax(np.real(np.einsum("ij,j->i", self.words, tail))))
            known = np.concatenate((known, np.conj(self.words[best])))
        K = len(known)
        if i + K > len(y) or K < 4:
            return
        z = y[i:i + K]*np.conj(known)
        M = K//2
        R = sum(np.vdot(z[:K - m], z[m:])/(K - m) for m in range(1, M + 1)) # (each lag's mean: arg R = w (M + 1)/2)
        own = 2*float(np.angle(R))/(M + 1)
        # The frame's own estimate against the tracked one: far more apart than its noise (4 standard deviations at
        # the Cramer-Rao bound, 6/(SNR K^3)) and the offset before it changed (a carrier step upstream acquired): the
        # frames before are no evidence, start again from this one
        a2 = abs(np.vdot(z[:-1], z[1:]))/(K - 1) # (the known symbols' power, from the lag-1 correlation)
        snr = a2/max(float(np.mean(np.abs(z)**2)) - a2, 1e-12*a2 + 1e-300)
        sig = np.sqrt(6/(max(snr, 1e-6)*K**3))
        if st.w is not None and abs(own - st.w) > 4*sig:
            st.R, st.n = 0j, 0
        w = 1.0 - 1.0/max(self.memory, 1.0)
        st.R = w*st.R + R # (each frame weighted by its own energy: a faded one counts less)
        st.n += 1
        st.w = 2*float(np.angle(st.R))/(M + 1)
        st.sig = sig/np.sqrt(min(st.n, (1 + w)/(1 - w) if w < 1 else st.n)) # (the frames it averages, at most 2 memory - 1)

    def _measure(self, y, alt, ph, metric, real, w=None):
        """What the preamble at y (L symbols) says: {metric, phase, scale (the gain), esn0 (dB, the residual after the
        known symbols), cfo (cycles a symbol: the phase between its halves, or `w`, a tracked frequency in radians a
        symbol; complex symbols), word and its fields}"""
        p, ep, L = self.pres[alt], float(self._eps[alt]), self.L
        info = {"metric": float(metric)}
        if real:
            g = float(np.real(np.vdot(p, y)))/ep
            r = y.real - g*p.real
            info["phase"] = 0.0 if g >= 0 else float(np.pi)
        else:
            h = L//2
            cfo = 0.0
            if self.dc: # (levels: there is no frequency to measure on them)
                pass
            elif w is not None:
                cfo = w/(2*np.pi)
                info["cfo"] = cfo
            elif h:
                c1, c2 = np.vdot(p[:h], y[:h]), np.vdot(p[h:], y[h:])
                cfo = float(np.angle(c2*np.conj(c1)))/(2*np.pi*L/2)
                info["cfo"] = cfo
            q = p*np.exp(2j*np.pi*cfo*(np.arange(L) - (L - 1)/2))
            g = np.vdot(q, y)/ep
            r = y - g*q
            info["phase"] = float(np.angle(g))
        if self.dc: # (p is without its mean, so the gain is fitted beside the constant; `r` without either)
            m = self._sent[alt].mean()
            turn = (1.0 if g >= 0 else -1.0)*abs(g) if real else g
            c = np.mean(y.real if real else y) - turn*m
            r = r - (np.mean(y.real if real else y))
            info["dc"] = float(np.real(c))
        sig = abs(g)**2*ep/L
        info["scale"] = float(abs(g))
        info["_noise"] = max(float(np.sum(np.abs(r)**2))/max(L - 1, 1), sig*1e-12, 1e-300) # (per symbol, as received)
        if self.names[alt] is not None:
            info["word"] = self.names[alt]
            info.update(self.fields[alt])
        return info

    def _emit(self, st, until, next_phase, out, meta, n_out):
        """Frame st.start .. until, phase turned back (real: turned over when upside down), scaled; returns its length"""
        a, b = st.start - st.base, until - st.base
        y = st.buf[a:b]
        info = dict(st.info)
        noise = info.pop("_noise")
        sig = info.pop("_sig", None)
        es = float(np.mean(np.abs(y)**2)) - noise if len(y) else 0.0 # The frame's symbols: their power less the noise
        info["esn0"] = float(10*np.log10(max(es, noise*1e-12)/noise))
        if st.real:
            y = (y.real - info.get("dc", 0.0))*(1.0 if np.cos(info["phase"]) >= 0 else -1.0)
        else:
            if self.dc:
                y = y - info["dc"]
            c = (st.p - st.start) + (self.L - 1)/2 # The preamble's centre, where its phase was measured
            if self.cfo == "track" and "cfo" in info:
                # The tracked frequency from the preamble's centre, and what is left of the phase at the next preamble.
                # It says how many turns lie between two preambles only once it is clearly off 0 (3 standard
                # deviations): a frame's known symbols measure it to some 1e-4 cycles a symbol, preambles tens of
                # thousands apart want under 1/(2 span); near 0 the offset is taken to be off already, as without it
                # (what it leaves, `cfo_left`, a step with known symbols spaced closer can take off: pilots)
                rate = 2*np.pi*info["cfo"]
                if sig is None or abs(rate) < 3*sig:
                    rate = 0.0
                if next_phase is not None:
                    span = max(until - st.p, 1)
                    rate += np.angle(np.exp(1j*(next_phase - info["phase"] - rate*span)))/span
                turn = track.line_phasor(info["phase"] - rate*c, rate, len(y))
                info["cfo_left"] = info["cfo"] - rate/(2*np.pi)
            elif self.cfo and "cfo" in info: # The frequency the preamble measured, from its centre on
                turn = np.exp(-1j*(info["phase"] + 2*np.pi*info["cfo"]*(np.arange(len(y)) - c)))
            elif next_phase is None:
                turn = np.exp(-1j*info["phase"])
            else: # a line from this preamble's phase to the next one's
                d = np.angle(np.exp(1j*(next_phase - info["phase"])))
                rate = d/max(until - st.p, 1)
                turn = track.line_phasor(info["phase"] - rate*c, rate, len(y))
            y = y*turn
        if self.scale:
            y = y/max(info["scale"], 1e-30)
        fields = {"frame": self.first + st.k, **info}
        if self.period is not None:
            fields["since"] = st.since
        if self.classify:
            mod = self._classify(y, st.p - st.start, info["esn0"], st, meta)
            if mod is not None:
                fields["modulation"], fields["mapping"] = mod
        out.append(y)
        publish(meta, self, fields, at=st.start, out=n_out)
        anchor(meta, self, st.start, n_out)
        st.est = fields
        st.k += 1
        return len(y)

    def _classify(self, y, off, esn0, st, meta):
        """(constellation, map) of `classify` this frame's symbols after (and before) its preamble fit best, at the
        preamble's Es/N0: each candidate as defined (map None) and as each of its maps that turns the points uses them
        (the preamble set the phase, so a turned set is told apart: DVB-S2 8PSK from 8PSK); the last one when the frame is
        too short or no candidate leads by `margin`"""
        from .acquire import turned_candidates, score
        from ..base.control import of
        pay = np.concatenate((y[:off], y[off + self.L:])).astype(np.complex128)
        if len(pay) < self.min_symbols:
            of(meta.stream).reports.append({"what": "unclassified", "step": self.name, "frame": st.k,
                                            "note": f"{len(pay)} symbols (classify needs {self.min_symbols})"})
            return st.modulation
        pay = pay/np.sqrt(max(np.mean(np.abs(pay)**2), 1e-30))
        s = {n: score(pay, pts, esn0=esn0) for n, pts in turned_candidates(self.classify).items()}
        ranked = sorted(s, key=s.get, reverse=True)
        if len(ranked) == 1 or s[ranked[0]] - s[ranked[1]] >= self.margin:
            st.modulation = ranked[0]
        else:
            of(meta.stream).reports.append({"what": "unclassified", "step": self.name, "frame": st.k,
                                            "note": f"{' '.join(filter(None, ranked[0]))} leads {' '.join(filter(None, ranked[1]))} "
                                                    f"by {s[ranked[0]] - s[ranked[1]]:.3f}"})
        return st.modulation

class Delimiter(BitStage):
    """Find frames in a bit stream by the word that comes before each one (a start-of-frame delimiter), give the bits
    after it

        frames = bits + rp.sync.Delimiter(word=0xF3A0, bits=16, order="lsb")      # 802.11b SFD, sent LSB first
        frames = bits + rp.sync.Delimiter(0x1ACFFC1D, 32, length=8160, keep=True) # CCSDS: the ASM and its frame, whole

    word: the delimiter's value, `bits` long, sent most (order "msb") or least significant bit first; or the bits
    themselves (an array, in the order sent), or a `sequence` definition of type word (rp.sequence.load). errors: bit
    errors a match may have (`word_errors` gives the most a false-alarm rate allows; a word longer than 64 bits is matched
    by FFT correlation). run: a match also has at least this many right bits in a row (`solve_word` gives the pair of
    `errors` and `run` that misses least at a false-alarm rate). length: bits in a frame after the word; after them the frame is over and the search starts
    again (also a controlled parameter: a header says how long its frame is); unknown, the bits pass until the next
    delimiter. keep: give each frame from its word on (so a `rp.code.Marker` after it can strip and check the word) rather
    than from the bit after it. polarity: match the inverted word too, and give such a frame inverted back (LLRs negated),
    for links whose sense an unknown carrier phase can flip. stride: bits between the places the word may start at,
    counted from the stream's first bit (8: a delimiter that is a byte of a stream of bytes, which the same bits across
    two bytes are not). Takes hard bits or LLRs, gives the same.
    Estimates in stream.est[name]: frames found, polarity of the last.
    """
    CONTROLS = {"length": "live"}

    def __init__(self, word, bits=None, order="msb", errors=0, name="delimiter", length=None, keep=False, polarity=False,
                 stride=1, run=0):
        from ..sequence.word import Word, word_bits
        self.run = int(run)
        self.stride = int(stride)
        if self.stride < 1:
            raise ValueError(_s.at_least(what=f"{name}: stride", least=1, got=self.stride))
        self.word = word.bits if isinstance(word, Word) else word_bits(word, bits, order)
        self.n, self.errors, self.name = len(self.word), int(errors), name
        self.length = None if length is None else int(length)
        if self.length is not None and self.length < 0 or self.errors < 0:
            raise ValueError(_s.length_and_errors_are_0_or(name=name, length=self.length, errors=self.errors))
        if not 0 <= self.run <= self.n:
            raise ValueError(_s.run_is_0_to_the_word(name=name, n=self.n, run=run))
        self.keep, self.polarity = bool(keep), bool(polarity)

    def __str__(self):
        return f"Delimiter({self.name})"

    def control(self, length=None):
        self.length = None if length is None else int(length)

    def pos_rate(self, decode):
        return 1.0

    def new_state(self, meta):
        return SimpleNamespace(tail=None, tail_pos=None, cur=None, mode="seek", emitted=0, k=0, seek_from=None, flip=False, closest=None)

    def _total(self):
        """Bits a frame gives out: its length, and the word too when kept"""
        return None if self.length is None else self.length + (self.n if self.keep else 0)

    def step(self, x, st, meta):
        x = np.asarray(x)
        n = self.n
        if st.tail is None:
            if not len(x) and not meta.flush: # (nothing in yet: where the bits start is not known)
                return x[:0]
            st.tail, st.tail_pos, st.cur, st.seek_from = x[:0], meta.pos, meta.pos, meta.pos
        buf = np.concatenate((st.tail, x))
        base, end = st.tail_pos, st.tail_pos + len(buf)
        hard = buf < 0 if buf.dtype.kind == "f" else buf.astype(bool)
        starts, closest = self._starts(hard, base)
        if closest is not None:
            st.closest = closest if st.closest is None else min(st.closest, closest)
        cur, out, n_out = st.cur, [], 0
        def emit(a, b):
            nonlocal n_out
            seg = buf[a - base:b - base]
            if st.flip:
                seg = -seg if seg.dtype.kind == "f" else ~seg
            out.append(seg)
            n_out += b - a
        total = self._total()
        while cur < end or (st.mode == "frame" and total is not None and st.emitted >= total):
            if st.mode == "frame" and total is not None:
                take = min(total - st.emitted, end - cur)
                if take > 0:
                    emit(cur, cur + take)
                    st.emitted += take
                    cur += take
                if st.emitted < total:
                    break
                st.mode, st.seek_from = "seek", cur # The frame is over: look for the next one
                continue
            frm = max(st.seek_from, cur)
            nxt = next((s for s in starts if s[0] >= frm), None) # A word starting here or later
            if st.mode == "frame": # Length unknown: the bits pass up to the next delimiter, kept back until they can't be one
                stop = nxt[0] if nxt is not None else (end if meta.flush else end - (n - 1))
                if stop > cur:
                    emit(cur, stop)
                    st.emitted += stop - cur
                    cur = stop
            if nxt is None:
                if st.mode == "seek":
                    cur = max(cur, end - (n - 1)) # What can't start a delimiter is dropped
                break
            at, st.flip = nxt
            cur = at if self.keep else at + n # A frame starts at the word (kept) or after it
            st.seek_from = at + n
            st.mode, st.emitted = "frame", 0
            publish(meta, self, {"frame": st.k}, at=cur, out=n_out)
            anchor(meta, self, cur, n_out)
            st.k += 1
        keep = max(min(cur, end) - (n - 1), base)
        st.tail, st.tail_pos, st.cur = buf[keep - base:], keep, cur
        meta.stream.est[self.name] = dict(frames=st.k, mode=st.mode, polarity=-1 if st.flip else 1, bits=n, errors=self.errors,
                                          closest=st.closest)
        return np.concatenate(out) if out else x[:0]

    def _starts(self, hard, base):
        """[(absolute position, inverted)] where the word starts in hard bits whose first one is at `base`, and the fewest
        bits any place differed from it (None: too few bits for one)"""
        n = self.n
        if len(hard) < n:
            return [], None
        if n > settings.frame.LONG_WORD: # Mismatches from the +-1 correlation, by FFT blocks: no window x word matrix
            pm = lambda b: 1.0 - 2.0*b
            bad = np.rint((n - convolve(pm(hard), pm(self.word)[::-1], "valid"))/2).astype(np.int64)
        else: # (a shift register and a popcount a bit, in C++)
            bad = bitops.distance(hard, self.word)
        found = {int(j): False for j in np.nonzero(bad <= self.errors)[0]}
        if self.polarity:
            for j in np.nonzero((n - bad) <= self.errors)[0]:
                found.setdefault(int(j), True)
        if self.run > 1 and found:
            found = {j: flip for j, flip in found.items() if self._in_a_row(hard[j:j + n] == (self.word ^ flip))}
        closest = int(min(bad.min(), n - bad.max()) if self.polarity else bad.min())
        return [(base + j, flip) for j, flip in sorted(found.items()) if not (base + j) % self.stride], closest

    def _in_a_row(self, right):
        """Whether `run` of the word's bits in a row are right"""
        ends = np.flatnonzero(np.concatenate(([True], ~right, [True])))
        return int(np.diff(ends).max()) - 1 >= self.run

    @gpu_only
    def rows_form(self, i, rows, gpu):
        """rpps.base.rows, a GPU's: frames of a given length after a word of up to 64 bits. LLRs are sliced to bits first"""
        if i.kind not in (BITS, SOFT) or self.length is None or self.stride != 1 or self.run > 1 or not (len(self.word) <= 64
                                                                      and self._total() >= len(self.word)):
            return None
        form = bits_of(gpu.delimit_rows(rows, self.word, self.length, self.errors, self.polarity, self.keep,
                                        incap=i.cap), i)
        return form if i.kind == BITS else after_hard(form, gpu)
