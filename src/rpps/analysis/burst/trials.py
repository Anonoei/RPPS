"""What a group of bursts is: each burst cut to baseband and looked at, the group's modulation tried, its profiles run

    g = rp.analysis.burst.find(src, seconds=10).groups()[0]
    t = rp.analysis.burst.trial(g, src)        # src: the source the inventory read (File/SigMF: read again), or the array
    print(t)    # "chirps (LoRa-like): SF7 at 125 kHz, sync word 0x12: lora/explicit, 9 of 10 frames' CRCs hold" ...
    t.kind, t.fsk, t.linear, t.ook, t.lora, t.sync_word, t.crc, t.checksum, t.profiles, t.named, t.bursts

Up to TRIAL_BURSTS of the group's bursts, the strongest spread over its channels, are read again and each cut to
baseband on its own center (one FFT of the burst and a margin, the bins about its center kept, back at Fs/D, D the
largest whole decimation leaving OVERSAMPLE widths, nothing kept more than a width off the center: the width is
the power's spread, and an FSK's tones and skirts reach past it): a hopper's bursts become one channel's. On each, between the inventory's
edges, with the noise level from the margins:
  - its envelope's kurtosis E|x|^4/(E|x|^2)^2 with the noise's part taken out: about 1 for a constant envelope (FSK,
    GFSK, MSK, CPM, chirps), 1.3-2 for filtered PSK and QAM;
  - its smoothed power falling to the noise within it (`OOK`: on-off keying's off bits);
  - a chirp's sweep: the mean of the phase's second difference at a lag d, exp(j 2 pi k d^2/Fs^2) all along a sweep,
    gives the slope k and, over its mean magnitude, the share of the burst at it (`CHIRP_SHARE`), the band swept at
    least once.
The group is what most of its bursts are, and then:
  - chirps: the sweep's band B (the LoRa bandwidth nearest it, within a factor sqrt(2): a slope is as many
    (bandwidth, SF) pairs as bandwidths) and slope k give the spreading factor, SF = log2(B^2/k); the LoRa profiles are run on the bursts resampled to B with the sync words of LoRa (0x12),
    LoRaWAN (0x34) and Meshtastic (0x2B), the one whose frames' header and payload checks hold kept;
  - constant envelope: rpps.analysis.modulation.fsk on the longest bursts one at a time (their symbol timings are their
    own: joined, their rate lines don't add), the commonest rate, then each burst's tones at it (fsk.demodulate): bits;
  - on-off keying: the pulses' unit (from the short on and off runs), the chip rate, and the coding (two pulse widths
    that pair to one period: PWM; one width and two spaces: pulse distance; runs of one and two units only:
    Manchester; else NRZ): bits, the data's under PWM or pulse distance, else the chips;
  - else rpps.analysis.burst.demodulate on the bursts laid end to end (each on its preamble), bits from its symbols.
On bits: the leading bits the bursts share (a preamble and sync word: each burst slid by up to 16 bits onto the first),
a CRC over the rest (rpps.analysis.framing.crc.search), else a checksum (framing.checksum.search). Then every shipped profile the measured rate and width fit
(rp.profile.candidates) is run on the bursts laid end to end at its rate: those whose frames' checks pass, the most
first, `named` the first when its checks pass more than fail.
"""
from typing import Any
import functools

import numpy as np
from pysdrlib import units

from ... import events
from ... import _config
from ..._sentinel import SENTINEL
from .. import settings
from ... import _strings
_s = _strings.of(__name__)


def chirp_systems():
    """[(name, profile, sync word, bandwidths)] of config/table/analysis/chirp_systems"""
    return _chirp_systems(_config.state())

@functools.lru_cache(maxsize=8)
def _chirp_systems(state):
    return [(n, p, int(w, 0), tuple(b)) for n, p, w, b in _config.table_rows("analysis/chirp_systems")]

# The demap of FSK's levels, by its tones (two: the higher is a one; four: as P25 and DMR label them)
FSK_DEMAP = {2: {"symbol": "constellation", "name": "bpsk", "mapping": "R180"},
             4: {"symbol": "constellation", "name": "ask/4level"}}

class BurstLook:
    """One burst as `trial` saw it: t0, t1 (s), freq (Hz, absolute), kind ("constant", "linear", "ook", "chirp"),
    kurtosis (noise taken out), low (share of its smoothed power at the noise), slope (Hz/s), sweep (Hz), snr (dB)"""
    __slots__ = ("t0", "t1", "freq", "kind", "kurtosis", "low", "slope", "sweep", "snr")
    t0: Any; t1: Any; freq: Any; kind: Any; kurtosis: Any; low: Any; slope: Any; sweep: Any; snr: Any
    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    def __repr__(self):
        return (f"<{self.kind} burst {self.t0*1e3:.3f}-{self.t1*1e3:.3f} ms at {self.freq/1e6:.4f} MHz, kurtosis "
                f"{self.kurtosis:.2f}, low {self.low:.2f}, slope {self.slope:.3g} Hz/s>")

class Trial:
    """Result of `trial` (see the module). kind: what most bursts are; Fs: the bursts' baseband rate; fsk
    (rpps.analysis.modulation.fsk.FSK), linear (rpps.analysis.burst.BurstResult), ook ({"unit", "rate", "coding"}), lora
    ({"sf", "bw", "slope", "sync"}): the one that applies, else None; bits: [bits a burst] when demodulated; payloads: each burst's bits past the shared leading ones; sync_word:
    the leading bits the bursts share (None: under 8); crc: framing.crc.search's fit (None); checksum: framing.checksum.search's, where no CRC fits (None); profiles: [(name, params,
    checks passed, failed, frames found)]; named: the profile name the bursts are, or None; bursts: [BurstLook]; why: notes"""
    def __init__(self, group):
        self.group = group
        self.kind = None
        self.Fs = None
        self.fsk = self.linear = self.ook = self.lora = None
        self.bits = None
        self.payloads = None
        self.sync_word = None
        self.crc = None
        self.checksum = None
        self.profiles = []
        self.named = None
        self.header = [] # linear, profiles="named": [{"steps", "order", "period"}], see `_headers`
        self.bursts = []
        self.why = []

    def symbol_steps(self, Fs=None):
        """Profile steps from a capture's samples (at Fs; default the one tried) to this group's chips or bits, for
        FSK of two or four tones and on-off keying: (steps, the samples a symbol of the capture, None), else (None,
        None, why). Bursts are cut out first (framing.messages.common_word then says where to line them up); a signal that
        is on most of the time is demodulated as it comes. A hopper's bursts are cut on each of its carriers
        (rp.sync.Bursts) and demodulated alike"""
        S, g = settings.trial_steps, self.group
        Fs = float(Fs or self.Fs)
        if self.fsk is not None and self.fsk.M in FSK_DEMAP:
            baud, center = self.fsk.baud, self.fsk.center
            cutoff = self.fsk.deviation + S.FSK_PASS*baud
        elif self.fsk is None and self.ook is not None:
            baud, center = self.ook["rate"], 0.0
            cutoff = S.OOK_PASS*baud
        else:
            return None, None, "only FSK of two or four tones and on-off keying have steps"
        sps = Fs/baud
        hops = len(g.channels) > 1
        down = 1 if hops else max(1, int(sps//S.SPS))
        left = S.SPS if hops else round(sps/down, 4)
        steps = []
        offset = g.channels[0] + center
        if not hops:
            if abs(offset) > S.OFFSET*baud:
                steps.append({"signal": "shift", "freq": round(-offset, 1)})
            if cutoff < 0.45*Fs:
                steps.append({"signal": "lowpass", "cutoff": round(cutoff, 1),
                              "transition": round(min(S.TRANSITION*baud, 0.5*Fs - cutoff), 1), "atten_db": 40})
            if down > 1:
                steps.append({"signal": "resample", "up": 1, "down": down})
        if hops or g.duty < S.CONTINUOUS:
            # (on-off keying is off for bits at a time: its gate is smoothed over several)
            win = max(8, int(round(left*(S.OOK_SMOOTH if self.fsk is None else 1))))
            cut = {"sync": "burst", "factor": 6.0, "window_samples": win, **self._lengths()}
            if hops: # (each carrier its own channel, at SPS samples a symbol)
                cut["carriers"] = [{"freq": round(float(f) + center, 1), "width": round(2*cutoff, 1),
                                    "rate": round(float(baud), 3)} for f in g.channels]
                cut["sps"] = S.SPS
            steps.append(cut)
        if self.fsk is not None:
            fm = {"wave": "fm", "h": round(self.fsk.h, 3), "sps": left}
            if self.fsk.M > 2: # (the demap's levels have unit power)
                fm["step"] = round(float(2*np.sqrt(3/(self.fsk.M**2 - 1))), 9)
            steps += [fm,
                      {"wave": "shape", "pulse": "gaussian/bt0p5" if self.fsk.gaussian else "rect/frequency", "sps": left},
                      {"sync": "timing", "sps": left}, dict(FSK_DEMAP[self.fsk.M])]
        else:
            steps += [{"wave": "am", "alpha": None},
                      {"sync": "agc", "method": "peak", "target": 1.4142, "decay": 0.9995},
                      {"wave": "shape", "pulse": "rect/symbol", "sps": left}, {"sync": "timing", "sps": left},
                      {"symbol": "constellation", "shape": "OOK"}]
        return steps, round(sps, 4), None

    def cut_steps(self):
        """The profile step that cuts this group's bursts out of the capture, whatever their modulation, for steps to
        follow: each of its channels brought to the center, at `settings.trial_steps.SPS` samples a symbol where the
        symbol rate was measured"""
        S, g = settings.trial_steps, self.group
        fsk = self.fsk if self.fsk is not None and self.fsk.M else None # (an unsolved reading's rate is not one)
        found = fsk or self.linear
        baud = found.baud if found is not None else self.ook["rate"] if self.ook is not None else None
        center = fsk.center if fsk is not None else 0.0
        width = round(float(max(g.width, g.inventory.Fs/g.inventory.nfft)), 1)
        carriers = [{"freq": round(float(f) + center, 1), "width": width,
                     **({} if baud is None else {"rate": round(float(baud), 3)})} for f in g.channels]
        return [{"sync": "burst", "factor": 6.0, "window_samples": S.SPS, **self._lengths(), "carriers": carriers, # (about a symbol)
                 **({} if baud is None else {"sps": S.SPS})}]

    def _lengths(self):
        """The shortest and longest bursts a burst step takes of this group's [s]"""
        S, lengths = settings.trial_steps, self.group.inventory.duration
        return {"min_s": float(f"{S.SHORTEST*np.percentile(lengths, 10):.3g}"),
                "max_s": float(f"{S.LONGEST*lengths.max():.3g}")}

    def describe(self):
        return {"kind": self.kind, "Fs": self.Fs, "fsk": None if self.fsk is None else str(self.fsk),
                "linear": None if self.linear is None else str(self.linear), "ook": self.ook, "lora": self.lora,
                "sync_word": None if self.sync_word is None else "".join(map(str, self.sync_word)),
                "crc": None if self.crc is None else str(self.crc),
                "checksum": None if self.checksum is None else str(self.checksum),
                "profiles": [[n, dict(p), a, b, f] for n, p, a, b, f in self.profiles], "named": self.named,
                "why": self.why}

    def __str__(self):
        bits = []
        if self.kind == "chirp" and self.lora:
            L = self.lora
            sync = f", sync word 0x{L['sync']:02X}" if L.get("sync") is not None else ""
            bits.append(f"chirps (LoRa-like): SF{L['sf']} at {units.format(L['bw'], 'Hz', precision=4, prefix='k')}{sync}")
        elif self.fsk is not None:
            bits.append(str(self.fsk) if self.fsk.M else f"constant envelope, {self.fsk}")
        elif self.ook is not None:
            o = self.ook
            bits.append(f"on-off keying: {o['rate']:.0f} b/s ({o['unit']*1e6:.1f} us units), {o['coding']}")
        elif self.linear is not None:
            bits.append(str(self.linear))
        else:
            bits.append(self.kind or "nothing decided")
        if self.sync_word is not None:
            bits.append(f"{len(self.sync_word)} leading bits shared: {''.join(map(str, self.sync_word[:64]))}" +
                        ("..." if len(self.sync_word) > 64 else ""))
        if self.crc is not None:
            bits.append(f"CRC: {self.crc}")
        if self.checksum is not None:
            bits.append(f"checksum: {self.checksum}")
        for h in self.header:
            every = f", every {h['period']} symbols" if h["period"] else ""
            word = "".join(map(str, h["steps"][:64])) + ("..." if len(h["steps"]) > 64 else "")
            bits.append(f"{len(h['steps']) + 1} shared symbols{every} (turns in 1/{h['order']}: {word})")
        for n, p, a, b, f in self.profiles[:3]:
            bits.append(f"{n}{'' if not p else ' ' + str(p)}: {f} frames, {a} checks passed, {b} failed")
        bits.append(f"named {self.named}" if self.named else "not named")
        if self.why:
            bits.append("; ".join(self.why))
        return "; ".join(bits)

    __repr__ = __str__

def _reader(source):
    """read(start, count) -> complex64 samples of the source the inventory was read from"""
    if isinstance(source, np.ndarray):
        x = source
        return lambda a, n: np.asarray(x[max(a, 0):max(a, 0) + n], np.complex64)
    if hasattr(source, "peek"):
        return lambda a, n: np.asarray(source.peek(n, max(a, 0)), np.complex64)
    raise TypeError(_s.trial_an_array_or_a_source())

def _cut(y, f, Fs, D, keep):
    """y moved down by f (Hz) and decimated by D: one FFT, the bins within Fs/(2D) of f taken, those more than `keep`
    Hz off it zeroed (a neighbor inside the decimated band stays out)"""
    n = -(-len(y)//D)*D
    Y = np.fft.fft(y, n)
    m = n//D
    k0 = int(round(f/Fs*n))
    j = np.arange(m) - m//2
    bins = (k0 + j) % n
    Z = Y[bins]*(np.abs(j)*Fs/n <= keep)
    Z = np.fft.ifftshift(Z)
    return (np.fft.ifft(Z)/D).astype(np.complex64)

def _headers(gated, Fs_b, noise):
    """(symbol rate or None, headers) of linear bursts, from their heads: the symbols they begin with in common (one
    header a kind of burst where lengths tell kinds apart: rpps.analysis.burst.preamble.burst_kinds), else a word that
    repeats inside the longest (`periodic_word`). A header: {"steps": each symbol's turn from the one before, in
    1/order of a circle (so no carrier phase is in it), "order", "period": symbols between a repeating word's, or None}"""
    from ..framing import frames
    from .preamble import burst_kinds, periodic_word
    from ... import symbol as rsym
    from ...sync.acquire import symmetry
    s = settings.burst
    x = _joined(gated, Fs_b, noise)
    B = [b for b in frames.bursts(x, Fs_b, head=s.HEAD, most=s.HEADS) if b.det is not None]
    if not B:
        return None, []
    baud = float(np.median([b.det.baud for b in B]))
    mods = [b.det.mod for b in B]
    mod = max(set(mods), key=mods.count)
    pts = np.asarray(rsym.load(mod).points, dtype=np.complex128)
    order = max(2, symmetry(pts))
    def header(word, period=None):
        turns = np.angle(word[1:]*np.conj(word[:-1]))*order/(2*np.pi)
        return {"steps": [int(q) % order for q in np.round(turns)], "order": order, "period": period}
    kinds, _ = burst_kinds(B, Fs_b/baud, pts, min_shared=s.HEADER)
    out = [header(k) for k in kinds if len(k) >= s.HEADER]
    if not out:
        word = periodic_word(frames.bursts(x, Fs_b, names=[mod], baud=baud, most=s.REPEATED), mod, pts)
        if word is not None:
            out = [header(word[0], word[1])]
    return baud, out

def _pick(group, most):
    """Indices into the group's inventory: the strongest bursts, as many from each channel as there are channels"""
    inv = group.inventory
    ch = group.channel_of(inv.mid)
    order = np.argsort(-inv.snr, kind="stable")
    per = {}
    for i in order:
        per.setdefault(int(ch[i]), []).append(int(i))
    out = []
    while len(out) < most and any(per.values()):
        for k in list(per):
            if per[k]:
                out.append(per[k].pop(0))
                if len(out) >= most:
                    break
    return sorted(out, key=lambda i: inv.t0[i])

def _look(y, a, b, Fs_b, width):
    """The statistics of burst y[a:b] (baseband at Fs_b) against the noise in y outside it"""
    out = np.concatenate((y[:a], y[b:]))
    p = np.abs(y)**2
    N = float(np.median(np.abs(out)**2)/np.log(2)) if len(out) > 8 else 0.0
    s = y[a:b]
    ps = p[a:b]
    m2, m4 = float(ps.mean()), float((ps**2).mean())
    S = max(m2 - N, 1e-30)
    kurt = (m4 - 4*S*N - 2*N*N)/S**2
    w = max(4, int(round(2*Fs_b/max(width, 1.0)))) # (about two symbols' worth of smoothing at the widest rates)
    sm = np.convolve(ps, np.ones(w)/w, mode="same") if len(ps) > w else ps
    low = float(np.mean(sm < 4*N)) if N else 0.0
    # A chirp's slope k (Hz/s), coherently over the whole burst: the phase's second difference at lag d,
    # y[n+2d] y*[n+d] y*[n+d] y[n] = exp(j 2 pi k d^2/Fs^2) all along a sweep (wraps spoil 2d samples a symbol), so
    # its mean's angle is k and its magnitude over the mean magnitude how much of the burst sweeps at k ("share").
    # d first at two samples a width (a sweep of the band in 32 symbols' time or more turns under 1/8 cycle), then
    # longer while the turn is small (a slow sweep, SF12, turns little at a short lag)
    slope, share, sweep = 0.0, 0.0, 0.0
    d = max(1, int(round(2*Fs_b/max(width, 1.0))))
    for _ in range(3):
        if len(s) < 4*d + 16:
            break
        z1 = s[d:]*np.conj(s[:-d])
        z = z1[d:]*np.conj(z1[:-d])
        m = z.mean()
        share = float(np.abs(m)/max(np.abs(z).mean(), 1e-30))
        turn = float(np.angle(m))/(2*np.pi) # cycles
        slope = turn*Fs_b*Fs_b/(d*d)
        if abs(turn) > 0.05 or 4*d*2 > len(s)//4:
            break
        d = min(len(s)//16, int(d*np.sqrt(0.1/max(abs(turn), 1e-4))))
    # The band swept: the median frequencies of windows of L samples (each sample's noise, and the phase slips of
    # noise that throw a sample's frequency anywhere, left out), widened by what a window itself sweeps
    f = np.angle(s[1:]*np.conj(s[:-1]))*Fs_b/(2*np.pi)
    L = 64
    if len(f) >= 4*L:
        mf = np.median(f[:len(f)//L*L].reshape(-1, L), axis=1)
        # (a sweep is at every frequency of its band alike: the middle 90% of the windows span 90% of it; a burst on
        # top for part of the time moves the outer ones)
        sweep = float((np.percentile(mf, 95) - np.percentile(mf, 5))/0.9 + abs(slope)*L/Fs_b)
    snr = 10*np.log10(S/N) if N else np.inf
    return dict(N=N, kurtosis=kurt, low=low, slope=slope, share=share, sweep=sweep, snr=snr)

def _kind(st, dur):
    s = settings.burst
    if st["share"] >= s.CHIRP_SHARE and abs(st["slope"])*dur >= st["sweep"] > 0:
        return "chirp"
    if st["low"] >= 0.15 and st["kurtosis"] > s.OOK - 1.0:
        return "ook"
    if st["kurtosis"] < s.CONSTANT:
        return "constant"
    return "linear"

def _shared_bits(rows, search=16, agree=0.6):
    """(the leading bits the rows share, where they start in each row, the rows used) or (None, None, None): bits as
    +-1 symbols to `shared_preamble`, which slides each row onto the others and takes the run where their steps (the
    product of neighboring bits: a flipped polarity drops out) agree"""
    from .preamble import shared_preamble
    R = [np.asarray(r, np.uint8) for r in rows]
    class Row:
        def __init__(self, bits):
            self.symbols = (2.0*bits - 1).astype(complex)
    n, _, offs = shared_preamble([Row(r) for r in R], search=search, agree=agree)
    used = [r for r in R if len(r) > 2*search + 12 + 4]
    if n < 8:
        return None, None, None
    return used[0][offs[0]:offs[0] + n + 1].copy(), offs, used

def _common(lengths):
    """The run lengths (units) that make up at least 15% of `lengths`, ascending"""
    v, c = np.unique(lengths[lengths > 0], return_counts=True)
    return [int(x) for x, n in zip(v, c) if n >= 0.15*c.sum()]

def _pulse_words(on_u, off_u, pairs):
    """(coding, [the chips of a 0, of a 1] or None) of on and off run lengths in units; pairs: (on, off) of each mark
    and the space after it. Two mark lengths with one period are pulse width; one mark and two spaces, pulse distance"""
    on, off = _common(on_u), _common(off_u)
    if len(on) == 2 and len(pairs):
        period = pairs.sum(axis=1)
        values, counts = np.unique(period[np.isin(pairs[:, 0], on)], return_counts=True)
        P = int(values[np.argmax(counts)])
        if counts.max() >= 0.7*counts.sum() and P > on[1]:
            return f"pulse width (PWM): a period of {P} units", ["1"*a + "0"*(P - a) for a in on]
    if len(on) == 1 and len(off) == 2:
        return f"pulse distance: marks of {on[0]}, spaces of {off[0]} or {off[1]} units", ["1"*on[0] + "0"*b for b in off]
    if set(on) <= {1, 2} and set(off) <= {1, 2}:
        return "Manchester or NRZ (runs of one and two units)", None
    return "NRZ", None

def _ook(bursts, Fs_b, N):
    """(unit s, rate chips/s, coding, words or None, [bits a burst]) of on-off keyed bursts. With words (pulse width or
    pulse distance) the bits are the data's (rp.code.Line("prefix", words)); else the chips"""
    ons, offs, marks = [], [], []
    for y, n0 in zip(bursts, N):
        p = np.abs(y)**2
        w = 4
        sm = np.convolve(p, np.ones(w)/w, mode="same")
        top = np.percentile(sm, 90)
        # Half the pulses' amplitude, where edges keep their widths; halfway (in dB) to the noise where that is higher
        m = sm > max(np.sqrt(max(n0, 1e-30)*top), 0.25*top)
        d = np.diff(np.concatenate(([0], m.astype(np.int8), [0])))
        a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        marks.append((b - a, a[1:] - b[:-1]))
        ons += list(b - a)
        offs += list(a[1:] - b[:-1])
    runs = np.array(ons + offs, float)
    if len(runs) < 4:
        return None
    u0 = np.percentile(runs, 10)
    near = runs[np.abs(runs - u0) < 0.35*u0]
    unit = float(np.median(near)) if len(near) else u0
    for _ in range(2): # Every short run says what a unit is: marks and spaces, so an edge's bias cancels
        n = np.round(runs/unit)
        use = (n >= 1) & (n <= 4)
        if use.any():
            unit = float(runs[use].sum()/n[use].sum())
    units_ = lambda r: np.maximum(np.round(r/unit), 1).astype(int)
    pairs = [np.stack((units_(on[:len(off)]), units_(off)), axis=1) for on, off in marks if len(off)]
    coding, words = _pulse_words(units_(np.array(ons, float)), units_(np.array(offs, float)) if offs else
                                 np.zeros(0, int), np.concatenate(pairs) if pairs else np.zeros((0, 2), int))
    rows = []
    for on, off in marks: # Each run by itself: a rate a little off does not slip
        levels = np.ones(len(on) + len(off), np.uint8)
        levels[1::2] = 0
        lengths = np.empty(len(levels), int)
        lengths[0::2], lengths[1::2] = units_(on), units_(off) if len(off) else off
        rows.append(np.repeat(levels, lengths))
    if words is not None:
        rows = [_pulse_bits(r, words) for r in rows]
    return unit/Fs_b, Fs_b/unit, coding, words, rows

def _pulse_bits(chips, words):
    """The data bits of a burst's chips by the words of a 0 and a 1 (the spaces the burst's end cuts put back)"""
    from ...base import Data
    from ...code import Line
    padded = np.concatenate((chips, np.zeros(max(len(w) for w in words) - 1, np.uint8))).astype(bool)
    d = Data(padded)
    d.meta.flush = True
    return np.asarray((d / Line("prefix", words)).data, np.uint8)

def _profiles(stream, Fs_b, baud, width, names=None, cf=None):
    """[(name, params, passed, failed, found)] of the shipped profiles `baud` and `width` fit, run on `stream` (at Fs_b)
    resampled to each one's rate: messages whose check passed and failed, and every message found; those that found
    any, the most passed first, then the most found"""
    from fractions import Fraction
    from ... import profile
    from ...base import Data
    from ...signal.sample import resample_poly
    out, seen = [], set()
    # The rate read may be the profile's bits or its chips (Manchester: twice), or a half of its symbols
    tries = [(name, params) for r in (baud, 2*baud, baud/2)
             for name, params in profile.candidates(names, baud=r, bw=width, measured={"cf": cf})]
    for i, (name, params) in enumerate(tries):
        events.emit("trying", f"profile {name}", done=i + 1, total=len(tries))
        key = (name, tuple(sorted(params.items())))
        if key in seen:
            continue
        seen.add(key)
        try:
            r = profile.info(name, **params).requires
            if r["Fs"] is None:
                continue
            q = Fraction(float(r["Fs"])/Fs_b).limit_denominator(64)
            x = resample_poly(stream, q.numerator, q.denominator) if q != 1 else stream
            rx = profile.load(name, **params).rx()
            sps = int(round(float(r["Fs"])/float(r["baud"]))) if r["baud"] else None
            rx(Data(np.asarray(x, np.complex64), Fs=float(r["Fs"]), flush=True, **({} if sps is None else {"sps": sps})))
            ms = rx.take_messages()
        except Exception:
            continue
        a = sum(m.crc_ok is True for m in ms)
        b = sum(m.crc_ok is False for m in ms)
        if ms:
            out.append((name, dict(params), a, b, len(ms)))
    out.sort(key=lambda t: (-t[2], t[3], -t[4]))
    return out

def _names(found, bursts):
    """Whether a profile's run names the bursts: more checks passed than failed, or (a profile whose frames carry no
    check) a frame found in half the bursts or more (a sync word and a header that parse: noise seldom gives one)"""
    _, _, a, b, n = found
    return a > b or (a == b == 0 and n >= max(2, bursts//2))

def _joined(bursts, Fs_b, N, gap=None):
    """The bursts laid end to end at unit power, each after `gap` samples of noise at its own level"""
    rng = np.random.default_rng(0)
    parts = []
    for y, n0 in zip(bursts, N):
        P = max(float(np.mean(np.abs(y)**2)) - n0, 1e-30)
        g = gap or max(4096, len(y)) # (as long as the burst: a gate's noise level is a low percentile of the power)
        z = (rng.standard_normal(g) + 1j*rng.standard_normal(g))*np.sqrt(n0/2)
        parts += [z.astype(np.complex64)/np.sqrt(P), (y/np.sqrt(P)).astype(np.complex64)]
    return np.concatenate(parts) if parts else np.zeros(0, np.complex64)

def _lora(bursts, Fs_b, looks, t):
    """Chirps: the chirp systems' profile (config/table/analysis/chirp_systems) at the measured SF and bandwidth, with the sync
    word read off the frames"""
    from fractions import Fraction
    from ... import profile
    from ...base import Data
    from ...signal.sample import resample_poly
    sweep = float(np.median([l["sweep"] for l in looks]))
    slope = float(np.median([abs(l["slope"]) for l in looks]))
    # A slope is as many (bandwidth, SF) pairs as bandwidths (B^2/2^SF: twice the band at SF+2 sweeps alike): the
    # LoRa bandwidth nearest the band swept, within a factor sqrt(2), then the SF its slope gives
    bws = sorted({b for *_, bws in chirp_systems() for b in bws})
    bw = min(bws, key=lambda b: abs(np.log(b/sweep))) if bws else sweep
    if abs(np.log(bw/sweep)) > 0.5*np.log(2):
        bw = sweep
        t.why.append(f"the sweep, {units.format(sweep, 'Hz', precision=4, prefix='k')}, is no LoRa bandwidth")
    raw = np.log2(bw*bw/slope) if slope else None
    sf = int(np.clip(round(raw), 5, 12)) if raw is not None else None
    if raw is not None and abs(raw - round(raw)) > 0.2:
        t.why.append(f"the slope gives SF {raw:.2f} at that bandwidth: not a whole spreading factor")
    t.lora = {"sf": sf, "bw": bw, "slope": slope, "sync": None}
    if sf is None or sf < 7 or not chirp_systems(): # (no chirp system's profile to read frames with)
        return
    st = settings.burst
    q = Fraction(bw/Fs_b).limit_denominator(256)
    pad = np.zeros(st.LORA_PAD*(1 << sf), np.complex64)
    ldro = int(sf >= 11 and bw <= 125e3)
    systems = [r for r in chirp_systems() if bw in r[3]] or chirp_systems()
    prof = systems[0][1]
    frames = []
    for y in sorted(bursts, key=len, reverse=True)[:st.LORA_FRAMES]: # (the longest first: pieces of a frame are short)
        symbols = len(y)/Fs_b*bw/(1 << sf) # the frame's length in symbols: its payload, at the best rate (4/5), is at most
        frames.append((np.concatenate((np.asarray(resample_poly(y, q.numerator, q.denominator) if q != 1 else y, np.complex64), pad)),
                       int(np.clip(np.ceil(0.1*max(symbols - 12, 0)*sf) + 3, 4, 255))))
    def run(frame, sw):
        y, longest = frame
        rx = profile.load(prof, sf=sf, bw=bw, sync1=8*(sw >> 4), sync2=8*(sw & 0xF), ldro=ldro, max_length=longest).rx()
        rx(Data(y, Fs=bw, flush=True))
        return rx.take_messages()
    def tally(ms):
        return sum(m.crc_ok is True for m in ms), sum(m.crc_ok is False for m in ms), len(ms)
    # The sync word is read off the chirps: each of the first few frames is found (by the first system's profile: any
    # sync word finds a frame), then its two symbols after the 8 preamble up-chirps are dechirped against the preamble's
    # own (timing and carrier offsets drop out), and the commonest word taken
    words = []
    for fr in frames[:st.LORA_PROBE]:
        try:
            for m in run(fr, systems[0][2])[:1]:
                w = _sync_word(fr[0], float(m.fields["detection"]["start"]), sf)
                if w is not None:
                    words.append(w)
        except Exception as e:
            t.why.append(f"{prof}: {type(e).__name__}: {e}")
    if not words:
        return
    sw = max(set(words), key=words.count)
    a = b = n = 0
    for fr in frames:
        try:
            a_, b_, n_ = tally(run(fr, sw))
        except Exception as e:
            t.why.append(f"{prof} 0x{sw:02X}: {type(e).__name__}: {e}")
            continue
        a, b, n = a + a_, b + b_, n + n_
    label = next((nm for nm, _, w, _ in systems if w == sw), "unlisted")
    if n:
        t.lora["sync"] = sw
        t.lora["frames"] = n
        t.profiles.append((prof, {"sf": sf, "bw": bw, "sync1": 8*(sw >> 4), "sync2": 8*(sw & 0xF)}, a, b, n))
        if _names(t.profiles[-1], len(frames)):
            t.named = prof
        t.why.append(f"{n} frames found with the {label} sync word (0x{sw:02X})")

def _sync_word(y, start, sf):
    """The sync word of a chirp frame found at sample `start` of y (one sample a chip): two nibbles, from the symbols after
    the 8 preamble up-chirps, each 8 x its nibble past where the preamble's own peak falls; None where it is no nibble"""
    N = 1 << sf
    n = np.arange(N)
    base = np.exp(-2j*np.pi*(n*n/(2*N) - 0.5*n))
    def peak(k):
        a = int(round(start)) + k*N
        if a < 0 or a + N > len(y):
            return None
        return int(np.argmax(np.abs(np.fft.fft(y[a:a + N]*base))))
    ks = list(range(-3, 14))
    pk = [peak(k) for k in ks]
    ok = [p for p in pk if p is not None]
    if len(ok) < 8:
        return None
    # The preamble is the longest run of symbols at one peak (within a bin: the up-chirps), the two after it the sync
    ref = max(ok, key=lambda r: sum(p is not None and min((p - r) % N, (r - p) % N) <= 1 for p in pk))
    near = [p is not None and min((p - ref) % N, (ref - p) % N) <= 1 for p in pk]
    best, i = (0, 0), 0
    while i < len(near):
        if near[i]:
            j = i
            while j + 1 < len(near) and near[j + 1]:
                j += 1
            best = max(best, (j - i + 1, i))
            i = j + 1
        else:
            i += 1
    run, first = best
    if run < 5 or first + run + 2 > len(pk) or None in pk[first + run:first + run + 2]:
        return None
    nib = []
    for p in pk[first + run:first + run + 2]:
        v = (p - ref) % N
        nib.append(int(round(v/8)) % 16 if abs(v/8 - round(v/8)) < 0.5 else None)
    return None if None in nib else (nib[0] << 4) | nib[1]

def trial(group, source, max_bursts=SENTINEL, profiles=True):
    """A Trial of a Group's bursts (see the module), read again from `source` (the inventory's: an array, or a source
    with peek). profiles: also run the shipped profiles that fit; "keyed": only for what `symbol_steps` receives (two-tone
    FSK, on-off keying), and bursts of anything else are told apart and left; "named": what says what they are (the
    kind, the profiles that fit, else the header they share): no CRC or checksum search, and of linear bursts the
    heads alone are read (`header`)"""
    s = settings.burst
    most = s.TRIAL_BURSTS if max_bursts is SENTINEL else int(max_bursts)
    inv = group.inventory
    Fs, cf = inv.Fs, inv.cf
    read = _reader(source)
    t = Trial(group)
    width = max(group.width, Fs/max(inv.nfft, 1))
    D = max(1, int(Fs//(s.OVERSAMPLE*width)))
    Fs_b = Fs/D
    t.Fs = Fs_b
    frame = inv.nfft/Fs if inv.nfft else 0.0
    bursts, looks, kinds = [], [], []
    for i in _pick(group, most):
        a0, a1 = inv.t0[i], inv.t1[i]
        margin = max(2*frame, 0.1*(a1 - a0))
        A = int((a0 - margin)*Fs)
        n = int((a1 - a0 + 2*margin)*Fs)
        y = read(A, n)
        if len(y) < 64:
            continue
        yb = _cut(y, inv.freq[i], Fs, D, width)
        a = int(round((a0*Fs - max(A, 0))/D))
        b = int(round((a1*Fs - max(A, 0))/D))
        a, b = max(a, 0), min(b, len(yb))
        if b - a < 32:
            continue
        st = _look(yb, a, b, Fs_b, width)
        k = _kind(st, a1 - a0)
        bursts.append((yb, a, b, st))
        looks.append(st)
        kinds.append(k)
        t.bursts.append(BurstLook(t0=a0, t1=a1, freq=inv.mid[i], kind=k, kurtosis=st["kurtosis"], low=st["low"],
                                  slope=st["slope"], sweep=st["sweep"], snr=st["snr"]))
    if not bursts:
        t.why.append("no burst could be read again")
        return t
    vals, cnt = np.unique(kinds, return_counts=True)
    t.kind = str(vals[np.argmax(cnt)])
    mine = [bb for bb, k in zip(bursts, kinds) if k == t.kind]
    gated = [yb[a:b] for yb, a, b, _ in mine]
    noise = [st["N"] for *_, st in mine]
    if t.kind == "chirp":
        _lora(gated, Fs_b, [st for *_, st in mine], t)
        return t
    rows = None
    baud = None
    if t.kind == "constant":
        # Each burst's symbol timing is its own: their rate lines don't add when joined. The longest few each analyzed,
        # the commonest rate taken; every burst's tones then at that rate. Analyzed on their last part: a preamble
        # leads, and a long alternating one (Z-Wave's 40 bytes, over half a frame) puts the rate line at half the rate
        from ..modulation import fsk
        found = []
        for y in sorted(gated, key=len, reverse=True)[:8]:
            if len(y) < 1024:
                break
            r_ = fsk.analyze(y[-max(512, int(s.TAIL*len(y))):], Fs_b)
            if r_.M:
                found.append(r_)
        if found:
            rates = np.array([q.baud for q in found])
            r = found[int(np.argmin(np.abs(rates - np.median(rates))))]
        else:
            r = fsk.analyze(max(gated, key=len), Fs_b)
        t.fsk = r
        if r.M:
            baud = r.baud
            rows = []
            for y in gated:
                try:
                    rb = fsk.analyze(y, Fs_b, lo=0.9*r.baud, hi=1.1*r.baud, force=True, mask=False)
                    if rb.M is None or abs(rb.baud/r.baud - 1) > 0.05:
                        rb = r
                    rows.append(np.asarray(fsk.demodulate(y, Fs_b, rb, mask=False) >= r.M//2, np.uint8))
                except Exception:
                    continue
    elif t.kind == "ook":
        o = _ook(gated, Fs_b, noise)
        if o is not None:
            unit, rate, coding, words, rows = o
            t.ook = {"unit": unit, "rate": rate, "coding": coding, "words": words}
            baud = rate
    elif profiles == "named":
        try:
            baud, t.header = _headers(gated, Fs_b, noise)
        except Exception as e:
            t.why.append(f"burst headers: {type(e).__name__}: {e}")
    elif profiles != "keyed":
        from . import demod
        x = _joined(gated, Fs_b, noise)
        try:
            r = demod.demodulate(x, Fs_b)
            t.linear = r
            baud = r.baud
            rows = [np.asarray(b.bits, np.uint8).ravel() for b in r.bursts if b.ok and b.bits is not None]
        except Exception as e:
            t.why.append(f"burst.demodulate: {type(e).__name__}: {e}")
    if rows:
        t.bits = rows
        word, starts, used = _shared_bits(rows)
        if word is not None:
            t.sync_word = word
            pays = [r[o + len(word):] for r, o in zip(used, starts)]
            pays = [p for p in pays if len(p) >= 24]
            t.payloads = pays
            if len(pays) >= 6 and profiles != "named":
                from ..framing import crc
                try:
                    fit = crc.search(pays)
                    if fit is not None and fit.hits >= max(6, fit.frames//2) and fit.log10_chance <= -6:
                        t.crc = fit
                except Exception:
                    pass
                if t.crc is None:
                    from ..framing import checksum
                    try:
                        fit = checksum.search(pays)
                        if fit is not None and fit.hits >= max(6, fit.frames//2) and fit.log10_chance <= -6:
                            t.checksum = fit
                    except Exception:
                        pass
    if profiles and baud and (profiles != "keyed" or t.symbol_steps()[0] is not None):
        x = _joined(gated, Fs_b, noise)
        t.profiles = _profiles(x, Fs_b, baud, group.width, cf=float(np.median(group.channels)) if cf else None)
        if t.profiles and _names(t.profiles[0], len(gated)):
            t.named = t.profiles[0][0]
    return t
