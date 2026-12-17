"""Blind scrambler search: self-synchronising (feedthrough) scramblers, and additive ones (and bare LFSR sequences: PRBS)

A feedthrough scrambler sends y[n] = d[n] ^ y[n-a] ^ y[n-b] ^ ...: descrambling is d[n] = y[n] ^ y[n-a] ^ y[n-b] ^ ..., with
no seed to find (the register fills from the received bits). Descrambling white bits with a wrong polynomial gives white
bits; the right one gives the data back, which almost always has structure: idle ones or zeros, HDLC flags, fixed headers,
frames. So every polynomial up to a degree is tried and the one whose output is furthest from white wins.

"White" here means looking random: about half ones, no byte pattern more common than another, no autocorrelation. Bits
that come out all ones (an idle line) or full of one pattern are the opposite, and the strongest evidence there is.

A multiple of the right polynomial also leaves structure (it is the right one followed by another descrambler, which keeps
a constant constant), so among the polynomials that stand out the one of lowest degree, then fewest taps, is taken.
Output that stays white under every polynomial was not scrambled this way, or what is under it is itself random
(compressed or encrypted data, or another layer such as an additive scrambler or a code).

An additive (synchronous) scrambler sends y[n] = d[n] ^ s[n], s an LFSR sequence. Wherever the data is constant for a
while (idle fill, padding, a fixed header) y is the LFSR sequence itself, or its complement, and a stretch of it has
linear complexity L (its register length) where random bits have half their length (`additive_search`, by
Berlekamp-Massey over sliding windows). A bare PRBS (a test pattern: ITU-T O.150/O.151) is the same everywhere.
"""
import functools
import itertools

import numpy as np

from .. import settings
from ...events import checkpoint
from ...math import bits as bitops
from ...math.fft import autocorrelation
from ...math.prob import z_critical
from ...math.gf2 import pdivmod, berlekamp_massey, lfsr_taps, fir, recur
from ..result import Hypothesis, Guess
from ...code.scram.scrambler import Feedthrough
from ...sequence import Recurrence
from ... import _config
from ... import _strings
_s = _strings.of(__name__)

def _uneven(counts, ones, N):
    """(bias, bytes) z-scores of each row of `rpps.math.bits.fir_byte_counts` of N bits (`structure`)"""
    bias = np.abs(2*ones/N - 1)*np.sqrt(N) if N else np.zeros(len(ones))
    n = (N - np.arange(8))//8 # bytes at each alignment
    use = n >= 512
    if not use.any():
        return bias, np.zeros(len(ones))
    e = n[use]/256
    chi = (((counts[:, use] - e[:, None])**2).sum(axis=2)/e - 255)/np.sqrt(510)
    return bias, np.maximum(chi.max(axis=1), 0.0)

def structure(bits, lags=4096):
    """How far bits are from white, as z-scores: {"bias", "bytes", "autocorr", "score" (the largest)}

    bias: ones vs zeros. bytes: chi-square of the byte values (the most uneven of the 8 bit alignments). autocorr: the
    strongest autocorrelation up to `lags` (frames, repeated headers; 0 when lags is 0)"""
    b = np.asarray(bits, dtype=np.uint8)
    N = len(b)
    bias, uneven = _uneven(*bitops.fir_byte_counts(b, np.zeros((1, 0), np.int64)), N)
    out = {"bias": float(bias[0]), "bytes": float(uneven[0]), "autocorr": 0.0}
    if lags and N > 4*lags:
        x = 1.0 - 2.0*b
        x = x - x.mean()
        v = x.var()
        if v > 0:
            ac = autocorrelation(x, lags + 1)[1:]/N/v
            out["autocorr"] = float(np.abs(ac).max()*np.sqrt(N))
    out["score"] = max(out.values())
    return out

def polynomials(max_degree=31, max_taps=2):
    """Tap sets to try: every 1..max_taps taps up to max_degree (1 + x^a is differential decoding / NRZI at a=1)"""
    out = []
    for k in range(1, max_taps + 1):
        out += [tuple(sorted(c, reverse=True)) for c in itertools.combinations(range(1, max_degree + 1), k)]
    return out

def search(bits, max_degree=31, max_taps=2, top=20):
    """Find the feedthrough scrambler on hard bits. Returns (hypotheses best first, trials, Guess or None)

    Every polynomial (and none) is scored on bias and byte statistics; the `top` best get the autocorrelation too. A
    polynomial stands out when its score is far above what the others typically get (robust z over all of them) and the
    structure is itself significant, both against the threshold for that many trials times the lags each score is the
    largest of. The Guess is the feedthrough definition of the
    lowest-degree one that stands out (see the module docstring), never decoded unless saved and loaded."""
    y = np.asarray(bits, dtype=np.uint8)
    cands = [()] + polynomials(max_degree, max_taps)
    checkpoint()
    K = max(1, max_taps)
    taps = np.array([list(t) + [0]*(K - len(t)) for t in cands], np.int64)
    quick = np.maximum(*_uneven(*bitops.fir_byte_counts(y, taps), len(y))) # structure(.., lags=0) of every candidate
    order = np.argsort(-quick)[:top]
    full = quick.copy()
    for i in order:
        checkpoint()
        full[i] = structure(Feedthrough.descramble(y, cands[i]))["score"]
    med = float(np.median(quick))
    mad = float(np.median(np.abs(quick - med)))*1.4826 or 1.0
    crit = z_critical(len(cands)*4096) # Each score is itself the largest of many (byte alignments, autocorrelation lags)
    hyps = []
    for i in np.argsort(-full)[:top]:
        rz = (full[i] - med)/mad
        if rz > crit and full[i] > crit:
            t = cands[i]
            hyps.append(Hypothesis("scrambler", "none" if not t else "1 + " + " + ".join(f"x^{a}" for a in t), float(rz),
                                   {"taps": list(t), "score": float(full[i]), "median": med}))
    guess = None
    if hyps:
        best = hyps[0].z
        near = [h for h in hyps if h.z >= 0.5*best]
        pick = min(near, key=lambda h: (max(h.params["taps"], default=0), len(h.params["taps"]), -h.z))
        hyps.remove(pick)
        hyps.insert(0, pick)
        if pick.params["taps"]:
            taps = pick.params["taps"]
            guess = Guess("scramble", {"base": "scramble", "type": "feedthrough", "register": "fibonacci",
                                       "comment": f"found by rpps.analysis.sequence.scrambler.search: {pick.name}",
                                       "poly": taps, "seed": [1]*max(taps)},
                          {"z": pick.z, "score": pick.params["score"], "median": med})
    return hyps, len(cands), guess


# --- Additive scramblers and PRBS: LFSR sequences, by linear complexity ------------------------------------------------

# Recurrences s[n] = s[n-a] ^ s[n-b] ^ ... known by name, by their taps (a polynomial and its reciprocal are one sequence
# read backwards, so both are looked up)
def known_lfsr():
    """{taps: name} of the recurrences known by name (config/table/analysis/lfsr)"""
    return _known_lfsr(_config.state())

@functools.lru_cache(maxsize=8)
def _known_lfsr(state):
    return {tuple(t): name for t, name in _config.table_rows("analysis/lfsr")}

def _poly(taps):
    """1 + sum x^t as an int (bit i: the coefficient of x^i)"""
    v = 1
    for t in taps:
        v |= 1 << int(t)
    return v

def _scrambler_polys():
    """{taps: name} of the feedthrough scramblers configured (config/scramble/feedthrough), and the known LFSRs"""
    from ... import code
    out = {}
    for name in code.scram.ls(blind=True).get("feedthrough", []):
        try:
            t = tuple(sorted(cached_scrambler(f"feedthrough/{name}")["poly"], reverse=True))
            out.setdefault(t, f"feedthrough/{name} ({lfsr_name(t)})")
        except Exception: # A definition without a plain tap list isn't one to factor by
            continue
    for t in known_lfsr():
        out.setdefault(t, lfsr_name(t))
    return out

def explain(taps, max_period=4096):
    """Factor an LFSR recurrence into known scramblers and what is left: (scramblers [(taps, name, times)], the period
    the data under them repeats with (the least P whose x^P + 1 the rest divides; None if none up to max_period), rest)

    A feedthrough scrambler over data that repeats every P bits gives a sequence whose minimal polynomial is the
    scrambler's times a divisor of x^P + 1 (the data's own recurrence); two scramblers in cascade multiply."""
    rest = _poly(taps)
    found = []
    for t, name in sorted(_scrambler_polys().items(), key=lambda kv: -max(kv[0])):
        g, k = _poly(t), 0
        while rest.bit_length() > g.bit_length() - 1 and rest != 1:
            q, r = pdivmod(rest, g)
            if r:
                break
            rest, k = q, k + 1
        if k:
            found.append((list(t), name, k))
    period = None
    if rest == 1:
        period = 1
    else:
        x_p = 1 # x^P mod rest, P counting up: rest divides x^P + 1 where that is 1
        for P in range(1, max_period + 1):
            x_p = pdivmod(x_p << 1, rest)[1]
            if x_p == 1:
                period = P
                break
    return found, period, rest

def lfsr_name(taps):
    """A known name for these taps (or their reciprocal), else the polynomial written out"""
    t = tuple(sorted(taps, reverse=True))
    if not t:
        return "constant"
    L = t[0]
    rec = tuple(sorted([L - a for a in t[1:]] + [L], reverse=True))
    name = known_lfsr().get(t) or known_lfsr().get(rec)
    return name or "1 + " + " + ".join(f"x^{a}" for a in sorted(t))

def recurrence_holds(bits, taps):
    """Per bit n >= max(taps): whether s[n] = XOR s[n-t] holds (1) there"""
    s = np.asarray(bits, dtype=np.uint8)
    L = max(taps)
    acc = s[L:].copy()
    for t in taps:
        acc ^= s[L - t:len(s) - t]
    return (acc == 0).astype(np.uint8)

def _backward(state, taps, n):
    """The first max(taps) bits of the LFSR sequence that has `state` at position n"""
    L = max(taps)
    if n == 0:
        return np.asarray(state[:L], np.uint8)
    # Read backwards it recurs too: r[m] = r[m-L] ^ XOR r[m-(L-t)] over the other taps
    back = {"length": L, "taps": [0] + [t for t in taps if t != L], "init": [int(v) for v in state[:L][::-1]]}
    return Recurrence("backward", [back]).bits(L, n)[::-1].copy()

def _forward(seed, taps):
    L = max(taps)
    return {"length": L, "taps": sorted(L - t for t in taps), "init": [int(v) for v in seed]}

def _place(b, taps, starts, window, holds, frame):
    """Where the sequence of `taps`, seen in the windows at `starts`, runs from: (seed at bit 0, period) with period
    None for one that runs on through the stream, `frame` for one that starts again with each frame; (None, period or
    None) when the stretches don't say: seed unknown, period the one they come again with"""
    L = max(taps)
    def seeds(period):
        return [_backward(b[p:p + L], taps, p % period if period else p) for p in starts]
    def agree(s):
        return all(np.array_equal(s[0], v) for v in s[1:])
    # (one stretch alone runs on through itself whatever happens around it)
    if holds > 0.95 or max(starts) - min(starts) >= window:
        s = seeds(None)
        if agree(s):
            return s[0], None
    if frame and max(starts)//frame > min(starts)//frame:
        s = seeds(int(frame))
        if agree(s):
            return s[0], int(frame)
    # How often the first stretch comes again
    head = b[starts[0]:starts[0] + max(2*L, 64)].tobytes()
    data, at, i = b.tobytes(), [], 0
    while (i := data.find(head, i)) >= 0 and len(at) < 1000:
        at.append(i)
        i += 1
    period = int(np.gcd.reduce(np.diff(at))) if len(at) > 2 else None
    return None, period if period and period >= len(head) else None

def additive_search(bits, window=512, max_len=None, step=None, frame=None):
    """Find an LFSR sequence in hard bits: a bare PRBS, or an additive scrambler showing through constant data. Returns
    (hypotheses best first, windows tried, Guess or None)

    Every `step` bits a window of `window` bits is put through Berlekamp-Massey; one whose linear complexity is at most
    `max_len` (random bits: window/2, within a few) is a stretch of some LFSR's output. The polynomial most windows agree
    on is the scrambler's; how much of the stream its recurrence predicts tells a PRBS (all of it) from a scrambler over
    data (the constant stretches) and gives where those stretches are (a frame period, when they repeat).

    The Guess is an additive scrambler with that sequence. Its params "aligned" says it descrambles these bits from the
    first one: the sequence runs on through every stretch found, or restarts with each frame of `frame` bits. Otherwise
    its seed is the one at the first stretch ("restart": how often that comes again, when it does)."""
    b = np.asarray(bits, dtype=np.uint8)
    step = step or window//2
    max_len = window//2 - 32 if max_len is None else max_len # Random windows come in within a few bits of window/2
    hits, tried = {}, 0
    for start in range(0, len(b) - window + 1, step):
        tried += 1
        C, L = berlekamp_massey(b[start:start + window])
        taps = lfsr_taps(C, L)
        if 0 < L <= max_len and 2*L + 64 <= window and taps:
            hits.setdefault(taps, []).append(start)
    if not hits:
        return [], tried, None
    hyps = []
    for taps, starts in hits.items():
        holds = recurrence_holds(b, taps)
        frac = float(holds.mean())
        # Each window is overwhelming evidence alone (random bits fall that short of window/2 about 2^-(window - 2L) of
        # the time), so the score is how many windows agree
        hyps.append(Hypothesis("scrambler-additive", lfsr_name(taps), float(len(starts)),
                               {"taps": list(taps), "length": max(taps), "windows": len(starts), "of": tried,
                                "holds": frac, "first": starts[0], "prbs": frac > 0.95}))
    hyps.sort(key=lambda h: (-h.params["windows"], h.params["length"]))
    best = hyps[0]
    kind = "a bare PRBS (test pattern)" if best.params["prbs"] else "an additive scrambler showing through constant data"
    scr, period, _ = explain(best.params["taps"])
    if scr and best.name not in known_lfsr().values():
        # Not a PRBS of its own: known feedthrough scramblers over data that repeats
        names = " then ".join(f"{name} x{k}" if k > 1 else name for _, name, k in scr)
        kind = (f"{names} over data repeating every {period} bits" if period and period > 1 else
                f"{names} over constant data" if period == 1 else f"{names} over data with recurrence of its own")
        best.params["scramblers"] = [{"taps": t, "name": n, "times": k} for t, n, k in scr]
        best.params["data_period"] = period
        if period and period <= 4096: # The data itself: descrambled, the commonest word of `period` bits
            d = b
            for t, _, k in scr:
                for _ in range(k):
                    d = Feedthrough.descramble(d, t)
            d = d[64*max(max(t) for t, _, _ in scr):]
            words = d[:len(d)//period*period].reshape(-1, period)
            vals, counts = np.unique(words, axis=0, return_counts=True)
            w = vals[np.argmax(counts)]
            best.params["pattern"] = "".join(map(str, w))
            best.params["pattern_holds"] = float(counts.max()/len(words))
            kind += f": {best.params['pattern']} ({best.params['pattern_holds']*100:.1f}% of words)"
    best.params["what"] = kind
    best.name = f"{best.name}: {kind}"
    taps = best.params["taps"]
    # Windows the recurrence holds all through: one that only ends in a stretch has the taps too, not the seed
    found = [p for p in hits[tuple(taps)] if recurrence_holds(b[p:p + window], taps).all()]
    if not found:
        return hyps, tried, None
    seed, period = _place(b, taps, found, window, best.params["holds"], frame)
    aligned = seed is not None
    if not aligned: # As if it started at the first stretch
        seed = b[found[0]:found[0] + max(taps)]
    best.params.update(aligned=aligned, restart=period)
    comment = f"found by rpps.analysis.sequence.scrambler.additive_search: {best.name}, {kind}"
    comment += ("" if aligned else f"; where it starts is not known: this seed is the one at bit {found[0]} of the bits "
                "searched" + (f", and the stretches come again every {period}" if period else ""))
    definition = {"base": "scramble", "type": "additive", "comment": comment,
                  "sequence": {"type": "recurrence", "sequences": [_forward(seed, taps)]},
                  **({"period": period} if aligned and period else {})}
    guess = Guess("scramble", definition, {"windows": best.params["windows"], "holds": best.params["holds"]})
    return hyps, tried, guess

def descramblers():
    """Self-synchronising descramblers {name: taps}: out[t] = in[t] ^ in[t-k] for each tap"""
    return {"g3ruh": (12, 17), "v34": (18, 23), "none": ()}

@functools.lru_cache(maxsize=None)
def cached_scrambler(ref):
    """A scrambler definition's JSON (its "poly": the taps), read once"""
    from ... import _config
    return _config.read(_config.find("scramble", ref))

def known_search(bits, period, at, value=1, max_degree=20):
    """An additive LFSR scrambler, from bits whose value before scrambling is known in every frame (idle signalling bits):
    {"taps", "restart", "first", "keystream"}, or None

        found = known_search(b, 512, at=range(128, 136))       # byte 16 of each 512-bit frame idles at 0xFF
        clear = b ^ np.resize(found["keystream"], ...)          # from frame found["first"], every found["restart"] frames

    bits: hard bits from the start of a frame; period: bits a frame, a power of two; at: positions in a frame that are
    `value` before scrambling, the sequence running on through the frame. An m-sequence taken every 2^k bits is the same
    m-sequence, so one known bit a frame is that many terms of a sequence with the scrambler's own recurrence:
    Berlekamp-Massey gives the taps with no search over polynomials, and the known bits then give the seed.

    taps: the delays of the recurrence; restart: frames after which the sequence starts again (None: it runs through all
    the bits); first: the first frame a restart is at; keystream: the sequence from there, `restart` frames of it (all
    that is left, without a restart). Needs error-free bits, and runs of 2 max_degree + 16 frames between restarts."""
    b = np.asarray(bits, dtype=np.uint8)
    at = np.asarray(list(at), dtype=np.int64)
    if period & (period - 1) or not len(at):
        raise ValueError(_s.known_search_a_frame_of_a(period=period, len_at=len(at)))
    F = len(b)//period
    frames = b[:F*period].reshape(F, period)[:, at] ^ np.uint8(value)
    s = frames[:, 0]
    window = 2*max_degree + 16
    if F < window:
        return None
    votes = {}
    for start in range(F - window + 1):
        C, L = berlekamp_massey(s[start:start + window])
        taps = lfsr_taps(C, L)
        if 0 < L <= max_degree and taps:
            votes[taps] = votes.get(taps, 0) + 1
    if not votes:
        return None
    taps = max(votes, key=votes.get)
    holds = recurrence_holds(s, taps)
    d = max(taps)
    span = window - d
    good = np.convolve(holds.astype(np.int64), np.ones(span, np.int64), "valid") == span
    if good.all():
        places = [(None, 0)]
    else: # where it starts again: what the good windows say best, then the seed decides (a window over a restart by a frame or two can hold by chance)
        fits = []
        k = np.arange(len(good))
        for R in range(window, F//2 + 1):
            for ph in range(R):
                miss = int((good != ((k - ph) % R <= R - window)).sum())
                if miss <= 4*(F//R + 1):
                    fits.append((miss, R, ph))
        places = [(R, ph) for _, R, ph in sorted(fits)[:settings.scrambler.RESTARTS]]
    for restart, first in places:
        ks = _known_keystream(frames, taps, period, at, restart, first, 4*window)
        if ks is not None:
            break
    else:
        return None
    return {"taps": tuple(int(t) for t in taps), "restart": restart, "first": int(first), "keystream": ks}

def _known_keystream(frames, taps, period, at, restart, first, most):
    """known_search's keystream from frame `first`, restarting every `restart` frames, when every known bit is it; else None"""
    F, d = len(frames), max(taps)
    span = restart or F - first
    length = span*period
    masks = [1 << i for i in range(d)] # each keystream bit, as the XOR of the first d it is
    for t in range(d, (min(span, most) - 1)*period + int(at.max()) + 1):
        m = 0
        for j in taps:
            m ^= masks[t - j]
        masks.append(m)
    basis = {}
    for f in range(min(span, most)):
        for i, p in enumerate(at):
            m, v = masks[f*period + int(p)], int(frames[first + f, i])
            while m:
                top = m.bit_length() - 1
                if top not in basis:
                    basis[top] = (m, v)
                    break
                m, v = m ^ basis[top][0], v ^ basis[top][1]
            else:
                if v:
                    return None
    if len(basis) < d:
        return None
    x = 0
    for top in sorted(basis):
        m, v = basis[top]
        if v ^ (bin(m & x & ~(1 << top)).count("1") & 1):
            x |= 1 << top
    ks = recur(np.concatenate((_start([(x >> i) & 1 for i in range(d)], taps), np.zeros(length, np.uint8)))[:length], taps)
    rest = frames[first:]
    said = ks.reshape(-1, period)[np.arange(len(rest)) % span][:, at]
    return ks if np.array_equal(said, rest) else None


def _start(seed, taps):
    """What `recur` takes to give a sequence beginning with `seed` (as long as the recurrence's degree)"""
    y = np.asarray(seed, dtype=np.uint8)
    return fir(y, taps)
