"""Frames behind a sync marker, the scrambler restarted at each, the block code inside (rpps.analysis.framing.marked)

`layer(bits)` on any bit stream: a shipped profile's marker (`markers`) repeating at one period, within
settings.marked.MAX_ERRORS bits, either polarity; then none or each additive scrambler restarted per frame; then each
byte RS code dividing the frame, behind each block interleaver with a `depth`, scored by the words that decode within t
against a random word's chance (`chance`). Returns `Frames`, whose `steps` are the profile steps that read it (CCSDS
TM: ASM, randomizer, RS interleaved to depth I)."""
import functools
import math
from collections import Counter
from typing import Any

import numpy as np

from ..._sentinel import SENTINEL
from ...events import checkpoint
from ...math import bits as mbits
from ...math.prob import deviance_z
from .. import settings


@functools.lru_cache(maxsize=None)
def _markers(state):
    from ... import sequence
    from ...profile.steps import word_name
    from .._shipped import _profiles
    out = {}
    for _, obj, _ in _profiles():
        for s in obj.get("steps", []):
            ref = word_name(s)
            if ref is None or not (s.get("sync") == "find_word" or s.get("code") == "insert") or ref in out:
                continue
            try:
                bits = np.asarray(sequence.load(ref).bits, dtype=np.uint8).reshape(-1)
            except Exception:
                continue
            if len(bits) >= settings.marked.MIN_MARKER:
                out[ref] = bits
    return out

def markers():
    """{name: bits} of the profiles' sync markers. settings.marked.MIN_MARKER bits or longer"""
    from ... import _config
    return dict(_markers(_config.state()))

def _symbols(code):
    """The Reed-Solomon code itself: of an arranged one (rpps.code.types.layout: its `num` and `den` are bits), the inner"""
    return getattr(code, "inner", code)

def _word_bytes(code):
    """Bytes of a code word as sent (GF(256) codes), or None: not whole bytes"""
    bits = code.den if hasattr(code, "inner") else 8*code.den
    return None if bits % 8 else bits//8

def chance(code):
    """A random word's chance to decode. Within t of an RS codeword: about C(n, t) (q - 1)^t / q^(2t), q = 2^m"""
    code = _symbols(code)
    n, k, m = code.den, code.num, getattr(code, "m", 8)
    t = (n - k)//2
    q = 2.0**m
    lg = math.lgamma(n + 1) - math.lgamma(t + 1) - math.lgamma(n - t + 1) + t*math.log(q - 1) - 2*t*math.log(q)
    return min(1.0, math.exp(lg))

class Frames:
    """A frame layer `layer` found. steps: the profile steps that read it (sync find_word, code scramble,
    interleave, block), as identify lays steps out"""
    __slots__ = ("marker", "inverted", "period", "first", "frames", "scrambler", "interleaver", "depth", "code", "ok",
                 "words", "z")
    marker: Any; inverted: Any; period: Any; first: Any; frames: Any; scrambler: Any; interleaver: Any; depth: Any
    code: Any; ok: Any; words: Any; z: Any
    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    @property
    def steps(self):
        L = self.period - len(markers().get(self.marker, ()))
        out = [{"sync": "find_word", "id": "asm", "word": self.marker, "length": L, "keep": True, "polarity": True,
                "errors": settings.marked.MAX_ERRORS},
               {"code": "insert", "id": "marker", "word": self.marker, "length": L}]
        if self.scrambler:
            out.append({"code": "scramble", "name": self.scrambler, "length": L})
        if self.interleaver:
            out.append({"code": "interleave", "name": self.interleaver, "args": {"depth": self.depth}})
        if self.code:
            out.append({"code": "fec", "name": self.code})
        return out

    def __repr__(self):
        inside = f", {self.code} x{self.depth}" + (f" behind {self.interleaver}" if self.interleaver else "") + \
                 f" ({self.ok}/{self.words} words decode, z={self.z:.1f})" if self.code else ""
        return (f"<Frames {self.marker}{' inverted' if self.inverted else ''} every {self.period} bits from {self.first}"
                f" ({self.frames} frames), scrambler {self.scrambler or 'none'}{inside}>")

def _find(bits, marker, max_errors=SENTINEL, min_frames=4):
    """Where `marker` repeats in bits: (period, first, frames, inverted) of the residue class at the commonest spacing
    holding the most hits (at least `min_frames`), or None"""
    if max_errors is SENTINEL:
        max_errors = settings.marked.MAX_ERRORS
    L = len(marker)
    if len(bits) < min_frames*L:
        return None
    checkpoint() # (a marker a call)
    best = None
    for inverted, hits in enumerate(mbits.marks(bits, marker, int(max_errors))):
        inverted = bool(inverted)
        if len(hits) < min_frames:
            continue
        gaps = Counter(np.diff(hits).tolist())
        for period, _ in gaps.most_common(3):
            if period <= L:
                continue
            res = Counter((hits % period).tolist())
            r, count = res.most_common(1)[0]
            if count >= min_frames and (best is None or count > best[2]):
                first = int(hits[hits % period == r][0])
                best = (int(period), first, int(count), inverted)
    return best

def _two_by_chance(n, L):
    """About the chance that a marker of L bits is found twice in n random bits, either way up, within the errors allowed"""
    near = sum(math.comb(L, k) for k in range(int(settings.marked.MAX_ERRORS) + 1))
    hits = 2*n*near/2.0**L
    return 1 - math.exp(-hits)*(1 + hits)

def _bodies(bits, period, first, L, inverted, count=None):
    """(F, period - L) the frames' bodies (after the marker), in the polarity the marker says"""
    x = np.asarray(bits, dtype=np.uint8)[first:]
    F = len(x)//period if count is None else min(count, len(x)//period)
    if F == 0:
        return np.zeros((0, period - L), np.uint8)
    f = x[:F*period].reshape(F, period)[:, L:]
    return f ^ 1 if inverted else f

def _scramblers():
    from ...code.scram import serial
    out = [None]
    for name in serial.ls(blind=True).get("additive", []):
        out.append(f"additive/{name}")
    return out

@functools.lru_cache(maxsize=None)
def _keystream(name, n):
    from ...code.scram import serial
    return np.asarray(serial.load(name).seq.bits(n), dtype=np.uint8).reshape(-1)[:n]

def _rs_codes():
    from ... import code as coding
    from ...code.coding import cached
    out = []
    for name in coding.names("block", "rs", blind=True):
        c = cached(f"block/{name}").encoder
        if getattr(_symbols(c), "m", 8) == 8 and _word_bytes(c) is not None:
            out.append((name, c))
    return out

def _interleavers(nbytes, n):
    """[(name, depth, encoder)] of the block interleavers with a depth that fit `nbytes` as `nbytes/n` codewords"""
    from ... import _config
    from ... import code as coding
    if nbytes % n:
        return []
    I = nbytes//n
    out = []
    for name in coding.names("interleave", "block", blind=True):
        try:
            obj = _config.read(_config.find("interleave", name))
        except Exception:
            continue
        if "depth" not in obj.get("params", {}) or obj.get("symbol", 1) != 8:
            continue
        try:
            enc = coding.load(f"interleave/{name}", depth=I).encoder
        except Exception:
            continue
        if getattr(enc, "n", None) == nbytes:
            out.append((name, I, enc))
    return out

def _decodes(code, words):
    """Codewords (W, 8n) bits that decode: (decoded, of)"""
    W = len(words)
    if W == 0:
        return 0, 0
    _, err = code.decode(words.reshape(-1).astype(bool), status=True)
    err = np.asarray(err)[:W]
    flat = (words.reshape(W, -1, 8) == words.reshape(W, -1, 8)[:, :1]).all(axis=(1, 2)) # (one value: any RS code's)
    return int(np.count_nonzero((err >= 0) & ~flat)), W

def _codes_in(body, z_need, codes):
    """The code in frame bodies (F, B): (name, interleaver, depth, ok, words, z) of the best above z_need, or None.
    codes: `_rs_codes()` (asked once by the caller: each ask lists the config)"""
    F, B = body.shape
    if B % 8:
        return None, 0
    nbytes = B//8
    best, trials = None, 0
    for name, code in codes:
        n = _word_bytes(code)
        if nbytes % n:
            continue
        p0 = chance(code)
        opts = [(None, nbytes//n, None)] + _interleavers(nbytes, n)
        for iname, I, enc in opts:
            rows = []
            for f in body[:max(1, -(-settings.marked.WORDS//I))]:
                x = enc.decode(f.astype(bool)) if enc is not None else f
                rows.append(np.asarray(x, dtype=np.uint8)[:B].reshape(-1, 8*n))
            words = np.concatenate(rows)[:settings.marked.WORDS]
            ok, W = _decodes(code, words)
            trials += 1
            z = float(deviance_z(ok, W, p0)) if W else 0.0
            # (at depth 1 an interleaver is the identity: a tie goes to it, as profiles name one at every depth)
            if z > z_need and (best is None or (ok/W, z, iname is not None) > (best[3]/best[4], best[5], best[1] is not None)):
                best = (name, iname, I, ok, W, z)
    return best, trials

def _structure(body, head=64):
    """Bits of the frames' first `head` that are the same in every frame (F, B): a frame header's constant fields
    (version, ids); random data leaves about head/2^F"""
    h = np.asarray(body)[:, :head]
    return int(np.count_nonzero((h == h[:1]).all(axis=0))) if len(h) > 1 else 0

def short_of_frames(bits, min_frames=4, min_len=24):
    """Whether a marker of at least `min_len` bits (one that repeats by chance is rare) repeats in `bits` at one spacing,
    but fewer than `min_frames` times: the bits may be too few to hold frames, and more of them may show them"""
    return layer_info(bits, min_frames, min_len=min_len, behind=False)[1]

def layer(bits, min_frames=4, z=None):
    """The frame layer in `bits`: a Frames, or None. None when no marker repeats. The markers that repeat are looked
    behind from the one with the most hits on, and the first with a code that decodes inside is the answer (a short one
    repeats often by chance). With none, the Frames is the commonest's marker and period (code None). z: the z a code
    hypothesis must pass (default: rpps.math.prob.z_critical over the hypotheses tried)"""
    return layer_info(bits, min_frames, z)[0]

def layer_info(bits, min_frames=4, z=None, min_len=24, behind=True):
    """(`layer`, `short_of_frames`) in one pass: each marker is correlated with the bits once, a repeat of `min_frames` or more
    is a frame layer, of two or more (of at least `min_len` bits) but fewer is the bits being too few to show one"""
    bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
    found, short = [], False
    for ref, m in markers().items():
        f = _find(bits, m, min_frames=2)
        if f is None:
            continue
        if f[2] >= min_frames:
            found.append((f[2], ref, f))
        elif len(m) >= min_len and (f[2] >= 3 or _two_by_chance(len(bits), len(m)) < settings.marked.SHORT_CHANCE):
            short = True # (two hits are always at one spacing: they say something only where two by chance are rare)
    bare = None
    for _, ref, at in sorted(found, key=lambda t: -t[0]) if behind else (): # (stable: equal counts in the markers' order)
        out = _behind(bits, ref, at, z)
        if out.code is not None:
            return out, False
        bare = bare or out
    return bare, bool(short and bare is None)

def _behind(bits, ref, at, z):
    """The Frames of marker `ref` repeating as `at` (`_find`) says, with the scrambler and code inside, if one decodes"""
    from ...math.prob import z_critical
    period, first, count, inverted = at
    L = len(markers()[ref])
    body = _bodies(bits, period, first, L, inverted)
    out = Frames(marker=ref, inverted=inverted, period=period, first=first, frames=count, scrambler=None,
                 interleaver=None, depth=None, code=None, ok=None, words=None, z=None)
    hyps = []
    scrs, codes = _scramblers(), _rs_codes()
    for scr in scrs:
        try:
            d = body ^ _keystream(scr, body.shape[1])[None, :] if scr else body
        except Exception:
            continue
        need = z if z is not None else z_critical(max(1, 4*len(codes)*(1 + len(scrs))))
        best, _ = _codes_in(d, need, codes)
        if best is not None:
            hyps.append((best, scr, _structure(d)))
    if hyps:
        # A keystream that is itself a codeword (the CCSDS randomizer's 255-bit period over one 255-byte word) decodes
        # either way: then what the frames carry tells, the bits that stay the same frame to frame (a header's)
        (code, iname, I, ok, W, zz), scr, _ = max(hyps, key=lambda h: (h[0][3]/h[0][4], h[0][5], h[2]))
        out.scrambler, out.code, out.interleaver, out.depth, out.ok, out.words, out.z = scr, code, iname, I, ok, W, zz
    return out
