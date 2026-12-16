"""The blind tools when no definition fits: bits, and the tiers symbols runs (rpps.analysis.identify)"""
import copy

import numpy as np

from .. import settings
from ...code.coding import puncture_period, cached
from ..code.conv.mother import scan_defined_conv
from ... import events
from ... import _work
from ...math.prob import z_critical
from ..result import Hypothesis, Report
from ..code.conv.mother import guess_conv
from ..framing.bits import scan_hdlc
from ..framing import frames
from ..sequence.scrambler import cached_scrambler
from ..sequence import scrambler
from ..code.conv import puncture
from ..code.block import rs as blind_rs, linear as blind_block
from ...code.scram.scrambler import Feedthrough

from ._scans import detect_fec, scan_rs
from ._window import digest, keep, upright

def _solve_block(bits, **kw):
    """linear.solve_block, kept: a window's blind pass is run again (rpps.sync.AcquireFEC asks twice)"""
    llr = kw.get("llr")
    key = ("solve_block", digest(bits), tuple(sorted((k, v) for k, v in kw.items() if k != "llr")),
           None if llr is None else digest(llr), settings.linear.EXTRA, settings.linear.LOW_RATE)
    return copy.deepcopy(keep(key, lambda: blind_block.solve_block(bits, **kw))) # (a caller adds to its hypotheses)


def bits(x, rs_lengths=None, max_taps=2, exhaustive=False, block=True, frame=None, codes=True):
    """Peel unknown layers off the bits x (a decoder's output): [(hypothesis, Guess or None)], outermost first

    1. Reed-Solomon on the bits as they are: a configured one (scan_rs, a Forney interleaver too), else a blind one
       (rpps.analysis.code.block.rs.search over `rs_lengths`, or every length with `exhaustive`)
    2. a binary block code (rpps.analysis.code.block.linear.solve_block: BCH / cyclic, product, LDPC or any linear code, by rank)
    3. a feedthrough scrambler (rpps.analysis.sequence.scrambler.search, up to `max_taps` taps); if one is found, the same codes on
       what it gives, then HDLC framing. A scrambler hypothesis with no taps means the bits already had structure.
       A blind block code of 2 gives way to a scrambler that leaves the bits far more structured than they were
       (settings.streams.SCRAMBLER_GAIN): a scrambler's own taps are parity checks wherever its data has constant bits
       (text, HDLC), which a rank test takes for a code
    4. none found (descrambled data that is random itself, compressed or encrypted, stays white): Reed-Solomon behind each
       configured feedthrough scrambler (its structure is algebraic: a scrambler search can't see it)
    frame: bits a frame, when the bits are frames' payloads end to end: what an additive scrambler that restarts with
    each frame needs to be placed (rpps.analysis.sequence.scrambler.additive_search)
    codes: False skips 1, 2 and 4 on the bits as they are, for bits whose inverse had nothing: the codes there look at
    both polarities, a scrambler search does not
    Nothing here decodes: a Guess is a definition once it is saved. Empty: nothing found (the bits stay white: another
    layer, or random payload such as encrypted data)."""

    def code_layer(b, with_block=block):
        _work.count("code_layer")
        h, t, _ = scan_rs(b)
        v = Report(h, t, None).verdict
        if v is not None:
            return [(v, None)]
        h, t, g = blind_rs.search(b, lengths=rs_lengths, exhaustive=exhaustive)
        if h:
            return [(h[0], g)]
        return _solve_block(b) if with_block else []

    events.emit("trying", "blind: Reed-Solomon, block codes and scramblers on the bits")
    x = np.asarray(x, dtype=np.uint8)
    # HDLC as the bits are: its frames' own checks outweigh a code or scrambler guessed from the constant flags
    hyps, trials = scan_hdlc({"bits": x})
    if (hd := Report(hyps, trials, None).verdict) is not None:
        plain = [h for h in hyps if h.name == "hdlc" and h.z >= hd.z] # (what names no more than the frames show)
        return [(plain[0] if plain else hd, None)]
    # The convolutional codes there are definitions of, each by how well re-encoding what it decodes gives the bits back:
    # ahead of the block searches, which name such a code by its short parity checks
    hyps, _ = scan_defined_conv({"bits": x}) if codes else ([], 0)
    if fits := [h for h in hyps if h.z > z_critical(max(len(hyps), 1))]:
        cv = min(fits, key=lambda h: h.params["mismatch"]/h.params["baseline"])
        code = cached("/".join(cv.coding))
        coded = x[cv.params["offset"]:]
        m = puncture_period(code)
        return [(cv, None)] + bits(code.decoder.decode(coded[:len(coded)//m*m]).astype(np.uint8))
    found = code_layer(x) if codes else []
    taken = None # The feedthrough search, where it was made already
    if found:
        if found[0][0].kind != "block-blind":
            return found
        taken = scrambler.search(x, max_taps=max_taps)
        h = taken[0]
        if not (h and h[0].params["taps"] and h[0].params["score"]
                > settings.streams.SCRAMBLER_GAIN*max(scrambler.structure(x)["score"], z_critical(len(x)))):
            return found
    # The whole stream an LFSR sequence (a PRBS, or scramblers over repeating data): that explains every bit, and a
    # feedthrough search would only find a part of it
    events.emit("trying", "blind: an additive scrambler")
    ha, ta, ga = scrambler.additive_search(x, frame=frame)
    if ha and ha[0].params["holds"] > 0.95:
        return [(ha[0], ga)]
    events.emit("trying", "blind: a feedthrough scrambler")
    h, t, g = taken or scrambler.search(x, max_taps=max_taps)
    if not h and ha: # Not a feedthrough scrambler: an additive one showing through constant stretches
        return [(ha[0], ga)]
    if not h and not codes:
        return []
    if not h: # Bits that stay white: maybe RS-coded random payload behind a known scrambler (RS structure is algebraic)
        from ... import code
        events.emit("trying", "codes behind the configured scramblers")
        for name in code.scram.ls(blind=True).get("feedthrough", []):
            obj = cached_scrambler(f"feedthrough/{name}")
            found = code_layer(Feedthrough.descramble(x, obj["poly"]), with_block=False)
            if found:
                return [(Hypothesis("scrambler", f"feedthrough/{name}", found[0][0].z, {"taps": list(obj["poly"]), "config": name}),
                         None)] + found
        return []
    out = [(h[0], g)]
    taps = h[0].params["taps"]
    d = Feedthrough.descramble(x, taps) if taps else x
    hd = Report(*scan_hdlc({"bits": d}), None).verdict
    if taps:
        found = code_layer(d)
        if found and not (found[0][0].kind == "block-blind" and hd is not None): # (HDLC's own check says more)
            return out + found
    if hd is not None:
        out.append((hd, None))
    return out


_DECODES = ("rs", "rs-blind", "block-blind", "hdlc") # Layers whose own checks say the bits are the right ones

class Framed:
    """`bits_framed`: turn (radians the payload was turned from `frames.cut`'s), frames (frames x period symbols so
    turned, unique word first), bits (their payloads end to end), aligned [(hypothesis, Guess)] block codes one frame
    long, layers: `bits`'s"""
    __slots__ = ("turn", "frames", "bits", "aligned", "layers")
    def __init__(self, turn, frames, bits, aligned, layers):
        self.turn, self.frames, self.bits, self.aligned, self.layers = turn, frames, bits, aligned, layers

    def _rank(self):
        """What the turn found: decoded layers (not inverted ones first), then how many layers, then their z"""
        decoded = [h for h, _ in self.layers + self.aligned if h.kind in _DECODES]
        real = [h for h, _ in self.layers if h.kind != "scrambler" or h.params.get("taps")]
        return (bool(decoded), bool(decoded) and not any(h.params.get("polarity") for h in decoded), len(real),
                max((h.z for h, _ in self.layers + self.aligned), default=0.0))

def bits_framed(symbols, frame, constellation, **solve_args):
    """`bits` on the payload of framed symbols (frame: rpps.analysis.framing.frames.find's). A Framed

    The unique word says how the frames sit on one another, not how the payload sits on the constellation: that is
    known modulo the constellation's symmetry only (`frames.grid_of`), and a payload turned wrong is another map's bits,
    in which a code or a scrambler does not show. So each turn is tried, the one `frames.cut` gives first, until layers
    that check themselves decode as they are; else the turn that found most. A turn whose bits are another's inverted (a
    half turn of QPSK) after that one found nothing gets only the scrambler and framing searches (`bits`, codes=False).
    solve_args: `bits`'s"""
    M = frames.grid_of(constellation)
    cut = frames.cut(symbols, frame, grid=constellation)
    best = None
    empty = set() # (the bits, either way up, of the turns that found nothing)
    for k in range(M):
        turn = 2*np.pi*k/M
        f = cut*np.exp(1j*turn) if k else cut
        fb = frames.payload_bits(f, frame, constellation)
        n = fb.shape[1]
        either = digest(upright(fb.ravel())[0])
        codes = either not in empty
        aligned = _solve_block(fb.ravel(), n=n, offset=0) if codes and len(fb) >= n + 48 else []
        got = Framed(turn, f, fb.ravel(), aligned, bits(fb.ravel(), frame=n, codes=codes, **solve_args))
        if not got.layers and not got.aligned:
            empty.add(either)
        if best is None or got._rank() > best._rank():
            best = got
        if got._rank()[:2] == (True, True):
            break
    return best


def _llrs(y, c, head):
    """LLRs of y under each coherent map of head (the soft side of bit_streams: what the configured scans score softly)"""
    from ... import symbol
    out = {}
    for key, bits in head.items():
        if key[0] != "abs":
            continue
        try:
            m = c.blind_maps[key[1]].copy()
            m.turn = 0.0 # (its labels on the points as the symbols sit: the turn is a carrier phase here)
            out[key] = symbol.load_or_generate(c.name, mapping=m).llr(y)[:len(bits)]
        except Exception: # A map the constellation can't take by index: that stream is scored hard only
            continue
    return out

def _distinct(head, c):
    """The coherent bit streams that differ by more than inverted bits: maps whose turn is below 180 degrees"""
    keys = [k for k in head if k[0] == "abs" and np.angle(np.exp(1j*c.blind_maps[k[1]].rotation)) >= -1e-9
            and np.angle(np.exp(1j*c.blind_maps[k[1]].rotation)) < np.pi - 1e-9]
    return {k: head[k] for k in keys} or {k: v for k, v in head.items() if k[0] == "abs"}


def _blind(head, c, y=None):
    """With no configured code: a known mother code with a puncture pattern none of them has (then what is inside it), or
    a binary block code, on the channel bits (y: the symbols, for soft values). [(hypothesis, Guess or None)], outermost
    first, or []"""
    events.emit("trying", "blind: a punctured mother code")
    hyps, trials = puncture.search(head)
    v, g = puncture.best(hyps, trials)
    if v is not None:
        code = puncture._code(v.params["K"], v.params["generator"], np.asarray(v.params["puncture"], dtype=bool))
        coded = np.asarray(head[v.params["stream"]][v.params["offset"]:], dtype=np.uint8)
        m = puncture_period(code)
        info = code.decoder.decode(coded[:len(coded)//m*m]).astype(np.uint8)
        return [(v, g)] + bits(info)
    # A convolutional code no definition has, before block codes: a convolutional code is a linear code over any block
    # length too, and the block search would name it one (scan_conv relabels short periodic checks as linear-block)
    events.emit("trying", "blind: a convolutional code")
    sub = {k: v for k, v in head.items() if k[0] == "abs"}
    cv = detect_fec(sub, blocks=False, max_offsets=32, llrs=_llrs(y, c, sub) if y is not None else None).verdict
    if cv is not None and cv.kind == "conv":
        g = guess_conv(cv)
        if g is not None:
            from ...code import Conv
            p = cv.params
            gens = np.asarray([p["g"][i] for i in sorted(p["g"])], dtype=np.uint8).reshape(p["n"], p["K"])
            coded = np.asarray(head[p["stream"]][p["offset"]:], dtype=np.uint8)
            info = Conv(gens).decoder.decode(coded[:len(coded)//p["n"]*p["n"]]).astype(np.uint8)
            return [(cv, g)] + bits(info)
    # Every map: one that swaps the bits within a symbol cuts across codewords of odd length, and can still show weaker
    # structure at a multiple of it, so the shortest code (then the most checks) of all the maps is the one
    events.emit("trying", "blind: a block code")
    best = None
    for key, coded in _distinct(head, c).items():
        llr = None
        if y is not None: # Soft values on this map: the cleanest words are the ones a sparse check search uses
            from ... import symbol
            cc = symbol.load_or_generate(c.name)
            cc.set_mapping(key[1])
            llr = cc.llr(y)[:len(coded)]
        found = _solve_block(coded, llr=llr)
        if found:
            for h, _ in found:
                h.params["stream"] = key
            n, k = found[0][0].params.get("n", 1 << 30), found[0][0].params.get("k", 0)
            if best is None or (n, k) < best[0]:
                best = ((n, k), found)
    if best and best[1][0][0].kind == "block-blind":
        idle = _differential_recurrence(y, c) if y is not None else None
        if idle is not None:
            return [(idle, None)]
    return best[1] if best else []


def _differential_recurrence(y, c):
    """A hypothesis that the symbols are a short recurrence (idle data through a scrambler) differentially encoded, or
    None. On the bits as sent such a stream is nonlinear, so `solve_block`'s own recurrence test can't see it, while it
    has sparse checks in plenty"""
    from ._streams import bit_streams
    for key, b in bit_streams(y, c).items():
        if key[0] == "abs":
            continue
        rec = blind_block.recurrence(b, settings.linear.IDLE_DEGREE)
        if rec is not None:
            L, taps, holds = rec
            return Hypothesis("frame-blind", f"a recurrence of degree {L} after differential decoding ({holds*100:.0f}% of bits): "
                              "idle data through a scrambler, not an error-correcting code", 0.0,
                              {"kind": "recurrence", "degree": L, "taps": list(taps), "holds": holds, "stream": key})
    return None
