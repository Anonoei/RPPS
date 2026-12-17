"""identify: which code a symbol stream carries (rpps.analysis.identify)"""
import copy

import numpy as np

from ...code.coding import puncture_period, cached
from ..result import Hypothesis, Report, pick
from ..code.conv.mother import scan_defined_conv, guess_conv
from ..code.block.linear import recover_dual
from ..framing.bits import frame_markers, scan_hdlc
from ..framing.marked import layer, layer_info
from ._window import digest, keep, upright
from ..code.block import linear as blind_block

from ._blind import _blind, _llrs, bits
from ..framing.repeat import repeat_period
from ._detection import CodeDetection
from ._profiles import _finish, _profile_codes
from ._scans import config_blocks, decode_tail, detect_fec, guess_block, scan_block, scan_rs
from ._streams import _constellation, bit_streams, diff_alphabets
from ... import events
from .. import settings

def symbols(x, constellation, names=None, blind=False, differential=True, profiles=True, baud=None, prior=None, measured=None):
    """Which code from config/fec timed, carrier-corrected symbols carry, under which map, and how to decode it

    In turn, stopping at the first that stands out: configured convolutional codes (any puncture phase), with a Reed-Solomon
    code behind them (scan_rs; then the markers that start its codewords, for Align); HDLC framing; configured block codes.
    blind: look for what no definition covers, as `Guess`es only (nothing decodes from a guess). With no configured code: a
        known mother code with an unknown puncture pattern (rpps.analysis.code.conv.puncture) and what is inside it, a binary block code
        on the channel bits (rpps.analysis.code.block.linear), then unknown rate 1/n convolutional codes (detect_fec). Inside a
        convolutional code with no configured RS behind it: `bits` (RS, block codes, scramblers). Tens of seconds.
    x: the symbols (any gain); constellation: a Constellation or its name (the detected modulation)
    names: only these convolutional definitions. baud: the symbol rate, when known: the shipped profile named
    (profile_name) is one whose "requires" admits it (rp.profile.fits). Returns a CodeDetection
    measured: what else was measured of the signal, {"rolloff", "bw", "cf"}, any of them: picks the named profile's params
    that say "from" (rp.profile.matched; the steps found say the constellation, `baud` the rate)
    A stream that repeats (`repeat_period`: fill, a test pattern) has the period in `repeat`, and a code found on it
    stands only when one period shows it too.
    prior: what this gave on the start of these same symbols (AcquireFEC's previous, shorter window). The configured
    scans look at the first CONV_SYMBOLS only: when prior saw all of them, its answer there stands (a convolutional code
    found is decoded again on the longer window for what is inside it; nothing found goes straight to the blind tools)
    """
    y = np.asarray(x, dtype=np.complex128)
    P = repeat_period(y) if len(y) >= 1024 else None
    out = _identify(y, constellation, names, blind, differential, profiles, baud, prior, measured)
    if profiles:
        out = _as_twin(out, y, constellation, differential, baud, measured)
    if P is not None:
        # A code over copies is only as good as it is on one: the layers inside it (RS behind a convolutional code over
        # repeated packets) still use every copy
        if out.found and not _identify(y[:P], constellation, names, False, differential, False, baud, None, measured).found:
            out = _identify(y[:P], constellation, names, blind, differential, profiles, baud, None, measured)
        out.repeat, out.complete = P, True # More symbols are more copies
    if blind and len(y) < settings.streams.MIN_SYMBOLS:
        out.blind_short = len(y) # (said, not left to look as if they had found nothing)
    return out

def _identify(x, constellation, names, blind, differential, profiles, baud, prior, measured):
    c = _constellation(constellation)
    y = np.asarray(x, dtype=np.complex128)
    if len(y):
        y = y/np.sqrt(np.mean(np.abs(y)**2))
    blind = blind and len(y) >= settings.streams.MIN_SYMBOLS # (the blind tools decide on no fewer symbols than a search starts with)
    out = CodeDetection(mod=c.name, n=len(y))
    if len(y) < 1024:
        return out
    head = bit_streams(y[:settings.streams.CONV_SYMBOLS], c, differential)
    pre = [{"sync": "timing"}]

    def symbol_steps(key):
        if key[0] == "diff":
            d = diff_alphabets(c)[key[1]]
            return [{"symbol": "differential"}, {"symbol": "constellation", "name": key[1], "mapping": d.maps[key[2]].comment}]
        from ... import _config
        turned = c.turned_name(c.blind_maps[key[1]]) # A turned map's labels: the step names it (the correction turns the symbols)
        return [{"symbol": "constellation", **({"name": c.name} if _config.find("constellation", c.name) else {"shape": c.name}),
                 **({"mapping": turned} if turned else {})}]

    tried = [] # Every tier's hypotheses: the report when nothing stands out
    same = prior is not None and prior.n is not None and min(prior.n, len(y)) >= settings.streams.CONV_SYMBOLS \
        and prior.report is not None and not prior.short_frames # The configured scans would see what prior's saw (the frames' search uses every symbol)
    if same and not prior.found:
        out.report, out.complete = prior.report, True # Nothing configured there: on to the blind tools, if any
        return _blind_tiers(out, head, c, y) if blind else out
    if same and prior.kind == "conv":
        rep = prior.report # (the convolutional tier's own report: the pick below makes the same choice)
    else:
        events.emit("trying", "configured convolutional codes")
        hyps, trials = scan_defined_conv(head, names, llrs=_llrs(y[:settings.streams.CONV_SYMBOLS], c, head))
        rep = Report(hyps, trials, None)
    tried.append(rep)
    conv = pick(rep.hyps, rep.z_crit, lambda h: h.params["mismatch"]/h.params["baseline"],
                 lambda b, h: h.params["mismatch"] < 0.5*(b.params["mismatch"] + b.params["baseline"]))
    if conv is not None and profiles:
        # Codes that are one another under a different map (a rate 1/2 code with its generators swapped is the same code
        # with I and Q swapped) fit exactly as well: of those, the one most shipped profiles decode with (`symbols` reads
        # the signal as the others when that one names no profile). One no profile uses gives way to one that fits nearly as well
        shipped = _profile_codes()
        twins = [h for h in _twins(rep, conv) if h.coding[1] in shipped]
        if twins:
            conv = max(twins, key=lambda h: shipped[h.coding[1]])
        elif conv.coding[1] not in shipped:
            alike = [h for h in rep.hyps if h.coding[1] in shipped and h.z > rep.z_crit
                     and h.params["mismatch"] < 0.5*(conv.params["mismatch"] + conv.params["baseline"])]
            if alike:
                conv = min(alike, key=lambda h: h.params["mismatch"]/h.params["baseline"])
    if conv is not None:
        key = conv.params["stream"]
        same = [h for h in rep.hyps if h.coding == conv.coding and h.params["stream"] != key and h.z > rep.z_crit
                and h.params["mismatch"] < 0.5*(conv.params["mismatch"] + conv.params["baseline"])]
        same = list({str(h.params["stream"]): h for h in same}.values())
        out = CodeDetection(found=True, mod=c.name, kind="conv", name=conv.coding[1], stream=key, offset=conv.params["offset"],
                            period=puncture_period(cached("/".join(conv.coding))),
                            equivalent=[h.params["stream"] for h in same], z=conv.z, mismatch=conv.params["mismatch"],
                            baseline=conv.params["baseline"], report=rep, n=len(y))
        steps = pre + symbol_steps(key) + [{"sync": "puncture_phase", "conv": out.name},
                                           {"code": "fec", "name": out.name}]
        info = decode_tail(bit_streams(y, c, differential, keys=[key])[key], cached("/".join(conv.coding)))
        events.emit("trying", f"what is inside {out.name}")
        # Frames behind a marker first, the code inside them (CCSDS TM concatenated): found, a Reed-Solomon scan over
        # every phase of the stream has nothing to add (it costs seconds on a stream whose code is in its frames)
        fl = layer(info)
        if fl is not None and fl.code is not None:
            rs, short = None, False
        else:
            h, t, short = scan_rs(info)
            rs = Report(h, t, None).verdict
            if rs is not None:
                fl = None
        out.complete = rs is not None or not short # More symbols could still show a Reed-Solomon code inside
        if rs is None and (fl is None or fl.code is None): # Long frames (10232 bits at depth 5) want more than the tail
            more = decode_tail(bit_streams(y, c, differential, keys=[key])[key], cached("/".join(conv.coding)), fraction=0.95)
            if len(more) > 1.3*len(info):
                fl = layer(more)
        if fl is not None and fl.code is not None:
            out.inner.append(Hypothesis("frame", fl.code, fl.z, {"marker": fl.marker, "period": fl.period,
                                        "scrambler": fl.scrambler, "interleaver": fl.interleaver, "depth": fl.depth,
                                        "words_ok": fl.ok/fl.words}, ("block", fl.code)))
            out.complete = True
            out.steps = steps + fl.steps
            return _finish(out, c, profiles, baud, measured)
        if rs is None and blind:
            _attach(out, bits(info))
            if not out.inner: # Nothing inside: what the bits are like (random-looking: keyed or compressed, no layer)
                from ..framing.payload import verdict
                out.payload = verdict(info)
        if rs is not None:
            out.inner.append(rs)
            p = rs.params
            n = cached(f"block/{rs.name}").encoder.den
            pat, _ = frame_markers(info ^ p["polarity"], n, p["bit_offset"], p["byte_phase"])
            if pat is None and len(info)//(n*8) < settings.bits.MARKER_PERIODS:
                out.complete = False # Too few codewords to see the markers that start them: more symbols may show them
            if pat is not None:
                p["pattern"] = pat
                steps += [{"sync": "find_period", "period": n, "pattern": pat, "id": "packets"}]
                if p["interleaver"]:
                    steps += [{"code": "interleave", "name": p["interleaver"]}]
                steps += [{"code": "fec", "name": rs.name}]
        out.steps = steps
        return _finish(out, c, profiles, baud, measured)

    events.emit("trying", "frames behind a sync marker")
    found, short = _framed_layer(y, c, differential)
    if found is not None:
        key, fl = found
        rep = Report([Hypothesis("frame", fl.code, fl.z, {"stream": key, "marker": fl.marker, "period": fl.period,
                                                          "words_ok": fl.ok/fl.words}, ("block", fl.code))], 1, None)
        out = CodeDetection(found=True, complete=True, mod=c.name, kind="block", name=fl.code, stream=key,
                            offset=fl.first, period=fl.period, z=fl.z, report=rep, n=len(y))
        out.steps = pre + symbol_steps(key) + fl.steps
        return _finish(out, c, profiles, baud, measured)

    events.emit("trying", "HDLC framing")
    hyps, trials = scan_hdlc(head)
    hyps = [h for h in hyps if h.params["polarity"] == 0] # Another map gives the other polarity: the profile has none
    rep = Report(hyps, trials, None)
    tried.append(rep)
    if rep.verdict is not None:
        v = rep.verdict
        out = CodeDetection(found=True, complete=True, mod=c.name, kind="hdlc", name=v.coding[1], stream=v.params["stream"],
                            offset=0, period=None, z=v.z, report=rep, n=len(y))
        out.steps = pre + symbol_steps(out.stream) + [{"code": "uncoded"}, {"link": "framing", "id": "frame", "name": out.name}]
        return _finish(out, c, profiles, baud, measured)

    events.emit("trying", "configured block codes")
    hyps, trials = [], 0
    blocks = config_blocks(max(len(b) for b in head.values())//settings.scans.MIN_WORDS if head else None)
    for key, coded in head.items():
        for name, folder, cfg, bn, r, fails in blocks:
            h, t = scan_block(coded, fails, r, bn, name, key, max_offsets=bn)
            for hh in h:
                hh.coding = (folder, cfg)
            hyps += h
            trials += t
    rep = Report(hyps, trials, None)
    v = pick(rep.hyps, rep.z_crit, lambda h: (-h.params["words_ok"], -h.params["n"]),
              lambda b, h: h.params["words_ok"] >= 0.5*b.params["words_ok"])
    if v is not None:
        out = CodeDetection(found=True, complete=True, mod=c.name, kind="block", name=v.coding[1], stream=v.params["stream"],
                            offset=v.params["offset"], period=v.params["n"], z=v.z, report=rep, n=len(y))
        out.steps = pre + symbol_steps(out.stream) + [{"code": "fec", "name": out.name}]
        if blind: # Its words may be the rows of a product code (a turbo product code): columns of them that are codewords too
            coded, n1 = head[out.stream], out.period
            p = blind_block.product(coded, n1, out.offset)
            found = None
            if p is not None:
                rows = recover_dual(coded, n1, out.offset, trials=20)
                found = blind_block._product(coded, n1, rows["k"], rows["H"], p[0], out.offset + p[1]*n1)
            if found is not None:
                _attach(out, [found])
        return _finish(out, c, profiles, baud, measured)

    tried.append(rep)
    out.report = Report([h for r in tried for h in r.hyps], sum(r.trials for r in tried), None)
    out.short_frames = short # (a sync marker repeats, but fewer times than the frames' search needs: more symbols may show them)
    out.complete = len(y) >= settings.streams.CONV_SYMBOLS and not short # The scans above look no further: more symbols would not change this
    return _blind_tiers(out, head, c, y) if blind else out


def _twins(rep, conv):
    """The hypotheses that fit exactly as `conv` does, `conv`'s own code first: the same code under other maps"""
    fit = lambda h: np.isclose([h.params["mismatch"], h.params["baseline"]], [conv.params["mismatch"], conv.params["baseline"]],
                               rtol=1e-9, atol=1e-12).all()
    return [conv] + [h for h in rep.hyps if h is not conv and h.z > rep.z_crit and fit(h)]


def _as_twin(out, y, constellation, differential, baud, measured):
    """`out`, or when its convolutional code names no profile and a twin of it does, the signal read as that twin"""
    if not (out.found and out.kind == "conv" and out.profile_name is None and out.report is not None):
        return out
    conv = next((h for h in out.report.hyps if h.coding[1] == out.name and h.params["stream"] == out.stream), None)
    if conv is None:
        return out
    shipped = _profile_codes()
    for name in dict.fromkeys(h.coding[1] for h in _twins(out.report, conv)):
        if name != out.name and name in shipped:
            other = _identify(y, constellation, [name], False, differential, True, baud, None, measured)
            if other.profile_name is not None:
                other.report = out.report
                return other
    return out


def _framed_layer(y, c, differential):
    """(stream key, Frames) of the first bit stream of y whose frames behind a sync marker carry a code that decodes
    (rpps.analysis.framing.marked), the streams in bit_streams' order, a marker found in its own polarity first"""
    streams = bit_streams(y, c, differential)
    found, shorts = [], []
    for key, stream in streams.items():
        fl, short = _layer(stream)
        shorts.append(short)
        if fl is not None and fl.code is not None:
            found.append((fl.inverted, -fl.ok/fl.words, len(found), key, fl))
            if not fl.inverted:
                break
    if found:
        return min(found)[3:], False
    return None, any(shorts)


def _layer(bits):
    """marked.layer_info, kept: the same stream is asked again by the blind pass. A stream that is another's bits
    inverted holds the same frames in the other polarity"""
    b, inverted = upright(bits)
    (kept, short), of_inverse = keep(("layer", digest(b)), lambda: (layer_info(bits), inverted))
    if kept is not None and of_inverse != inverted:
        kept = copy.copy(kept)
        kept.inverted = not kept.inverted
    return kept, short


def _blind_tiers(out, head, c, y):
    """identify's blind tools, when no configured code fits: a mother code's unknown puncture, a block code, an unknown
    convolutional code (_blind), else detect_fec's guess"""
    found = _blind(head, c, y[:settings.streams.CONV_SYMBOLS])
    if found:
        _attach(out, found)
        return out
    sub = {k: v for k, v in head.items() if k[0] == "abs"}
    brep = detect_fec(sub, max_offsets=32, llrs=_llrs(y[:settings.streams.CONV_SYMBOLS], c, sub))
    out.report = brep
    v = brep.verdict
    if v is not None:
        g = None
        if v.kind.startswith("conv"):
            g = guess_conv(v)
        elif v.kind == "linear-block":
            g = guess_block(sub[v.params["stream"]], hints=[int(round(2*v.params["period_pairs"]))])
        out.guesses = [g] if g is not None else []
    return out


def _attach(out, found):
    """Add [(hypothesis, Guess or None)] to a detection: each hypothesis as an inner layer, carrying its guess"""
    for h, g in found:
        h.guess = g
        out.inner.append(h)
        if g is not None:
            out.guesses.append(g)
