"""Frames found on timed symbols by a shipped profile, and a preamble's offset (rpps.analysis.identify.capture)"""
import functools
import json
import math
from collections import Counter, OrderedDict

from ....profile.catalogue import lineage
from ....sync.rolloff import measured_rolloff

import numpy as np

from ...survey import centre_band
from .... import _work, events
from ... import settings

_BUILT: OrderedDict = OrderedDict() # (config state, name, params) -> (`_config.seen` of its definitions, the profile)

def _load(name, **params):
    """`profile.load`, once a search: the profiles a search tries (a candidate, its variants, the next signal) are built once
    (rpps.code.sharing's memo). Kept past the search too, the settings.framed.BUILT last used, while every definition
    it was built from is unchanged (`_config.unchanged`): the next identify (a monitor's next look) builds none of them
    again. A profile that doesn't build is not kept"""
    from .... import _config, profile
    from ....code.coding import search_memo
    memo = search_memo()
    if memo is None:
        return profile.load(name, **params)
    key = ("profile", _config.state(), name, json.dumps(params, sort_keys=True, default=repr))
    if key in memo:
        return memo[key]
    hit = _BUILT.get(key)
    if hit is not None and _config.unchanged(hit[0]):
        _BUILT.move_to_end(key)
        prof = hit[1]
    else:
        with _config.watching() as files:
            prof = profile.load(name, **params)
        _BUILT[key] = (_config.seen(files), prof)
        while len(_BUILT) > settings.framed.BUILT:
            _BUILT.popitem(last=False)
    memo[key] = prof
    return prof

class Checks(dict):
    """{step id: (passed, failed)}, and in `chance` {step id: passes noise would be expected to give} for the steps that
    search many hypotheses (rpps.profile.search.Try)"""
    def __init__(self, *args, chance=None):
        super().__init__(*args)
        self.chance = dict(chance or {})

def _by_chance(passed, expected):
    """Whether `passed` checks are no more than noise giving `expected` of them might (a Poisson tail)"""
    term = below = math.exp(-expected)
    for k in range(1, passed):
        term *= expected/k
        below += term
    return passed > 0 and 1.0 - below > settings.framed.CHANCE

def checks(messages, est=None):
    """{step id: (passed, failed)} of messages. Those with crc_ok True or False (None: no check); est: a stream's
    estimates, whose packet steps (rpps.link.packets) count their lengths meeting the frames' pointers ("aligned") or
    not ("misaligned"): that layer's check"""
    out = Checks()
    for m in messages:
        if m.crc_ok is None:
            continue
        p, f = out.get(m.kind, (0, 0))
        out[m.kind] = (p + bool(m.crc_ok), f + (not m.crc_ok))
    for k, v in (est or {}).items():
        if isinstance(v, dict) and "aligned" in v and (v["aligned"] or v.get("misaligned")):
            p, f = out.get(k, (0, 0))
            out[k] = (p + int(v["aligned"]), f + int(v.get("misaligned", 0)))
    return out

def evidence(chk, weak=(), searches=()):
    """(verified, refuted) step ids of `checks`. Verified: its check passed settings.framed.VERIFIED times and in a
    tenth of the frames
    or more (a check passing by chance is rare: a CRC-8 1 in 256, so weak symbols that fail most frames still verify
    on the ones they pass); refuted when it failed settings.framed.REFUTED times and passed in under a tenth of them
    (frames this profile
    reads that aren't this profile's). weak: step ids whose pass proves nothing (`_weak`: a header code that reads
    almost any word): they cannot verify, though failing can still refute. Nor does a step verify on passes a search
    of many hypotheses would give on noise (`Checks.chance`). searches: step ids that look for what a frame may
    not hold (`_searches`): they verify, but their misses refute nothing"""
    chance = getattr(chk, "chance", {})
    ver = sorted(k for k, (p, f) in chk.items() if k not in weak and p >= settings.framed.VERIFIED and 10*p >= p + f
                 and not (k in chance and _by_chance(p, chance[k])))
    ref = sorted(k for k, (p, f) in chk.items() if k not in searches and f >= settings.framed.REFUTED and 10*p < p + f)
    return ver, ref

def _flat(steps):
    """The steps of a profile, those of its branches included"""
    for st in steps:
        yield st
        br = st.get("branches")
        for b in (br.values() if isinstance(br, dict) else br or ()):
            yield from _flat(b.get("steps", []) if isinstance(b, dict) else b)

def _searches(prof):
    """The ids of the steps of `prof` that take every hypothesis of a search that passes ({"code": "try", "all": true}):
    what they look for (a control message) need not be in a frame, so a frame without it is no failure of the profile's"""
    return tuple(st["id"] for st in _flat(prof.obj["steps"]) if st.get("code") == "try" and st.get("all") and st.get("id"))

def _weak(prof):
    """The ids of the headers of `prof` that are only a short code read within errors (`symbol` headers: DVB-S2's PLS decodes
    any 7 bits), when the profile has a real check past them (a `link` layer: a header CRC, a frame check): their passes
    are not evidence, the layer behind them is. A profile with no such layer has nothing else to verify by"""
    flat = list(_flat(prof.obj["steps"]))
    if not any(st.get("link") for st in flat):
        return ()
    return tuple(st["id"] for st in flat if st.get("symbol") == "header" and st.get("id"))

def rank(found):
    """framed()'s rows, best first. Most steps verified by their own checks, fewest refuted, a payload decoded,
    most headers read; then the most general profile (the fewest it extends): one that only adds layers nothing verified
    is no better a name than the profile it extends"""
    def key(t):
        name, heads, n, _, _, ids, ev = t
        payload = bool(ids) and any(h in heads for h in ids[-1])
        return (-len(ev["verified"]), len(ev["refuted"]), not payload, -len(heads), len(lineage(name)), -n)
    return sorted(found, key=key)

def ties(found):
    """rank()'s rows tied with the first. On everything but how general they are: names the evidence can't tell apart"""
    if not found:
        return []
    def key(t):
        name, heads, n, _, _, ids, ev = t
        payload = bool(ids) and any(h in heads for h in ids[-1])
        return (len(ev["verified"]), len(ev["refuted"]), payload, len(heads))
    k0 = key(found[0])
    return [t for t in found if key(t) == k0]

def framed(raw, det, skip=6000, max_symbols=400000, min_headers=3, measured=None):
    """Shipped profiles with a frame sync step, run on timed symbols (the frequency offset taken off), conjugated first
    when the preamble turns the wrong way (rpps.sync.inversion.sense: a spectrum inverted on the way down, in which the coherent frame
    sync finds nothing): [(name,
    {header id: ([(fields, count)] commonest first, how many)}, headers, inverted, params, ids, evidence)] of those whose
    headers decode, ids: the profile's header step ids in order, a list each (the headers of a branch point's branches
    together): one of the last decoded says the frames' payload decoded too; evidence: {"verified": step ids whose own
    check (CRC, FCS, a header code) passed, "refuted": step ids whose check kept failing, "checks": {step id: (passed,
    failed)}} (see `evidence`), ranked by `rank`. Each variant a profile's choices make (rp.profile.variants) is tried,
    `params` the one that decoded, of the profiles whose "requires" admits the symbol rate (rp.profile.candidates); a
    param picked ("from") by det's modulation or roll-off, its rate, or what `measured` adds ({"bw", "cf"}) has that
    one choice"""
    from .... import _config, profile, symbol
    from ....sync.inversion import sense
    out = []
    z = _symbols(raw, det, skip, max_symbols)
    if z is None:
        return out
    searched = {} # preamble -> (inverted, the symbols put right for it): searched once, however many profiles read it
    # Only the profiles a signal at this rate can be ("requires"): one whose rate is set elsewhere is never built. Not by
    # length: min_samples is the longest frame's, and short frames show their headers in less
    measured = {"mod": getattr(det, "mod", None), "rolloff": measured_rolloff(det), **(measured or {})}
    for name, params in profile.candidates(baud=det.baud, input="baseband", measured=measured):
        try: # (the definition alone says the preamble: a profile is built only where its own is found)
            obj = _config.resolve(_config.read(_config.find("profile", name)), params, f"profile/{name}")
            header = (_symbol_sync(obj["steps"]) or {}).get("header")
            if header is None: # No frame sync, or one by a word (no header to read)
                continue
            pre = symbol.load_header(header).preamble
            key = np.asarray(pre, np.complex128).tobytes()
            if key not in searched:
                searched[key] = _put_right(z, pre, sense(z, pre))
            inverted, zz = searched[key]
            if inverted is None: # The preamble isn't there either way round
                continue
            prof = _load(name, **params)
        except Exception: # One candidate that doesn't build isn't a reason to lose the others' frames
            continue
        events.emit("trying", f"{name}: its preamble is there")
        got = _run(prof, zz)
        if got is None: # A profile that can't run on these symbols isn't this signal
            continue
        heads, chk, _ = got
        if max((len(v) for v in heads.values()), default=0) >= min_headers:
            summary = {k: ([(json.loads(f), n) for f, n in Counter(v).most_common(4)], len(v)) for k, v in heads.items()}
            ids = _header_ids(prof.obj["steps"])
            ver, ref = evidence(chk, _weak(prof), _searches(prof))
            if ver and not ref:
                events.emit("found", f"{name}: {', '.join(ver)} verify")
            out.append((name, summary, max(len(v) for v in heads.values()), inverted, params, ids,
                        {"verified": ver, "refuted": ref, "checks": chk}))
    # Verified steps first: DVB-S2 normal, ts, ule and mis share the PL header, and the layers past it tell them apart
    return rank(out)

def worded(z, det, period, measured=None):
    """The profile that syncs on a unique word, run on timed symbols z either way up: (name, params, inverted, evidence
    as in framed), or None. A frame sync by a word has no header for `framed` to read, so something else says which
    profiles are worth building:

    period: a frame period found [symbols]. The profiles whose frame length it is a whole number of are run, and the one
    whose own checks verify, none refuted, the most verified first, is the answer.
    period None: no period to go by (frames that are all the same show none, nor do too few). The profiles whose word is
    long (settings.framed.SYNC_BITS) are run, and the one that found it most often, every step that looks for it
    settings.framed.SYNCS times or more, with none of its checks refuting it, is the answer (evidence "syncs": frames)"""
    from .... import _config, profile
    best = None
    measured = {"mod": getattr(det, "mod", None), "rolloff": measured_rolloff(det), **(measured or {})}
    z = (z/np.sqrt(np.mean(np.abs(z)**2))).astype(np.complex64)
    for name, params in profile.candidates(baud=det.baud, input="baseband", measured=measured):
        try:
            obj = _config.resolve(_config.read(_config.find("profile", name)), params, f"profile/{name}")
            step = _symbol_sync(obj["steps"])
            if step is None or "header" in step or not ("word" in step or "words" in step):
                continue
            length = step.get("length")
            if not isinstance(length, int) or length <= 0:
                continue
            if not _sync_words([step]) if period is None else period % length:
                continue
            prof = _load(name, **params)
        except Exception: # One candidate that doesn't build isn't a reason to lose the others
            continue
        events.emit("trying", f"{name}: its " + ("unique word" if period is None else "frames are this long"))
        for inverted in (False, True):
            syncs = {}
            got = _run(prof, np.conj(z) if inverted else z, syncs=syncs)
            if got is None:
                continue
            ver, ref = evidence(got[1], _weak(prof), _searches(prof))
            # Every step that looks for the word has to find it: a correlation over a few tens of symbols finds it in
            # random data, the delimiter's bits do not
            seen = min((syncs.get(k, 0) for k in _sync_words(prof.obj["steps"])), default=0)
            if ref or not (ver or period is None and seen >= settings.framed.SYNCS):
                continue
            key = (len(ver), sum(n for n, _ in got[1].values()), seen, -len(lineage(name)))
            if best is None or key > best[0]:
                best = key, (name, params, inverted, {"verified": ver, "refuted": ref, "checks": got[1], "syncs": seen})
            break
    if best is None:
        return None
    ev = best[1][3]
    events.emit("found", f"{best[1][0]}: " + (f"{', '.join(ev['verified'])} verify" if ev["verified"] else f"its unique word in {ev['syncs']} frames"))
    return best[1]

def _put_right(z, pre, inverted):
    """(inverted, symbols z for a profile whose preamble is `pre`, found that way round); (None, None) where it isn't"""
    if inverted is None:
        return None, None
    zz = np.conj(z) if inverted else z
    # The chain's carrier offset is an M-th power's, which a constellation not M-fold symmetric (APSK) leaves off by
    # a good part of the rate: the rest from the preamble's own phase steps
    w = preamble_offset(zz, pre)
    if w:
        zz = (zz*np.exp(-1j*w*np.arange(len(zz)))).astype(np.complex64)
    return inverted, zz

def _symbols(raw, det, skip=6000, max_symbols=400000, least=20000):
    """Timed symbols from `skip` on, the carrier offset (and a drift: det.drift) taken off and scaled to unit power; None
    under `least` of them (a profile asks for fewer in its own "requires": the minimum before blind analysis,
    settings.streams.MIN_SYMBOLS, is not asked of one that verifies on less)"""
    z = np.asarray(raw)[skip:skip + max_symbols]
    if len(z) < least:
        return None
    n = np.arange(len(z))
    z = z*np.exp(-2j*np.pi*det.cfo/det.baud*n)
    if getattr(det, "drift", None): # A drifting carrier (Hz/s): its curve off too, about the middle (the frequency
        t = n - len(z)/2           # left there is the frame sync's and the carrier step's to take)
        z = z*np.exp(-1j*np.pi*det.drift/det.baud**2*t**2)
    return (z/np.sqrt(np.mean(np.abs(z)**2))).astype(np.complex64)

def _run(prof, z, Fs=None, sps=None, found=None, applied=(), syncs=None, quiet=None):
    """A profile's receive on symbols z (or, with `Fs`, on samples z at that rate, `sps` a symbol: from its first
    step): ({header step id: [its fields as JSON]}, checks(...), produced(...)), None when it fails. found: a dict that
    takes the params a profile's "detect" found. syncs: a dict that
    takes {step id: frames found} of the profile's long sync words (_sync_words). quiet: a dict that takes "found": whether
    any sync step (a preamble, a frame sync or a delimiter) found its word in any stream of the run, and "bursts": the
    most a burst step cut (None with no burst step)"""
    from ....base import Data
    from ....base.types import Rep
    data = Data(z, sps=1, flush=True) if Fs is None else Data(z, Fs=Fs, sps=sps or 1, flush=True)
    try:
        rx = prof.rx(start=Rep.SYMBOLS, applied=applied) if Fs is None else prof.rx()
        res = rx(data)
        msgs = rx.take_messages() if hasattr(rx, "take_messages") else []
        if found is not None:
            found.update(getattr(rx, "found", None) or {})
    except Exception:
        return None
    # A profile ending in branches gives {branch: output}: its trunk publishes in the input's stream, each branch in
    # its own; bursts each their own
    def outs(r): # (a profile ending in branches gives a dict, one of bursts a list)
        if isinstance(r, dict):
            return [o for v in r.values() for o in outs(v)]
        if isinstance(r, (list, tuple)):
            return [o for v in r for o in outs(v)]
        return [r] if hasattr(r, "stream") else []
    streams = {id(s): s for s in [data.stream] + [o.stream for o in outs(res)]}
    heads, est = {}, {}
    own = {s.get("id", "inversion") for s in prof.obj["steps"] if s.get("sync") == "inversion"} # (the profile's own
    for st in streams.values():                                              # inversion step: the symbols are put right here)
        for step, fields, at in (st.control.fields() if st.control is not None else []):
            if step not in own:
                heads.setdefault(step, []).append(json.dumps(fields, sort_keys=True, default=str))
        est.update(st.est)
    if quiet is not None:
        seen = got = False
        for st in streams.values():
            for e in st.est.values():
                if isinstance(e, dict) and "found" in e:
                    seen, got = True, got or bool(e["found"])
                elif isinstance(e, dict) and "mode" in e and "frames" in e:
                    seen, got = True, got or e["frames"] > 0
        quiet["found"] = got or not seen # (no sync step to say: not quiet)
        bursts = [st.est["burst"]["bursts"] for st in streams.values() if isinstance(st.est.get("burst"), dict)]
        quiet["bursts"] = max(bursts) if bursts else None # (None: no burst step)
    if syncs is not None:
        for k in _sync_words(prof.obj["steps"]):
            if isinstance(est.get(k), dict) and est[k].get("frames"):
                syncs[k] = int(est[k]["frames"])
    chk = checks(msgs, est)
    for st in streams.values(): # (bursts each their own stream: their searches add up)
        for k, e in st.est.items():
            if isinstance(e, dict) and e.get("chance"):
                chk.chance[k] = chk.chance.get(k, 0.0) + e["chance"]
    return heads, chk, produced(msgs, heads, est)

SYNC_KINDS = ("preamble", "find_word")

def _symbol_sync(steps):
    """A definition's word search among symbols: its first find_word step, if that comes before the symbols become bits"""
    for s in steps:
        if s.get("sync") == "find_word":
            return s
        if s.get("symbol") == "constellation":
            return None
    return None

def _head(name, params):
    """(key, (lo, hi)) of what the run of profile `name` loaded with `params` up to its last sync word depends on, for `shipped` to run no profile that
    would find what another did not: the steps to the last preamble, frame sync or delimiter as built (the params in
    them), the burst step's length window left out and returned [s]; None where there is no such step, or the steps
    branch. From the definition with its params put in, without building the profile"""
    from .... import _config
    try:
        steps = _config.resolve_file(_config.find("profile", name), params, f"profile/{name}")["steps"]
    except Exception:
        return None
    last = [i for i, s in enumerate(steps) if s.get("sync") in SYNC_KINDS]
    if not last or any("branch" in s or "branches" in s for s in steps):
        return None
    window, head = None, []
    for s in steps[:last[-1] + 1]:
        if s.get("sync") == "burst":
            if "min_s" not in s or "max_s" not in s:
                return None
            window, s = (float(s["min_s"]), float(s["max_s"])), {k: v for k, v in s.items() if k not in ("min_s", "max_s")}
        head.append(s)
    return json.dumps(head, sort_keys=True, default=repr), window

def _covered(window, spans):
    """Whether the length window (lo, hi) lies within the union of `spans`; with no window (no burst step) a key seen is"""
    if window is None:
        return True
    lo = window[0]
    for a, b in sorted(spans):
        if a > lo:
            break
        lo = max(lo, b)
    return lo >= window[1]

def _sync_words(steps):
    """The estimate names of the steps that find a sync word of at least settings.framed.SYNC_BITS: its being found again and again
    says the signal is there, where nothing it carries can be checked"""
    from ....sequence import load
    out, bits = [], False
    for s in steps:
        bits = bits or s.get("symbol") == "constellation"
        br = s.get("branches")
        for b in (br.values() if isinstance(br, dict) else br or ()):
            out += _sync_words(b.get("steps", []) if isinstance(b, dict) else b)
        if s.get("sync") != "find_word":
            continue
        words = list(s["words"].values()) if "words" in s else [s if "bits" in s else s.get("word")]
        try:
            bits = [_word_length(w, load) for w in words]
        except Exception: # (a word not among the sequences)
            continue
        if all(v is not None and v >= settings.framed.SYNC_BITS for v in bits):
            # (the name its estimates go under: the step's defaults, rpps.profile.steps)
            out.append(s.get("id", "delimiter" if bits and not _SYMBOL_KEYS & set(s) else "frame"))
    return out

_SYMBOL_KEYS = frozenset(("threshold", "words", "zc", "period", "before", "segments", "unaligned", "cpm", "layout"))

def _word_length(w, load):
    """Bits of a frame sync's word: a sequence's name, 0x or 0b digits, or {"word", "bits"}; None unknown"""
    if isinstance(w, dict):
        if "bits" in w:
            return w["bits"]
        w = w.get("word")
    if not isinstance(w, str):
        return None
    from ....sequence.word import word_literal
    if word_literal(w):
        return (4 if w[:2].lower() == "0x" else 1) * (len(w) - 2)
    bits = getattr(load(w), "bits", None)
    return None if bits is None else len(bits)

def produced(msgs, heads, est):
    """The step ids that gave anything: a message, a header read, or packets cut (rpps.link.packets' est)"""
    out = {m.kind for m in msgs} | set(heads)
    out |= {k for k, v in est.items() if isinstance(v, dict) and v.get("packets")}
    return out

def deeper(name, params, raw, det, inverted=False, skip=6000, max_symbols=400000, ties=(), correct=None, symbols=None):
    """A profile extending `name` (at any depth: rp.profile.lineage) whose added layers verify on the timed
    symbols: (its name, its params, evidence as in framed), or None. A code names the most general profile with its steps
    (identify.match_profile: ccsds/tm_rs for ccsds/tm_packets, whose packet layer the code doesn't show); this runs
    the ones built on it and names the deepest whose own steps' checks pass (a packet layer: its lengths meeting the
    frames' pointers), none of its checks refuted, and every link layer it adds gave something. params: the variant of `name` the code matched (kept where the
    deeper profile has them too). ties: [(name, params)] of other profiles the code names just as well (siblings: they
    differ past the code, in a frame check, say): the one whose own checks verify, none refuted, is the name taken, then
    the profiles built on it are tried. correct: a function that turns the symbols to the named profile's map (the code
    detection's: carrier turn and sense), which the profiles then take as timed and carrier-corrected. symbols: the
    carrier-tracked symbols the chain kept (rp.sync.phase.FFCarrier's output): with `correct`, these are what the profiles read"""
    from .... import _config, profile
    applied = ()
    if correct is not None and symbols is not None:
        z, applied = correct(np.asarray(symbols)), ("timing", "carrier")
        if len(z) < 4096:
            return None
    else:
        z = _symbols(raw, det, skip, max_symbols, least=4096)
        if z is None:
            return None
        if correct is not None:
            z, applied = correct(z), ("timing", "carrier")
        elif inverted:
            z = np.conj(z)
    sibling = None
    if ties:
        best = None
        for sname, sparams in [(name, params), *ties]:
            try:
                prof = _load(sname, **(sparams or {}))
            except Exception:
                continue
            got = _run(prof, z, applied=applied)
            if got is None:
                continue
            ver, ref = evidence(got[1], _weak(prof), _searches(prof))
            if not ver or ref:
                continue
            key = (len(ver), sum(p for p, _ in got[1].values()), -len(lineage(sname)))
            if best is None or key > best[0]:
                best = (key, sname, sparams or {}, {"verified": ver, "refuted": ref, "checks": got[1]})
        if best is not None:
            sibling = best[1:]
            name, params = sibling[0], sibling[1]
    kids = [f"{fam}/{m}" for fam, modes in profile.ls(blind=True).items() for m in modes]
    kids = [k for k in kids if name in lineage(k)]
    if not kids:
        return sibling
    base = set()
    try:
        base = {s.get("id") for s in _load(name, **(params or {})).obj["steps"] if s.get("id")}
    except Exception:
        pass
    best = None
    for kid in kids:
        decl = _config.read(_config.find("profile", kid)).get("params") or {}
        own = {k: v for k, v in (params or {}).items() if k in decl or k in _inherited(kid)}
        try:
            prof = _load(kid, **own)
        except Exception:
            continue
        got = _run(prof, z, applied=applied)
        if got is None:
            continue
        ver, ref = evidence(got[1], _weak(prof), _searches(prof))
        new = [k for k in ver if k not in base]
        added = [st["id"] for st in prof.obj["steps"] if st.get("id") and st.get("link") and st["id"] not in base]
        if not new or ref or any(a not in got[2] for a in added): # (a layer of its own that gave nothing isn't there:
            continue                                               # dvbs/si's sections on transport packets of no table)
        key = (len(new), len(lineage(kid)))
        if best is None or key > best[0]:
            best = (key, kid, own, {"verified": ver, "refuted": ref, "checks": got[1]})
    return sibling if best is None else best[1:]

def _inherited(name):
    """The params a profile takes from the profiles it extends"""
    from .... import _config
    out = set()
    for parent in lineage(name):
        out |= set(_config.read(_config.find("profile", parent)).get("params") or {})
    return out

def shipped(x, Fs, mid, width, budget=2**22, spectra=None, cf=None, widest=None, synced=None, done=None):
    """The shipped profiles of a fixed rate a signal may be (rp.profile.candidates: its box `width` no wider than their
    channel), each run from its first step on its own channel: the capture's samples x (at Fs) about `mid`, as wide as
    the profile's bandwidth, from one rp.signal.FFTBank for all of them, resampled to its rate (an audio input, FM's,
    ax25/afsk1200, on the channel's real part and on its FM discriminator's output). An FM profile that doesn't verify
    is run again with the spectrum turned over: its sync word is then found only that way up, and "inverted" says so; at most `budget` capture samples, or
    what the profile's min_samples needs. spectra: a dict the same x's spectra are kept in from one call to the next
    (`centre_band`). cf: the capture's center frequency [Hz], when known: with the box's it picks params that say
    "from": "cf" (rp.profile.matched), as the width does those of "bw". widest: try no profile taking a channel wider
    than this [Hz] (a box known to be its signal's own). [(name, params, evidence as in framed, with "at"
    and "width": the band decoded, Hz)] of those whose own checks verify, none refuted, the most verified first, then the most checks passed, then the most general. How the waveforms the linear chain doesn't take
    are named (FSK and GFSK bursts, pulse position, spread spectrum, OFDM: each profile's own receiver, a cell search,
    a burst's preamble), with nothing kept here per standard; a box may be far narrower than its signal (the survey
    takes a pulse train's center line for it).

    synced: a list that takes the same tuples for profiles none of whose checks passed or failed to the point of refuting
    them, but whose sync word was found settings.framed.SYNCS times or more, the most found first (evidence "syncs":
    (step id, frames))

    done: a dict each profile's run is kept in from one call to the next (the same x): a profile run on a band it already
    ran on (the same center and width found there, the same samples: another box of the same signal) gives what it gave
    then, and is not run again"""
    from fractions import Fraction
    from .... import profile, signal
    from ....signal.sample import resample_poly
    from ....wave import FMDemod
    from ....base import Data
    x = np.asarray(x)
    spectra = {} if spectra is None else spectra
    tried = [] # (name, params, requires, the channel it takes: (bandwidth, samples of the capture))
    # (a recording shorter than what a profile needs for a message can verify nothing: not tried)
    carrier = {} if cf is None else {"cf": cf + mid}
    for name, params in profile.candidates(bw=width, seconds=len(x)/Fs, measured=carrier):
        try:
            r = profile.info(name, **params).requires
        except Exception:
            continue
        if r["baud"] is None or r["Fs"] is None or r["bw"] is None or abs(mid) + r["bw"]/2 > Fs/2:
            continue # (an open rate is the linear chain's; a channel the capture doesn't hold can't be tried)
        if widest is not None and r["bw"] > widest:
            continue
        need = int(min(len(x), max(budget, 2*(r["min_samples"] or 0)*Fs/r["Fs"])))
        tried.append((name, params, r, (r["bw"], need)))
    where = {} # channel -> (its center [Hz], the width of the band found there or None)
    for _, _, _, key in tried:
        if key not in where:
            c, w = centre_band(x[:key[1]], Fs, mid, key[0], spectra=spectra)
            if w is not None and w < settings.framed.TONE*width and width <= key[0]: # (one tone of a box that is all
                c, w = 0.0, width                                                    # one signal: wide-deviation FSK)
            if abs(mid + c) + key[0]/2 <= Fs/2:
                where[key] = (mid + c, w)
    done = {} if done is None else done
    ran = lambda name, params, key: (name, json.dumps(params, sort_keys=True, default=repr), key, *where[key])
    out, todo = [], []
    for t in tried:
        if t[3] not in where:
            continue
        if (k := ran(t[0], t[1], t[3])) in done:
            _given(done[k], out, synced, width)
        else:
            todo.append(t)
    keys = list(dict.fromkeys(t[3] for t in todo))
    if not keys:
        return _ranked(out, synced)
    # Cut at the bandwidth's edges: a receiver with no filter of its own (pulse position) loses frames to a gentle skirt,
    # which lets in noise that folds back when it is resampled
    # (its length from every band of the box, run or given: a band's samples are then the same however many are left)
    bank = signal.FFTBank(Fs, [(where[k][0], k[0]) for k in keys], guard=1.0, transition=settings.framed.EDGE,
                          n=signal.FFTBank.size(Fs, [k[0] for k in where], transition=settings.framed.EDGE))
    n = max(need for _, need in keys)
    channels = [np.concatenate((a, b)) for a, b in zip(bank.step(x[:n]), bank.flush())]
    dead = {} # head key -> the burst length windows [s] a profile of it found no sync word in
    made, inputs = None, None # The latest inputs made: candidates of one family, side by side, take the same ones
    last = {t[3]: n for n, t in enumerate(todo, 1)} # A channel's last candidate: the channel is let go after it
    syncs = None
    for n_try, (name, params, r, key) in enumerate(todo, 1):
        for k, held in enumerate(keys):
            if last[held] < n_try:
                channels[k] = None
        events.emit("trying", name, done=n_try, total=len(todo))
        k_ran = ran(name, params, key)
        done[k_ran] = None # (what it gives, once run: nothing, a verified or a synced tuple)
        at, w = where[key]
        if made != (key, r["Fs"], r["input"]):
            made, inputs = (key, r["Fs"], r["input"]), None
            k = keys.index(key)
            D, Fsc = bank.D[k], bank.Fs_out[k]
            f = Fraction(float(r["Fs"])/Fsc).limit_denominator(1000)
            if f.numerator >= 1 and abs(float(f)*Fsc/r["Fs"] - 1) <= 1e-3:
                y = channels[k][:-(-key[1]//D)]
                inputs = [y]
                if r["input"] == "audio": # (gain 1/D: radians a sample of the capture, as before the channel's rate)
                    fm = np.asarray((Data(y, Fs=Fsc, flush=True) + FMDemod(gain=1.0/D)).data, np.float32)
                    inputs = [y.real.astype(np.float32), fm]
                inputs = [resample_poly(v, f.numerator, f.denominator) if f != 1 else v for v in inputs]
        if inputs is None: # (no rate to resample to)
            continue
        # A profile whose run to its last sync word is another's, on bursts of lengths that one took, and whose sync word
        # that one never found, finds none either: not run (the 64 rates and orders of a code behind one preamble)
        head = _head(name, params)
        if head is not None and head[0] in dead and _covered(head[1], dead[head[0]]):
            _work.count("shipped_skipped")
            done[k_ran] = None
            continue
        try:
            prof = _load(name, **params)
        except Exception:
            continue
        # A turned-over spectrum turns a discriminator over, and with it the sync word: an FM profile is run both ways up
        turned = [] # (made when their turn comes: each is as large as what it turns)
        if any(s.get("wave") == "fm" for s in prof.obj["steps"]):
            turned = [(functools.partial(np.conj, v), True) for v in inputs]
        elif r["input"] == "audio":
            turned = [(functools.partial(np.negative, inputs[-1]), True)] # (the discriminator's output)
        best = None # (frames, step id, inverted, checks): the way up the sync word was found most
        silent = head is not None
        for way, inverted in [(v, False) for v in inputs] + turned:
            v = way() if inverted else way
            found, syncs, quiet = {}, {}, {}
            got = _run(prof, v, Fs=float(r["Fs"]), sps=float(r["Fs"])/float(r["baud"]), found=found, syncs=syncs, quiet=quiet)
            if got is None:
                silent = False
                continue
            # (a burst step that cut none says as much as sync steps that found nothing in what it cut)
            silent = silent and (not quiet.get("found", True) or quiet.get("bursts") == 0)
            ver, ref = evidence(got[1], _weak(prof), _searches(prof))
            if not ver and not syncs and (wide := _reached(name, params, r["bw"], w or width)):
                # (a box's center is where the survey put it: a signal of sync signals here and there, its fragment's.
                # The profile's own search of carrier offsets goes as far as the channel leaves room for)
                try:
                    prof_w = _load(name, **{**params, **wide})
                except Exception:
                    prof_w = None
                if prof_w is not None:
                    silent = False
                    found, syncs = {}, {}
                    got_w = _run(prof_w, v, Fs=float(r["Fs"]), sps=float(r["Fs"])/float(r["baud"]), found=found, syncs=syncs)
                    if got_w is not None:
                        got, prof, params = got_w, prof_w, {**params, **wide}
                        ver, ref = evidence(got[1], _weak(prof), _searches(prof))
            if ver and not ref:
                if prof.detect is not None: # With what it searched for and found (left unset: rp.profile.variants)
                    params = {**params, **{k: v for k, v in found.items() if k in prof.detect.params}}
                events.emit("found", f"{name}: {', '.join(ver)} verify")
                done[k_ran] = ("verified", (name, params, {"verified": ver, "refuted": ref, "checks": got[1], "at": at,
                                                           "width": w, "inverted": inverted}))
                _given(done[k_ran], out, synced, width)
                break
            for k, frames in syncs.items():
                if not ref and frames >= settings.framed.SYNCS and (best is None or frames > best[0]):
                    best = (frames, k, inverted, got[1])
        else:
            if silent and best is None and not syncs:
                if head[1] is not None:
                    dead.setdefault(head[0], []).append(head[1])
                else:
                    dead.setdefault(head[0], []).append((0.0, 0.0))
            if best is not None:
                done[k_ran] = ("synced", (name, params, {"verified": [], "refuted": [], "checks": best[3], "at": at,
                                                         "width": w, "inverted": best[2], "syncs": (best[1], best[0])}))
                _given(done[k_ran], out, synced, width)
    return _ranked(out, synced)

def _reached(name, params, bw, width):
    """{param: value}: what the params of profile `name` that say "reach" (the carrier offsets it searches) come to when
    searched as far as a channel of bandwidth `bw` leaves room about a box of `width`, at most settings.framed.REACH; {}
    when that is no more than they are"""
    from .... import _config
    out = {}
    room = min(max(float(bw) - float(width or 0), 0.0)/2, settings.framed.REACH)
    for k, spec in (_config.read(_config.find("profile", name)).get("params") or {}).items():
        if isinstance(spec, dict) and spec.get("reach") and room > float(params.get(k, spec.get("default", 0.0))):
            out[k] = room
    return out

def _given(ran, out, synced, width):
    """A profile's run (`shipped`'s `done`) put where this box's results go: its band's width this box's where none was
    found"""
    if ran is None or (ran[0] == "synced" and synced is None):
        return
    name, params, ev = ran[1]
    (out if ran[0] == "verified" else synced).append((name, params, {**ev, "width": ev["width"] or width}))

def _ranked(out, synced):
    """`shipped`'s results in order: the most verified first, then the most checks passed, then the most general; the
    synced ones the most found first"""
    def key(t):
        n = sum(p for p, _ in t[2]["checks"].values())
        return (-len(t[2]["verified"]), -n, len(lineage(t[0])))
    if synced is not None:
        synced.sort(key=lambda t: (-t[2]["syncs"][1], len(lineage(t[0]))))
    return sorted(out, key=key)

def preamble_offset(z, preamble, threshold=0.6, top=16, sigmas=3.0):
    """The carrier offset left on symbols z, in radians a symbol (within +-pi), from where a known preamble is: the phase
    steps symbol to symbol, the preamble's own taken off, are the offset's (differential: the carrier phase doesn't
    matter). For symbols the preamble was found in (rpps.sync.inversion.sense); 0.0 when nothing correlates past `threshold`, and when
    the offset is under `sigmas` standard errors of the preambles' own estimates (no offset to see: a noise estimate,
    applied, drifts a long frame's phase by radians)"""
    pre = np.asarray(preamble, dtype=complex)
    ref = pre[1:]*np.conj(pre[:-1])
    d = np.asarray(z[1:])*np.conj(np.asarray(z[:-1]))
    d = d/(np.abs(d) + 1e-12)
    up = np.correlate(d, ref, "valid")/len(ref)
    size = np.abs(up)
    if not len(size) or size.max() <= threshold:
        return 0.0
    # (the preambles: near the strongest; data matches the preamble's steps by chance less well, and at any angle)
    peaks = np.nonzero(size > max(threshold, 0.75*size.max()))[0]
    best = peaks[np.argsort(-size[peaks])[:top]]
    w = float(np.angle(np.sum(up[best])))
    if len(best) > 1:
        spread = np.angle(up[best]*np.exp(-1j*w))
        if abs(w) < sigmas*np.sqrt(np.sum(spread**2)/(len(best) - 1)/len(best)):
            return 0.0
    return w

def _header_ids(steps):
    """A profile's header step ids (symbol or link headers) in order: [[id], ...], the headers of a branch point's
    branches one list"""
    out = []
    for s in steps:
        if s.get("id") and (s.get("symbol") == "header" or s.get("link") == "header"):
            out.append([s["id"]])
        br = s.get("branches")
        if br:
            inner = [h for b in (br.values() if isinstance(br, dict) else br)
                     for g in _header_ids(b.get("steps", []) if isinstance(b, dict) else b) for h in g]
            if inner:
                out.append(inner)
    return out

# --- One signal's chain ----------------------------------------------------------------------------------------------
