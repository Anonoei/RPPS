"""Shipped profiles a detection matches, and the constellation it targets (rpps.analysis.identify)"""
import copy
import functools
import math
import json

import numpy as np

from .. import settings
from ._streams import diff_alphabets

def _transform(points, src, dst, rotate=True):
    """(angle, conj) that moves symbols decoded right by labels `src` to where labels `dst` decode them right, or None

    A received symbol near point p carries src[p]; after y -> conj?(y)*e^(j angle) it is near q[p], which dst labels
    dst[q[p]]: the transform where those agree for every point. rotate False: inversion only (phase changes)."""
    from ...symbol.mapping import symmetries
    src, dst = np.asarray(src), np.asarray(dst)
    for th, flip, q in symmetries(points):
        if not rotate and abs(np.angle(np.exp(1j*th))) > 1e-6:
            continue
        if np.array_equal(dst[q], src):
            return float(th), bool(flip)
    return None


def _fec_steps(steps):
    """The code steps that are codes: fec (type, name), and a line code or a sync marker, which a find never has (ax25/afsk1200
    is HDLC behind NRZI, not the HDLC a find names), with their args (an interleaver's depth: a variant of the profile).
    Scramblers and alignment are not compared: a find leaves those to the profile"""
    return [(s["code"], s.get("name"), json.dumps(s.get("args") or {}, sort_keys=True, default=str))
            for s in steps if s.get("code") in ("block", "conv", "interleave", "line", "marker", "words", "diversity")]


def _codes_in_branches(steps):
    """Whether a branch of a profile decodes a code"""
    return any(_fec_steps(chain) or _codes_in_branches(chain)
               for s in steps if "branch" in s for chain in s.get("branches", {}).values())


def _symbol_steps(steps):
    """(differential?, constellation definitions, steps) of a profile's symbol steps"""
    diff = any(s.get("symbol") == "differential" for s in steps)
    cons = [s for s in steps if s.get("symbol") == "constellation"]
    from ...profile.catalogue import definition
    from ...profile.steps import constellation
    return diff, [definition(constellation(s).name) for s in cons], cons


def _profile_codes():
    """The names of the convolutional codes the profiles the blind tools try decode with"""
    from ... import _config
    return _codes_of(_config.state())

@functools.lru_cache(maxsize=None)
def _codes_of(state):
    out = set()
    for name, obj, _ in _profiles():
        out |= {st["name"] for st in obj.get("steps", []) if st.get("code") == "conv" and isinstance(st.get("name"), str)}
    return frozenset(out)


def _profiles(baud=None, measured=None):
    """(name, resolved definition, params) of every shipped profile and each variant its choices make (rp.profile.variants);
    baud: only those a signal at that symbol rate can be (rp.profile.candidates); measured: what the signal was measured
    to be, which picks the params that say "from" (rp.profile.matched)"""
    from ... import _config
    from ...code.coding import search_memo
    memo, key = search_memo(), ("profiles", _config.state(), baud, tuple(sorted((measured or {}).items())))
    found = None if memo is None else memo.get(key)
    if found is None:
        found = _resolved(baud, measured)
        if memo is not None:
            memo[key] = found
    for name, obj, params in found:
        yield name, _config._copy(obj), dict(params)

def _resolved(baud, measured):
    from ... import _config
    from ...profile.catalogue import candidates
    out = []
    for name, params in candidates(baud=baud, measured=measured):
        try:
            out.append((name, _config.resolve(_config.read(_config.find("profile", name)), params, f"profile/{name}"), params))
        except Exception:
            continue
    return out


PROBE = 900001 # A value no param has: an arg that comes out as it (or PROBE + k) is that param's

def _bind(name, params, steps):
    """(resolved definition, params) of profile `name` with the params its code steps' args come from set as `steps`
    has them (ccsds/tm_rs's interleave depth from a find at depth 1), or None when none do"""
    from ... import _config
    try:
        raw = _config.read(_config.find("profile", name))
        free = [k for k, v in (raw.get("params") or {}).items()
                if k not in params and isinstance(v, dict) and isinstance(v.get("default"), int)
                and not isinstance(v.get("default"), bool)]
        if not free:
            return None
        probe = {k: PROBE + i for i, k in enumerate(free)}
        mine = [s for s in _config.resolve(raw, {**params, **probe}, f"profile/{name}")["steps"]
                if s.get("code") in ("block", "conv", "interleave", "line", "marker")]
        theirs = [s for s in steps if s.get("code") in ("block", "conv", "interleave", "line", "marker")]
        if len(mine) != len(theirs):
            return None
        set_ = {}
        for a, b in zip(mine, theirs):
            for k, v in (a.get("args") or {}).items():
                if isinstance(v, int) and PROBE <= v < PROBE + len(free):
                    set_[free[v - PROBE]] = (b.get("args") or {}).get(k)
        if not set_ or any(v is None for v in set_.values()):
            return None
        params = {**params, **set_}
        return _config.resolve(raw, params, f"profile/{name}"), params
    except Exception:
        return None

def window_symbols(baud, measured=None, most=None):
    """The symbols a first window holds for a signal at `baud`: what the most any profile it may be asks (rp.profile.candidates:
    the ones whose "requires" admits this rate), its `min_samples` over its samples a symbol, so that every usable profile can be
    tried on it at once. Never under settings.streams.MIN_SYMBOLS (65536), where the blind tools start, unless every profile
    asks for less: then the smallest of its halves (32768, 16384: not under settings.streams.FLOOR_SYMBOLS) that holds it. A
    profile that asks for more than MIN_SYMBOLS gets what it asks: no cap of its own. most: the longest window the caller can
    hold (AcquireFEC's `max_wait`): a profile that asks for more than that cannot be decided in a window, and is not counted
    (DVB-SH's TDM asks for 1.8 million symbols). No profile that fits, or one that says nothing, leaves MIN_SYMBOLS. A window
    that shows none of them doubles"""
    from ... import _config, profile
    from ...code.coding import search_memo
    memo = search_memo()
    key = ("window_symbols", _config.state(), None if baud is None else round(float(baud), 3), tuple(sorted((measured or {}).items())), most)
    if memo is not None and key in memo:
        return memo[key]
    need = 0
    for name in dict.fromkeys(n for n, _ in profile.candidates(baud=baud, input="baseband", measured=measured)):
        try:
            r = profile.info(name, baud=baud).requires
        except Exception:
            continue
        if r.get("min_samples") and r.get("Fs"):
            asks = r["min_samples"]*float(baud)/r["Fs"]
            if most is None or asks <= most:
                need = max(need, asks)
    n = settings.streams.MIN_SYMBOLS
    if need > n:
        n = int(math.ceil(need))
    else:
        while n//2 >= max(need, settings.streams.FLOOR_SYMBOLS):
            n //= 2
    if memo is not None:
        memo[key] = n
    return n


def match_profile(steps, baud=None, measured=None):
    """A shipped profile (config/profile), or a variant of one, with the same code and symbol steps as `steps`, the most
    general when several do (rp.profile.catalogue.lineage): (name, its steps, the params of the variant: {} for the
    defaults) or (None, None, None). baud: the symbol rate,
    when known: a profile whose "requires" sets another isn't named. measured: as `_profiles`'"""
    hits = matches(steps, baud, measured)
    return hits[0] if hits else (None, None, None)

def matches(steps, baud=None, measured=None):
    """Every profile `match_profile` would take, the one it takes first: [(name, its steps, params)]. The rest are its
    siblings: they read the code alike, and what is past it (a frame check) tells them apart"""
    from ...profile.catalogue import lineage
    want = (_fec_steps(steps), _symbol_steps(steps)[:2])
    hits = []
    for name, obj, params in _profiles(baud, measured):
        try:
            got = (_fec_steps(obj["steps"]), _symbol_steps(obj["steps"])[:2])
        except Exception: # A profile whose steps a header names (no fixed code) can't match
            continue
        if any(s.get("sync") in ("startstop", "runs") for s in obj["steps"]):
            continue # Framed by its own characters or run lengths: no stream a find reads is its
        if not got[0] and _codes_in_branches(obj["steps"]):
            continue # Its codes are its branches': a stream read without any is not shown to be its
        if got != want and got[1] == want[1] and [g[:2] for g in got[0]] == [w[:2] for w in want[0]]:
            # The same codes, other args: a param of the profile's (an interleaver's depth) may set them as found
            bound = _bind(name, params, steps)
            if bound is not None:
                obj, params = bound
                got = (_fec_steps(obj["steps"]), _symbol_steps(obj["steps"])[:2])
        if got == want:
            hits.append((len(lineage(name)), len(hits), name, obj["steps"], params))
    # The most general of those that match: ccsds/tm_packets extends ccsds/tm_rs with a link layer the code doesn't show
    return [h[2:] for h in sorted(hits)]


def near(steps, baud=None, measured=None):
    """Profiles whose steps hold what `steps` has and more: the same symbol steps, and every code of `steps` among theirs,
    in order (a line code, a layer the find can't see). Not a name by themselves (`matches` names): one is only shown to be
    the signal by running it and passing its checks. [(name, its steps, params)], those adding least first"""
    want = (_fec_steps(steps), _symbol_steps(steps)[:2])
    if not want[0]:
        return []
    hits = []
    for name, obj, params in _profiles(baud, measured):
        try:
            got = (_fec_steps(obj["steps"]), _symbol_steps(obj["steps"])[:2])
        except Exception:
            continue
        if got == want or got[1] != want[1] or any(s.get("sync") in ("startstop", "runs") for s in obj["steps"]):
            continue
        rest = iter(g[:2] for g in got[0])
        if all(w[:2] in rest for w in want[0]): # (in order: `in` uses the iterator up)
            hits.append((len(got[0]) - len(want[0]), len(hits), name, obj["steps"], params))
    return [h[2:] for h in sorted(hits)]

def aimed(det, c, name, steps, params):
    """`det` as profile `name` would decode it: a copy with its steps, and the correction that turns the symbols to its
    map; None when no turn of these symbols gives that map"""
    out = copy.copy(det)
    out.steps, out.profile_name, out.profile_params = steps, name, params
    out.target, out.correction = _target(out, c)
    return None if out.correction is None else out

def _finish(out, c, profiles, baud=None, measured=None):
    """The shipped profile with the same steps (one a signal at `baud` can be), if any, and the correction that turns the symbols to the map it decodes with"""
    own = out.steps
    found = matches(own, baud, measured) if profiles else []
    name, steps, params = found[0] if found else (None, None, None)
    out.profile_ties = [(n, p) for n, _, p in found[1:]]
    for out.profile_name, out.profile_params, out.steps in ((name, params, steps), (None, None, own)):
        if out.steps is None:
            continue
        out.target, out.correction = _target(out, c)
        if out.correction is not None:
            out.inverted = _inverted(out, c) if out.profile_name else None
            return out
    out.found = False # (no turn of these symbols gives the map their own steps name: can't happen)
    return out


def _inverted(out, c):
    """Whether the symbols are spectrally inverted, by a standard's labelling: a shipped profile's map, which the code
    decodes on only conjugated (True) or only as received (False). None when the streams that decode (the one found and
    its equivalents: a code that can't tell inverted bits apart) need both senses"""
    flips = set()
    for key in [out.stream, *out.equivalent]:
        t = _target(out, c, key)[1]
        if t is not None:
            flips.add(t[1])
    return flips.pop() if len(flips) == 1 else None


def _target(out, c, stream=None):
    """(the map the steps decode with, the correction that turns the symbols to it, or None); stream: the bit stream
    whose labels to start from (default the one found)"""
    stream = out.stream if stream is None else stream
    spec = _symbol_steps(out.steps)[2][0]
    from ...profile.steps import constellation
    target = constellation(spec).mapping
    if stream[0] == "diff": # A phase change sees no turn of the carrier, only the IQ sense
        alph = diff_alphabets(c)[stream[1]]
        return target, _transform(alph.points, alph.maps[stream[2]].arr, target.arr, rotate=False)
    t = _transform(c._base, c.blind_maps[stream[1]].arr, target.arr)
    if t is None or not target.turn:
        return target, t
    return target, ((t[0] + target.turn) % (2*np.pi), t[1]) # Then onto the points the target's map turns them to
