"""Scans of hard bits for block / LDPC codes, whiteness and Reed-Solomon (rpps.analysis.identify)"""
import copy
import functools

import numpy as np

from ... import _accel, _work
from ...code.coding import cached, mismatch, puncture_period
from ...events import checkpoint
from ...math.fft import autocorrelation
from ...math.gf2 import systematic
from ...math.prob import deviance_z
from ...profile.steps import code_kind
from .. import settings
from ..code.block.linear import recover_dual
from ..code.conv.mother import scan_conv
from ..framing.bits import frame_length
from ..result import Guess, Hypothesis, Report
from ..sequence.scrambler import descramblers

# --- Block / LDPC ---------------------------------------------------------------------------------

def repeat_check(count):
    """Parity checks of a repetition code: all bits of the word equal"""
    H = np.zeros((count-1, count), dtype=bool)
    for i in range(count-1):
        H[i, i] = H[i, i+1] = True
    return H


def scan_block(bits, fails, r, n, name, tag=None, max_offsets=None):
    """Fraction of words satisfying every parity check, at each word alignment. Returns (hypotheses, trials)

    fails: words (W, n) -> (W,) bool, the words that fail some check (`config_blocks` builds these); r: number of checks
    An alignment is screened on its first settings.scans.SCREEN_WORDS words: under 15% of them passing, the rest are
    not checked (a
    wrong alignment passes 2^-r of the time; a code just at the cut below, two fifths, falls under 15% of 24 words
    0.2% of the time)
    """
    bits = np.asarray(bits, dtype=np.uint8)
    hyps, trials = [], 0
    p0 = 2.0**-r
    # (every offset's screen at once, from the checks the code tests first: what `fails` would reject, it rejects)
    passes = _screen(bits, fails.taps, n, settings.scans.SCREEN_WORDS) if getattr(fails, "taps", None) else None
    for off in range(n if max_offsets is None else min(n, max_offsets)):
        checkpoint()
        w = len(bits[off:])//n
        if w < settings.scans.MIN_WORDS:
            break
        if passes is not None and w > settings.scans.SCREEN_WORDS + 8 and passes[off]/settings.scans.SCREEN_WORDS < max(0.15, 4*p0):
            trials += 1
            continue
        words = bits[off:off+w*n].reshape(w, n)
        if w > settings.scans.SCREEN_WORDS + 8 and (~fails(words[:settings.scans.SCREEN_WORDS])).mean() < max(0.15, 4*p0):
            trials += 1
            continue
        zero = int((~fails(words)).sum())
        trials += 1
        z = float(deviance_z(zero, w, p0))
        # A real code at a sane error rate passes most words; a high baseline (few checks) passes some by chance
        if z > 3.0 and zero/w >= max(0.4, 8*p0):
            hyps.append(Hypothesis("block", name, z, {"n": n, "k": n-r, "offset": off, "words_ok": zero/w, "stream": tag}))
    return hyps, trials


_BLOCKS: dict = {} # (config state, name) -> `config_blocks`' entry, or None

_PARTS: dict = {} # (config state, name) -> `_parts`' entry, or None

def scan_frames(rows, offsets):
    """The configured block codes (and product codes) whose words start with the frames' payloads

    rows: (frames, bits) hard bits, each frame's payload; offsets: how far into it a first word may start. A code's words
    are taken end to end from there. A product code is scored on the rows of its words and on their columns, each a check of its
    own (a whole word of thousands of bits passes only without a bit error), and both must hold. Returns Hypotheses, those
    that stand out, params["product"] saying which are product codes
    """
    from ... import _config
    from ...math.prob import z_critical
    rows = np.asarray(rows, dtype=np.uint8)
    state = _config.state()
    hyps, trials = [], 0
    if not rows.size or not 0.1 < rows.mean() < 0.9: # (constant bits, a fill, hold any linear code's checks)
        return hyps
    for name in _block_names(state):
        hint = _length_hint(name, state)
        if hint is not None and hint > rows.shape[1]:
            continue
        if (state, name) not in _PARTS:
            _PARTS[(state, name)] = _parts(name, state)
        entry = _PARTS[(state, name)]
        if entry is None:
            continue
        n, r, passes = entry
        p0 = 2.0**-r
        for off in offsets:
            w = (rows.shape[1] - off)//n
            if w < 1:
                continue
            sets = passes(rows[:, off:off + w*n].reshape(-1, n))
            if min(len(ok) for ok in sets) < settings.scans.SCREEN_WORDS:
                continue
            trials += 1
            frac = min(float(ok.mean()) for ok in sets)
            if frac >= max(0.4, 8*p0):
                z = min(float(deviance_z(int(ok.sum()), len(ok), p0)) for ok in sets)
                hyps.append(Hypothesis("block", name, z, {"n": n, "offset": off, "words_ok": frac, "product": len(sets) > 1},
                                       ("block", name)))
    return [h for h in hyps if h.z > z_critical(max(trials, 1))]

def _parts(name, state):
    """(bits a word, checks a part, words (W, n) -> [bool of each part that passes]) of block code `name`, or None. The
    part is the word itself; a product code has two sets, its rows and its columns"""
    from ... import code as coding
    try:
        enc = coding.shared(f"block/{name}").encoder
    except Exception:
        return None
    if hasattr(enc, "n1"): # (a product code)
        H1, H2 = (getattr(c.encoder, "check", None) for c in (enc.rows, enc.cols))
        if H1 is None or H2 is None:
            return None
        H1, H2 = np.asarray(H1, np.uint8), np.asarray(H2, np.uint8)
        def passes(words):
            if enc.offset is not None:
                words = words ^ enc.offset
            M = words[:, enc.lead:].reshape(len(words), enc.n2, enc.n1)
            a = ~((M @ H1) % 2).any(axis=2)
            b = ~((M.transpose(0, 2, 1) @ H2) % 2).any(axis=2)
            return [a.ravel(), b.ravel()]
        return enc.den, min(H1.shape[1], H2.shape[1]), passes
    entry = _load_block(name)
    if entry is None:
        return None
    _, _, _, n, r, fails = entry
    return n, r, lambda words: [~fails(words)]


def _screen(bits, taps, n, words):
    """(n,) how many of the first `words` words at each offset hold every check of `taps` (the index arrays, below n, of the
    checks): each check at every word start at once, as the XOR of the stream shifted by its taps. None where the stream is
    too short to hold them"""
    P = len(bits) - n + 1
    if P < words*n:
        return None
    bad = np.zeros(P, np.uint8)
    for tap in taps:
        c = np.zeros(P, np.uint8)
        for i in tap:
            c ^= bits[i:i + P]
        bad |= c
    return (bad[:words*n] == 0).reshape(words, n).sum(axis=0)


def _fails(partial, full, r):
    """words -> which fail some check, from partial(words, m) (the first m checks) and full(words): the first
    settings.scans.FIRST_CHECKS on every word, all of them only on the words that pass those (on bits not of the code,
    about 2^-8 of them)"""
    def fails(words):
        if r <= 2*settings.scans.FIRST_CHECKS:
            return full(words).any(axis=1)
        out = partial(words, settings.scans.FIRST_CHECKS).any(axis=1)
        rest = np.flatnonzero(~out)
        if len(rest):
            out[rest] = full(words[rest]).any(axis=1)
        return out
    return fails


def config_blocks(max_n=None):
    """(name, folder, config name, n, r checks, fails function) for the block codes in config/fec (each built once)

    max_n: only the codes of at most this many bits a word: a window of `settings.scans.MIN_WORDS` words of a longer code is
    more bits than there are, so it is not built (a definition that gives its length says so: DVB-S2's LDPC of 16200 and
    64800 bits are most of what a user's config holds, and building them is the better part of a second)"""
    from ... import _config
    state = _config.state()
    out = []
    for name in _block_names(state):
        if max_n is not None and (hint := _length_hint(name, state)) is not None and hint > max_n:
            continue
        if (state, name) not in _BLOCKS:
            _BLOCKS[(state, name)] = _load_block(name)
        if _BLOCKS[(state, name)] is not None:
            out.append(_BLOCKS[(state, name)])
    return out


@functools.lru_cache(maxsize=4)
def _block_names(state):
    from ... import code as coding
    return tuple(coding.names("block", blind=True))


@functools.lru_cache(maxsize=4096)
def _length_hint(name, state):
    """At most the bits a word of block code `name` has, when its definition says so without building it (an "n" or a
    "length" that is a number, or a quasi-cyclic matrix of "shifts" lifted by "z"), else None"""
    from ... import _config
    from ... import code as coding
    try:
        obj = _config.expand(coding.serial.find(f"block/{name}")) # (a child takes its parent's length)
    except Exception:
        return None
    for key in ("n", "length"):
        if _is_int(obj.get(key)):
            return obj[key]
    return _lifted_length(obj)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _lifted_length(obj):
    """The bits sent of a quasi-cyclic code, less those "shorten" and "puncture" take out (what adds bits is left out: a
    hint may only be short), or None where the definition doesn't say it outright"""
    shifts, z = obj.get("shifts"), obj.get("z")
    if not _is_int(z) or not isinstance(shifts, list) or not shifts or not isinstance(shifts[0], list) or "send" in obj:
        return None
    n = len(shifts[0])*z
    for key in ("shorten", "puncture"):
        v = obj.get(key, [])
        if key == "shorten" and _is_int(v):
            n -= v
        elif isinstance(v, list):
            n -= len(v)
        elif isinstance(v, dict) and _is_int(v.get("n")):
            n -= v["n"]
        elif isinstance(v, dict) and len(v) == 1 and _is_int(v.get("head", v.get("tail"))):
            n -= v.get("head", v.get("tail"))
        else:
            return None
    return n


def _load_block(name):
    """The entry of `config_blocks` for block code `name`, or None where it cannot be a hypothesis"""
    from ... import code as coding
    try:
        enc = coding.shared(f"block/{name}").encoder
    except Exception: # A config that doesn't load can't be a hypothesis
        return None
    first = lambda r: r if r <= 2*settings.scans.FIRST_CHECKS else settings.scans.FIRST_CHECKS # (the checks `fails` tests on every word)
    if hasattr(enc, "syndrome"): # LDPC: sparse checks
        r = enc.M
        fails = _fails(enc.syndrome, enc.syndrome, r)
        ends = np.append(enc.cstart, len(enc.var))
        fails.taps = [enc.var[ends[j]:ends[j + 1]] for j in range(first(r))]
    elif hasattr(enc, "check"): # linear: check is H transposed
        chk = np.asarray(enc.check, dtype=np.uint8)
        r = chk.shape[1]
        fails = _fails(lambda w, m, chk=chk: (w.astype(np.uint8) @ chk[:, :m]) % 2, lambda w, chk=chk: (w.astype(np.uint8) @ chk) % 2, r)
        fails.taps = [np.flatnonzero(chk[:, j]) for j in range(first(r))]
    elif enc.num == 1: # repetition: all bits of the word equal
        H = repeat_check(enc.den).astype(np.uint8)
        r = H.shape[0]
        fails = _fails(lambda w, m, H=H: (w.astype(np.uint8) @ H[:m].T) % 2, lambda w, H=H: (w.astype(np.uint8) @ H.T) % 2, r)
        fails.taps = [np.flatnonzero(H[j]) for j in range(first(r))]
    else:
        return None
    return (name.partition("/")[0], "block", name, enc.den, r, fails)

# --- Whiteness -----------------------------------------------------------------------------------

def whiteness(bits, max_lag=4096):
    """Basic facts: bias and the strongest autocorrelation (both in z). Scrambled/coded/encrypted data is flat"""
    x = 1.0 - 2.0*np.asarray(bits, dtype=np.float64)
    N = len(x)
    bias = float(abs(x.mean())*np.sqrt(N))
    ac = autocorrelation(x - x.mean(), max_lag + 1)[1:]/N/x.var()
    return {"bits": N, "bias_z": bias, "autocorr_z": float(np.abs(ac).max()*np.sqrt(N)),
            "autocorr_lag": int(np.argmax(np.abs(ac))+1), "lags": max_lag}


def detect_fec(streams, ks=range(3, 8), rates=(2, 3), periods=(), blocks=True, descramble=False, max_offsets=256,
               llrs=None):
    """Identify the FEC of unknown bit streams

    streams: bits, or {tag: bits} when the bit mapping is ambiguous (see `bit_streams`)
    llrs: {tag: LLRs} of the streams that have them: the convolutional scan weighs each bit by its reliability
    Returns a Report
    """
    if not isinstance(streams, dict):
        streams = {"bits": streams}
    hyps, trials = [], 0
    facts = None
    block_codes = config_blocks(max(len(b) for b in streams.values())//settings.scans.MIN_WORDS if streams else None) if blocks else []
    for tag, bits in streams.items():
        variants = {"": np.asarray(bits, dtype=np.uint8)}
        if descramble:
            for name, taps in descramblers().items():
                b = np.asarray(bits, dtype=np.uint8).copy()
                for k in taps:
                    b[k:] ^= np.asarray(bits, dtype=np.uint8)[:-k]
                variants[name] = b
        for dname, b in variants.items():
            t = (tag, dname) if dname else tag
            if facts is None:
                facts = whiteness(b)
            llr = (llrs or {}).get(tag) if not dname else None
            from ._window import digest, keep, upright
            # Kept: the same stream with the same arguments is asked by each pass over a window. A stream that is another's
            # bits inverted (a half turn) is the same scan: a relation fails where it held, its |z| the same, and the soft
            # weights are |LLR|s
            h, n = keep(("scan_conv", digest(upright(b)[0]), tuple(ks), tuple(rates), tuple(periods),
                         None if llr is None else digest(np.abs(llr))),
                        lambda: scan_conv(b, ks, rates, periods, t, llr=llr))
            h = copy.deepcopy(h) # (a caller adds to its hypotheses: `coding`, the profile's params)
            for hh in h:
                hh.params["stream"] = t
            hyps += h
            trials += n
            for name, folder, cfg, bn, r, fails in block_codes:
                h, n = scan_block(b, fails, r, bn, name, t, max_offsets)
                for hh in h:
                    hh.coding = (folder, cfg)
                hyps += h
                trials += n
    _label_configs(hyps)
    return Report(hyps, trials, facts)


def _label_configs(hyps):
    """Attach the matching config/fec entry to convolutional hypotheses"""
    from ... import code as coding
    known = {}
    for name in coding.names("conv", blind=True):
        c = coding.load(f"conv/{name}")
        g = np.asarray(c.encoder.generator, dtype=np.uint8)
        known[name] = {tuple(map(tuple, g)), tuple(map(tuple, g[::-1]))}
    for h in hyps:
        if h.kind.startswith("conv") and "g" in h.params and len(h.params["g"]) == 2:
            gs = tuple(h.params["g"][i] for i in sorted(h.params["g"]))
            for name, forms in known.items():
                if gs in forms or tuple(reversed(gs)) in forms:
                    h.coding = ("conv", name)


def _rs_zero(code, seg, n, phases, words, need=0, memo=None):
    """Zero-syndrome words among the last `words` whole codewords at each phase of seg: (len(phases),) counts. A random
    word has zero syndromes 256^-nroots of the time"""
    first = (len(seg) - max(phases) - 1)//n - words # Codewords from each phase that fit, less those used
    seg = np.asarray(seg)
    if (found := _count_native(code, seg, n, phases, first, words, 0, zero=True)) is not None:
        return found # (the loop below, from one buffer)
    # S_1 of every word first: a word not of the code has it nonzero but for 1/256; all of them only for the rest.
    # Every window's at once (`_s1_zero`): the same as code.syndromes(words, 1)[:, 0] == 0
    starts = (np.asarray(phases)[:, None] + (first + np.arange(words))[None, :]*n).reshape(-1)
    zero = _s1_zero(code, seg, n, starts, memo)
    rest = np.flatnonzero(zero)
    if len(rest):
        rows = seg[starts[rest, None] + np.arange(n)[None, :]]
        flat = (rows == rows[:, :1]).all(axis=1) # One value repeated (idle, a dead carrier) is a codeword of any RS code
        zero[rest] = ~code.syndromes(rows).any(axis=1) & ~flat
    return zero.reshape(len(phases), words).sum(axis=1)


def _s1_zero(code, seg, n, starts, memo=None):
    """Whether the first syndrome of the n-symbol window at each of `starts` of seg (field elements) is 0: bool, starts'
    shape. S_1(p) = sum_k seg[p + k] b^(n - 1 - k), b = alpha^(fcr prim), is b^(n - 1 + p) times the XOR of
    x_j = seg[j] b^-j over the window: a prefix XOR gives any window's (zero when that XOR is), where the words one
    by one cost n field products each, at every phase. The prefix depends on seg, the field and b, not on n: memo (a
    dict that goes with seg) keeps it for the next code"""
    gf = code.gf
    q1 = (1 << code.m) - 1
    step = (code.fcr*code.prim) % q1
    key = (gf.exp[:q1].tobytes(), step)
    P = None if memo is None else memo.get(key)
    if P is None:
        seg = np.asarray(seg, dtype=np.int64)
        j = np.arange(len(seg), dtype=np.int64)
        nz = seg != 0
        x = np.zeros(len(seg), np.int64)
        x[nz] = gf.exp[(gf.log[seg[nz]] - j[nz]*step) % q1]
        P = np.concatenate(([0], np.bitwise_xor.accumulate(x)))
        if memo is not None:
            memo[key] = P = P.astype(np.uint16) # (field elements)
    return P[starts + n] == P[starts]

def _rs_ok(code, seg, n, phases, words, need=0):
    """Words that decode (within the code's t errors, rpps.code: errors >= 0) among the last `words` whole codewords at
    each phase of seg (field elements): (len(phases),) counts. A word of errors decodes as well as a clean one, so a
    code behind a Viterbi at a few errors a word is still seen; a random word decodes 1e-14 of the time (RS(255,223))
    to 1e-5 (RS(204,188)). The last words: the start of a window is where the sync before it was still settling.
    need: the caller asks only whether a phase has this many: a phase that can no longer reach it is left (its count is
    then short of the words that decode, and under `need`)"""
    first = (len(seg) - max(phases) - 1)//n - words # Codewords from each phase that fit, less those used
    if (found := _count_native(code, seg, n, phases, first, words, need)) is not None:
        return found # (the loop below, from one buffer)
    rows = seg[(np.asarray(phases)[:, None] + (first + np.arange(words))[None, :]*n)[:, :, None] + np.arange(n)]
    flat = (rows == rows[:, :, :1]).all(axis=2) # One value repeated (idle, a dead carrier) is a codeword of any RS code

    def decodes(r):
        _, err = code._decode(r.reshape(-1), symbols=True)
        return np.asarray(err)[:r.shape[0]*r.shape[1]].reshape(r.shape[:2]) >= 0

    head = words if not need else words - need + 1 # Words after which a phase with none can't reach `need`
    ok = (decodes(rows[:, :head]) & ~flat[:, :head]).sum(axis=1)
    alive = np.flatnonzero(ok > 0)
    if head < words and len(alive):
        ok[alive] += (decodes(rows[alive, head:]) & ~flat[alive, head:]).sum(axis=1)
    return ok


def _count_native(code, seg, n, phases, first, words, need, zero=False):
    """rpps._native.rs_decode_counts (zero: count only words whose syndromes are zero), or None where it doesn't apply:
    no kernels, or a code whose sent positions are not one run of its codeword"""
    sent = code.sent
    if _accel.native is None or len(sent) != n or sent[-1] - sent[0] != n - 1:
        return None
    return _accel.native.rs_decode_counts(np.ascontiguousarray(seg, np.int64), np.asarray(phases, np.int64), first, words,
                                          need, n, code.n, int(sent[0]), np.asarray(code.puncture, np.int64), code.gf.exp,
                                          code.gf.log, code.nroots, code.t, code.fcr, code.prim, zero=zero)

def decode_tail(bits, code, fraction=0.5, probe=4000, settle=16384):
    """Viterbi output of the later part of a stream, at the puncture phase that holds there

    Inner layers are looked for in the later part of a window, where the sync before it has settled: the last `fraction`
    of it, or all but the first `settle` bits when that is more (a long window keeps nearly all its bits for the layers
    inside, which need codewords: an RS behind a deinterleaver loses its delay too). A symbol the timing slipped on the
    way moves the puncture phase, so it is found again at the start of that part."""
    bits = np.asarray(bits, dtype=np.uint8)
    from ... import _config
    from ._window import digest, keep
    return keep(("tail", digest(bits), getattr(code, "name", id(code)), _config.state(), fraction, probe, settle),
                lambda: _decode_tail(bits, code, fraction, probe, settle)).copy()


def _decode_tail(bits, code, fraction, probe, settle):
    nb = puncture_period(code)
    start = min(int(len(bits)*(1 - fraction)), settle)
    seg = bits[start:start + probe//nb*nb + nb]
    best = min(range(nb), key=lambda o: (lambda k, n: k/max(n, 1))(*mismatch(code, seg[o:o + probe//nb*nb])))
    tail = bits[start + best:]
    return code.decoder.decode(tail[:len(tail)//nb*nb]).astype(np.uint8)


@functools.lru_cache(maxsize=1)
def _behind(state):
    """{(interleaver, block code)} the shipped profiles decode together (definition names), for config state `state`"""
    from .._shipped import _profiles
    out = set()
    def steps(node, found):
        if isinstance(node, dict):
            if code_kind(node) in found and isinstance(node.get("name"), str):
                found[code_kind(node)].add(node["name"])
            node = node.values()
        if not isinstance(node, str) and hasattr(node, "__iter__"):
            for v in node:
                steps(v, found)
    for _, obj, _ in _profiles():
        found = {"interleave": set(), "block": set()}
        steps(obj.get("steps", []), found)
        out |= {(i, b) for i in found["interleave"] for b in found["block"]}
    return frozenset(out)

def scan_rs(bits, names=None, interleavers=True):
    """Find a Reed-Solomon code (config/fec/block type rs), optionally behind a Forney interleaver (config/interleave/forney)

    Every polarity, bit offset and codeword phase is probed on a few words, and the phases where two of them are
    codewords are scored on settings.scans.RS_WORDS words: first by zero syndromes (cheap, and enough for clean bits),
    then, when no
    phase stands out that way, by words that decode within t errors (a code behind a Viterbi at a few errors a word),
    against a random word's chance to decode (rpps.analysis.framing.marked.chance; not at effort "fast": seconds a stream
    with no RS in it). An interleaver of more than settings.scans.SCAN_BRANCHES branches (each a stream to try) goes
    with the codes a
    shipped profile has behind it, and with codewords its branches divide. Both are the last words of the stream
    (its start is where the sync was settling). Behind an interleaver the deinterleaver runs once per commutator phase,
    and codewords start on its branch 0 (as the interleaver's definition has them).
    Returns (hypotheses, trials, short): short is True when some combination had too few bits to be tried.
    params: polarity, bit_offset, byte_phase (where a codeword starts in the bytes as given, before deinterleaving),
        branch (the byte the deinterleaver is started at), phase (the codeword's start in what it gives),
        interleaver (its config name or None), words_ok, decoded (scored on decodes, not zero syndromes)
    """
    from ... import _config, _effort
    from ._window import digest, keep
    bits = np.asarray(bits, dtype=np.uint8)
    # The same bits are scanned again (the blind pass over a window, solve on what it decodes): kept, whoever asks
    key = ("scan_rs", digest(bits), len(bits), None if names is None else tuple(names), interleavers,
           _effort.choice("rs_decode_scan", True), settings.scans.RS_WORDS, settings.scans.RS_PROBE,
           settings.scans.RS_DECODE_PROBE, settings.scans.SCAN_BRANCHES, _config.state())
    _work.count("scan_rs")
    return copy.deepcopy(keep(key, lambda: _scan(bits, names, interleavers))) # (a caller adds to its hypotheses' params)


def _scan(bits, names, interleavers):
    """`scan_rs` itself"""
    _work.count("scan_rs_runs")
    from ...math.prob import z_critical
    from ..framing.marked import chance
    streams = {} # The bytes behind each deinterleaver, made once for both passes
    hyps, trials, short = _scan_rs(bits, names, interleavers, _rs_zero, lambda code: 256.0**-code.nroots, False,
                                  settings.scans.RS_PROBE, streams)
    from ... import _effort
    if _effort.choice("rs_decode_scan", True) and not any(h.z > z_critical(max(trials, 1)) for h in hyps):
        more, _, _ = _scan_rs(bits, names, interleavers, _rs_ok, chance, True, settings.scans.RS_DECODE_PROBE, streams)
        hyps += more
    return hyps, trials, short


def _scan_rs(bits, names, interleavers, count, chance_of, decoded, probe_words, streams=None):
    """scan_rs with one word test: count(code, seg, n, phases, words) -> codewords at each phase, chance_of(code) a
    random word passing it. streams: a dict that keeps each deinterleaver's output (and what is worked out from it) from
    one call on the same bits to the next"""
    from ... import code as coding
    names = names or coding.names("block", "rs", blind=True)
    inters = [(None, None)]
    if interleavers:
        found = {} # (I, M) -> one of the byte interleavers with them, an untrimmed one first (a trimmed copy is the same)
        for nm in coding.names("interleave", blind=True):
            enc = cached(f"interleave/{nm}").encoder # (loaded once a process: scan_rs runs on every decoded stream)
            if hasattr(enc, "I") and hasattr(enc, "M") and getattr(enc, "symbol", 8) == 8:
                if (enc.I, enc.M) not in found or (found[enc.I, enc.M][1].trim and not enc.trim):
                    found[enc.I, enc.M] = (nm, enc)
        inters += list(found.values())
    trials, short = 0, False
    bits = np.asarray(bits, dtype=np.uint8)
    codes = [(name, cached(f"block/{name}").encoder) for name in names]
    # The search runs on bytes: codes over other fields (P25's GF(64)) don't apply
    codes = [(name, code) for name, code in codes if getattr(code, "m", 8) == 8]
    hyps = {name: [] for name, _ in codes}
    streams = {} if streams is None else streams # By (polarity, bit offset, byte basis, interleaver): each branch's bytes
    from ... import _config
    wide = any(e is not None and e.I > settings.scans.SCAN_BRANCHES for _, e in inters)
    pairs = _behind(_config.state()) if wide else frozenset()
    def hypothesis(name, code, pol, off, iname, c, ph, ok):
        z = float(deviance_z(ok, settings.scans.RS_WORDS, chance_of(code)))
        # seg[ph] was sent at B[c + ph]
        return Hypothesis("rs", name, z, {"polarity": pol, "bit_offset": off, "byte_phase": (c + ph) % code.den, "branch": c,
                          "phase": ph, "interleaver": iname, "words_ok": ok/settings.scans.RS_WORDS, "decoded": decoded},
                          ("block", name))

    same = {name for name, code in codes if _either_way(code)}
    seen = {} # (bit offset, name) -> (trials, short, [(interleaver, branch, phase, codewords)]) of the bits as they are
    for pol in (0, 1):
        b = bits ^ pol
        for off in range(8):
            raw = np.packbits(b[off:][:(len(b)-off)//8*8]).astype(np.int64)
            for name, code in codes:
                if pol and name in same: # The inverted bits decode exactly where the bits as they are do
                    did, was_short, found_ = seen[off, name]
                    trials += did
                    short |= was_short
                    for iname, c, ph, ok in found_:
                        hyps[name].append(hypothesis(name, code, pol, off, iname, c, ph, ok))
                    continue
                seen[off, name] = [0, False, []]
                dual = getattr(code, "_from_dual", None) # Bytes in the dual basis (CCSDS): to the field's elements
                key = None if dual is None else dual.tobytes()
                n = code.den
                for iname, inter in inters:
                    step = 1 if inter is None or n % inter.I else inter.I
                    if inter is not None and inter.I > settings.scans.SCAN_BRANCHES and n % inter.I \
                            and (iname, name) not in pairs:
                        continue
                    groups = streams.get((pol, off, key, iname))
                    if groups is None:
                        B = raw if dual is None else dual[raw]
                        # Output byte t of a deinterleaver started at B[c] was sent (branch 0, no delay) at B[c + t - delay]
                        out = [(0, B)] if inter is None else \
                            [(c, inter.decode(B[c:], symbols=True)[inter.delay:]) for c in range(inter.I)]
                        # (kept as bytes, an eighth of the memory; the dict beside each keeps `_s1_zero`'s prefixes)
                        groups = streams[pol, off, key, iname] = [(c, x.astype(np.uint8), {}) for c, x in out]
                    for c, seg8, memo in groups:
                        checkpoint()
                        seg = seg8.astype(np.int64)
                        test = functools.partial(count, memo=memo) if count is _rs_zero else count
                        phases = list(range(0, n, step))
                        if len(seg) < (settings.scans.RS_WORDS + 1)*n:
                            short = seen[off, name][1] = True
                            continue
                        trials += len(phases)
                        seen[off, name][0] += len(phases)
                        probe = test(code, seg, n, phases, probe_words, 2)
                        for ph in [p for p, k in zip(phases, probe) if k >= 2]:
                            ok = int(test(code, seg, n, [ph], settings.scans.RS_WORDS)[0])
                            seen[off, name][2].append((iname, c, ph, ok))
                            hyps[name].append(hypothesis(name, code, pol, off, iname, c, ph, ok))
    return [h for found in hyps.values() for h in found], trials, short


def _either_way(code):
    """Whether inverting the bits changes nothing for an RS code: a full-length one of which the constant word that
    inversion adds (in its byte basis) is a codeword"""
    if code.den != (1 << code.m) - 1:
        return False
    dual = getattr(code, "_from_dual", None)
    flip = 0xFF if dual is None else dual[0xFF] ^ dual[0]
    return not code.syndromes(np.full((1, code.den), flip, np.int64)).any()


def guess_block(bits, n=None, offsets=None, hints=()):
    """Find a block code's length, alignment and parity checks. Returns a Guess or None

    n: block length if known, else taken from `hints` and the autocorrelation (frame_length)
    The H it finds is a dense basis of the dual code; message positions come from elimination. Large n
    (thousands of bits) needs ~n words and error-free-ish data: see recover_dual's `needed`.
    """
    bits = np.asarray(bits, dtype=np.uint8)
    cands = [n] if n else list(dict.fromkeys(list(hints) + [c for c, _ in frame_length(bits)]))
    for c in cands:
        offs = list(offsets) if offsets is not None else list(range(c if c <= 512 else 1))
        # Wrong alignments still verify the checks that fall inside one codeword: the right one finds the most
        scores = []
        for off in offs:
            r = recover_dual(bits, c, off, trials=3)
            scores.append((len(r["H"]), off))
        if not scores or max(scores)[0] == 0:
            continue
        off = max(scores)[1]
        r = recover_dual(bits, c, off, trials=40)
        H = r["H"].astype(bool)
        try:
            _, info = systematic(H)
            sysp = sorted(int(i) for i in info)
        except Exception:
            sysp = None
        checks = [list(map(int, np.nonzero(row)[0])) for row in H]
        d = {"base": "block", "type": "ldpc", "n": int(c), "k": int(r["k"]), "checks": checks}
        if sysp is not None:
            d["systematic"] = sysp
        return Guess("block", d, {"offset": int(off), "words": r["words"], "needed_words": r["needed"]})
    return None
