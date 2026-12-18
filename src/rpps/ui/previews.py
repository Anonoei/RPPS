"""What a definition looks like where a picture says more than its file: the pictures the Profiles view draws beside a definition

`of(domain, name)` gives {"show": "parts", "parts": [...]} (or None): each part is one thing to draw, as plain data. A part
is {"show": "facts", "facts": [[name, value]]}, "ldpc" (the parity-check matrix as a density grid and the degrees of its
bits and checks), "register" (a shift register with its taps), "scatter" (a permutation), "delays" (a branch of a
convolutional interleaver each), "map" (what a mapping puts where), "response" (a filter's gain by frequency), "carriers"
(an OFDM symbol's bins), "table" (a table's rows) and the older "points", "word", "curve" and "fields". A picture is
extra: a definition it cannot be made of is still shown, without it"""
import math
import time

import numpy as np

from .. import _config
from . import settings
from .. import _strings
_s = _strings.of(__name__)


def spectrum(x, fs):
    """The power spectrum of a transmitted signal: {"fs", "complex", "db" (about SPECTRUM points, against the peak, from -fs/2 up for a complex signal, from 0 for a real one), "obw" (the width holding 99% of the power, in Hz)}"""
    x = np.asarray(x).reshape(-1)
    if x.size < 64:
        return None
    size = int(min(settings.previews.SPECTRUM_FFT, 1 << int(np.log2(x.size))))
    window = np.hanning(size)
    count = min(x.size//size*2 - 1, settings.previews.SPECTRUM_AVERAGES)
    starts = np.linspace(0, x.size - size, max(count, 1)).astype(int)
    power = np.mean([np.abs(np.fft.fft(x[i:i + size]*window))**2 for i in starts], axis=0)
    cplx = bool(np.iscomplexobj(x))
    power = np.fft.fftshift(power) if cplx else power[:size//2 + 1]
    db = 10*np.log10(np.maximum(power/power.max(), 1e-12))
    keep = np.linspace(0, db.size - 1, settings.previews.SPECTRUM_POINTS).astype(int)
    total = np.cumsum(power)/power.sum()
    lo, hi = np.searchsorted(total, 0.005), np.searchsorted(total, 0.995)
    return {"fs": float(fs), "complex": cplx, "db": db[keep].round(1).tolist(), "obw": float((hi - lo)*fs/size)}


class Stopped(BaseException):
    """What a progress function raises to end a run the person cancelled (not an Exception: a picture does not swallow it)"""


def unwatched(fraction, text):
    """(a picture drawn with nobody watching it come)"""


def _facts(*pairs):
    return {"show": "facts", "facts": [[k, str(v)] for k, v in pairs if v is not None and v != ""]}


def _density(rows, cols, hits):
    """The (rows x cols) cells of a sparse matrix as a grid of counts (at most settings.previews.GRID cells): `hits` yields (row, col) arrays"""
    down, across = min(settings.previews.GRID[0], rows), min(settings.previews.GRID[1], cols)
    grid = np.zeros((down, across), np.int32)
    for r, c in hits:
        np.add.at(grid, (np.minimum(r*down//rows, down - 1), np.minimum(c*across//cols, across - 1)), 1)
    return grid


def _checks_of(obj):
    """(the bits each check holds, m, n) of a code whose parity-check matrix is known, or None"""
    enc, dec = obj.encoder, obj.decoder
    if getattr(enc, "checks", None) is not None and hasattr(enc, "M"):
        return list(enc.checks), int(enc.M), int(enc.N)
    H = getattr(dec, "H", None)
    if isinstance(H, np.ndarray) and H.ndim == 2 and H.size <= 4_000_000:
        return [np.flatnonzero(row) for row in H], H.shape[0], H.shape[1]
    return None


def _ldpc(obj, raw):
    checks, m, n = _checks_of(obj)
    degree_check = np.array([len(c) for c in checks])
    degree_bit = np.bincount(np.concatenate(checks), minlength=n) if checks else np.zeros(n, int)
    grid = _density(m, n, ((np.full(len(c), i), np.asarray(c)) for i, c in enumerate(checks)))
    hist = lambda d: [[int(k), int(v)] for k, v in zip(*np.unique(d, return_counts=True))][:24]
    return [_facts(("block length n", n), ("checks m", m), ("information k", n - m), ("rate", f"{(n - m)/n:.4g}"),
                   ("ones in H", int(degree_check.sum())), ("check degree", f"{degree_check.min()}..{degree_check.max()}"),
                   ("bit degree", f"{degree_bit.min()}..{degree_bit.max()}")),
            {"show": "ldpc", "rows": m, "cols": n, "grid": grid.tolist(), "bit_degrees": hist(degree_bit), "check_degrees": hist(degree_check),
             "k": n - m, "first": [[int(b) for b in sorted(c)] for c in checks[:settings.previews.LDPC_ROWS]]}]


def _linear_facts(obj, raw):
    enc = obj.encoder
    pairs = [("n", getattr(enc, "den", None)), ("k", getattr(enc, "num", None)), ("rate", round(float(getattr(obj, "e_rate", 0)), 5) or None),
             ("decoding", "soft" if getattr(enc, "soft", False) else None)]
    have = {k for k, _ in pairs}
    for key in ("n", "k", "t", "m", "poly", "constraint", "generators"):
        if key in raw and not isinstance(raw[key], (dict,)) and key not in have:
            pairs.append((key, raw[key]))
    return [_facts(*pairs)]


def _conv(obj, raw):
    """The trellis of a feed-forward convolutional code: from each state, what the next input bit leads to and gives"""
    enc = obj.encoder
    gen = np.asarray(enc.generator, bool)
    k = int(gen.shape[1])
    states = 1 << (k - 1)
    invert = [int(b) for b in (getattr(enc, "invert", None) if getattr(enc, "invert", None) is not None else [0]*gen.shape[0])]
    branches, weight = [], {}
    for s in range(states):
        for u in (0, 1):
            window = [u] + [(s >> i) & 1 for i in range(k - 1)] # the new bit, then the ones before it, the latest first
            outs = [int(np.bitwise_xor.reduce(np.asarray(window, bool) & g)) for g in gen]
            nxt = ((s << 1) | u) & (states - 1)
            branches.append([s, u, nxt, "".join(str(o ^ i) for o, i in zip(outs, invert))])
            weight[(s, u)] = (nxt, sum(outs))
    best = {}
    todo = [(weight[(0, 1)][1], weight[(0, 1)][0])] # the cheapest way out of the zero state and back (the free distance)
    import heapq
    heapq.heapify(todo)
    while todo:
        w, s = heapq.heappop(todo)
        if s in best:
            continue
        best[s] = w
        if s == 0:
            break
        for u in (0, 1):
            nxt, cost = weight[(s, u)]
            if nxt not in best:
                heapq.heappush(todo, (w + cost, nxt))
    out = [_facts(("constraint length", k), ("states", states), ("outputs a bit", gen.shape[0]),
                  ("generators (octal)", ", ".join(f"{int(''.join('1' if b else '0' for b in g), 2):o}" for g in gen)),
                  ("free distance", best.get(0)), ("termination", getattr(enc, "termination", None)))]
    if states <= 64:
        out.append({"show": "trellis", "con": k, "states": states, "branches": branches})
    else: # (too many states to draw: the encoder that has them, a shift register for each output)
        for i, g in enumerate(gen):
            out.append(_register(k, [j for j in range(k) if g[j]], f"output {i + 1}: the new bit and the {k - 1} before it, the marked ones added (exclusive-or)", ends=("in", f"out {i + 1}")))
    punct = getattr(enc, "puncture", None)
    if punct is not None:
        out.append({"show": "puncture", "rows": [[int(b) for b in row] for row in np.asarray(punct)]})
    return out


def _conv_behavior(obj, progress=unwatched):
    """Bit errors against Eb/N0 with soft decisions over BPSK, measured with the code's own encoder and decoder, next to no code"""
    try:
        rng = np.random.default_rng(4)
        enc, dec = obj.encoder, obj.decoder
        m = rng.integers(0, 2, (settings.previews.CONV_MESSAGES, settings.previews.CONV_BITS)).astype(np.uint8)
        c = np.asarray(enc.encode_batch(m)).astype(np.uint8)
        rate = m.shape[1]/c.shape[1]
        db = [d/2 for d in range(0, 2*settings.previews.CONV_EBN0_TOP + 1)]
        coded, plain = [], []
        for d in db:
            lin = 10**(d/10)
            x = (1.0 - 2.0*c) + rng.normal(0, math.sqrt(1/(2*rate*lin)), c.shape)
            got = np.asarray(dec.decode_batch(x.astype(np.float32), soft=True))
            keep = min(got.shape[1], m.shape[1])
            coded.append(max(settings.previews.BER_FLOOR, float((got[:, :keep] != m[:, :keep]).mean())))
            plain.append(max(settings.previews.BER_FLOOR, _q(math.sqrt(2*lin))))
            progress(len(coded)/(2*settings.previews.CONV_EBN0_TOP + 1), f"sending bits at {d:g} dB")
        return [{"show": "lines", "xname": "Eb/N0 (dB)", "yname": "bit errors (fraction)", "x": db, "ylim": [settings.previews.BER_FLOOR, 1], "log": True,
                 "series": [{"name": f"this code (rate {rate:.3g}, soft decisions, measured)", "y": coded}, {"name": "no code", "y": plain}],
                 "label": f"How many bits come out wrong on a noisy channel (BPSK), measured with its own encoder and decoder over {m.size} bits a point: the further the code's line is below the other, the more it gains"}]
    except Exception:
        return []


def _generator_of(enc):
    """The generator matrix of a linear code of bits, by encoding each unit message (None: it has none this way, or is too large to)"""
    try:
        k, n = int(enc.num), int(enc.den)
        if not 1 <= k <= n or k*n > settings.previews.GENERATOR_CELLS:
            return None
        G = np.asarray(enc.encode_batch(np.eye(k, dtype=np.uint8))) != 0
        zero = np.asarray(enc.encode_batch(np.zeros((1, k), np.uint8))) != 0 # (a code that adds a mask is the linear one, offset)
    except Exception:
        return None
    return (G ^ zero) if G.shape == (k, n) else None


def _matrix(G):
    """A generator matrix as a density grid, with where its message bits are if they are sent as they are, and how many ones its codewords have"""
    k, n = G.shape
    grid = _density(k, n, [np.nonzero(G)])
    lead = k <= n and bool(np.array_equal(G[:, :k], np.eye(k, dtype=bool)))
    trail = not lead and k <= n and bool(np.array_equal(G[:, n - k:], np.eye(k, dtype=bool)))
    out = {"show": "matrix", "rows": k, "cols": n, "grid": grid.tolist(), "split": k if lead else n - k if trail else None,
           "left": "message bits" if lead else "parity bits", "right": "parity bits" if lead else "message bits"}
    rng = np.random.default_rng(5)
    if k <= settings.previews.WEIGHT_EXACT:
        messages = (np.arange(1 << k)[:, None] >> np.arange(k)) & 1
        exact = True
    else:
        messages = rng.integers(0, 2, (max(50, min(settings.previews.WEIGHT_SAMPLES, int(2e9//(k*n)))), k))
        exact = False
    words = (messages.astype(np.float32) @ G.astype(np.float32)) % 2
    weights = np.bincount(words.sum(1).astype(int), minlength=n + 1)
    nonzero = np.flatnonzero(weights)
    nonzero = nonzero[nonzero > 0] if nonzero.size > 1 else nonzero
    smallest = int(min(G.sum(1).min(), nonzero.min())) if nonzero.size else None
    bins = [[int(w), int(weights[w])] for w in np.flatnonzero(weights)]
    return [out, {"show": "weights", "pairs": bins[:80], "exact": exact, "smallest": smallest, "words": int(len(messages))}]


def _strip(states, legend, rows=1, first=0, xname="position", yname=""):
    """A row (or grid) of cells of two kinds: 1 first kind, 2 second kind, 0 unused"""
    return {"show": "cells", "first": first, "last": first + len(states[0]) - 1, "symbols": rows, "cells": states, "legend": legend, "xname": xname, "yname": yname}


def _blocks(items):
    return {"show": "blocks", "items": [[str(a), str(b)] for a, b in items]}


def _parts_of(raw):
    out = []
    for part in raw.get("parts") or ():
        if not isinstance(part, dict):
            continue
        name = part.get("code") or ("uncoded" if "uncoded" in part else "coded" if "coded" in part else next(iter(part), "?"))
        detail = ", ".join(f"{k} {v if not isinstance(v, dict) else v.get('expr', v.get('param', ''))}" for k, v in part.items() if k not in ("code",) and not isinstance(v, (list, dict)) or k in ("coded", "uncoded", "puncture"))
        out.append((name, detail[:60]))
    return out


def _rs(enc, raw):
    n, k, m, t = int(enc.n), int(enc.k), int(enc.m), int(enc.t)
    return [_facts(("symbols a codeword", n), ("data symbols", k), ("bits a symbol", m), ("corrects", f"{t} wrong symbols ({t*m} bits at most, in a burst)"),
                   ("field polynomial", raw.get("poly")), ("first root", enc.fcr), ("root step", enc.prim), ("parity symbols", n - k)),
            _strip([[1]*k + [2]*(n - k)], ["data symbols", "parity symbols"], xname="symbol in the codeword"),
            {"show": "curve", "values": [float(v) for v in np.asarray(enc.gen)], "label": f"generator polynomial: its {int(np.asarray(enc.gen).size)} coefficients as field elements (0 to {2**m - 1})"}]


def _polar(enc, raw):
    frozen = np.asarray(enc.frozen, bool)
    return [_facts(("length n", int(enc.N)), ("information k", int(enc.K)), ("rate", f"{enc.K/enc.N:.4g}"), ("frozen bits", int(frozen.sum()))),
            _strip([[2 if f else 1 for f in frozen]], ["information bits", "frozen bits (always zero)"], xname="channel, from the least reliable", yname="")]


def _product(enc, raw):
    (rows, cols), (kr, kc) = enc.ns, enc.ks
    grid = [[1 if i < kr and j < kc else 2 for j in range(cols)] for i in range(rows)]
    return [_facts(("rows × columns", f"{rows} × {cols}"), ("information", f"{kr} × {kc} = {kr*kc} bits"), ("rate", f"{kr*kc/(rows*cols):.4g}"),
                   ("row code", raw.get("rows")), ("column code", raw.get("cols")), ("reserved bits", enc.reserved)),
            _strip(grid, ["information bits", "parity bits (of the row and column codes)"], rows=rows, xname="column", yname="row")]


def _turbo(enc, raw):
    perm = np.asarray(enc.perm)
    pick = np.linspace(0, perm.size - 1, min(perm.size, settings.previews.SCATTER_POINTS)).astype(int)
    return [_facts(("information bits", perm.size), ("rate", f"{perm.size/int(enc.den):.4g}" if getattr(enc, "den", None) else None), ("iterations", raw.get("iters")),
                   ("constraint length", raw.get("constraint")), ("feed-forward polynomials", ", ".join(map(str, (raw.get("forward") or {}).values())) or None),
                   ("feedback polynomial", raw.get("g0"))),
            {"show": "scatter", "n": int(perm.size), "points": np.stack([pick, perm[pick]], 1).tolist()}]


def _fsm(enc, raw):
    nxt, out = np.asarray(enc.next), np.asarray(enc.out)
    S, U = nxt.shape
    bits = int(np.ceil(np.log2(S))) + 1
    width = max(1, int(enc.n))
    branches = [[s, u, int(nxt[s, u]), format(int(out[s, u]), f"0{width}b")] for s in range(S) for u in range(U)]
    return [_facts(("states", S), ("inputs", f"{U} ({int(enc.k)} bits)"), ("bits sent", int(enc.n)), ("rate", f"{enc.k}/{enc.n}")),
            {"show": "trellis", "con": bits, "states": S, "branches": branches, "state_bits": max(1, S.bit_length() - 1), "inputs": U}]


def _words(enc, raw):
    H = np.asarray(enc.H)
    return [_facts(("word bits", int(enc.n)), ("data bits", int(enc.k)), ("parity bits", int(enc.n - enc.k)), ("rate", f"{enc.k/enc.n:.4g}")),
            {"show": "matrix", "rows": int(H.shape[0]), "cols": int(H.shape[1]), "grid": H.astype(int).tolist(), "split": int(enc.k), "left": "data bits", "right": "parity bits",
             "row_name": "parity check", "col_name": "bit of the word"}]


def _codebook(enc, raw):
    words = np.asarray(enc.words)
    k = int(np.log2(len(words)))
    return [_facts(("codewords", len(words)), ("bits in", k), ("bits out", words.shape[1])),
            {"show": "table", "columns": ["bits in", "codeword"], "rows": [[format(i, f"0{k}b"), "".join(map(str, w))] for i, w in enumerate(words[:settings.previews.TABLE_ROWS])],
             "more": max(0, len(words) - settings.previews.TABLE_ROWS)}]


def _sequential(enc, raw):
    k = int(raw.get("constraint", 0))
    gens = [int(g, 0) if isinstance(g, str) else int(g) for g in raw.get("generator") or ()]
    out = [_facts(("constraint length", k), ("generators (hex)", ", ".join(f"{g:x}" for g in gens)), ("information bits", raw.get("length")), ("search nodes", raw.get("nodes")))]
    out += [_register(k, [i + 1 for i in range(k) if g >> (k - 1 - i) & 1], f"generator {n + 1}: the cells added together for each output bit", gap=False) for n, g in enumerate(gens) if k <= 64]
    return out


def _structure(enc, raw):
    items = _parts_of(raw)
    code = raw.get("code")
    if code and not items:
        items = [(code, "")]
    if raw.get("type") == "uep":
        items = [("convolutional code", f"constraint {raw.get('constraint')}, generators {', '.join(map(str, raw.get('generator') or ()))}"), *items]
    return [_blocks(items)] if items else []


FEC_BY_TYPE = {"rs": _rs, "polar": _polar, "product": _product, "turbo": _turbo, "fsm": _fsm, "codebook": _codebook, "sequential": _sequential}


def _fec(obj, raw):
    if _checks_of(obj) is not None:
        return _ldpc(obj, raw)
    enc = obj.encoder
    if getattr(enc, "generator", None) is not None and not raw.get("feedback") and raw.get("base") != "block":
        return _conv(obj, raw)
    kind = raw.get("type") if raw.get("base") != "words" else "words"
    out = []
    if kind == "words":
        out = _words(enc, raw)
    elif kind in FEC_BY_TYPE:
        out = FEC_BY_TYPE[kind](enc, raw)
    elif kind in ("chain", "concat", "segmented", "uep"):
        out = _structure(enc, raw)
    if not any(p["show"] in ("facts",) for p in out):
        out = _linear_facts(obj, raw) + out
    if kind not in ("rs", "polar", "product", "turbo", "fsm", "words"):
        G = _generator_of(enc)
        if G is not None:
            out += _matrix(G)
        elif all(p["show"] == "facts" for p in out):
            out += _codeword(enc)
    return out


def _codeword(enc):
    """How a codeword is laid out, for a code too large to draw its matrix"""
    n, k = getattr(enc, "den", None), getattr(enc, "num", None)
    if not (isinstance(n, (int, np.integer)) and isinstance(k, (int, np.integer)) and 0 < k < n):
        return []
    return [_blocks([("message", f"{int(k)} bits, sent as they are"), ("parity", f"{int(n - k)} bits, worked out from the message (the code's n - k)")])]


def _q(x):
    return 0.5*math.erfc(x/math.sqrt(2))


def _tail(n, p, t):
    """The chance that more than `t` of `n` bits are wrong when each is with chance `p` (a binomial tail, summed in logs)"""
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    ok = 0.0
    for e in range(int(t) + 1):
        ok += math.exp(math.lgamma(n + 1) - math.lgamma(e + 1) - math.lgamma(n - e + 1) + e*math.log(p) + (n - e)*math.log1p(-p))
    return min(1.0, max(0.0, 1.0 - ok))


def _modes(obj):
    """The ways a code's decoder can be handed what was received (±1 around each bit, the way it is told the bits it has), each a function of the words"""
    dec = obj.decoder
    yield "soft", lambda x: dec.decode_batch(x.astype(np.float32), soft=True)
    yield "plain", lambda x: dec.decode_batch(x.astype(np.float32))
    yield "hard", lambda x: dec.decode_batch((x < 0).astype(np.uint8))


def _receiver(obj, c, m, rng):
    """How to put what was received through the decoder: the mode that gives the messages back at a noise level most codes cope with"""
    best = None
    x = (1.0 - 2.0*c) + rng.normal(0, 0.55, c.shape)
    for name, run in _modes(obj):
        try:
            got = np.asarray(run(x))
            wrong = float((got[:, :m.shape[1]] != m).mean()) if got.shape[0] == m.shape[0] else 1.0
        except Exception:
            continue
        if best is None or wrong < best[0] - 1e-9:
            best = (wrong, name, run)
    if best is None or best[0] > 0.3:
        return None
    clock = time.monotonic()
    best[2](x)
    return best[1], best[2], (time.monotonic() - clock)/len(x)


def _behavior(obj, progress=unwatched):
    """What a block code does, on the same axes for every code so that they compare: a worked example, how many wrong bits it
    fixes, and how often a block is lost against Eb/N0 next to sending the message with no code"""
    try:
        progress(0.0, "encoding random messages")
        enc = obj.encoder
        u = int(getattr(enc, "m", 1)) if type(enc).__name__ == "rs" else 1 # (a Reed-Solomon code works in symbols of this many bits)
        k, n = int(enc.num)*u, int(enc.den)*u
        rng = np.random.default_rng(3)
        words = max(10, min(settings.previews.WORDS_MAX, settings.previews.WORD_CELLS//n))
        msg = rng.integers(0, 2, (words, k)).astype(np.uint8)
        sent = np.asarray(enc.encode_batch(msg)).astype(np.uint8)
        if sent.shape != (words, n):
            return []
        t = getattr(enc, "t", None)
        t = int(t) if isinstance(t, (int, np.integer)) else None
        progress(0.02, "finding how its decoder is given what it hears")
        heard = _receiver(obj, sent[:8], msg[:8], rng)
        if heard is None:
            return []
        mode, run, per = heard
        words = max(8, min(words, int(settings.previews.SIM_SECONDS/12/max(per, 1e-6))))
        sent, msg = sent[:words], msg[:words]
        begun = time.monotonic()
        top = min(max(n//8, 4), 2*(t or 4)*(u if t else 1) + 4)
        top = min(top, settings.previews.ERRORS_TOP)
        xs, ys = [], []
        for e in range(top + 1):
            x = 1.0 - 2.0*sent.astype(np.float32)
            for w in range(words):
                x[w, rng.choice(n, e, replace=False)] *= -1
            got = np.asarray(run(x))
            if xs and time.monotonic() - begun > settings.previews.SIM_SECONDS/2:
                break
            progress(0.05 + 0.4*max((e + 1)/(top + 1), (time.monotonic() - begun)/(settings.previews.SIM_SECONDS/2)), f"putting {e} wrong bits in each block")
            xs.append(e)
            ys.append(float((got[:, :k] == msg).all(1).mean()))
        out = []
        if n <= settings.previews.EXAMPLE_BITS:
            e = max(1, t or 1)
            hit = rng.choice(n, e, replace=False)
            x = 1.0 - 2.0*sent[:1].astype(np.float32)
            x[0, hit] *= -1
            got = np.asarray(run(x))[0, :k].astype(np.uint8)
            wrong = np.zeros(n, int)
            wrong[:k] = (got != msg[0]) * 2 + (got == msg[0])
            seen = np.ones(n, int)
            seen[hit] = 2
            out.append({**_strip([seen.tolist(), wrong.tolist()], ["ok", "wrong"], rows=2, xname="bit", yname="row"),
                        "title": f"A worked example: {e} bit{'s' if e > 1 else ''} flipped on the way (row 0, the codeword as received) and the message the decoder gives back (row 1): a wrong bit is marked"})
        out.append({"show": "lines", "xname": f"wrong bits in a block of {n}", "yname": "blocks decoded right", "x": xs, "series": [{"name": "decoded right (measured)", "y": ys}],
                    "ylim": [0, 1], "log": False, "label": f"What it fixes: {words} blocks of the code, each with this many bits flipped at random, put through its decoder" + (f" (it corrects up to {t} {'symbols' if u > 1 else 'bits'})" if t is not None else "")})
        rate = k/n
        plain = lambda d: max(settings.previews.BLER_FLOOR, 1 - (1 - _q(math.sqrt(2*10**(d/10))))**k)
        if t is not None and mode == "hard" or (t is not None and type(enc).__name__ != "rs" and not getattr(enc, "soft", False)):
            db = list(range(0, settings.previews.EBN0_TOP + 1))
            coded = [max(settings.previews.BLER_FLOOR, _tail(n//u, 1 - (1 - _q(math.sqrt(2*rate*10**(d/10))))**u, t)) for d in db]
            how = "worked out from how many wrong bits it corrects, hard decisions"
        else:
            db, coded = [], []
            how = f"measured with its own decoder ({mode} decisions) over {words} blocks a point"
            for d in range(0, settings.previews.EBN0_TOP + 1):
                lin = 10**(d/10)
                x = (1.0 - 2.0*sent) + rng.normal(0, math.sqrt(1/(2*rate*lin)), sent.shape)
                got = np.asarray(run(x))
                db.append(d)
                coded.append(max(settings.previews.BLER_FLOOR, float((got[:, :k] != msg).any(1).mean())))
                progress(0.45 + 0.55*max((d + 1)/(settings.previews.EBN0_TOP + 1), (time.monotonic() - begun)/settings.previews.SIM_SECONDS), f"sending blocks at {d} dB")
                if time.monotonic() - begun > settings.previews.SIM_SECONDS:
                    break
        progress(1.0, "drawing")
        series = [{"name": f"this code (rate {rate:.3g})", "y": coded}, {"name": f"no code ({k}-bit message)", "y": [plain(d) for d in db]}]
        out.append({"show": "lines", "xname": "Eb/N0 (dB)", "yname": "message lost", "x": db, "series": series, "ylim": [settings.previews.BLER_FLOOR, 1], "log": True,
                    "label": f"How often a message is lost on a noisy channel (BPSK), {how}: the further the code's line is below the other, the more it gains"})
        return out
    except Exception:
        return []


def _register(width, taps, label, ends=("in", "out"), gap=False):
    return {"show": "register", "gap": gap, "width": int(width), "taps": sorted({int(t) for t in taps}), "label": label, "ends": list(ends)}


def _crc(obj, raw):
    enc = obj.encoder
    width, poly = int(enc.width), int(enc.poly)
    taps = [i for i in range(width) if poly >> i & 1]
    return [_facts(("width", f"{width} bits"), ("polynomial", f"0x{poly:0{(width + 3)//4}x}"), ("init", f"0x{int(enc.init):0{(width + 3)//4}x}"),
                   ("final xor", f"0x{int(enc.xorout):0{(width + 3)//4}x}"), ("reflect input", enc.refin), ("reflect output", enc.refout)),
            _register(width, taps, "CRC register: the bits fed back through an exclusive-or (⊕) in front of each marked cell", gap=True)]


def _scramble(obj, raw):
    parts = []
    poly = raw.get("poly")
    if isinstance(poly, (list, tuple)) and poly and all(isinstance(t, int) for t in poly):
        width = max(poly)
        parts.append(_facts(("kind", raw.get("type")), ("register", raw.get("register")), ("taps", ", ".join(map(str, poly))),
                            ("period", f"2^{width} - 1 at most"), ("input fed back", "yes: it synchronizes itself" if raw.get("type") == "feedthrough" else "no")))
        parts.append(_register(width, poly, "scrambler register: the cells fed back through an exclusive-or"))
    else:
        period = getattr(obj, "period", None)
        parts.append(_facts(("kind", raw.get("type")), ("sequence", raw.get("sequence")), ("period", period)))
    seq = getattr(obj, "seq", None)
    if seq is not None:
        try:
            bits = np.asarray(seq.bits(256), int).reshape(-1)
            x = 1.0 - 2.0*bits
            parts.append({"show": "word", "bits": "".join(map(str, bits)), "values": (np.correlate(x, x, "full")/bits.size).tolist()})
        except Exception:
            pass
    return parts


def _interleave(obj, raw):
    enc = obj.encoder
    dst = getattr(enc, "dst", None)
    if dst is not None:
        dst = np.asarray(dst)
        n = dst.size
        pick = np.linspace(0, n - 1, min(n, settings.previews.SCATTER)).astype(int)
        return [_facts(("block", f"{n} bits"), ("kind", "block: a fixed permutation")),
                {"show": "scatter", "n": int(n), "points": np.stack([pick, dst[pick]], 1).tolist()}]
    delays = getattr(enc, "delays", None)
    if delays is not None:
        return [_facts(("branches I", enc.I), ("delay step M", enc.M), ("total delay", f"{enc.delay} symbols"), ("symbol", f"{enc.symbol} bits")),
                {"show": "delays", "delays": [int(d) for d in delays]}]
    return []


def _constellation(obj, raw):
    pts = np.asarray(obj.points, complex).reshape(-1)
    bits = int(obj.bits_per_symbol)
    labels = np.asarray(obj.labels).reshape(-1) if np.size(obj.labels) == pts.size else np.arange(pts.size)
    out = [{"show": "points", "points": [[float(z.real), float(z.imag), format(int(v), f"0{bits}b")] for z, v in zip(pts, labels)]}]
    d = np.abs(pts[:, None] - pts[None, :]) + np.diag(np.full(pts.size, np.inf))
    nearest = d.argmin(1)
    gray = all(bin(int(labels[i]) ^ int(labels[j])).count("1") == 1 for i, j in enumerate(nearest)) if pts.size > 1 else None
    power = float(np.mean(np.abs(pts)**2))
    radii = np.unique(np.round(np.abs(pts), 4))
    facts = _facts(("points", pts.size), ("bits a symbol", bits), ("minimum distance", f"{float(d.min()):.4g}"), ("mean power", f"{power:.4g}"),
                   ("peak to mean power", f"{float(np.max(np.abs(pts)**2)/power):.3g}" if power else None),
                   ("rings", radii.size if radii.size < 12 else None), ("neighbors differ by one bit (Gray)", "yes" if gray else "no" if gray is not None else None))
    out.insert(0, facts)
    if pts.size <= 256:
        order = np.argsort(labels)
        out.append({"show": "map", "rows": [[format(int(labels[i]), f"0{bits}b"), f"{pts[i].real:.4g}", f"{pts[i].imag:.4g}"] for i in order]})
    return out


def _response_of(taps):
    taps = np.asarray(taps, float).reshape(-1)
    if not 1 < taps.size <= settings.profiles.TAPS:
        return None
    n = max(2048, 1 << int(np.ceil(np.log2(taps.size)) + 2))
    h = np.abs(np.fft.rfft(taps, n))
    h = 20*np.log10(np.maximum(h/ max(h.max(), 1e-12), 1e-6))
    pick = np.linspace(0, h.size - 1, settings.previews.RESPONSE).astype(int)
    return {"show": "response", "db": h[pick].round(2).tolist(), "label": "gain by frequency, 0 to half the sample rate (dB, against the peak)"}


def _eye(taps, sps, root):
    """The eye of random symbols through a pulse (a root pulse through the matched one too): traces of two symbols' length"""
    if not isinstance(sps, int) or sps < 2:
        return None
    rng = np.random.default_rng(3)
    n = settings.previews.EYE_SYMBOLS
    up = np.zeros(n*sps)
    up[::sps] = rng.choice([-1.0, 1.0], n)
    shape = np.convolve(taps, taps[::-1]) if root else taps
    y = np.convolve(up, shape)
    centre = (shape.size - 1)//2
    y = y[centre:centre + n*sps]
    y /= max(np.abs(y).max(), 1e-12)
    traces = [y[i*sps:(i + 2)*sps].round(3).tolist() for i in range(settings.previews.EYE_SKIP, min(n - 2, settings.previews.EYE_SKIP + settings.previews.EYE_TRACES))]
    return {"show": "eye", "sps": sps, "traces": traces, "label": "eye diagram" + (" (after the matched filter)" if root else "")}


def _taps_of(obj, raw):
    """The taps of a pulse (a shape with none of its own, a rectangle or a biphase pair, from its type), or None"""
    taps = getattr(obj, "taps", None)
    try:
        taps = np.asarray(taps(sps=settings.profiles.SPS) if callable(taps) else taps)
    except Exception:
        taps = np.zeros(0)
    if taps.ndim != 1 or taps.size < 2: # (a shape with no taps of its own: a rectangle, or a biphase pair)
        sps = int(raw.get("sps") or settings.profiles.SPS)
        taps = (np.concatenate([np.ones(sps//2), -np.ones(sps - sps//2)]) if raw.get("type") == "biphase" else np.ones(sps)) if raw.get("type") in ("rect", "biphase") else taps
        if raw.get("type") == "rect" and sps == 1:
            taps = np.ones(settings.previews.SAMPLE_PULSE)
    if taps.ndim != 1 or not 1 < taps.size <= settings.profiles.TAPS:
        return None
    return taps


def _pulse(obj, raw):
    taps = _taps_of(obj, raw)
    if taps is None:
        return []
    out = [{"show": "curve", "values": np.real(taps).astype(float).tolist(), "label": "impulse response (time domain)"}]
    eye = _eye(np.real(taps), settings.profiles.SPS, root=bool(raw.get("root")) or "rrc" in str(raw.get("base", "")) + str(raw.get("type", "")))
    gain = _response_of(np.real(taps))
    return out + ([gain] if gain else []) + ([eye] if eye else [])


def h_full(sos, n=4096):
    """The frequency response of the cascade of second-order sections `sos` on n/2 + 1 points"""
    z = np.exp(-1j*np.linspace(0, np.pi, n//2 + 1))
    h = np.ones(z.size, complex)
    for b0, b1, b2, a0, a1, a2 in sos[:, :6]:
        h *= (b0 + b1*z + b2*z**2)/(a0 + a1*z + a2*z**2)
    return h


def _filter(obj, raw):
    sos = getattr(obj, "sos", None)
    if callable(sos):
        sos = sos()
    if sos is not None:
        sos = np.atleast_2d(np.asarray(sos, float))
        z = np.exp(-1j*np.linspace(0, np.pi, settings.previews.RESPONSE))
        h = np.ones(settings.previews.RESPONSE, complex)
        for b0, b1, b2, a0, a1, a2 in sos[:, :6]:
            h *= (b0 + b1*z + b2*z**2)/(a0 + a1*z + a2*z**2)
        db = 20*np.log10(np.maximum(np.abs(h), 1e-6))
        impulse = np.fft.irfft(h_full(sos), 4096)[:settings.previews.IMPULSE]
        return [{"show": "curve", "values": impulse.round(6).tolist(), "label": "impulse response (time domain, samples)"},
                {"show": "response", "db": db.round(2).tolist(), "label": "gain by frequency, 0 to half the sample rate (dB)"}]
    if callable(obj) and not hasattr(obj, "taps"):
        return _window(obj, raw)
    return _pulse(obj, raw)


def _cells(obj, active):
    """The cells of a stretch of carriers over the first symbols: 0 not used, 1 data (unknown), 2 known (pilots, signalling)"""
    try:
        n = int(obj.n_fft)
        symbols = int(min(obj.frame, max(2*int(obj.pattern_period()), settings.previews.OFDM_SYMBOLS)))
        mid = active.size//2
        wide = active[max(0, mid - settings.previews.OFDM_CARRIERS//2):mid + settings.previews.OFDM_CARRIERS//2]
        used = np.isin(np.arange(n), active % n)
        rows = []
        for l in range(symbols):
            known = np.abs(np.asarray(obj.grid(l))) > 0
            rows.append([int(2 if known[k % n] else 1 if used[k % n] else 0) for k in wide])
    except Exception:
        return []
    return [{"show": "cells", "first": int(wide[0]), "last": int(wide[-1]), "symbols": symbols, "cells": rows}]


def _ofdm(obj, raw):
    n = int(obj.n_fft)
    active = np.sort(np.asarray(obj.active).astype(int))
    runs = []
    for k in active:
        if runs and k == runs[-1][1] + 1:
            runs[-1][1] = int(k)
        else:
            runs.append([int(k), int(k)])
    pilots = sorted({int(c) for g in obj.groups for c in (g.get("carriers") or ()) if isinstance(c, int)})
    roles = []
    for g in obj.groups:
        role = g.get("role", "")
        if role and role not in roles:
            roles.append(role)
    return [_facts(("FFT size", n), ("cyclic prefix", f"{obj.cp} samples"), ("carriers a symbol", active.size), ("lowest, highest", f"{active.min()}, {active.max()}"),
                   ("symbols a frame", obj.frame), ("differential", obj.differential), ("kinds of cell", ", ".join(roles))),
            {"show": "carriers", "n_fft": n, "runs": runs[:64], "pilots": pilots[:400]}, *_cells(obj, active)]


def _table(obj, raw):
    cols = [str(c) for c in raw.get("columns", ())]
    rows = raw.get("rows", ())
    if isinstance(rows, dict):
        rows = [[k, *(v if isinstance(v, (list, tuple)) else [v])] for k, v in rows.items()]
    rows = [[("" if v is None else str(v)) for v in (r if isinstance(r, (list, tuple)) else [r])] for r in rows]
    if not rows:
        return []
    return [_facts(("key", raw.get("key")), ("rows", len(rows)), ("columns", len(cols) or None)),
            {"show": "table", "columns": cols, "rows": rows[:settings.previews.TABLE_ROWS], "more": max(0, len(rows) - settings.previews.TABLE_ROWS)}]

# ---- frames, headers and the definitions with no loadable object: drawn from their definitions alone

FCS_WIDTHS = {"crc16": 16, "crc32": 32, "crc8": 8, "crc24": 24, "crc12": 12, "crc10": 10, "crc5": 5}


def _width_of(name):
    """Bits of check `name` (a crc definition), from its own definition else from the digits in its name"""
    try:
        return int(_config.expand(_config.find("crc", name)).get("width"))
    except Exception:
        digits = "".join(c for c in str(name) if c.isdigit())
        return int(digits[:2]) if digits[:2] in ("16", "32", "24", "12", "10", "8") else (int(digits[:1]) if digits[:1] == "8" else None)


def _field(part, name, bits, rule="", values=None):
    return {"part": part, "name": name, "bits": None if bits is None else str(bits), "if": rule, "values": values or {}}


def _fields_of(raw, frame):
    out = []
    if frame:
        flag = raw.get("flag")
        if isinstance(flag, str) and flag.lower().startswith("0x"):
            out.append(_field("header", "opening flag", 4*(len(flag) - 2)))
    for part, key in (("header", "fields"), ("payload", "payload_fields")):
        for f in raw.get(key) or ():
            bits = f.get("bits", 8*f["bytes"] if isinstance(f.get("bytes"), int) else f.get("bytes"))
            out.append(_field(part, f.get("name", ""), bits, str(f.get("if", "")), {str(k): str(v) for k, v in (f.get("enum") or {}).items()}))
    if not (raw.get("fields") or raw.get("payload_fields")):
        size = raw.get("length", raw.get("payload"))
        fixed = isinstance(size, int) and not isinstance(size, bool)
        out.append(_field("payload", "payload" if frame or not fixed else "contents", size if fixed else None))
    fcs = raw.get("fcs")
    if isinstance(fcs, str):
        out.append(_field("fcs", f"check ({fcs})", _width_of(fcs)))
    if frame and out and out[0]["name"] == "opening flag":
        out.append({**out[0], "part": "trailer", "name": "closing flag"})
    return out


def _framing(obj, raw):
    frame = raw.get("base") == "frame"
    fields = _fields_of(raw, frame)
    facts = _facts(("kind", raw.get("type")), ("flag", raw.get("flag")), ("bit stuffing after ones", raw.get("stuff")),
                   ("line coding", "NRZI" if raw.get("nrzi") else None), ("bit order", raw.get("order")),
                   ("length (bits)", raw.get("length")), ("smallest (bytes)", raw.get("min_bytes")), ("check", raw.get("fcs")))
    return [facts, {"show": "fields", "fields": fields} if fields else None]


def _scalars(raw):
    return [(k, v) for k, v in raw.items() if isinstance(v, (str, int, float, bool)) and k not in ("comment", "ref", "base")]


def _how(domain, raw):
    """What happens in order, for a definition that is a procedure more than a shape (a list of (step, detail))"""
    if domain == "filename":
        import re
        names = re.findall(r"\(\?P<(\w+)>", str(raw.get("match", "")))
        return [("name matches", str(raw.get("match", ""))[:70])] + [(n, "read from that part of the name") for n in names] + [("samples", raw.get("fmt", "")) ]
    if domain == "linktype":
        return [("link type", f"number {raw.get('dlt')} in a capture file"), ("dissector", raw.get("dissector")), ("frame check", raw.get("fcs"))]
    if domain == "compression":
        wrap = raw.get("wrap")
        return [("header", f"{wrap} wrapper" if wrap else "none"), ("body", f"{raw.get('type')} stream, {raw.get('flush', 'flushed')} per packet"), ("trailer", "its check, then the end" if raw.get("end") else "its check" if wrap else "none")]
    if domain == "crc":
        return [("start", f"{raw.get('width')} bits at {raw.get('init', 0)}"), ("each byte", f"worked in by {raw.get('algorithm', raw.get('type'))}"), ("finish", f"exclusive-or {raw.get('xorout', 0)}"), ("check value", f"{raw.get('check')} for '123456789'")]
    if domain == "pulse":
        return [("shape", raw.get("type")), ("long", f"{raw.get('sps')} sample" if raw.get("sps") else "one symbol"), ("what it filters", raw.get("kind"))]
    return []


def _params_table(raw):
    """What a definition takes: each parameter with its default and range, as a table"""
    rows = []
    for name, spec in (raw.get("params") or {}).items():
        if isinstance(spec, dict):
            low, high = spec.get("min"), spec.get("max")
            rows.append([name, str(spec.get("default", "")), f"{low} to {high}" if low is not None or high is not None else ", ".join(map(str, spec.get("choices") or spec.get("values") or ()))])
    return {"show": "table", "columns": ["parameter", "default", "range or choices"], "rows": rows[:settings.previews.TABLE_ROWS], "more": max(0, len(rows) - settings.previews.TABLE_ROWS)} if rows else None


def _alphabet(obj, raw):
    codes = raw.get("codes")
    if not isinstance(codes, dict) or not codes:
        return []
    shifts = list((raw.get("shifts") or {}))
    rows = []
    for code, value in codes.items():
        value = value if isinstance(value, (list, tuple)) else [value]
        rows.append([str(code), *[(repr(v) if str(v).strip() == "" or not str(v).isprintable() else str(v)) for v in value]])
    rows.sort(key=lambda r: r[0])
    width = max(len(r) for r in rows)
    columns = ["code (first element first)"] + (shifts if len(shifts) == width - 1 else [f"character {i + 1}" for i in range(width - 1)])
    return [_facts(("kind", raw.get("type")), ("bits a character", raw.get("bits")), ("characters", len(rows)), ("shifts", ", ".join(shifts)), ("starts in", raw.get("start")), ("gap between characters", raw.get("gap"))),
            {"show": "table", "columns": columns, "rows": [r + [""]*(width - len(r)) for r in rows[:settings.previews.TABLE_ROWS]], "more": max(0, len(rows) - settings.previews.TABLE_ROWS)}]


def _spacetime(obj, raw):
    matrix = raw.get("matrix")
    if not (isinstance(matrix, list) and matrix and isinstance(matrix[0], list)):
        return []
    symbols = {t.strip("-*+ ") for row in matrix for t in map(str, row) if t.strip("-*+ ")}
    return [_facts(("time slots", len(matrix)), ("ports", len(matrix[0])), ("distinct symbols", len(symbols)), ("symbols a slot (rate)", f"{len(symbols)/len(matrix):g}")),
            {"show": "table", "columns": ["slot"] + [f"port {j}" for j in range(len(matrix[0]))], "rows": [[str(i)] + [str(v) for v in row] for i, row in enumerate(matrix)], "more": 0}]


def _layers(obj, raw):
    params = {k: v.get("default") for k, v in (raw.get("params") or {}).items() if isinstance(v, dict)}
    layers, group = int(params.get("layers", 2)), int(params.get("group", 1))
    count = 4*layers*group
    return [_facts(("layers", layers), ("symbols a turn", group), ("kind", "taken in turn")),
            {"show": "table", "columns": ["symbol"] + [str(i) for i in range(count)], "rows": [["layer"] + [str(i//group % layers) for i in range(count)]], "more": 0}]


def _layout(obj, raw):
    """Where a frame's known symbols are, to scale: each run of known values painted over the frame's length"""
    frames = raw.get("frames") or [{"runs": raw.get("runs") or []}]
    runs = frames[0].get("runs") or []
    painted, end = [], 0
    for run in runs:
        at = run.get("at")
        size = run.get("n") if isinstance(run.get("n"), int) else len(run["values"]) if isinstance(run.get("values"), list) else None
        if not isinstance(at, int) or size is None:
            return []
        for k in range(int(run.get("count", 1))):
            start = at + k*int(run.get("every", 0))
            painted.append((start, start + size))
            end = max(end, start + size)
    total = max(end, int(raw["data"]) if isinstance(raw.get("data"), int) else 0)
    if not painted or not total:
        return []
    cells = min(settings.previews.LAYOUT_CELLS, total)
    row = [0]*cells
    for a, b in painted:
        for c in range(a*cells//total, min(cells, (b - 1)*cells//total + 1)):
            row[c] = 2
    known = sum(b - a for a, b in painted)
    strip = {**_strip([[c or 1 for c in row]], ["unknown (data)", "known (the same every frame)"], xname=f"symbol (a cell is about {max(1, total//cells)})"), "first": 0, "last": cells - 1, "step": total/cells,
             "title": f"One frame of {total} symbols to scale: where the known symbols (synchronization, pilots, preambles) are"}
    return [_facts(("symbols a frame", total), ("known symbols", known), ("known share", f"{known/total:.1%}"), ("runs", len(runs))), strip]


def _system(obj, raw):
    f = raw.get("features") or {}
    bands = [[float(a), float(b)] for a, b in (f.get("frequency") or []) if isinstance(a, (int, float)) and isinstance(b, (int, float))]
    out = [_facts(("title", raw.get("title")), ("profile", raw.get("profile")), ("modulation", ", ".join(map(str, f.get("modulation") or []))), ("baud", f.get("baud")),
                  ("bandwidth (Hz)", f.get("bandwidth")), ("burst", f.get("burst")), ("bands", len(bands) or None))]
    rows, names = [], []
    for key, label in (("baud", "symbol rate (Bd)"), ("chip_rate", "chip rate (chips/s)"), ("bandwidth", "bandwidth (Hz)")):
        v = f.get(key)
        v = [float(x) for x in v] if isinstance(v, list) else [float(v)] if isinstance(v, (int, float)) and not isinstance(v, bool) else []
        if v and min(v) > 0:
            rows.append([min(v), max(v)])
            names.append(label)
    rows += bands[:80]
    names += [""]*len(bands[:80])
    if rows:
        out.append({"show": "bands", "bands": rows, "labels": names, "xname": "Hz, Bd or chips/s", "label": "Its rates, its width, and the bands it may be found in, on one log axis shared by every system (a bar is a range, a dot a single value)"})
    return out


def _beacon(obj, raw):
    scs, ffts = raw.get("scs"), raw.get("n_ffts")
    if not (isinstance(scs, (int, float)) and isinstance(ffts, list) and ffts):
        return []
    hyp = [(k, v.get("values")) for k, v in raw.items() if isinstance(v, dict) and "hyp" in v]
    count = 1
    for _, v in hyp:
        count *= v if isinstance(v, int) else len(v or [])
    return [_facts(("subcarrier spacing (Hz)", scs), ("identity", raw.get("identity")), ("hypotheses to try", count if hyp else None), ("variants", ", ".join((raw.get("layouts") or {})))),
            {"show": "bars", "labels": [str(n) for n in ffts], "values": [float(scs)*n for n in ffts], "xname": "FFT size", "yname": "sample rate (Hz)",
             "label": "Sample rate for each FFT size it is found at (subcarrier spacing x FFT size): the capture's rate says which one it is"}]


def _encapsulation(obj, raw):
    out = []
    for part, key in (("header", "header"), ("payload", "fields")):
        for f in raw.get(key) or ():
            bits = f.get("bits", 8*f["bytes"] if isinstance(f.get("bytes"), int) else None)
            out.append(_field(part, f.get("name", ""), bits, str(f.get("when", f.get("if", ""))), {}))
    if isinstance(raw.get("check"), str):
        out.append(_field("fcs", f"check ({raw['check']})", _width_of(raw["check"])))
    return [_facts(("padding when", raw.get("padding")), ("length field", raw.get("length")), ("starts when", raw.get("first")), ("ends when", raw.get("last"))), {"show": "fields", "fields": out} if out else None]


def _plan(obj, raw):
    follow = raw.get("follow") or {}
    slot, slots = follow.get("slot"), follow.get("slots")
    items = [(k, v) for k, v in follow.items() if isinstance(v, (str, int, float))]
    out = [_facts(("clock (Hz)", raw.get("clock")), *items[:10])]
    if isinstance(slot, (int, float)) and isinstance(slots, int) and slots:
        out.append(_blocks([("slot", f"{slot*1e3:g} ms"), ("frame", f"{slots} slots = {slot*slots:g} s")]))
        shown = min(slots, settings.previews.PLAN_SLOTS)
        out.append({**_strip([[1 + (i % 2) for i in range(shown)]], ["slot", "next slot"], xname="slot"), "title": f"The first {shown} of {slots} slots, each {slot*1e3:g} ms long"})
    return out


def _outline(obj, raw, domain=None):
    """What a definition is made of: each of its settings, and the lists and groups it holds, one block each"""
    items = list(_how(domain, raw))
    for k, v in raw.items():
        if k in ("comment", "ref", "tags", "base", "type"):
            continue
        if isinstance(v, (list, tuple)) and v:
            items.append((k, f"{len(v)} entries"))
        elif isinstance(v, dict) and v:
            items.append((k, ", ".join(map(str, list(v)[:6]))))
    return [_facts(("base", raw.get("base")), ("type", raw.get("type")), *_scalars(raw)[:14]), _blocks(items) if items else None, _params_table(raw)]


def _window(obj, raw):
    w = np.asarray(obj(settings.previews.WINDOW_POINTS), float)
    return [_facts(("kind", raw.get("type")), *_scalars(raw)[:6]),
            {"show": "curve", "values": w.round(6).tolist(), "label": f"the window's weights over {settings.previews.WINDOW_POINTS} samples"},
            _response_of(w)]


def _cpm(obj, raw):
    L = float(obj.L)
    t = np.linspace(0, L, settings.previews.CPM_POINTS)
    return [_facts(("alphabet", ", ".join(map(str, obj.alphabet))), ("modulation index h", ", ".join(map(str, obj.h))), ("pulse", raw.get("pulse")),
                   ("pulse length (symbols)", f"{L:g}"), ("states", getattr(obj, "K", None))),
            {"show": "curve", "values": np.asarray(obj.frequency(t), float).round(6).tolist(), "label": f"frequency pulse over {L:g} symbols: how hard each symbol pushes the frequency"},
            {"show": "curve", "values": np.asarray(obj.q(t), float).round(6).tolist(), "label": f"phase pulse over {L:g} symbols: the phase (in turns) one symbol adds, ending at a half of its sum"}]


BUILDERS = {"fec": _fec, "crc": _crc, "scramble": _scramble, "interleave": _interleave, "constellation": _constellation, "pulse": _pulse,
            "filter": _filter, "ofdm": _ofdm, "table": _table, "header": _framing, "frame": _framing, "cpm": _cpm}
RAW_BUILDERS = {"alphabet": _alphabet, "spacetime": _spacetime, "layers": _layers, "layout": _layout, "system": _system, "beacon": _beacon, "encapsulation": _encapsulation, "plan": _plan}
BUILDERS.update(RAW_BUILDERS)
OUTLINED = ("compression", "multilevel", "linktype", "filename") + tuple(RAW_BUILDERS)
RAW_ONLY = ("table", "header", "frame") + OUTLINED


def of(domain, name):
    """The pictures of definition `domain`/`name`, or None where it has none (or cannot be loaded)"""
    build = BUILDERS.get(domain, (lambda o, r: _outline(o, r, domain)) if domain in OUTLINED else None)
    if build is None:
        return None
    raw = _config.expand(_config.find(domain, name))
    try:
        obj = _config.load(domain, name, example=True) if domain not in RAW_ONLY else None
        parts = [p for p in build(obj, raw) if p]
    except Exception: # (one that needs what only its user knows has no picture)
        return None
    return {"show": "parts", "parts": parts, "behavior": behaves(domain, raw)} if parts else None


def outline(domain, name):
    """What a definition is made of, from its definition alone: the last picture, for one that cannot be built"""
    try:
        parts = [p for p in _outline(None, _config.expand(_config.find(domain, name)), domain) if p]
    except Exception:
        return None
    return {"show": "parts", "parts": parts} if parts else None


def _pulse_behavior(obj, raw, progress=unwatched):
    """BPSK sent with the pulse and taken back through the same pulse as a matched filter: bit errors against Eb/N0 next to the ideal, and at one
    Eb/N0 against how far off the symbol clock the decisions are taken (what the eye diagram's width says)"""
    taps = _taps_of(obj, raw)
    if taps is None:
        return []
    sps = int(settings.profiles.SPS)
    h = np.real(taps).astype(float)
    h = h/np.sqrt(np.sum(h**2))
    rng = np.random.default_rng(8)
    n = settings.previews.PULSE_SYMBOLS
    sym = 1.0 - 2.0*rng.integers(0, 2, n)
    up = np.zeros(n*sps)
    up[::sps] = sym
    tx = np.convolve(up, h)
    noise = rng.normal(size=tx.size)
    peak = int(np.argmax(np.abs(np.convolve(h, h[::-1]))))    # (the matched filter's centre: where the pulse and its copy line up)
    def errors(db, shift=0):
        rx = np.convolve(tx + noise/np.sqrt(2*10**(db/10)), h[::-1])
        at = peak + shift + np.arange(n)*sps
        ok = (at >= 0) & (at < rx.size)
        return float(np.mean(np.sign(rx[at[ok]]) != sym[ok]))
    db = list(range(0, settings.previews.PULSE_EBN0_TOP + 1))
    got = []
    for d in db:
        got.append(max(settings.previews.BER_FLOOR, errors(d)))
        progress(0.5*len(got)/len(db), f"sending symbols at {d} dB")
    shifts = list(range(-(sps//2), sps//2 + 1))
    late = []
    for k in shifts:
        late.append(max(settings.previews.BER_FLOOR, errors(settings.previews.PULSE_OFFSET_DB, k)))
        progress(0.5 + 0.5*len(late)/len(shifts), f"deciding {k} samples off the symbol clock")
    return [{"show": "lines", "xname": "Eb/N0 (dB)", "yname": "bits wrong", "x": db, "ylim": [settings.previews.BER_FLOOR, 1], "log": True,
             "series": [{"name": "this pulse, matched filter", "y": got}, {"name": "ideal BPSK", "y": [max(settings.previews.BER_FLOOR, _q(math.sqrt(2*10**(d/10)))) for d in db]}],
             "label": f"Bits wrong against noise, BPSK sent with this pulse and taken back through it ({n} symbols a point): a pulse that overlaps its neighbors loses against the ideal line"},
            {"show": "lines", "xname": "samples off the best moment to decide (of %d a symbol)" % sps, "yname": "bits wrong", "x": shifts, "ylim": [settings.previews.BER_FLOOR, 1], "log": True,
             "series": [{"name": f"this pulse at {settings.previews.PULSE_OFFSET_DB} dB Eb/N0", "y": late}],
             "label": "Bits wrong against how far off the symbol clock the decisions are taken: the narrower the dip, the less timing error the pulse stands (what the eye's opening says)"}]


def _runs(bits):
    edges = np.flatnonzero(np.diff(bits.astype(np.int8))) + 1
    return np.diff(np.concatenate([[0], edges, [bits.size]]))


def _scramble_behavior(obj, raw, progress=unwatched):
    """What a scrambler does to the worst input it can be given: runs of ones and zeros, and a bit pattern that repeats, made white"""
    n = settings.previews.SCRAMBLE_BITS
    zeros, alt = np.zeros(n, bool), (np.arange(n) % 2).astype(bool)
    progress(0.1, "scrambling zeros")
    z = np.asarray(obj.encode(zeros)).astype(bool)
    progress(0.4, "scrambling alternating bits")
    a = np.asarray(obj.encode(alt)).astype(bool)
    lengths = list(range(1, settings.previews.SCRAMBLE_RUN + 1))
    def share(bits):
        r = _runs(bits)
        return [max(settings.previews.RUN_FLOOR, float(np.mean(r == k))) for k in lengths]
    block = settings.previews.SCRAMBLE_BLOCK
    def spectrum_of(bits):
        m = bits.size//block
        x = (1.0 - 2.0*bits[:m*block].reshape(m, block).astype(float))
        p = np.mean(np.abs(np.fft.rfft(x, axis=1))**2, 0)/block
        return p
    freqs = np.fft.rfftfreq(block)
    picks = np.linspace(0, freqs.size - 1, settings.previews.SCRAMBLE_POINTS).astype(int)
    def db(p):
        return [float(min(15.0, max(-30.0, 10*np.log10(max(v, 1e-9))))) for v in p[picks]]
    progress(0.8, "measuring")
    return [{"show": "lines", "xname": "run length (bits in a row alike)", "yname": "share of the runs", "x": lengths, "ylim": [settings.previews.RUN_FLOOR, 1], "log": True,
             "series": [{"name": "zeros, scrambled", "y": share(z)}, {"name": "0101..., scrambled", "y": share(a)}, {"name": "random bits", "y": [max(settings.previews.RUN_FLOOR, 2.0**-k) for k in lengths]}],
             "label": "How long the runs of alike bits are after scrambling an input that is all zeros, and one that alternates: a good scrambler's are as short as random bits' (half of the runs are one bit, a quarter two...)"},
            {"show": "lines", "xname": "frequency (cycles a bit)", "yname": "power (dB, 0 is white)", "x": [round(float(freqs[i]), 4) for i in picks], "ylim": [-30, 15], "log": False,
             "series": [{"name": "0101..., unscrambled", "y": db(spectrum_of(alt))}, {"name": "0101..., scrambled", "y": db(spectrum_of(a))}, {"name": "zeros, scrambled", "y": db(spectrum_of(z))}],
             "label": "Where the power of the bits is, as a signal of 1 and -1: an alternating pattern is a line at half a cycle a bit, and scrambled it is spread flat"}]


def _frame_behavior(obj, raw, progress=unwatched):
    """A frame's size and efficiency against the payload it carries, for a payload that is random and for the one that costs it most"""
    import rpps as rp
    rng = np.random.default_rng(9)
    sizes = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256]
    kinds = {"random payload": lambda k: rng.integers(0, 256, k).astype(np.uint8), "all 0xFF": lambda k: np.full(k, 0xFF, np.uint8),
             "all 0x7E": lambda k: np.full(k, 0x7E, np.uint8)}
    series = {}
    for i, (name, make) in enumerate(kinds.items()):
        out = []
        for j, k in enumerate(sizes):
            out.append(float(len(np.asarray((rp.Data(make(k)) * obj).data))))
            progress((i*len(sizes) + j + 1)/(len(kinds)*len(sizes)), f"framing {k} bytes ({name})")
        series[name] = out
    top = max(max(v) for v in series.values())
    return [{"show": "lines", "xname": "payload (bytes)", "yname": "bits on the wire", "x": sizes, "ylim": [0, float(np.ceil(top/100)*100)], "log": False,
             "series": [{"name": n, "y": v} for n, v in series.items()],
             "label": "What goes on the wire for a payload of each size: the gap above 8 bits a byte is the flags, the check and the stuffing (and a payload that makes the most stuffing costs the most)"},
            {"show": "lines", "xname": "payload (bytes)", "yname": "payload share of the bits", "x": sizes, "ylim": [0, 1], "log": False,
             "series": [{"name": n, "y": [8*k/v for k, v in zip(sizes, series[n])]} for n in series],
             "label": "How much of what is sent is the payload: small frames are mostly overhead"}]


def _beacon_behavior(name, progress=unwatched):
    """How often the beacon's search names the cell right, against the signal over the noise: its own profile's transmission (loopback, at
    one level) with noise added at falling levels, each searched by `rp.sync.beacons`"""
    import rpps as rp
    profile = f"{name}/downlink"
    progress(0.01, f"making a transmission with {profile} (the slow part: it is a whole frame)")
    sent = rp.profile.trace(profile, loopback=True, noise=0.0, show=0)
    x, fs = np.asarray(sent.sent).astype(np.complex64), float(sent.Fs)
    found = rp.sync.beacons(x, fs, name)
    if not found:
        raise ValueError(_s.s_own_transmission_holds_no_cell(profile=profile))
    ident = found[0]["ident"]
    rng = np.random.default_rng(10)
    power = float(np.mean(np.abs(x)**2))
    levels = list(range(settings.previews.BEACON_SNR_TOP, settings.previews.BEACON_SNR_BOTTOM - 1, -settings.previews.BEACON_SNR_STEP))
    got = []
    for i, snr in enumerate(levels):
        hit = 0
        for _ in range(settings.previews.BEACON_TRIES):
            noise = np.sqrt(power/10**(snr/10)/2)*(rng.standard_normal(x.size) + 1j*rng.standard_normal(x.size))
            hit += any(c["ident"] == ident for c in rp.sync.beacons(x + noise.astype(np.complex64), fs, name))
        got.append(hit/settings.previews.BEACON_TRIES)
        progress(0.2 + 0.8*(i + 1)/len(levels), f"searching {settings.previews.BEACON_TRIES} captures with the signal {snr} dB over the noise")
    quiet = sum(bool(rp.sync.beacons((rng.standard_normal(x.size) + 1j*rng.standard_normal(x.size)).astype(np.complex64), fs, name)) for _ in range(settings.previews.BEACON_TRIES))
    return [{"show": "lines", "xname": "signal over noise (dB, over the whole capture)", "yname": "cell found", "x": levels[::-1], "ylim": [0, 1], "log": False,
             "series": [{"name": f"cell {ident} named right ({settings.previews.BEACON_TRIES} captures a point)", "y": got[::-1]}],
             "label": f"How often the search finds the cell {profile} sends, against the noise added (a capture of noise alone gave a cell in {quiet} of {settings.previews.BEACON_TRIES}): the further left it still finds it, the weaker a cell it can find"}]


def behaves(domain, raw):
    """Whether a definition has charts of what it does, which are made only when asked for (they run the code)"""
    if domain == "constellation":
        return True
    if domain in ("pulse", "scramble", "frame", "beacon"):
        return not raw.get("abstract")
    return (domain == "fec" and raw.get("type") not in ("trellis", "ratematch", "repeat") and raw.get("base") != "words" and not raw.get("abstract")) or (domain == "profile" and not raw.get("abstract"))


def _symbols(obj, progress=unwatched):
    """Symbols wrong against Es/N0, measured with the constellation's own points and nearest-point decisions, and the same bits sent with no
    constellation's help to compare: BPSK at the same Eb/N0 is not drawn, the points of a smaller constellation are the other lines of a page"""
    try:
        pts = np.asarray(obj.points, complex).reshape(-1)
        rng = np.random.default_rng(6)
        power = float(np.mean(np.abs(pts)**2))
        bits = int(obj.bits_per_symbol)
        n = settings.previews.SYMBOLS
        db = list(range(0, settings.previews.SYMBOLS_TOP + 1))
        wrong, bit_wrong = [], []
        sent = rng.integers(0, pts.size, n)
        for i, d in enumerate(db):
            sigma = math.sqrt(power/(2*10**(d/10)))
            z = pts[sent] + sigma*(rng.normal(size=n) + 1j*rng.normal(size=n))
            got = np.empty(n, int)
            for lo in range(0, n, 4096):
                got[lo:lo + 4096] = np.abs(z[lo:lo + 4096, None] - pts[None, :]).argmin(1)
            wrong.append(max(settings.previews.SER_FLOOR, float((got != sent).mean())))
            progress((i + 1)/len(db), f"sending symbols at {d} dB")
        qpsk = [max(settings.previews.SER_FLOOR, 1 - (1 - _q(math.sqrt(10**(d/10))))**2) for d in db]
        return [{"show": "lines", "xname": "Es/N0 (dB)", "yname": "symbols wrong", "x": db, "ylim": [settings.previews.SER_FLOOR, 1], "log": True,
                 "series": [{"name": f"this constellation ({pts.size} points, {bits} bits a symbol)", "y": wrong}, {"name": "QPSK", "y": qpsk}],
                 "label": f"How often a symbol is taken for another on a noisy channel, measured over {n} symbols a point with the nearest point as the decision: the lower the line, the more noise it stands; QPSK is the reference"}]
    except Exception:
        return []


def behavior(domain, name, progress=unwatched):
    """The charts of what a definition does, as `of` gives its pictures: {"show": "parts", "parts"}, None where it has none. Runs the code
    for up to about settings.previews.SIM_SECONDS, saying how far it is through `progress(fraction, text)`"""
    raw = _config.expand(_config.find(domain, name))
    if not behaves(domain, raw):
        return None
    if domain == "beacon":
        parts = _beacon_behavior(name, progress)
        return {"show": "parts", "parts": parts} if parts else None
    obj = _config.load(domain, name, example=True)
    if domain == "constellation":
        parts = _symbols(obj, progress)
    elif domain in ("pulse", "scramble", "frame"):
        parts = {"pulse": _pulse_behavior, "scramble": _scramble_behavior, "frame": _frame_behavior}[domain](obj, raw, progress)
    elif getattr(obj, "decoder", None) is not None and getattr(obj.encoder, "generator", None) is not None and not raw.get("feedback") and raw.get("base") != "block":
        parts = _conv_behavior(obj, progress)
    else:
        parts = _behavior(obj, progress)
    return {"show": "parts", "parts": parts} if parts else None
