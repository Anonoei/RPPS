"""Permutations by rule, for interleaver definitions: what a standard gives as an algorithm rather than a list

A definition writes one where a list would go, `{"kind": ..., "n": N, ...}`, as a block interleaver's "perm" (its "map"
says the direction) or its per-block "shift" (`rpps.code.types.interleave`). Every generator gives a permutation of
0..n-1:

    lfsr          addresses from a maximum length shift register of `bits` - 1 cells and a top bit that toggles every
                  step, the addresses of n or more skipped (a pseudo-random cell or frequency interleaver). "taps": the
                  register bits whose XOR enters at its top as it shifts down, a list, or {"<bits>": list} by width;
                  "bits": address width (default: the smallest that holds n); "zeros": leading all-zero register states (2);
                  "init": the register after them (1); "toggle": the toggling top bit (true; false: the register has `bits`
                  cells); "wires": register bit j goes to address bit wires[j] (a bit permutation after the register)
    congruential  p(0) = 0, p(i) = (a p(i-1) + c) mod m, applied again while the value is n or more. "m": the modulus
                  (default: the smallest power of two that holds n); "c": default m/4 - 1. "keep": [low, high]: instead, the
                  values of the sequence over 0..m-1 within low..high (both included), less those in "holes", in the order
                  they come, each as its place among the n values kept (a frequency interleaver over a carrier set with a
                  gap in it)
    bit_reversed  a counter of "bits" bits (default: the smallest that holds n) read backwards, values of n or more skipped
    polynomial    p(i) = (c0 + c1 i + c2 i^2 + ...) mod n, "coeffs": [c0, c1, ...] (a QPP is [0, f1, f2])
    twist         rows x cols items written column by column, column c starting "twist"[c] rows down (a number t: column c
                  starts c*t down), read row by row: item i of the output is item p(i) of the input. Rows twisted and
                  read by columns is its inverse ("map": "to")
    concat        "parts": permutations (or lists) one after another, each over its own stretch (a part of n = 0 is empty);
                  "count": that many stretches, the parts taken in turn from part "first" (0) round and round (a frame's
                  symbols alternating between two interleavers)
    inverse       "of": a permutation, inverted: p(of(i)) = i (a symbol interleaver that writes where it reads on every
                  other block: concat of it and its inverse)

`permutation(spec)` makes one from a spec or a list.
"""
import numpy as np

def _bits_of(n):
    return max(1, int(n - 1).bit_length())

def lfsr(n, taps, bits=None, zeros=2, init=1, toggle=True, wires=None):
    bits = _bits_of(n) if bits is None else int(bits)
    if isinstance(taps, dict):
        if str(bits) not in taps:
            raise ValueError(f"lfsr: no taps for {bits} address bits (have {sorted(taps)})")
        taps = taps[str(bits)]
    width = bits - 1 if toggle else bits
    if width < 1 or any(not 0 <= int(t) < width for t in taps):
        raise ValueError(f"lfsr: taps {list(taps)} of a register of {width} bits")
    if wires is not None and sorted(wires) != list(range(width)):
        raise ValueError(f"lfsr: wires is a permutation of the register's {width} bits")
    out, r = [], 0
    for i in range(1 << bits):
        if i < zeros:
            r = 0
        elif i == zeros:
            r = int(init)
        else:
            f = 0
            for t in taps:
                f ^= (r >> int(t)) & 1
            r = (r >> 1) | (f << (width - 1))
        a = r if wires is None else sum(((r >> j) & 1) << int(w) for j, w in enumerate(wires))
        if toggle:
            a |= (i & 1) << (bits - 1)
        if a < n:
            out.append(a)
    return np.array(out, dtype=np.int64)

def congruential(n, a, c=None, m=None, keep=None, holes=()):
    if keep is not None:
        return _congruential_kept(n, a, c, m, keep, holes)
    if holes:
        raise ValueError("congruential: `holes` are left out of `keep`'s range")
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    m = 1 << _bits_of(n) if m is None else int(m)
    c = m//4 - 1 if c is None else int(c)
    if m < n:
        raise ValueError(f"congruential: the modulus {m} is under n = {n}")
    out = np.zeros(n, dtype=np.int64)
    x = 0
    for i in range(1, n):
        for _ in range(m):
            x = (a*x + c) % m
            if x < n:
                break
        else:
            raise ValueError(f"congruential: a = {a}, c = {c}, m = {m} never come back under {n}")
        out[i] = x
    return out

def _congruential_kept(n, a, c, m, keep, holes):
    low, high = int(keep[0]), int(keep[1])
    values = np.setdiff1d(np.arange(low, high + 1), np.asarray(holes, dtype=np.int64))
    if len(values) != n:
        raise ValueError(f"congruential: {len(values)} values in {low}..{high} less the holes, not n = {n}")
    m = 1 << _bits_of(high + 1) if m is None else int(m)
    c = m//4 - 1 if c is None else int(c)
    x, seq = 0, []
    for _ in range(m):
        seq.append(x)
        x = (a*x + c) % m
    seq = np.array(seq, dtype=np.int64)
    got = seq[np.isin(seq, values)]
    if len(got) != n:
        raise ValueError(f"congruential: a = {a}, c = {c}, m = {m} give {len(got)} of the {n} values kept")
    return np.searchsorted(values, got)

def inverse(of, n=None):
    p = permutation(of)
    if n is not None and int(n) != len(p):
        raise ValueError(f"inverse: n = {n} for a permutation of {len(p)}")
    return np.argsort(p)

def bit_reversed(n, bits=None):
    bits = _bits_of(n) if bits is None else int(bits)
    k = np.arange(1 << bits, dtype=np.int64)
    r = np.zeros_like(k)
    for j in range(bits):
        r |= ((k >> j) & 1) << (bits - 1 - j)
    return r[r < n]

def polynomial(n, coeffs):
    i = np.arange(n, dtype=np.int64)
    p = np.zeros(n, dtype=np.int64)
    for c in reversed(list(coeffs)): # Horner, reduced at each step: nothing overflows
        p = (p*i + int(c)) % n
    return p

def twist(rows, cols, twist=0, n=None):
    rows, cols = int(rows), int(cols)
    if n is not None and int(n) != rows*cols:
        raise ValueError(f"twist: n = {n} is not rows x cols = {rows*cols}")
    t = np.arange(cols)*int(twist) if np.isscalar(twist) else np.asarray(twist, dtype=np.int64)
    if len(t) != cols:
        raise ValueError(f"twist: one start per column ({cols}), not {len(t)}")
    j = np.arange(rows*cols, dtype=np.int64)
    r, c = j//cols, j % cols
    return c*rows + (r - t[c]) % rows

def concat(parts, count=None, first=0, n=None):
    made = [permutation(p) for p in parts]
    if count is not None:
        if count < 0 or (count and not made):
            raise ValueError(f"concat: a count of 0 or more of the parts, not {count}")
        made = [made[(int(first) + j) % len(made)] for j in range(int(count))]
    elif first:
        raise ValueError("concat: `first` is the part a `count` begins with")
    out, at = [], 0
    for q in made:
        out.append(q + at)
        at += len(q)
    if n is not None and int(n) != at:
        raise ValueError(f"concat: n = {n} for parts of {at}")
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)

GENERATORS = {"lfsr": lfsr, "congruential": congruential, "bit_reversed": bit_reversed, "polynomial": polynomial,
              "twist": twist, "concat": concat, "inverse": inverse}

def permutation(spec):
    """The permutation (int64 array) a spec gives: a list as it is, or {"kind": ..., ...} (the module docstring);
    ValueError when it is not a permutation of 0..n-1"""
    if isinstance(spec, dict):
        args = {k: v for k, v in spec.items() if k not in ("kind", "comment")}
        make = GENERATORS.get(spec.get("kind"))
        if make is None:
            raise ValueError(f"permutation kind {spec.get('kind')!r}: one of {sorted(GENERATORS)}")
        try:
            p = make(**args)
        except TypeError as e:
            raise ValueError(f"permutation {spec['kind']}: {e}") from None
        n = args.get("n", len(p))
    else:
        p = np.asarray(spec, dtype=np.int64).reshape(-1)
        n = len(p)
    if len(p) != n or not np.array_equal(np.sort(p), np.arange(len(p))):
        raise ValueError(f"Not a permutation of 0..{n-1} (repeated or missing positions)")
    return p
