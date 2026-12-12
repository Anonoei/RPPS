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
    row_multiply  a counter whose low log2(T) bits, T = len("table"), pick a row j and whose upper "bits" bits m give the
                  address bitrev(j) 2^bits + ((m + 1) table[j] mod 2^bits), values of n or more skipped (a table-driven,
                  bit-reversed, pruned turbo interleaver). "table": T odd multipliers; "bits": default the fewest that
                  reach n
    rotated       "of": a permutation of n, taken `count` times, each over its own stretch, copy j shifted cyclically by
                  s = "shift"[j % period]: (of[i] + s) mod n ("shift": a list or a permutation; "period": default its
                  length). A cell interleaver that shifts one permutation from block to block
    inverse       "of": a permutation, inverted: p(of(i)) = i (a symbol interleaver that writes where it reads on every
                  other block: concat of it and its inverse)
    compose       "parts": permutations of one length applied in turn, each reading what the one before gave ("map":
                  "from"): x[p0][p1]. A dithered relative prime interleaver is a `concat` of the dither with a "count",
                  a `polynomial`, and a dither again

Rule-driven matrices and random ones (item i of the output is item p(i) of the input):

    prime_matrix  a rectangular matrix written by rows and read by columns, each row's columns permuted by a power of a
                  primitive root of a prime p (the turbo interleaver of TS 25.212 4.2.3.2.3). "rows": [[largest n, rows], ...]
                  (the first whose n is large enough; null: any), "primes": [[p, primitive root], ...], "fixed": [{"from": a,
                  "to": b, "p": p}] (an n in a..b uses p and p columns), "patterns": [{"n": [[a, b], ...] or absent for
                  the rest, "rows": R or absent, "T": [...]}, ...] (the first to match picks the inter-row order). The
                  smallest p with n <= rows (p + 1), the columns p - 1, p or p + 1 as n fits; n of the matrix's size or
                  less is padded and pruned
    triangular    n = m (m + 1)/2 items written row by row into rows of 1, 2 ... m items ("decreasing": m ... 1) and read
                  column by column
    s_random      a pseudo-random permutation where items closer than "spread" (default sqrt(n/2) rounded down) apart
                  stay at least that far apart, drawn from "seed" (numpy's default generator): the seed is the table

Matrices written one way and read another (item i of the output is item p(i) of the input):

    zigzag        rail fence: the input is written along a zigzag over "rails" rails (2 or more) and read rail by rail;
                  "offset": where in the zigzag's cycle of 2 (rails - 1) the first item is (0: the first rail, going on)
    diagonal      a helical scan: "rows" x "cols" written by rows and read along diagonals, the k-th from row k of the
                  first column, "step" rows (1) down at each column, wrapping
    stepped       item j of the input is loaded at row j "load_step" mod "rows", the columns filled in turn; fetched a
                  row down each time and "fetch_step" columns back, each pass over the rows starting a column further
                  (MIL-STD-188-110B 5.3.2.3.4-5: 40 rows, 9, 17)

Algebraic constructions:

    arp           almost regular: p(i) = ("p" i + "shifts"[i mod Q]) mod n, Q = len(shifts) dividing n
    welch_costas  p(i) = ("root"^i mod (n + 1)) - 1, n + 1 prime and "root" a primitive element of it
    takeshita_costello
                  n a power of two, "k" odd: the cycle c(m) = k m (m + 1)/2 mod n; the table takes c(m) to c(m + 1),
                  then is shifted cyclically left by "h" (0)

`permutation(spec)` makes one from a spec or a list.
"""
import functools
import math

import numpy as np

def _bits_of(n):
    return max(1, int(n - 1).bit_length())

@functools.lru_cache(maxsize=64)
def _addresses(bits, width, taps, zeros, init, toggle, wires):
    """Every address of an `lfsr` register, before any is skipped (a long one is asked for at several lengths)"""
    out, r = np.zeros(1 << bits, dtype=np.int64), 0
    for i in range(1 << bits):
        if i < zeros:
            r = 0
        elif i == zeros:
            r = init
        else:
            f = 0
            for t in taps:
                f ^= (r >> t) & 1
            r = (r >> 1) | (f << (width - 1))
        a = r if wires is None else sum(((r >> j) & 1) << w for j, w in enumerate(wires))
        if toggle:
            a |= (i & 1) << (bits - 1)
        out[i] = a
    out.flags.writeable = False
    return out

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
    a = _addresses(bits, width, tuple(int(t) for t in taps), int(zeros), int(init), bool(toggle),
                   None if wires is None else tuple(int(w) for w in wires))
    return a[a < n]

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

def rotated(of, shift, count, period=None, n=None):
    p, shift = permutation(of), permutation(shift) if isinstance(shift, dict) else np.asarray(shift, dtype=np.int64)
    count = int(count)
    period = len(shift) if period is None else int(period)
    if count < 0 or not 1 <= period <= len(shift):
        raise ValueError(f"rotated: a count of 0 or more and a period within the {len(shift)} shifts, not {count}, {period}")
    s = shift[np.arange(count) % period]
    out = ((p[None, :] + s[:, None]) % max(len(p), 1) + np.arange(count)[:, None]*len(p)).reshape(-1)
    if n is not None and int(n) != len(out):
        raise ValueError(f"rotated: n = {n} for {len(out)}")
    return out

def bit_reversed(n, bits=None):
    bits = _bits_of(n) if bits is None else int(bits)
    k = np.arange(1 << bits, dtype=np.int64)
    r = np.zeros_like(k)
    for j in range(bits):
        r |= ((k >> j) & 1) << (bits - 1 - j)
    return r[r < n]

def row_multiply(n, table, bits=None):
    table = np.asarray(table, dtype=np.int64)
    T = len(table)
    if T < 1 or T & (T - 1):
        raise ValueError(f"row_multiply: a table of a power of two entries, not {T}")
    row = T.bit_length() - 1
    bits = max(1, _bits_of(n) - row) if bits is None else int(bits)
    if n > T << bits:
        raise ValueError(f"row_multiply: {bits} bits a row reach {T << bits}, under n = {n}")
    c = np.arange(T << bits, dtype=np.int64)
    j, m = c & (T - 1), c >> row
    back = np.zeros_like(j)
    for i in range(row):
        back |= ((j >> i) & 1) << (row - 1 - i)
    a = (back << bits) | (((m + 1)*table[j]) & ((1 << bits) - 1))
    return a[a < n]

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

def zigzag(n, rails, offset=0):
    n, rails, offset = int(n), int(rails), int(offset)
    if rails < 2 or not 0 <= offset < 2*(rails - 1):
        raise ValueError(f"zigzag: 2 rails or more and an offset within the cycle of 2 (rails - 1), not {rails}, {offset}")
    turn = rails - 1
    rail = turn - np.abs((np.arange(n, dtype=np.int64) + offset) % (2*turn) - turn)
    return np.argsort(rail, kind="stable")

def _matrix(kind, rows, cols, n):
    rows, cols = int(rows), int(cols)
    if rows < 1 or cols < 1 or (n is not None and int(n) != rows*cols):
        raise ValueError(f"{kind}: rows x cols of 1 or more (and n their product), not {rows} x {cols}, n = {n}")
    return rows, cols

def diagonal(rows, cols, step=1, n=None):
    rows, cols = _matrix("diagonal", rows, cols, n)
    j = np.arange(rows*cols, dtype=np.int64)
    k, c = j//cols, j % cols
    return ((k + int(step)*c) % rows)*cols + c

def stepped(rows, cols, load_step, fetch_step, n=None):
    rows, cols = _matrix("stepped", rows, cols, n)
    j = np.arange(rows*cols, dtype=np.int64)
    at = np.full(rows*cols, -1, dtype=np.int64) # the input item each cell (column by column) holds
    at[(j//rows)*rows + (j*(int(load_step) % rows)) % rows] = j
    if (at < 0).any():
        raise ValueError(f"stepped: a load step of {load_step} does not reach all {rows} rows")
    r = j % rows
    return at[((j//rows - (int(fetch_step) % cols)*r) % cols)*rows + r]

def compose(parts, n=None):
    made = [permutation(p) for p in parts]
    if not made or len({len(q) for q in made}) > 1 or (n is not None and int(n) != len(made[0])):
        raise ValueError(f"compose: parts of one length (n = {n}), not {[len(q) for q in made]}")
    out = made[0]
    for q in made[1:]:
        out = out[q]
    return out

def arp(n, p, shifts):
    n, shifts = int(n), np.asarray(shifts, dtype=np.int64).reshape(-1)
    if not len(shifts) or n % len(shifts):
        raise ValueError(f"arp: a number of shifts that divides n = {n}, not {len(shifts)}")
    i = np.arange(n, dtype=np.int64)
    return (int(p)*i + shifts[i % len(shifts)]) % n

def welch_costas(n, root):
    n, root = int(n), int(root)
    if n < 1 or any((n + 1) % f == 0 for f in range(2, int((n + 1)**0.5) + 1)):
        raise ValueError(f"welch_costas: n + 1 is prime, not {n + 1}")
    out, x = np.zeros(n, dtype=np.int64), 1
    for i in range(n):
        out[i] = x - 1
        x = x*root % (n + 1)
    if len(np.unique(out)) != n or out.min() < 0:
        raise ValueError(f"welch_costas: {root} is not a primitive element modulo {n + 1}")
    return out

def takeshita_costello(n, k, h=0):
    n, k, h = int(n), int(k), int(h)
    if n < 2 or n & (n - 1) or not (0 < k < n and k & 1) or not 0 <= h < n:
        raise ValueError(f"takeshita_costello: n a power of two, k odd and under it, h from 0 under it, not {n}, {k}, {h}")
    m = np.arange(n, dtype=np.int64)
    c = (k*(m*(m + 1)//2)) % n
    table = np.empty(n, dtype=np.int64)
    table[c] = np.roll(c, -1)
    return np.roll(table, -h)

def cyclic(n, shift):
    n = int(n)
    if n < 1:
        raise ValueError("cyclic: n of 1 or more")
    return (np.arange(n, dtype=np.int64) + int(shift)) % n

def rowcol(length, cols, col_perm=None, fill="front", row_perm=None):
    from .interleave import rowcol as make
    return make(int(length), int(cols), col_perm, fill, row_perm)

def _primes_over(lo, count):
    out, c = [], lo
    while len(out) < count:
        c += 1
        if c > 1 and all(c % f for f in range(2, int(c**0.5) + 1)):
            out.append(c)
    return out

def prime_matrix(n, rows, primes, patterns, fixed=()):
    n = int(n)
    R = next((int(r) for top, r in rows if top is None or n <= top), None)
    if R is None:
        raise ValueError(f"prime_matrix: no rows for n = {n}")
    root = {int(p): int(v) for p, v in primes}
    pick = next((f for f in fixed if f["from"] <= n <= f["to"]), None)
    if pick is not None:
        p = int(pick["p"])
        C = p
    else:
        p = next((q for q in sorted(root) if n <= R*(q + 1)), None)
        if p is None:
            raise ValueError(f"prime_matrix: n = {n} is larger than the primes allow")
        C = p - 1 if n <= R*(p - 1) else p if n <= R*p else p + 1
    s = [1]
    for j in range(1, p - 1):
        s.append(s[-1]*root[p] % p)
    q = [1]
    while len(q) < R:
        c = q[-1] + 1
        while c <= 6 or math.gcd(c, p - 1) != 1 or any(c % f == 0 for f in range(2, int(c**0.5) + 1)):
            c += 1
        q.append(c)
    patt = next(x for x in patterns if ("n" not in x or any(a <= n <= b for a, b in x["n"])) and ("rows" not in x or x["rows"] == R))
    T = patt["T"]
    if sorted(T) != list(range(R)):
        raise ValueError(f"prime_matrix: an inter-row pattern is a permutation of the {R} rows")
    r = [0]*R
    for i in range(R):
        r[T[i]] = q[i]
    U = []
    for i in range(R):
        u = [s[(j*r[i]) % (p - 1)] - (1 if C == p - 1 else 0) for j in range(p - 1)]
        if C == p:
            u.append(0)
        elif C == p + 1:
            u += [0, p]
        U.append(u)
    if C == p + 1 and n == R*C:
        U[R - 1][p], U[R - 1][0] = U[R - 1][0], U[R - 1][p]
    out = []
    for j in range(C):
        for i in range(R):
            k = T[i]*C + U[T[i]][j]
            if k < n:
                out.append(k)
    return np.asarray(out, dtype=np.int64)

def triangular(n, decreasing=False):
    n = int(n)
    m = (int(round((8*n + 1)**0.5)) - 1)//2
    if m*(m + 1)//2 != n:
        raise ValueError(f"triangular: n is a triangle number m (m + 1)/2, not {n}")
    lens = [m - r if decreasing else r + 1 for r in range(m)]
    start = np.concatenate(([0], np.cumsum(lens)))
    out = [start[r] + c for c in range(m) for r in range(m) if c < lens[r]]
    return np.asarray(out, dtype=np.int64)

def s_random(n, seed, spread=None):
    n = int(n)
    S = int(np.sqrt(n/2)) if spread is None else int(spread)
    if S < 1 or n < 2*S + 1:
        raise ValueError(f"s_random: a spread of 1 or more, and n over twice it, not {S} for n = {n}")
    rng = np.random.default_rng(int(seed))
    while True:
        left, out = list(rng.permutation(n)), []
        while left:
            for k, c in enumerate(left):
                if all(abs(c - out[j]) >= S for j in range(max(0, len(out) - S), len(out))):
                    out.append(left.pop(k))
                    break
            else:
                break
        if not left:
            return np.asarray(out, dtype=np.int64)

GENERATORS = {"prime_matrix": prime_matrix, "triangular": triangular, "s_random": s_random, "cyclic": cyclic, "rowcol": rowcol, "lfsr": lfsr, "congruential": congruential, "bit_reversed": bit_reversed, "polynomial": polynomial,
              "twist": twist, "concat": concat, "inverse": inverse,
              "rotated": rotated, "row_multiply": row_multiply, "zigzag": zigzag, "diagonal": diagonal, "stepped": stepped,
              "compose": compose, "arp": arp, "welch_costas": welch_costas, "takeshita_costello": takeshita_costello}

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
