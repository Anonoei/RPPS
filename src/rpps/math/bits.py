"""Bit manipulation; on hard bits (one a byte): the Hamming distance to a word at every position (`distance`, `find`)
and bit destuffing over many spans (`unstuff`), in C++ when rpps._native is built"""
import numpy as np


def entropy(bits):
    """Entropy of a bit stream [bits per bit]: H = -p0 log2 p0 - p1 log2 p1 (0 log 0 = 0)"""
    bits = np.asarray(bits)
    p = np.array([np.mean(bits == 0), np.mean(bits == 1)])
    p = p[p > 0]
    return float(-np.sum(p*np.log2(p)))

def reflect(v, width):
    """Reverse the order of the low `width` bits of an integer"""
    return int(format(v, f"0{width}b")[::-1], 2)

def to_base2(order):
    """Every `order`-bit pattern in counting order: (2^order, order) array of 0/1, most significant bit first"""
    return ((np.arange(2**order)[:, None] >> np.arange(order - 1, -1, -1)) & 1)

def to_base10(arr):
    """Rows of bits (most significant first) -> integers"""
    arr = np.asarray(arr)
    return np.dot(arr, 2**np.arange(arr.shape[1] - 1, -1, -1))

def hamming(a, b):
    """Hamming distance: the number of positions where bit arrays a and b differ"""
    return int(np.count_nonzero(np.asarray(a, dtype=bool) != np.asarray(b, dtype=bool)))

# ---- hard bits (one a byte, 0 or 1): the C++ kernels (rpps._native) when built, these loops their reference

def distance(bits, word):
    """The Hamming distance to `word` at every position of `bits` (len(bits) - len(word) + 1 of them, int): 0 where the
    word starts, len(word) where its inverse does. In C++ (a shift register and a popcount per 64 bits of the word);
    without the kernels, and as their reference, a window by window count (by correlation past 64 bits)"""
    from .. import _accel
    b = np.ascontiguousarray(bits, dtype=np.uint8)
    w = np.ascontiguousarray(word, dtype=np.uint8)
    if len(w) < 1 or len(b) < len(w):
        return np.zeros(0, np.int64)
    if _accel.native is not None and len(w) <= 32767: # (its counts are int16)
        return _accel.native.bit_distance(b, w).astype(np.int64)
    if len(w) > 64: # (the +-1 correlation is len(word) - 2 x the distance: exact in floats, and no window copied)
        c = np.correlate(2.0*(b & 1) - 1.0, 2.0*(w & 1) - 1.0, "valid")
        return ((len(w) - c)//2).astype(np.int64)
    win = np.lib.stride_tricks.sliding_window_view(b & 1, len(w))
    return np.count_nonzero(win != (w & 1)[None, :], axis=1).astype(np.int64)

def find(bits, word, errors=0):
    """Where `word` starts in `bits` with at most `errors` bits wrong"""
    return np.nonzero(distance(bits, word) <= errors)[0]

def marks(bits, word, errors=0):
    """(where `word` starts in `bits` with at most `errors` bits wrong, where its inverse does): `find` for both
    polarities in one pass"""
    from .. import _accel
    b = np.ascontiguousarray(bits, dtype=np.uint8)
    w = np.ascontiguousarray(word, dtype=np.uint8)
    if _accel.native is not None and 0 < len(w) <= 32767:
        return _accel.native.bit_marks(b, w, int(errors))
    d = distance(b, w)
    return np.flatnonzero(d <= errors), np.flatnonzero(d >= len(w) - errors)

def fir_byte_counts(bits, taps):
    """For each row of `taps` (delays; under 1: none), d = the bits through that GF(2) FIR (math.gf2.fir: a feedthrough
    descrambler) -> (counts (rows, 8, 256), ones (rows,)): counts[r, a, v] positions i = a mod 8 of d where the 8 bits
    from i read v (most significant first: every byte alignment, and every rotation of a repeated byte, such as HDLC's
    idle flags), and d's ones. In C++ for all rows at once; else, and as the reference, a row at a time"""
    from .. import _accel
    from .gf2 import fir
    b = np.ascontiguousarray(bits, dtype=np.uint8) & 1
    taps = np.ascontiguousarray(taps, dtype=np.int64)
    if _accel.native is not None and len(b) >= 8:
        return _accel.native.fir_byte_counts(b, taps)
    counts, ones = np.zeros((len(taps), 8, 256), np.uint32), np.zeros(len(taps), np.int64)
    place = 256*(np.arange(max(len(b) - 7, 0)) & 7)
    for r, row in enumerate(taps):
        d = fir(b, [int(t) for t in row if t > 0])
        counts[r] = np.bincount(_units(d, 8) + place, minlength=8*256).reshape(8, 256)
        ones[r] = d.sum()
    return counts, ones

def _units(bits, unit):
    """The value of the `unit` bits (most significant first) starting at each position of `bits`"""
    b = np.asarray(bits, dtype=np.uint8) & 1
    if len(b) < unit:
        return np.zeros(0, np.int64)
    count = len(b) - unit + 1
    v = b[:count].astype(np.int32 if unit < 31 else np.int64)
    for i in range(1, unit): # (a shift and an or over the whole array a bit of the unit: no product of windows)
        v <<= 1
        v |= b[i:i + count]
    return v

def periodic_scores(bits, span, unit, allowed, periods=None, polarity=True):
    """Periodic marker fit.

    The fraction of periods that start with an `allowed` unit, at every (polarity, bit offset, pattern position).
    span: bits a period; unit: bits a marker unit; allowed: [pattern position, unit value] booleans. Returns
    (2 or 1, span, len(allowed)); its first maximum is what rpps.sync.Align locks on"""
    allowed = np.asarray(allowed, dtype=bool)
    L = len(allowed)
    b = np.asarray(bits).astype(bool)
    n = (len(b) - span)//span if periods is None else int(periods)
    out = np.zeros((2 if polarity else 1, span, L))
    if n <= 0:
        return out
    v = _units(b[:n*span + unit - 1] if span >= unit else b, unit)
    heads = v[np.arange(n)[:, None]*span + np.arange(span)[None, :]] # [period, offset]: the unit starting each period
    # A pattern has few different rows (DVB-S: 0xB8 once, 0x47 seven times). Each is looked up once a head, and a
    # product with which periods want it from each first position counts the fits
    found = {} # a row's bytes -> its index (np.unique of rows costs more than the whole search)
    which = np.array([found.setdefault(r.tobytes(), len(found)) for r in allowed])
    rows = [allowed[np.argmax(which == u)] for u in range(len(found))]
    wants = which[(np.arange(L)[:, None] + np.arange(n)[None, :]) % L] # [first position, period]: its row
    use = [(wants == u).astype(np.float32) for u in range(len(rows))]
    top = (1 << unit) - 1
    for f, h in enumerate((heads, top - heads) if polarity else (heads,)): # (inverted bits: every unit's complement)
        fits = sum(use[u] @ rows[u][h].astype(np.float32) for u in range(len(rows))) # [first position, offset]
        out[f] = fits.T.astype(np.float64)/n
    return out

def unstuff(bits, starts, ends, stuff=5):
    """Bit destuffing (HDLC's: after `stuff` ones a 0 is dropped, `stuff` + 1 ones abort) of the spans [starts[i], ends[i])
    of `bits`, each span's bits then packed into bytes least significant bit first. Returns (status per span: 0 whole
    bytes, 1 aborted, 2 not a whole number of bytes; the bytes of each span, b"" where the status is not 0)"""
    from .. import _accel
    b = np.ascontiguousarray(bits, dtype=np.uint8)
    s = np.ascontiguousarray(starts, dtype=np.int64)
    e = np.ascontiguousarray(ends, dtype=np.int64)
    if _accel.native is not None:
        status, off, raw = _accel.native.bit_unstuff(b, s, e, int(stuff))
        raw = raw.tobytes()
        return status.astype(np.int64), [raw[off[i]:off[i + 1]] for i in range(len(s))]
    status, out = np.zeros(len(s), np.int64), []
    for i, (a, z) in enumerate(zip(s, e)):
        bits_out, ones, bad = [], 0, 0
        for bit in b[max(int(a), 0):min(int(z), len(b))] & 1:
            if ones == stuff:
                ones = 0
                if bit == 0:
                    continue # the stuffed zero
                bad = 1 # more than `stuff` ones inside a span: an abort
                break
            bits_out.append(bit)
            ones = ones + 1 if bit else 0
        if not bad and len(bits_out) % 8:
            bad = 2
        status[i] = bad
        out.append(np.packbits(np.array(bits_out, dtype=np.uint8), bitorder="little").tobytes() if not bad else b"")
    return status, out
