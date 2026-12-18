"""Rate matching by a circular buffer: E bits read round a buffer of the coded word's bits

    {"base": "block", "type": "circular_buffer",
     "length": 44,                  bits of each of the coded word's streams
     "out": 132,                    E: bits sent
     "streams": 3,                  streams in the input (default 1)
     "input": "interleaved",        how they arrive: "interleaved" (one bit of each in turn, default) or "serial" (one
                                    stream after the other)
     "columns": 32,                 each stream's sub-block interleaver (default none): written by rows of `columns`,
                                    <NULL>s first, columns read in a stream's "orders", top to bottom
     "orders": [[0, 16, ...]],      each stream's column order (one: every stream's)
     "offsets": [0, 0, 1],          each stream's step past that position, in the written matrix read as one row
                                    (default 0)
     "collect": [[0], [1, 2]],      the buffer: the groups one after the other, a group's streams a bit of each in turn
                                    (default every stream alone, in order)
     "start": 130,                  k0: where reading starts (the redundancy version's)
     "size": 0,                     the soft buffer's bits (0 or none: all of it)
     "qm": 1,                       the bit interleaver after it groups by qm: f[i + j qm] = e[i E/qm + j]
     "known": {"streams": [0, 1], "count": 8}}   the first `count` bits of these streams are known zeros (filler):
                                    not sent, and given back by decode() as certain

<NULL> filler is skipped, and reading wraps round the buffer (repetition) or stops early (puncturing). encode() selects
the E bits of each word of `streams * length`. decode() takes E LLRs and gives the word's LLRs in the input layout,
repetitions added (positions never sent stay 0: erasures), ready for the decoder. The orders and `start` are the
signal's, written in its definition (`"derive"` works out rows and buffer sizes from the parameters).
"""
import numpy as np

from ... import _strings
from .code_type import CodeType, as_llr, register
from .layout import KNOWN

_s = _strings.of(__name__)


def select(buffer, start, count, size=None, qm=1):
    """The `count` entries read round `buffer` (its first `size`) from `start`, the negative ones (<NULL>) skipped, then
    interleaved in groups of `qm`"""
    ring = np.asarray(buffer, np.int64)
    if size:
        ring = ring[:int(size)]
    count, qm = int(count), int(qm)
    if count <= 0:
        return np.zeros(0, np.int64)
    ring = np.roll(ring, -(int(start) % len(ring))) if len(ring) else ring
    usable = ring[ring >= 0]
    if not len(usable):
        raise ValueError(_s.nothing_to_send_in_the_circular())
    out = usable[np.arange(count) % len(usable)]
    if qm > 1:
        if count % qm:
            raise ValueError(_s.bits_are_not_a_multiple_of(count=count, qm=qm))
        out = out.reshape(qm, count//qm).T.reshape(-1)
    return out


def sub_block(length, columns, order, offset=0):
    """Where each bit of a stream of `length` goes through its sub-block interleaver: the stream's indices in read order,
    -1 for <NULL>"""
    columns = int(columns)
    rows = -(-length//columns)
    total = rows*columns
    y = np.full(total, -1, np.int64)
    y[total - length:] = np.arange(length)
    order = np.arange(columns) if order is None else np.asarray(order, np.int64)
    if sorted(order.tolist()) != list(range(columns)):
        raise ValueError(_s.a_column_order_is_a_permutation(columns=columns - 1))
    k = np.arange(total)
    return y[(order[k//rows] + columns*(k % rows) + int(offset)) % total]


@register("circular_buffer")
class circular_buffer(CodeType):
    """Streams of a coded word to E bits through a circular buffer (see the module)"""
    soft = True

    @classmethod
    def from_config(cls, log, obj):
        return cls(log, **{k: obj[k] for k in ("length", "out", "streams", "input", "columns", "orders", "offsets",
                                               "collect", "start", "size", "qm", "known") if k in obj})

    def __init__(self, log, length, out, streams=1, input="interleaved", columns=None, orders=None, offsets=None,
                 collect=None, start=0, size=None, qm=1, known=None):
        D, E, S = int(length), int(out), int(streams)
        if input not in ("interleaved", "serial"):
            raise ValueError(_s.one_of(what="circular_buffer: input", choices=('interleaved', 'serial'), got=input))
        super().__init__(log, None, S*D, E)
        orders = [None]*S if orders is None else list(orders)*(S if len(orders) == 1 else 1)
        offsets = [0]*S if offsets is None else list(offsets)
        if len(orders) != S or len(offsets) != S:
            raise ValueError(_s.circular_buffer_orders_and_offsets_are(s=S))
        parts, self.certain = [], [] # (the input positions known to be zero)
        for s in range(S):
            p = np.arange(D) if columns is None else sub_block(D, columns, orders[s], offsets[s])
            at = p*S + s if input == "interleaved" else s*D + p
            if known and s in known["streams"]:
                p = np.where((p >= 0) & (p < int(known["count"])), -2, p)
                self.certain.extend(at[p == -2].tolist())
            parts.append(np.where(p >= 0, at, -1))
        groups = [[s] for s in range(S)] if collect is None else collect
        buffer = np.concatenate([np.stack([parts[s] for s in g], axis=1).reshape(-1) for g in groups])
        self.E = E
        self.index = select(buffer, start, E, size, qm) # The input bit each bit sent is

    def encode(self, bits):
        x = np.asarray(bits)
        n = self.num
        return np.concatenate([w[self.index] for w in x[:len(x)//n*n].reshape(-1, n)]) if len(x) >= n else x[:0]

    def batch_key(self, n):
        """Inputs of `n` soft bits that are each one word, of coders with the same key, decode in one `decode_batch`
        (None: not so)"""
        return ("circular_buffer", self.num, self.index.tobytes()) if n == self.E else None

    def decode_batch(self, words, soft=None, status=False):
        """Words (W, E) of LLRs -> (W, streams * length), each as decode() gives it"""
        llr = as_llr(words, soft)
        W, n = len(llr), self.num
        at = (self.index[None, :] + n*np.arange(W)[:, None]).reshape(-1)
        out = np.bincount(at, weights=llr.reshape(-1), minlength=n*W).reshape(W, n)
        out[:, self.certain] = KNOWN
        return (out, None) if status else out

    def _decode(self, values, soft=None):
        llr = as_llr(values, soft)
        out = []
        for w in llr[:len(llr)//self.E*self.E].reshape(-1, self.E):
            acc = np.zeros(self.num)
            np.add.at(acc, self.index, w)
            acc[self.certain] = KNOWN
            out.append(acc)
        return (np.concatenate(out) if out else np.zeros(0)), None
