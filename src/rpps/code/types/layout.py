"""Which of a block code's bits are sent, where they go in the word sent and what is done to them on the way: keys of any
block definition

    "append": check bits after the codeword (before everything below), each the XOR of the codeword bits it lists (indices
              into the codeword and the bits appended before it): P25's NID bit 64 is [[14, 15]]. Checked after the
              inner decode: a mismatch is one more error, a failure past the code's `t`
    "extend": an overall parity bit, of every bit before it (an extended code); a code with matrices (linear, cyclic,
              expr) builds it into them, any other gets it appended here
    "shorten": message bits fixed to 0 and not sent: a count s (the first s message bits), {"head": s} (the same),
              {"tail": s} (the last s message bits) or a list of message bit indices ({"each": ..., "n": N}). k and n drop by that many. The code's message bits must be codeword bits
              (systematic: an LDPC code's "systematic" positions, else the first k, which is checked). The decoder is
              given them as known (a strong LLR); a word decoded with one of them 1 is a failure
    "puncture": codeword positions not sent (codeword order, appended bits included; negative counts from the end): a
              list, {"each": "i + 2048", "n": 512}, or a count from one end, {"tail": 400} (the last 400 bits) or
              {"head": 400}. The decoder is given them as erasures (LLR 0), hard input
              included, so it should be a soft one (a hard decoder takes them as 0s, which count against its t). The
              errors of a punctured code's word are the sent bits that differ from the codeword decoded
    "repeat": codeword positions sent once more (a list, or {"each": ...}; a position listed twice is sent twice more;
              negative counts from the end), after the others, in the order listed. The decoder adds the copies' LLRs
              (hard bits: a majority, the first copy deciding a tie); the errors of such a word are the sent bits that
              differ from the codeword decided
    "layout": where each bit sent (codeword order: the code's own, message first for linear, cyclic, bch, rs..., the
              shortened and punctured ones taken out, the repeated ones after) goes in the word sent, as a list (or
              {"each": ..., "n": N}), or {"message": [...], "parity": [...]} with "rest" for one of them (the positions
              the other leaves, in order)
    "send":   instead of "puncture", "repeat" and "layout": the codeword position of each bit sent, in the order sent (a
              list or {"each": ..., "n": N}). A position it does not list is punctured, one listed again is repeated: a
              rate matching a standard writes as the word's order. Or {"of": a permutation by rule
              (rpps.code.types.permutation), "keep": a, "every": b}: its order, of which only the first a of every b are
              sent (a bit interleaver, then the end of every block dropped)
    "xor":    a fixed pattern on the sent word (a coset: inverted or masked parity), a number of n bits (first sent bit
              most significant) or a list of bits
    "pad":    a count of 0 bits sent after the word (and its pattern), which the decoder drops unread: a word filled up to
              a size the frame wants

On encode: the shortened zeros put in, the code, the appended bits, the bits not sent taken out, the repeated ones added,
the layout, the pattern, the padding; on decode the same undone in reverse, on bits or LLRs alike. A code type that gives a key a meaning of its own keeps it
(`own_keys`): "puncture" of rs counts symbols, "shorten" of cyclic is a count taken by the code itself. rs is shortened
by its "n" and "k". Every other key counts bits, of a Reed-Solomon codeword too (symbols first sent first, each most
significant bit first), and the arranged code's `num` and `den` are bits.
"""
import numpy as np

from .code_type import CodeType
from .ldpc import ldpc
from .permutation import permutation
from .rs import rs

KNOWN = 1e3 # The LLR of a bit the receiver knows (a shortened 0)

# What describes the inner code's own codeword (its matrices and checks): not the word as sent
OF_THE_CODEWORD = ("syndrome", "check", "checks", "generator", "H", "G", "M", "dense")

def layout_perm(spec, n):
    """`to` map of a layout spec: codeword bit j goes to sent position perm[j], for an n-bit word"""
    if isinstance(spec, dict):
        if set(spec) - {"message", "parity", "comment"} or not {"message", "parity"} <= set(spec):
            raise ValueError(f"layout {spec}: give \"message\" and \"parity\" (one of them may be \"rest\")")
        msg, par = spec["message"], spec["parity"]
        if msg == "rest" and par == "rest":
            raise ValueError("layout: only one of message / parity can be \"rest\"")
        given = [int(p) for p in (par if msg == "rest" else msg)]
        rest = [p for p in range(n) if p not in set(given)]
        perm = rest + given if msg == "rest" else given + ([int(p) for p in par] if par != "rest" else rest)
    else:
        perm = [int(p) for p in spec]
    perm = np.asarray(perm, dtype=np.int64)
    if len(perm) != n or not np.array_equal(np.sort(perm), np.arange(n)):
        raise ValueError(f"layout: not a placement of the {n} codeword bits on {n} positions (repeated, missing or out of range)")
    return perm

def xor_mask(spec, n):
    from ...sequence.word import word_bits
    m = word_bits(spec, n) if not isinstance(spec, (list, tuple)) else np.asarray(spec).astype(bool)
    if len(m) != n:
        raise ValueError(f"xor: {len(m)} bits for a {n}-bit word")
    return m

def _from_end(key, spec, n):
    """The positions 0..n-1 a {"head": c} or {"tail": c} spec names (the first or the last c), or None for any other"""
    if not isinstance(spec, dict) or not set(spec) & {"head", "tail"}:
        return None
    if set(spec) - {"head", "tail", "comment"} or len(set(spec) & {"head", "tail"}) != 1:
        raise ValueError(f"{key}: give one of \"head\" and \"tail\" (a count), not {sorted(spec)}")
    side = "head" if "head" in spec else "tail"
    c = spec[side]
    if not isinstance(c, (int, np.integer)) or isinstance(c, bool) or not 0 <= c <= n:
        raise ValueError(f"{key}: {side} is a count of 0..{n} bits, not {c!r}")
    return np.arange(c, dtype=np.int64) if side == "head" else np.arange(n - c, n, dtype=np.int64)

def punctured_positions(spec, n):
    """The sorted codeword positions of a "puncture" list for an n-bit word (negative from the end)"""
    ends = _from_end("puncture", spec, n)
    if ends is not None:
        return ends
    p = [int(v) for v in ([] if spec is None else spec)]
    if any(not -n <= v < n for v in p):
        raise ValueError(f"puncture: positions of the {n}-bit codeword ({-n}..{n - 1})")
    out = np.array(sorted(v % n for v in p), dtype=np.int64)
    if len(np.unique(out)) != len(out):
        raise ValueError("puncture: a position is listed twice")
    return out

def repeated_positions(spec, n):
    """The codeword positions of a "repeat" list for an n-bit word, in the order listed (negative from the end)"""
    p = [int(v) for v in ([] if spec is None else spec)]
    if any(not -n <= v < n for v in p):
        raise ValueError(f"repeat: positions of the {n}-bit codeword ({-n}..{n - 1})")
    return np.array([v % n for v in p], dtype=np.int64)

def sent_order(spec):
    """The codeword positions a "send" key lists, in the order sent"""
    if not isinstance(spec, dict):
        return np.array([int(v) for v in spec], dtype=np.int64)
    if set(spec) - {"of", "keep", "every", "comment"} or "of" not in spec or ("keep" in spec) != ("every" in spec):
        raise ValueError(f"send {sorted(spec)}: a list, or {{\"of\": a permutation, \"keep\": a, \"every\": b}}")
    order = permutation(spec["of"])
    if "every" in spec:
        keep, every = int(spec["keep"]), int(spec["every"])
        if not 0 < keep <= every:
            raise ValueError(f"send: keep {keep} of every {every}")
        order = order[np.arange(len(order)) % every < keep]
    return order

def shortened_bits(spec, k):
    """The sorted message bit indices of a "shorten" key (a count: the first that many) for a k-bit message"""
    if spec is None:
        return np.zeros(0, dtype=np.int64)
    ends = _from_end("shorten", spec, k)
    if ends is not None:
        if len(ends) >= k:
            raise ValueError(f"shorten: {len(ends)} of {k} message bits")
        return ends
    if isinstance(spec, (int, np.integer)):
        if not 0 <= spec < k:
            raise ValueError(f"shorten: {spec} of {k} message bits")
        return np.arange(spec, dtype=np.int64)
    out = np.array(sorted(int(v) for v in spec), dtype=np.int64)
    if len(out) >= k or (len(out) and (out[0] < 0 or out[-1] >= k)) or len(np.unique(out)) != len(out):
        raise ValueError(f"shorten: distinct message bits 0..{k - 1}, not all of them")
    return out

def message_positions(code):
    """The codeword position of each message bit of a systematic block code: an LDPC code's own, else the first k
    (checked by encoding random messages)"""
    if isinstance(code, rs):
        raise ValueError("shorten: a Reed-Solomon code is shortened in symbols, by its \"n\" and \"k\"")
    if isinstance(code, ldpc) and len(code.info) == code.num:
        return np.asarray(code.info, dtype=np.int64)
    k, n = code.num, code.den
    u = np.random.default_rng(0).integers(0, 2, (16, k)).astype(bool)
    c = np.asarray(code.encode(u.reshape(-1))).astype(bool)
    if len(c) != 16*n or not np.array_equal(c.reshape(16, n)[:, :k], u):
        raise ValueError(f"shorten: {type(code).__name__} does not send its message as the first {k} bits of its codeword, "
                         "so a message bit cannot be left out")
    return np.arange(k, dtype=np.int64)

class arranged(CodeType):
    """A block code with check bits appended (`append`, `extend`), bits not sent (`shorten`, `puncture`), bits sent again
    (`repeat`), all placed (`layout`), masked (`xor`) and padded (`pad`) as sent. `inner`: the code (its encoder), `dec`: what decodes it (default: the code
    itself). `num` and `den` are the message bits and the bits sent (whatever the inner code counts). Decode status is
    the decoder's, plus each appended bit that disagrees with the decision; a code punctured or repeated counts the sent
    bits that differ from the codeword decided"""
    def __init__(self, log, inner, layout=None, xor=None, extend=False, dec=None, append=None, puncture=None, shorten=None, pad=0,
                 repeat=None, send=None):
        eqs = [np.asarray(e, dtype=np.int64) for e in (append or [])]
        n0, k0 = inner.den*inner.unit, inner.num*inner.unit # In bits
        for j, e in enumerate(eqs):
            if len(e) == 0 or e.min() < 0 or e.max() >= n0 + j:
                raise ValueError(f"append {j}: codeword bits 0..{n0 + j - 1}, not {e.tolist()}")
        if extend: # Overall parity: of every bit before it
            eqs.append(np.arange(n0 + len(eqs)))
        full = n0 + len(eqs)
        punct = punctured_positions(puncture, full)
        short = shortened_bits(shorten, k0)
        known = np.sort(message_positions(inner)[short]) if len(short) else short
        if len(np.intersect1d(punct, known)):
            raise ValueError("puncture: a shortened bit is not sent already")
        if send is None:
            kept = np.setdiff1d(np.arange(full), np.concatenate((punct, known)))
            again = repeated_positions(repeat, full)
            if not np.isin(again, kept).all():
                raise ValueError("repeat: only bits that are sent (not punctured or shortened ones)")
            word = np.concatenate((kept, again)) # Codeword bit of each bit sent, in codeword order
        else:
            if puncture is not None or repeat is not None or layout is not None:
                raise ValueError("send: it says which bits are sent and where, so no \"puncture\", \"repeat\" or \"layout\"")
            word = sent_order(send)
            if len(word) and (word.min() < 0 or word.max() >= full):
                raise ValueError(f"send: positions of the {full}-bit codeword (0..{full - 1})")
            if np.isin(word, known).any():
                raise ValueError("send: a shortened bit is not sent")
            punct = np.setdiff1d(np.arange(full), np.concatenate((word, known)))
            again = np.delete(word, np.unique(word, return_index=True)[1])
        n = len(word)
        if not n:
            raise ValueError("puncture: nothing is sent")
        value = 0
        if isinstance(pad, dict): # (ones: {"bits": 8, "value": 1}, GSM's stealing flags on a control channel)
            if set(pad) - {"bits", "value", "comment"} or pad.get("value", 0) not in (0, 1):
                raise ValueError(f"pad: a count of bits, or {{\"bits\": n, \"value\": 0 or 1}}, not {pad}")
            pad, value = pad.get("bits", 0), pad.get("value", 0)
        if int(pad) < 0:
            raise ValueError(f"pad: a count of bits, not {pad}")
        super().__init__(log, getattr(inner, "name", None), k0 - len(short), n + int(pad))
        self.pad, self.pad_value = int(pad), bool(value)
        self.inner, self.eqs = inner, eqs
        self.dec = inner if dec is None else dec
        self.soft = getattr(self.dec, "soft", False)
        self.t = getattr(self.dec, "t", None)
        if self.t is None:
            self.t = getattr(inner, "t", None)
        self.full = full                       # Bits of the codeword with the appended ones
        self.punctured, self.known = punct, known # Codeword positions not sent: erased, and known to be 0
        self.repeated = again                  # Codeword positions sent once more
        self.shortened = short                 # Message bits fixed to 0
        self.message = np.setdiff1d(np.arange(k0), short) # The inner message bits that carry the message
        if layout is None:
            self.index = word                  # Codeword bit of each bit sent
        else:
            self.index = np.empty(n, dtype=np.int64)
            self.index[layout_perm(layout, n)] = word
        self.mask = None if xor is None else xor_mask(xor, n)

    def with_decoder(self, dec):
        """The same arrangement decoded by `dec` (a decoder built from `inner`)"""
        import copy
        out = copy.copy(self)
        out.dec, out.soft = dec, getattr(dec, "soft", False)
        out.t = getattr(dec, "t", None) if getattr(dec, "t", None) is not None else self.t
        return out

    def __getattr__(self, k):
        """The inner code's attributes, but for its matrices and checks (`inner` has them): they do not fit the sent word"""
        if k in OF_THE_CODEWORD:
            raise AttributeError(f"{k}: of the codeword before it was arranged, see .inner")
        return getattr(self.__dict__["inner"], k) if "inner" in self.__dict__ else object.__getattribute__(self, k)

    def _appended(self, c):
        for e in self.eqs:
            c = np.concatenate((c, np.bitwise_xor.reduce(c[:, e], axis=1)[:, None]), axis=1)
        return c

    def _codewords(self, u):
        """Whole codewords (W, full) of inner messages"""
        c = np.asarray(self.inner.encode(u)).astype(bool).reshape(-1, self.inner.den*self.inner.unit)
        return self._appended(c)

    def encode(self, bits):
        if len(self.shortened):
            b = np.asarray(bits).astype(bool).reshape(-1)
            b = np.concatenate((b, np.zeros((-len(b)) % self.num, dtype=bool))).reshape(-1, self.num)
            u = np.zeros((len(b), self.inner.num*self.inner.unit), dtype=bool)
            u[:, self.message] = b
            if not len(u):
                return np.zeros(0, dtype=bool)
            bits = u.reshape(-1)
        out = self._codewords(bits)[:, self.index]
        if self.mask is not None:
            out = out ^ self.mask
        if self.pad:
            out = np.concatenate((out, np.full((len(out), self.pad), self.pad_value)), axis=1)
        return out.reshape(-1)

    def encode_batch(self, bits):
        """Messages (W, num) to words (W, den)"""
        bits = np.asarray(bits)
        return self.encode(bits.reshape(-1)).reshape(len(bits), -1) # (a row: one or more whole words)

    def decode_batch(self, words, soft=None, status=False):
        """Words (W, den) to messages (W, num); status=True: with the errors per word"""
        words = np.asarray(words)
        u, errs = self.decode(words.reshape(-1), soft=soft, status=True)
        u = np.asarray(u).reshape(len(words), -1)
        return (u, errs) if status else u

    def _decode(self, x, soft=None, **kw):
        x = np.asarray(x)
        soft = x.dtype.kind == "f" if soft is None else soft
        w = x[:len(x)//self.den*self.den].reshape(-1, self.den)
        if not len(w):
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=int)
        w = w[:, :len(self.index)] # (without the padding)
        if self.mask is not None:
            w = np.where(self.mask, -w, w) if soft else w.astype(bool) ^ self.mask
        sent = w
        # Hard bits become LLRs for a soft decoder where only those can say what is missing
        if not soft and self.soft and (len(self.punctured) or len(self.known) or len(self.repeated)):
            w, soft = 2.0*(1.0 - 2.0*w.astype(np.float64)), True
        whole = np.zeros((len(w), self.full), dtype=np.float64 if soft else w.dtype)
        if not len(self.repeated):
            whole[:, self.index] = w
        elif soft:
            np.add.at(whole, (slice(None), self.index), w)
        else: # A hard decoder: each bit's majority, the first copy sent deciding a tie
            votes = np.zeros((len(w), self.full))
            np.add.at(votes, (slice(None), self.index), 1.0 - 2.0*w.astype(np.float64))
            at, first = np.unique(self.index, return_index=True)
            votes[:, at] += 0.5*(1.0 - 2.0*w[:, first].astype(np.float64))
            whole = (votes < 0).astype(w.dtype)
        if soft:
            whole[:, self.known] = KNOWN
        n0 = self.inner.den*self.inner.unit
        inner = np.ascontiguousarray(whole[:, :n0]).reshape(-1)
        decided = None
        # An LDPC decoder gives the codewords it chose: no need to encode its message again
        if len(self.punctured) and not self.eqs and type(self.dec)._decode is ldpc._decode:
            _, decided, ok = self.dec.decode_words(inner, soft, **kw)
            u = decided[:, self.dec.info]
            errs = np.where(ok, 0, -1)
        else:
            u, errs = self.dec.decode(inner, status=True, **kw)
        u = np.asarray(u).reshape(len(w), -1)
        out = (u if not len(self.shortened) else u[:, self.message]).reshape(-1)
        if errs is None:
            return out, None
        errs = np.asarray(errs).copy()
        ok = errs >= 0
        differing = len(self.punctured) or len(self.repeated) # (the decoder's own count is not of the bits sent)
        if differing or self.eqs:
            if decided is None:
                decided = self._codewords(u.astype(bool).reshape(-1))
            if differing: # Of the bits sent, those the codeword decided differs from
                got = sent < 0 if sent.dtype.kind == "f" else sent.astype(bool)
                errs[ok] = np.count_nonzero(got != decided[:, self.index], axis=1)[ok]
            else:
                add = self.index[self.index >= n0] # The appended bits sent
                got = whole[:, add] < 0 if soft else whole[:, add].astype(bool)
                errs[ok] += np.count_nonzero(decided[:, add] != got, axis=1)[ok]
            if self.eqs and self.t is not None:
                errs[errs > self.t] = -1 # past what the code corrects, counting the check bits: a miscorrection
        if len(self.shortened):
            errs[u[:, self.shortened].astype(bool).any(axis=1)] = -1 # A known 0 decided 1: not the word sent
        return out, errs
