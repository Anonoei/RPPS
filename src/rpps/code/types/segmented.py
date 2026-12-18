"""One payload over several codewords of a block code, each shortened, punctured and repeated to fit: segmented rate
matching, where what is sent follows from the payload's length

    {"type": "segmented", "code": "block/ldpc/dvbs2_16200_1_2",     the mother code (or {"name": .., "args": {..}})
     "words": 3,                      codewords the payload takes
     "length": 900,                   payload bits: shared in order, as the shortening below leaves them
     "coded": 12000,                  bits sent in all (default: neither punctured nor repeated)
     "shorten": [...],                message bits of the mother code in the order they are given up (fixed to 0, not sent)
     "puncture": [...],               codeword positions in the order they are left out
     "repeat": [...]}                 codeword positions in the order they are sent once more, round and round

With k message and n codeword bits in the mother code, `words`*k - `length` bits are shortened, and the difference
between `coded` and what is left (`words`*n less those) is punctured (fewer sent) or repeated (more). Each of the three
amounts is spread evenly over the words, the first ones taking one more of what does not divide (so those carry a
payload bit less). A word shortens the first of "shorten" it needs, punctures the first of
"puncture" (shortened bits passed over) and repeats along "repeat" (shortened and punctured bits passed over, again from the start when it runs out). The words are sent one after another,
each as `rpps.code.types.layout` arranges it: what is left of the codeword in codeword order, then the repeated bits.

The orders are the standard's, written as lists ({"each": .., "n": ..}), and `length`, `coded` and `words` are
expressions over the definition's parameters, which a header sets ("args.<key>", `rpps.profile.control`). A chain of codes
(an outer BCH, an inner LDPC) is one such definition each, with the same shortening order. The decode status is one per
payload: the words' corrected bits together, -1 where any of them failed.
"""
import numpy as np

from ... import _strings
from .code_type import CodeType, register
from .layout import arranged, message_positions

_s = _strings.of(__name__)

def _shares(total, words):
    """`total` spread over `words`, the first taking one more of what does not divide"""
    return [total//words + (i < total % words) for i in range(words)]

@register("segmented")
class segmented(CodeType):
    """A payload over several shortened, punctured and repeated codewords (see the module). `inner`: the mother code's
    encoder, `dec`: what decodes it"""
    own_keys = ("shorten", "puncture", "repeat") # Orders to take from, not what every word leaves out

    @classmethod
    def from_config(cls, log, obj):
        from ..serial import load
        for k in ("code", "words", "length"):
            if k not in obj:
                raise ValueError(_s.segmented_needs(k=k))
        ref, args = obj["code"], {}
        if isinstance(ref, dict):
            ref, args = ref["name"], ref.get("args") or {}
        mother = load(ref, **args)
        if getattr(mother, "folder", None) != "block":
            raise ValueError(_s.segmented_is_not_a_block_code(ref=ref))
        return cls(log, mother.encoder, mother.decoder,
                   **{k: obj[k] for k in ("words", "length", "coded", "shorten", "puncture", "repeat") if k in obj})

    def __init__(self, log, inner, dec=None, words=1, length=None, coded=None, shorten=None, puncture=None, repeat=None):
        dec = inner if dec is None else dec
        k, n = inner.num*inner.unit, inner.den*inner.unit
        words, length = int(words), int(length)
        if words < 1 or not 0 < length <= words*k:
            raise ValueError(_s.segmented_payload_bits_in_words_of(length=length, words=words, k=k))
        cut = _shares(words*k - length, words)
        order = lambda spec, top, what: self._order(spec, top, what)
        shorten = order(shorten, k, "shorten")
        puncture, repeat = order(puncture, n, "puncture"), order(repeat, n, "repeat")
        if cut[0] >= k:
            raise ValueError(_s.segmented_payload_bits_leave_a_word(length=length, words=words))
        if cut[0] > len(shorten):
            raise ValueError(_s.segmented_bits_to_shorten_the_shorten(cut=cut[0], len_shorten=len(shorten)))
        left = words*n - sum(cut)
        coded = left if coded is None else int(coded)
        more = _shares(abs(coded - left), words)
        positions = message_positions(inner) if cut[0] else None
        made, self.words = {}, []
        for i, s in enumerate(cut):
            gone = shorten[:s]
            known = set(positions[gone].tolist()) if s else set()
            punct, again = [], []
            if coded < left:
                punct = [p for p in puncture if p not in known][:more[i]]
                if len(punct) < more[i]:
                    raise ValueError(_s.segmented_bits_to_puncture_the_puncture(more_i=more[i], len_punct=len(punct)))
            elif more[i]:
                usable = [p for p in repeat if p not in known]
                if not usable:
                    raise ValueError(_s.segmented_bits_to_repeat_the_repeat(more_i=more[i]))
                again = (usable*(more[i]//len(usable) + 1))[:more[i]]
            key = (s, len(punct), len(again)) # (the orders are the same for every word: the counts say it all)
            if key not in made:
                made[key] = arranged(log, inner, dec=dec, shorten=gone or None, puncture=punct or None,
                                     repeat=again or None)
            self.words.append(made[key])
        super().__init__(log, getattr(inner, "name", None), length, sum(w.den for w in self.words))
        assert self.den == coded
        self.soft = getattr(dec, "soft", False)
        self.inner, self.dec = inner, dec
        # Where each word's message and sent bits are in a frame, the words of one arrangement together
        at_u = np.concatenate(([0], np.cumsum([w.num for w in self.words])))
        at_c = np.concatenate(([0], np.cumsum([w.den for w in self.words])))
        self._groups = []
        for w in made.values():
            mine = [i for i, x in enumerate(self.words) if x is w]
            self._groups.append((w, np.array(mine), np.stack([np.arange(at_u[i], at_u[i + 1]) for i in mine]),
                                 np.stack([np.arange(at_c[i], at_c[i + 1]) for i in mine])))

    @staticmethod
    def _order(spec, top, what):
        out = [int(v) for v in ([] if spec is None else spec)]
        if any(not 0 <= v < top for v in out) or len(set(out)) != len(out):
            raise ValueError(_s.segmented_is_an_order_of_distinct(what=what, top=top - 1))
        return out

    def encode(self, bits):
        b = np.asarray(bits).astype(bool).reshape(-1)
        b = np.concatenate((b, np.zeros((-len(b)) % self.num, dtype=bool))).reshape(-1, self.num)
        out = np.zeros((len(b), self.den), dtype=bool)
        if len(b):
            for code, _, u, c in self._groups:
                out[:, c] = np.asarray(code.encode(b[:, u].reshape(-1))).reshape(len(b), *c.shape)
        return out.reshape(-1)

    def encode_batch(self, bits):
        bits = np.asarray(bits)
        return self.encode(bits.reshape(-1)).reshape(len(bits), -1) # (a row: one or more whole words)

    def decode_batch(self, words, soft=None, status=False):
        words = np.asarray(words)
        u, errs = self.decode(words.reshape(-1), soft=soft, status=True)
        u = np.asarray(u).reshape(len(words), -1)
        return (u, errs) if status else u

    def _decode(self, x, soft=None, **kw):
        x = np.asarray(x)
        soft = x.dtype.kind == "f" if soft is None else soft
        w = x[:len(x)//self.den*self.den].reshape(-1, self.den)
        F = len(w)
        if not F:
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=int)
        out = np.zeros((F, self.num), dtype=bool)
        errs = np.zeros((F, len(self.words)), dtype=int)
        known = True
        for code, mine, u, c in self._groups:
            got, e = code.decode(w[:, c].reshape(-1), soft=soft, status=True, **kw)
            out[:, u] = np.asarray(got).reshape(F, *u.shape)
            if e is None:
                known = False
            else:
                errs[:, mine] = np.asarray(e).reshape(F, len(mine))
        total = np.where((errs < 0).any(axis=1), -1, errs.sum(axis=1)) if known else None
        return out.reshape(-1), total
