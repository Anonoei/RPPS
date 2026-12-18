"""Copies of units sent apart in one stream (time diversity), combined back

    code = rp.code.Diversity(unit=7, step=2, copies=[0, 5], weight=4)    # each character, and again 5 places later
    code = rp.code.Diversity(unit=49, step=3, copies=[0, 1, 2])          # each word three times over: a majority

The stream is units of `unit` bits. Item m is sent at units `m*step + c` for each c of `copies` (their remainders mod
`step` differ, so no two items share a place); `step` units go out per item.

Decoding gives one unit per item, starting at the first place given (`rpps.sync.Align` with a {"same": ...} or
{"majority": ...} check finds it). The copies' LLRs are added (hard bits count as +-1) and decided bit by bit, so an
odd number of hard copies is a majority vote. With `weight`, units have that many ones: a copy that has them is taken
as it is (of several, the one the sum agrees with most: no word is made up while one arrived), else the combined
decision when it has them, else the item is marked failed (given as the combined decision). The
status of an item is the bits in which its copies differ from what was decided (summed), -1 failed. An item waits for
its last copy; a flush decides what is left from the copies that arrived.

Encoding puts each unit at its places, `fill` in places no item takes (a unit's bits as a string, or {"0": ..., "1":
...} by the place mod step), after `lead` groups of fill alone (a phasing preamble). Places a later item may still
fill wait; a flush sends up to the last copy.
"""
from types import SimpleNamespace

import numpy as np

from .. import _strings
from ..base.rpps import FLUSH, STREAM
from ..errors import ConfigError
from .coding import Coding
from .types.code_type import CodeType, as_llr

_s = _strings.of(__name__)

class _diversity(CodeType):
    soft = True

    def __init__(self, log, unit, step, copies, weight=None, fill=None, lead=0):
        unit, step, copies = int(unit), int(step), [int(c) for c in copies]
        if unit < 1 or step < 1 or not copies or min(copies) < 0:
            raise ConfigError(_s.diversity_unit_and_step_are_positive())
        if len({c % step for c in copies}) != len(copies):
            raise ConfigError(_s.diversity_copies_must_have_different_remainders(copies=copies, step=step))
        super().__init__(log, "diversity", 1, step)
        self.num, self.den = 1, step
        self.width, self.step_, self.copies, self.lead = unit, step, copies, int(lead)
        self.weight = None if weight is None else int(weight)
        self.fill = np.zeros((step, unit), bool)
        if fill is not None:
            table = fill if isinstance(fill, dict) else {str(i): fill for i in range(step)}
            for k, v in table.items():
                if len(v) != unit or set(v) - {"0", "1"} or not 0 <= int(k) < step:
                    raise ConfigError(_s.diversity_fill_is_characters_of(unit=unit, step=step))
                self.fill[int(k)] = [c == "1" for c in v]

    @staticmethod
    def new_stream():
        return SimpleNamespace(held=None, base=0, item=0)

    def _decode(self, bits, state=None, final=True):
        """state (`new_stream()`) goes on from the last call; final: the stream ends here"""
        st = self.new_stream() if state is None else state
        L = as_llr(bits).reshape(-1)
        if st.held is not None:
            L = np.concatenate((st.held, L))
        U = L[:len(L)//self.width*self.width].reshape(-1, self.width)
        have = st.base + len(U) # units so far
        first, last = min(self.copies), max(self.copies)
        stop = (have - 1 - last)//self.step_ + 1 if not final else (have - 1 - first)//self.step_ + 1
        n = max(stop - st.item, 0)
        out = np.zeros((n, self.width), bool)
        errors = np.zeros(n, int)
        if n:
            at = (st.item + np.arange(n))[:, None]*self.step_ + np.asarray(self.copies)[None, :] - st.base
            there = at < len(U)
            V = np.where(there[:, :, None], U[np.minimum(at, len(U) - 1)], 0.0) # [item, copy, bit]
            total = V.sum(axis=1)
            tie = total == 0
            total[tie] = V[:, 0][tie] # (a tie: as the first copy)
            out = total < 0
            hard = V < 0
            good = None
            if self.weight is not None:
                valid = there & (hard.sum(axis=2) == self.weight)
                fit = np.where(valid, (np.where(hard, -1.0, 1.0)*total[:, None, :]).sum(axis=2), -np.inf)
                own = valid.any(axis=1) # a copy that is a word: the one the sum agrees with most
                out[own] = hard[own, np.argmax(fit[own], axis=1)]
                good = own | (out.sum(axis=1) == self.weight)
            errors = np.count_nonzero((hard != out[:, None, :]) & there[:, :, None], axis=(1, 2))
            if self.weight is not None:
                errors[~good] = -1
        st.item += n
        keep = min(max(st.item*self.step_ + first - st.base, 0), len(U))
        st.held = L[keep*self.width:].copy()
        st.base += keep
        return out.reshape(-1), errors

    def encode(self, bits, state=None, final=True):
        st = self.new_stream() if state is None else state
        d = np.asarray(bits).astype(bool).reshape(-1)
        if len(d) % self.width:
            raise ValueError(_s.bits_not_whole_units_of(len_d=len(d), width=self.width))
        d = d.reshape(-1, self.width)
        if st.held is None: # Places from st.base on, already holding copies or fill
            st.held = np.zeros((0, self.width), bool)
        first, last = min(self.copies), max(self.copies)
        lead = self.lead
        end = (lead + st.item + len(d))*self.step_ + last # one past what can be written
        size = max(end - st.base, len(st.held))
        buf = self.fill[(st.base + np.arange(size)) % self.step_]
        buf[:len(st.held)] = st.held
        for c in self.copies:
            buf[(lead + st.item + np.arange(len(d)))*self.step_ + c - st.base] = d
        st.item += len(d)
        if final: # Up to the last copy written
            n = (lead + st.item - 1)*self.step_ + last + 1 - st.base if st.item else 0
        else: # What no later item can still write
            n = (lead + st.item)*self.step_ + first - st.base
        n = max(min(n, size), 0)
        out, st.held = buf[:n], buf[n:].copy()
        st.base += n
        return out.reshape(-1)

class Diversity(Coding):
    """Units sent more than once at fixed offsets (see module): `bits / code` combines the copies"""
    SCOPE = STREAM # Items wait for their later copies
    name = "Diversity"
    folder = "diversity"
    CONTROLS = {}

    def __init__(self, unit, step, copies, weight=None, fill=None, lead=0):
        from .. import _config
        from ..logger import Logger
        code = _diversity(Logger().Child("Coding", _config.LOG_CODING), unit, step, copies, weight, fill, lead)
        super().__init__(code, code)

    def __str__(self):
        c = self.encoder
        return f"Diversity({c.width}, {c.step_}, {c.copies})"

    def _block(self, enc):
        return self.encoder.width

    def pos_rate(self, decode):
        return 1/self.encoder.step_ if decode else float(self.encoder.step_)

    def _process(self, coder, x, ctx, enc):
        key = (self, enc, "copies")
        final = bool(ctx.get(FLUSH))
        st = SimpleNamespace(**vars(ctx[key])) if key in ctx else coder.new_stream()
        if enc:
            y, errs = coder.encode(x, state=st, final=final), None
        else:
            y, errs = coder.decode(x, state=st, final=final, status=True)
        if final:
            ctx.pop(key, None)
        else:
            ctx[key] = st
        return y, errs
