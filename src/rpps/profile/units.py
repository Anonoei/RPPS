"""Steps whose output is a run of fixed-size frames, cut into messages ("message" of a step, rpps.profile.message)

The runner owns one MessageUnits; a parallel runner's region reads the same sizes and fields from it.
"""
import numpy as np

from .. import _config
from ..base.rpps import failed_of
from ..errors import ConfigError
from ..link.fields import Schema, Short


class MessageUnits:
    """The message steps of a runner: {slot index: the step's "message" spec}, and what each holds of a frame that a
    block cut"""
    def __init__(self, specs=None):
        self._specs = dict(specs or {})
        self._held = {}
        self._schemas = {} # A message step's field schema, by slot

    def __contains__(self, index):
        return index in self._specs

    def __iter__(self):
        """The message steps' slot indices"""
        return iter(self._specs)

    def spec(self, index):
        return self._specs[index]

    def reset(self):
        """Drop what was held of cut frames"""
        self._held = {}

    @staticmethod
    def size(slot, spec):
        """A message step's frame size: "bits", a number, or {"calc": ...} over the step's own settings and the
        parameters controls set on it; None while they don't say"""
        n = spec["bits"]
        if isinstance(n, dict):
            known = {**{k: v for k, v in dict.items(slot.step.spec) if isinstance(v, (int, float))}, **slot.params}
            try:
                n = _config.evaluate(n["calc"], known, f"{slot.step.id} message")
            except (ConfigError, TypeError, ValueError, ArithmeticError):
                return None
        n = int(n)
        return n if n > 0 else None

    def fields(self, slot, spec, bits):
        """What a message step's "fields" (a schema: rpps.link.fields) read of one frame; {} where they don't fit"""
        if slot.index not in self._schemas:
            self._schemas[slot.index] = Schema(spec.get("fields", ()), "msb", f"{slot.step.id} message")
        try:
            return self._schemas[slot.index].parse(bits)[0]
        except (Short, ValueError, ConfigError):
            return {}

    def cut(self, slot, out, emit):
        """A message step's output, cut into its frames: each one given to emit(slot, kind, fields, bits, ok, at, check)
        from where it starts (a frame cut by a block waits for the rest; a gap in the positions starts over)"""
        spec, u = self._specs[slot.index], self._held.get(slot.index)
        n = self.size(slot, spec)
        if n is None:
            self._held.pop(slot.index, None)
            return
        y = np.asarray(out.data)
        y = (y < 0) if y.dtype.kind == "f" else y.astype(bool)
        f = failed_of(out)
        f = np.zeros(len(y), bool) if f is None else np.asarray(f, bool)
        known = failed_of(out) is not None
        if u is None or u[0] + len(u[1]) != out.meta.pos or u[4] != n: # (a new size: what the old one held is cut short)
            u = [out.meta.pos, y[:0], f[:0], known, n]
        u = [u[0], np.concatenate((u[1], y)), np.concatenate((u[2], f)), u[3] or known, n]
        while len(u[1]) >= n:
            bits, bad = u[1][:n], u[2][:n]
            fields = self.fields(slot, spec, bits)
            at = slot.map.back(u[0]) # Where it starts, in the slot's input
            # crc_ok: the failed mask's verdict; none at all after a checking decoder ("check": an RS) is all good
            chk = spec.get("check")
            emit(slot, spec.get("kind"), fields, bits, (not bad.any()) if u[3] or chk else None, at,
                          chk if isinstance(chk, str) else None)
            u = [u[0] + n, u[1][n:], u[2][n:], u[3], n]
        self._held[slot.index] = u
