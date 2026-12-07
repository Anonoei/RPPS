"""A sequence computed from others by an expression: the synchronization signals of LTE and NR

    {"type": "compose",
     "params": {"n_id1": {...}, "half": {...}},
     "values": {"n_id1": {"param": "n_id1"}, "half": {"param": "half"}},     the numbers the expression uses
     "parts": {"s": {"sequence": "lte_sss_s", "length": 31}},                 binary sequences as +1 (bit 0) / -1 (bit 1)
     "length": 62,
     "let": {"n": "arange(62)", "m0": "n_id1 % 31"},                          in order, each seeing the ones before it
     "symbols": "choose(n % 2 == 0, s[(n//2 + m0) % 31], 1)"}                  the sequence, over the same names

"imag": an expression added as the quadrature part (symbols + j imag): UMTS's scrambling code is two real sequences.

`n` (0..length-1) is always there. Expressions are those of every definition (rpps._config.evaluate) over numpy arrays:
a part indexes by an array, `choose(c, a, b)` picks item by item. The result is complex: `.symbols`, and `.fields`.
"""
import numpy as np

from .. import _config
from ..errors import ConfigError


class Composed:
    """A sequence of an expression: `symbols` (length, complex), `fields` (the values it was made with)"""
    def __init__(self, name, symbols, fields):
        self.name, self.symbols, self.fields = name, symbols, fields

    def __len__(self):
        return len(self.symbols)

    def __repr__(self):
        return f"<Composed {self.name}: {len(self.symbols)} symbols>"

    @staticmethod
    def load(name, obj):
        from . import load
        for k in ("length", "symbols"):
            if k not in obj:
                raise ConfigError(f"sequence {name}: a compose sequence needs {k!r}")
        n = int(obj["length"])
        env = {"n": np.arange(n), **{k: v for k, v in obj.get("values", {}).items()}}
        for k, spec in obj.get("parts", {}).items():
            part = load(spec["sequence"], **{a: b for a, b in spec.get("args", {}).items()})
            env[k] = 1 - 2*part.bits(int(spec.get("length", n))).astype(np.int8)
        for k, expr in obj.get("let", {}).items():
            env[k] = _config.evaluate(expr, env, f"sequence {name}: {k}")
        symbols = np.asarray(_config.evaluate(obj["symbols"], env, f"sequence {name}"), dtype=np.complex128)
        if "imag" in obj: # (the quadrature part's own expression: a definition has no imaginary constant)
            symbols = symbols + 1j*np.asarray(_config.evaluate(obj["imag"], env, f"sequence {name}: imag"), dtype=np.float64)
        if symbols.shape != (n,):
            raise ConfigError(f"sequence {name}: the expression gives {symbols.shape}, not {n} symbols")
        return Composed(name, symbols, {k: obj["values"][k] for k in obj.get("values", {})})
