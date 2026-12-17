"""A sequence computed from others by an expression: the synchronization signals of LTE and NR

    {"type": "compose",
     "params": {"n_id1": {...}, "half": {...}},
     "values": {"n_id1": {"param": "n_id1"}, "half": {"param": "half"}},     the numbers the expression uses
     "parts": {"s": {"sequence": "lte_sss_s", "length": 31}},                 binary sequences as +1 (bit 0) / -1 (bit 1)
     "length": 62,
     "let": {"n": "arange(62)", "m0": "n_id1 % 31"},                          in order, each seeing the ones before it
     "symbols": "choose(n % 2 == 0, s[(n//2 + m0) % 31], 1)"}                  the sequence, over the same names

"bits" instead of "symbols": an expression whose result is bits (0 or 1), for words a frame counter runs through: `.bits(n, start)`
reads them cyclically.

"imag": an expression added as the quadrature part (symbols + j imag): UMTS's scrambling code is two real sequences.

`n` (0..length-1) is always there. Expressions are those of every definition (rpps._config.evaluate) over numpy arrays:
a part indexes by an array, `choose(c, a, b)` picks item by item. The result is complex: `.symbols`, and `.fields`.
"""
import numpy as np

from .. import _config
from ..errors import ConfigError
from .. import _strings
_s = _strings.of(__name__)


class ComposedBits:
    """A bit sequence of an expression: `bits(n, start)`, the `length` bits over and over"""
    def __init__(self, name, values):
        self.name, self._bits = name, values

    def __len__(self):
        return len(self._bits)

    def __repr__(self):
        return f"<ComposedBits {self.name}: {len(self._bits)} bits>"

    def bits(self, n, start=0):
        return self._bits[(start + np.arange(n)) % len(self._bits)].copy()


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
        for k in ("length",) if "bits" in obj else ("length", "symbols"):
            if k not in obj:
                raise ConfigError(_s.sequence_a_compose_sequence_needs(name=name, k=k))
        n = int(obj["length"])
        env = {"n": np.arange(n), **{k: v for k, v in obj.get("values", {}).items()}}
        for k, spec in obj.get("parts", {}).items():
            part = load(spec["sequence"], **{a: b for a, b in spec.get("args", {}).items()})
            bits = part.bits(int(spec.get("length", n))) if callable(part.bits) else part.bits # (a word: its own bits)
            env[k] = 1 - 2*np.asarray(bits).astype(np.int8)
        for k, expr in obj.get("let", {}).items():
            env[k] = _config.evaluate(expr, env, f"sequence {name}: {k}")
        if "bits" in obj:
            values = np.asarray(_config.evaluate(obj["bits"], env, f"sequence {name}"))
            if values.shape != (n,) or not np.isin(values, (0, 1)).all():
                raise ConfigError(_s.sequence_the_expression_gives_bits_each(name=name, n=n))
            return ComposedBits(name, values.astype(np.uint8))
        symbols = np.asarray(_config.evaluate(obj["symbols"], env, f"sequence {name}"), dtype=np.complex128)
        if "imag" in obj: # (the quadrature part's own expression: a definition has no imaginary constant)
            symbols = symbols + 1j*np.asarray(_config.evaluate(obj["imag"], env, f"sequence {name}: imag"), dtype=np.float64)
        if symbols.shape != (n,):
            raise ConfigError(_s.sequence_the_expression_gives_not_symbols(name=name, symbols_shape=symbols.shape, n=n))
        return Composed(name, symbols, {k: obj["values"][k] for k in obj.get("values", {})})
