"""Layer mapping: the symbols of one stream <-> the columns of several spatial layers

A definition (config/layers/<name>.json, `rp.symbol.load_layers("round_robin", layers=4)`):

    {"layers": 2,                  how many
     "group": 1,                   consecutive symbols that go to one layer together
     "pattern": [0, 1]}            the layer of each group in turn, repeating (default 0, 1, ...: round robin);
                                   every layer as often as the others
"""
import numpy as np

from .. import _config
from ..errors import ConfigError, StreamError
from ..base import Mod, dtype
from ..base.types import Category, Rep
from ..base.rpps import align_weighted
from .modulation import Modulation

class LayerMap:
    """Which layer each item of a stream goes to (module docstring). `period` items fill `rows` rows of the layers;
    `order[r, l]` is the stream index of layer l's item r of a period"""
    def __init__(self, layers, group=1, pattern=None, name="layers"):
        self.name, self.layers, self.group = name, int(layers), int(group)
        pattern = list(range(self.layers)) if pattern is None else [int(p) for p in pattern]
        count = [pattern.count(l) for l in range(self.layers)]
        if self.layers < 1 or self.group < 1 or len(set(count)) != 1 or not count[0] or sum(count) != len(pattern):
            raise ConfigError(f"{name}: layers and group are positive; the pattern names each layer 0..{layers}-1 equally often")
        self.pattern = tuple(pattern)
        self.period = len(pattern)*self.group
        self.rows = self.period//self.layers
        which = np.repeat(pattern, self.group)
        self.order = np.stack([np.flatnonzero(which == l) for l in range(self.layers)], axis=1)
        self._back = np.argsort(self.order.reshape(-1))

    def split(self, x):
        """A stream (n, ...) of whole periods -> (n/L, L, ...)"""
        x = x.reshape(-1, self.period, *x.shape[1:])
        return x[:, self.order].reshape(-1, self.layers, *x.shape[2:])

    def join(self, y):
        """(m, L, ...) of whole periods -> the stream (m L, ...)"""
        y = y.reshape(-1, self.period, *y.shape[2:])
        return y[:, self._back].reshape(-1, *y.shape[2:])

    def __repr__(self):
        return f"<LayerMap {self.name}: {self.layers} layers, groups of {self.group}, {list(self.pattern)}>"

# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_config.declare_definition("layers", {"layers": "int! spatial layers", "group": "int symbols a turn", "pattern": "list which layer takes each"})

DOMAIN = _config.register_domain("layers", {"layers": lambda name, obj: _load(name, obj)})

def _load(name, obj):
    if "layers" not in obj:
        raise ConfigError(f"layers {name}: needs 'layers'")
    return LayerMap(obj["layers"], obj.get("group", 1), obj.get("pattern"), name)

def load_layers(ref, **params):
    """A layer map: a definition's name (`load_layers("round_robin", layers=2)`, config/layers), a definition as a dict,
    or a `LayerMap` (given back)"""
    if isinstance(ref, LayerMap):
        return ref
    if isinstance(ref, dict):
        return _config.load_obj("layers", "inline", {"base": "layers", **ref}, params or None)
    return _config.load("layers", ref, params=params)

class Layers(Modulation):
    """Symbols (n,) <-> spatial layers (m, L)

        layers = symbols * rp.symbol.Layers("round_robin", layers=2)       # (n/2, 2)
        symbols = layers / rp.symbol.Layers("round_robin", layers=2)       # with the layers' weights, symbol by symbol

    code: a definition's name, its dict, or a `LayerMap`; params: the definition's. Works on whole periods of the map: a
    flush pads (encoding) the last one. One layer is a 1-D block"""
    name = "Layers"

    def __init__(self, code="round_robin", **params):
        super().__init__()
        self.map = load_layers(code, **params)

    def __str__(self):
        return f"Layers:{self.map.name} ({self.map.layers})"

    def takes(self, encode):
        return {Rep.SYMBOLS}

    def pos_rate(self, decode):
        return float(self.map.layers) if decode else 1/self.map.layers

    def encode(self, data):
        m = self.map
        ctx = dict(data.ctx)
        x = np.asarray(data.data)
        if x.ndim != 1:
            raise StreamError(f"{self} encodes one stream of symbols, not {x.shape}")
        x, w = align_weighted(ctx, (self, True), data, m.period, pad=True)
        y = m.split(x)
        res = data.derive(y[:, 0] if m.layers == 1 else y, Category.SYMBOL, dtype.SYMBOLS, Mod, ctx, rep=Rep.SYMBOLS)
        if w is not None:
            res.weights = m.split(w)[:, 0] if m.layers == 1 else m.split(w)
        return res

    def decode(self, data):
        m = self.map
        ctx = dict(data.ctx)
        x = np.asarray(data.data)
        if not (x.ndim == 2 and x.shape[1] == m.layers) and not (x.ndim == 1 and m.layers == 1):
            raise StreamError(f"{self} decodes a block (n, {m.layers}), not {x.shape}")
        x, w = align_weighted(ctx, (self, False), data, m.rows, pad=False, log=self.log)
        join = lambda a: m.join(a.reshape(len(a), m.layers))
        res = data.derive(join(x), Category.SYMBOL, dtype.SYMBOLS, Mod, ctx, rep=Rep.SYMBOLS)
        res.weights = None if w is None else join(w)
        return res
