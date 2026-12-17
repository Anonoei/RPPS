"""Multi-antenna steps: the ports' channel estimators and detectors (rpps.sync), space-time codes, layer mapping and joint
demapping (rpps.symbol). A step of single-channel operators says "per_channel": true to run on each channel
(rpps.base.rpps.PerChannel)"""
import numpy as np

from ... import _config
from ...errors import ConfigError
from ...base.rpps import PerChannel
from ...base.types import Category, Rep
from ._core import STAGE, DECODE, ENCODE, register_step, _need, _given, ARGS, MAP, declare_steps
from ._transform import constellation, _pair
from ... import _strings
_s = _strings.of(__name__)

def _port_maps(spec, where, count=None):
    """The resource maps of the transmit ports: one definition with a "port" parameter, loaded for each of "ports" (the
    step's own, else the map's argument "ports", which a header may set: "args.ports"). count: only the first so many"""
    from ... import symbol
    ref, args = _need(spec, "map", where), spec.get("args") or {}
    n = spec.get("ports", args.get("ports"))
    if n is None:
        raise ConfigError(_s.needs_ports_or_the_map_s(where=where))
    return [symbol.load_map(ref, **args, port=p) for p in range(int(n) if count is None else min(int(n), count))]

class _Ports(PerChannel):
    """The transmit ports' operators, made when first used: a receiver whose headers change the map builds the step again
    and again, and needs none of them"""
    def __init__(self, make):
        self._make, self._ops = make, None
        self.CATEGORY = Category.SYMBOL

    @property
    def ops(self):
        if self._ops is None:
            self._ops = tuple(self._make())
        return self._ops

    def encode(self, data):
        """One port is a plain stream in and out: its layer as rp.symbol.Layers gives it, or the (n, 1) of a one-port
        space-time code"""
        if len(self.ops) == 1 and (np.ndim(data.data) == 1 or np.shape(data.data)[1] == 1):
            if np.ndim(data.data) == 2:
                data = data.derive(np.asarray(data.data)[:, 0], data.CAT, data.DT, ctx=dict(data.ctx))
            return data * self.ops[0]
        return super().encode(data)

def _map_source(spec):
    ref = spec.get("map")
    return None if not isinstance(ref, str) else _config.find("ofdm", ref)

@register_step("sync", "ports", "args", _map_source)
def _ports(kind, spec, rep, ctx):
    """{"sync": "ports", "map": a resource map with a "port" parameter, "ports": 2 (or "args": {"ports": 2}), "args",
    "span_samples", "snr", "block"}"""
    from ... import sync
    maps = _port_maps(spec, "sync ports")
    st = sync.PortEstimator(maps, name=spec.get("id", "ports"), **_given(spec, ("span_samples:span", "snr", "neighbors", "block", "interpolate")))
    return [(STAGE, st)], [], rep

@register_step("sync", "port_subset", keys={"ports": "int! the first this many ports of the channel estimate"})
def _port_subset(kind, spec, rep, ctx):
    """{"sync": "port_subset", "ports": 2}: an estimate for more ports as one for the first few"""
    from ... import sync
    return [(STAGE, sync.PortSubset(_need(spec, "ports", "sync port_subset")))], [], rep

@register_step("sync", "port_training")
def _training(kind, spec, rep, ctx):
    """{"sync": "port_training", "layouts": [a layout per port], "data"}"""
    from ... import sync
    st = sync.PortTraining(_need(spec, "layouts", "sync port_training"), spec.get("data"), spec.get("id", "port_training"))
    return [(STAGE, st)], [], rep

@register_step("sync", "spatial")
def _spatial(kind, spec, rep, ctx):
    """{"sync": "spatial", "method": "mrc" | "zf" | "mmse", "noise"}"""
    from ... import sync
    return [(STAGE, sync.SpatialEqualizer(**_given(spec, ("method", "noise"))))], [], rep

@register_step("symbol", "spacetime")
def _spacetime(kind, spec, rep, ctx):
    """{"symbol": "spacetime", "name": "alamouti", "step": 1}"""
    from ... import symbol
    make = lambda: symbol.SpaceTime(_need(spec, "name", "symbol spacetime"), **_given(spec, ("step",)))
    return _pair(make(), make(), Rep.SYMBOLS)

@register_step("symbol", "layers", loads="args")
def _layers(kind, spec, rep, ctx):
    """{"symbol": "layers", "name": "round_robin", "args": {"layers": 2}}"""
    from ... import symbol
    make = lambda: symbol.Layers(spec.get("name", "round_robin"), **(spec.get("args") or {}))
    return _pair(make(), make(), Rep.SYMBOLS)

@register_step("symbol", "spatial_demap")
def _spatial_demap(kind, spec, rep, ctx):
    """{"symbol": "spatial_demap", "constellation": {"name" or "shape"}, "layers": 2, "noise"}"""
    from ... import symbol
    c = _need(spec, "constellation", "symbol spatial_demap")
    make = lambda: symbol.SpatialDemap(constellation(c), **_given(spec, ("layers", "noise")))
    return _pair(make(), make(), Rep.CHANNEL)

@register_step("symbol", "frame_order", "args", _map_source, keys={"map": "str|dict! the resource map whose `frame_rank` orders the cells",
                                                                  "args": "dict the map's params",
                                                                  "say": "list names of the map's params published with each frame"})
def _frame_order(kind, spec, rep, ctx):
    """{"symbol": "frame_order", "map": "lte/control", "args": {...}}: a frame's data cells in the map's `frame_rank` order,
    publishing how many there are; transmitting puts them back (rpps.symbol.FrameOrder)"""
    from ... import symbol
    from ...base.types import Rep as _Rep
    make = lambda: symbol.FrameOrder(_need(spec, "map", "symbol frame_order"), say=spec.get("say", ()), **(spec.get("args") or {}))
    return [(DECODE, make())], [(ENCODE, make())], _Rep.SYMBOLS

def port_carriers(spec):
    """{"symbol": "carriers", "map", "ports" (or "args": {"ports": 2}), "args"}: OFDM carriers of several antennas. Receiving,
    the data cells of each antenna (all the ports' maps have the same); transmitting, each port's layer on its own map's grid"""
    from ... import symbol
    first = _port_maps(spec, "symbol carriers", 1)[0]
    each = lambda: [symbol.Carriers(m) for m in _port_maps(spec, "symbol carriers")]
    return _pair(symbol.Carriers(first), _Ports(each), Rep.SYMBOLS)

# ---- the keys these steps take (rpps._config.Key), checked when a profile loads

declare_steps("symbol",
    spacetime={"name": "str! the space-time code", "step": "int symbols apart"},
    layers={"name": "str the layer mapping", "args": ARGS},
    spatial_demap={"constellation": "dict! {\"name\" or \"shape\"}", "layers": "int spatial layers",
    "noise": "float noise variance"})

declare_steps("sync",
    ports={**MAP, "ports": "int transmit ports", "span_samples": "list channel spread", "snr": "float [dB]",
    "neighbors": "int pilots a cell reads", "block": "int subframes",
    "interpolate": "bool the channel blends between windows of pilots (false: each window holds for its own symbols)"},
    port_training={"layouts": "list! a layout per port", "data": "int data symbols"},
    spatial={"method": "str{mrc,zf,mmse} the detector", "noise": "float noise variance"})
