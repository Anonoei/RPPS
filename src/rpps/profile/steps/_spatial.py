"""Multi-antenna steps: the ports' channel estimators and detectors (rpps.sync), space-time codes, layer mapping and joint
demapping (rpps.symbol). A step of single-channel operators says "per_channel": true to run on each channel
(rpps.base.rpps.PerChannel)"""
from ... import _config
from ...errors import ConfigError
from ...base.rpps import PerChannel
from ...base.types import Rep
from ._core import STAGE, register_step, _need, _given
from ._transform import constellation, _pair

def _port_maps(spec, where):
    """The resource maps of the transmit ports: one definition with a "port" parameter, loaded for each of "ports" (the
    step's own, else the map's argument "ports", which a header may set: "args.ports")"""
    from ... import symbol
    ref, args = _need(spec, "map", where), spec.get("args") or {}
    n = spec.get("ports", args.get("ports"))
    if n is None:
        raise ConfigError(f"{where}: needs \"ports\" (or the map's argument \"ports\")")
    return [symbol.load_map(ref, **args, port=p) for p in range(int(n))]

def _map_source(spec):
    ref = spec.get("map")
    return None if not isinstance(ref, str) else _config.find("ofdm", ref)

@register_step("sync", "ports", "args", _map_source)
def _ports(kind, spec, rep, ctx):
    """{"sync": "ports", "map": a resource map with a "port" parameter, "ports": 2 (or "args": {"ports": 2}), "args",
    "span", "snr", "block"}"""
    from ... import sync
    maps = _port_maps(spec, "sync ports")
    st = sync.PortEstimator(maps, name=spec.get("id", "ports"), **_given(spec, ("span", "snr", "neighbors", "block")))
    return [(STAGE, st)], [], rep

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

@register_step("symbol", "port_carriers", "args", _map_source)
def _port_carriers(kind, spec, rep, ctx):
    """{"symbol": "port_carriers", "map", "ports" (or "args": {"ports": 2}), "args"}: OFDM carriers of several antennas. Receiving, the data cells of
    each antenna (all the ports' maps have the same); transmitting, each port's layer on its own map's grid"""
    from ... import symbol
    maps = _port_maps(spec, "symbol port_carriers")
    return _pair(symbol.Carriers(maps[0]), PerChannel(*[symbol.Carriers(m) for m in maps]), Rep.SYMBOLS)
