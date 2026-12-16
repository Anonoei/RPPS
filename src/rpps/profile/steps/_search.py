"""The pattern search steps: `{"sync": "find_pattern"}` (a block per detection) and `{"sync": "track_code"}` (a spreading code)"""
from ...base.types import Rep
from ...errors import ConfigError
from ._core import STAGE, register_step, _need, _given, ARGS, BW, BURST_TX, declare_steps

def _patterns(spec, where):
    """The pattern a step names: "sequence" (a pattern definition) with "args"; "indices": {parameter: [values]}, the
    patterns of those values searched together, each detection's fields saying which"""
    from ... import sequence
    name, args = _need(spec, "sequence", where), dict(spec.get("args") or {})
    indices = spec.get("indices")
    def load(**more):
        p = sequence.load(name, **args, **more)
        if not isinstance(p, sequence.Pattern):
            raise ConfigError(f"{where}: sequence {name!r} is not a pattern")
        return p
    if not indices:
        return load(), load()
    if not isinstance(indices, dict) or len(indices) != 1 or not next(iter(indices.values())):
        raise ConfigError(f"{where}: indices is {{parameter: [values]}}")
    (key, values), = indices.items()
    return {f"{key}{v}": (load(**{key: v}), {key: v}) for v in values}, load(**{key: values[0]})

@register_step("sync", "find_pattern")
def _search(kind, spec, rep, ctx):
    """A pattern anywhere in time and frequency (rpps.sync.PatternSearch): {"sync": "find_pattern", "sequence": a pattern,
    "args", "indices", "freq": Hz or [low, high], "step", "drift", "drift_step", "pfa", "window_periods:window", "limit", "data",
    "length", "guard", "derotate", "normalize", "rep": "samples" | "symbols" (chips, for symbol keying)}. The steps after
    it are built anew for every detection (rpps.profile.burst); its fields drive controls. Transmitting
    (rpps.sync.SearchTx): each burst's data in the first pattern's frame; "gap_s", "ramp_s", "Fs" """
    from ... import sync
    where = "sync find_pattern"
    if rep is not None and rep != Rep.SAMPLES:
        raise ConfigError(f"{where}: searches samples, not {rep}")
    patterns, first = _patterns(spec, where)
    try:
        op = sync.PatternSearch(patterns, **_given(spec, ("freq", "step", "drift", "drift_step", "pfa", "window_periods:window", "limit",
                                                          "data", "length", "guard", "derotate", "normalize", "rep")),
                                name=spec.get("id", "find_pattern"))
        tx = sync.SearchTx(first, spec.get("Fs"), spec.get("gap_s", 0.0), spec.get("ramp_s", 0.0))
    except ValueError as e:
        raise ConfigError(f"{where}: {e}") from None
    return [(STAGE, op)], [(STAGE, tx)], Rep.SYMBOLS if op.rep == "symbols" else Rep.SAMPLES

@register_step("sync", "track_code")
def _follow(kind, spec, rep, ctx):
    """A continuous spreading code found and followed (rpps.sync.PatternTrack): {"sync": "track_code", "sequence", "args",
    "indices", "freq", "step", "pfa", "window", "spacing", "bw", "misses", "output": "prompt" | "samples", "samples",
    "sps", "carrier"}. Transmitting (rpps.sync.FollowTx): each prompt times a period of the (first) pattern's code,
    "pilot": {"sequence", "args", "overlay" (a sequence), "sps", "turn", "mode", "level_db" (its power over the channel's)} a component with no data sent beside it
    (rpps.sync.Pilot)"""
    from ... import sync
    where = "sync track_code"
    if rep is not None and rep != Rep.SAMPLES:
        raise ConfigError(f"{where}: follows samples, not {rep}")
    patterns, first = _patterns(spec, where)
    try:
        op = sync.PatternTrack(patterns, **_given(spec, ("freq", "step", "pfa", "window_periods:window", "spacing", "bw", "misses",
                                                         "output", "samples", "sps", "carrier")),
                               name=spec.get("id", "track_code"))
    except ValueError as e:
        raise ConfigError(f"{where}: {e}") from None
    tx = [] if spec.get("output", "prompt") != "prompt" else [(STAGE, sync.FollowTx(first, spec.get("id", "track_code"),
                                                                                       _pilot(spec.get("pilot"), where)))]
    return [(STAGE, op)], tx, Rep.SAMPLES

def _pilot(spec, where):
    if spec is None:
        return None
    from ... import sequence, sync
    bad = set(spec) - {"sequence", "args", "overlay", "sps", "turn", "mode", "level_db", "comment"}
    if bad or "sequence" not in spec or "sps" not in spec:
        raise ConfigError(f"{where}: pilot is {{\"sequence\", \"args\", \"sps\", \"overlay\", \"turn\", \"mode\", \"level_db\"}}, "
                          f"not {spec!r}")
    s = sequence.load(spec["sequence"], **(spec.get("args") or {}))
    code = s.chips[0] if hasattr(s, "chips") else s.symbols # (chips, or complex symbols: a quadrature pair)
    overlay = None if spec.get("overlay") is None else sequence.load(spec["overlay"]).chips[0]
    try:
        return sync.Pilot(code, spec["sps"], overlay, spec.get("turn", 0.0), spec.get("mode", "add"),
                         10**(float(spec.get("level_db", 0.0))/20)) # (its power over the channel's)
    except ValueError as e:
        raise ConfigError(f"{where}: {e}") from None

# ---- the keys these steps take (rpps._config.Key), checked when a profile loads

_PATTERN = {"sequence": "str! the pattern definition", "args": ARGS, "indices": "dict {param: [values]} searched together",
    "freq": "float|list offset, or [low, high] [Hz]", "step": "float frequency step [Hz]", "pfa": "float false alarms",
    "window_periods": "int periods integrated"}

declare_steps("sync",
    find_pattern={**_PATTERN, "drift": "float|list frequency drift [Hz/s]", "drift_step": "float", "limit": "int detections",
    "data": "bool|int data follows", "length": "int the block's length", "guard": "float after it",
    "derotate": "bool take off offset and drift", "normalize": "bool scale", "rep": "str{samples,symbols} given",
    **BURST_TX},
    track_code={**_PATTERN, "spacing": "float correlator spacing", "bw": BW, "misses": "int before it searches again",
    "output": "str{prompt,samples} given", "samples": "int", "sps": "int samples a chip", "carrier": "any carrier loop",
    "pilot": "dict transmit: a component with no data beside it"})
