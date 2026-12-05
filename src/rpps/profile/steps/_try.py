"""`{"code": "try"}`: frames read under several hypotheses, the first whose check passes taken (rpps.profile.search)"""
from ...base.types import Rep
from ...errors import ConfigError
from ._core import STAGE, DECODE, register_step, build

@register_step("code", "place", keys={"length": "int! items of the word", "offset": "int where the soft bits it is given start"})
def _place(kind, spec, rep, ctx):
    """{"code": "place", "length": 1920, "offset": 480}: soft bits of part of a word among erasures (rpps.code.Place)"""
    from ... import code
    if not spec.get("length"):
        raise ConfigError(f"code place {spec.get('id', 'place')!r}: needs \"length\"")
    return [(DECODE, code.Place(spec["length"], spec.get("offset", 0)))], [], Rep.CHANNEL

@register_step("code", "try")
def _try(kind, spec, rep, ctx):
    """{"code": "try", "frame": items, "each": {name: [values]}, "hypotheses": [{name: value}], "steps": [...]}"""
    from ..search import Try, _hypotheses, _substitute
    where = f"code try {spec.get('id', 'try')!r}"
    if not spec.get("steps"):
        raise ConfigError(f"{where}: needs \"steps\", the chain each hypothesis is read by")
    if spec.get("frame") is None:
        raise ConfigError(f"{where}: needs \"frame\", the items of a frame")
    def prepare(values):
        return [_substitute(s, values, f"{where} {values}") for s in spec["steps"]]
    prepare.spec = spec["steps"] # (what it fills in: which live values it can read)
    chains = {} # (what a profile's receivers share: a chain holds no stream's state, so a receiver made again starts warm)
    built_steps = {} # one step, once: most are the same under every hypothesis (operators hold no stream's state)
    def one(s, now):
        key = (repr(s), now)
        got = built_steps.get(key)
        if got is None:
            if len(built_steps) >= 4096:
                built_steps.clear()
            got = built_steps[key] = build(s, now, ctx)
        return got
    def make(steps):
        key = repr(steps)
        if key in chains:
            return chains[key]
        built, now = [], rep
        for s in steps:
            step = one(s, now)
            built += [(how, op) for how, op in step.rx if how in (STAGE, DECODE)]
            now = step.gives
        if not built:
            raise ConfigError(f"{where}: its steps have no receive side")
        if len(chains) >= 4096:
            chains.clear()
        chains[key] = built
        return built
    hyps = _hypotheses(spec.get("each"), spec.get("hypotheses") or ())
    return [(STAGE, Try(hyps, prepare, make, spec["frame"], rep, spec.get("id", "try"), spec.get("all", False), spec.get("params") or (), spec.get("span", False), spec.get("accept", "checked")))], [], Rep.DATA
