"""`{"code": "try"}`: frames read under several hypotheses, the first whose check passes taken (rpps.profile.search)"""
from ...base.types import Rep
from ...errors import ConfigError
from ._core import STAGE, DECODE, register_step, build, declare_steps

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
    hyps = _hypotheses(spec.get("each"), spec.get("hypotheses") or (), spec.get("calc"))
    tx = []
    if hyps and not spec.get("params"): # Transmitting: the chain of one hypothesis (the first, or the one `tx` indexes), its steps' transmit sides in reverse
        at = int(spec.get("tx", 0))
        if not 0 <= at < len(hyps):
            raise ConfigError(f"{where}: \"tx\" is the number of a hypothesis, 0 to {len(hyps) - 1}, not {at}")
        try:
            now, built = rep, []
            for s in prepare(hyps[at]):
                built.append(one(s, now))
                now = built[-1].gives
            tx = [(how, op) for step in reversed(built) for how, op in step.tx]
        except ConfigError: # (a value only a control gives: a profile of that sort receives only)
            tx = []
    return [(STAGE, Try(hyps, prepare, make, spec["frame"], rep, spec.get("id", "try"), spec.get("all", False), spec.get("params") or (), spec.get("span", False), spec.get("accept", "checked"), spec.get("partial", False)))], tx, Rep.DATA

# ---- the keys these steps take (rpps._config.Key), checked when a profile loads

declare_steps("code",
    **{"try": {"frame": "int! items of a frame", "steps": "list! the chain each hypothesis reads a frame by ({\"hyp\": name} and "
    "{\"hcalc\": expression} stand for its values)",
    "each": "dict {name: [values] or {\"range\": [first, end, step]}}: every combination is a hypothesis",
    "calc": "dict {name: expression} worked out for each hypothesis from its values (a \"slice\": [0, 54 + 8*n])",
    "hypotheses": "list hypotheses, as dicts (\"slice\": [a, b] reads items a to b of the frame)",
    "all": "bool every hypothesis that passes gives its frame, not the first alone",
    "accept": "str{checked,unfailed} a hypothesis passes by its chain's check (default) or by no frame of it being failed",
    "span": "bool what it publishes holds for the frame it was read from only (then the controls' defaults)",
    "params": "list names of live parameters controls give: a hypothesis's \"when\" and \"hcalc\" read them",
    "partial": "bool a stream's last frame, short of `frame` items, is read too when the stream ends (a packet of any length up to it)",
    "tx": "int the hypothesis a transmitter sends by (its number among them, default the first)"}})
