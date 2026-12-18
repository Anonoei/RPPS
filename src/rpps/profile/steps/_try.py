"""`{"code": "try"}`: frames read under several hypotheses, the first whose check passes taken (rpps.profile.search)"""
from ... import _strings
from ...base.types import Rep
from ...errors import ConfigError
from ._core import DECODE, STAGE, build, declare_steps, register_step

_s = _strings.of(__name__)

@register_step("code", "try")
def _try(kind, spec, rep, ctx):
    """{"code": "try", "frame": items, "each": {name: [values]}, "hypotheses": [{name: value}], "steps": [...]}"""
    from ..search import Try, _hypotheses, _substitute
    where = f"code try {spec.get('id', 'try')!r}"
    if not spec.get("steps"):
        raise ConfigError(_s.needs_steps_the_chain_each_hypothesis(where=where))
    if spec.get("frame") is None:
        raise ConfigError(_s.needs_frame_the_items_of_a(where=where))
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
            raise ConfigError(_s.its_steps_have_no_receive_side(where=where))
        if len(chains) >= 4096:
            chains.clear()
        chains[key] = built
        return built
    hyps = _hypotheses(spec.get("each"), spec.get("hypotheses") or (), spec.get("calc"))
    tx = []
    if hyps and not spec.get("params"): # Transmitting: the chain of one hypothesis (the first, or the one `tx` indexes), its steps' transmit sides in reverse
        at = int(spec.get("tx", 0))
        if not 0 <= at < len(hyps):
            raise ConfigError(_s.tx_is_the_number_of_a(where=where, len_hyps=len(hyps) - 1, at=at))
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
