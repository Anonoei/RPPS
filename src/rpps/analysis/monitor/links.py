"""What a profile's link says that the monitor goes by (rp.links): its other direction, whether it hops, how it is on"""
import functools

from ... import _config
from ..._config.links import PAIRS, link_of, link_properties


def _link(profile):
    try:
        return link_of("profile", profile)
    except Exception: # (a demod written by hand, naming no profile there is: nothing is known of it)
        return {}

@functools.lru_cache(maxsize=512)
def _of(state, profile):
    link = _link(profile)
    pairs = tuple(p for p in link.get(PAIRS, ()) if _config.find("profile", p) is not None)
    plan = None
    if "scheduled" in link_properties(link, "access", "timing"):
        plan = next((f"builder/{p}" for p in pairs if _config.find("plan", f"builder/{p}") is not None), None)
    return {"pairs": pairs, "plan": plan,
            "same": "same-channel" in link_properties(link, "duplex", "other"),
            "hops": "between-packets" in link_properties(link, "hopping", "retunes"),
            "emission": frozenset(link_properties(link, "access", "emission"))}

def of(profile):
    """{"pairs": the profiles of the other direction, "same": it may be on the same channel, "hops": a transmitter of it
    changes channel between packets, "emission": how its access is on ("continuous", "burst", "either"), "plan": the plan
    builder that reads its time plan from the other direction, or None}. Read once a profile and config"""
    return _of(repr(_config.state()), profile)

def following(profile):
    """Whether receivers of `profile` follow it from channel to channel: it hops, by its link"""
    return of(profile)["hops"]

def anywhere(demod):
    """A demod (without its offset) as it is tried on another channel: a hopping profile's without the params that follow
    from the channel's frequency ("requires" from_cf: BLE's channel index)"""
    if not following(demod["profile"]) or not demod.get("params"):
        return demod
    from ...profile import info
    try:
        local = set(info(demod["profile"]).requires.get("from_cf") or ())
    except Exception:
        return demod
    params = {k: v for k, v in demod["params"].items() if k not in local}
    out = {k: v for k, v in demod.items() if k != "params"}
    return {**out, "params": params} if params else out
