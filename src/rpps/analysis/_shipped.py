"""Every shipped profile and the variants its choices make, resolved: what the blind tools compare their finds with"""

def _profiles(baud=None, measured=None):
    """(name, resolved definition, params) of every shipped profile and each variant its choices make (rp.profile.variants);
    baud: only those a signal at that symbol rate can be (rp.profile.candidates); measured: what the signal was measured
    to be, which picks the params that say "from" (rp.profile.matched)"""
    from .. import _config
    from ..code.coding import search_memo
    memo, key = search_memo(), ("profiles", _config.state(), baud, tuple(sorted((measured or {}).items())))
    found = None if memo is None else memo.get(key)
    if found is None:
        found = _resolved(baud, measured)
        if memo is not None:
            memo[key] = found
    for name, obj, params in found:
        yield name, _config._copy(obj), dict(params)

def _resolved(baud, measured):
    from .. import _config
    from ..profile.catalogue import candidates
    out = []
    for name, params in candidates(baud=baud, measured=measured):
        try:
            out.append((name, _config.resolve(_config.read(_config.find("profile", name)), params, f"profile/{name}"), params))
        except Exception:
            continue
    return out
