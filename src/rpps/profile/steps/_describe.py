"""The step kinds and their keys as text (`python -m rpps steps sync timing`) and as Markdown (the reference page)"""
from ._core import REGISTRY, METHODS, KEYS, METHOD_KEYS

COMMON_HELP = ('Every step also takes "id" (what controls call it; its kind otherwise), "comment", "per_channel" (run on '
               'each antenna\'s channel), "message" (cut its output into messages) and, in a definition, "when".')

def _about(builder):
    return " ".join((builder.__doc__ or "").split())

def sections(category, kind=None, method=None):
    """[(title, what it does, {key: Key} or None where not declared)] of a category's kinds, a sync kind's methods after
    it. KeyError, naming what there is, for a category, kind or method there is not"""
    from ... import _config
    from ...errors import ConfigError
    def need(name, have, what):
        if name not in have:
            raise ConfigError(f"no {what} {name!r}{_config.suggest(name, have)} (have {', '.join(sorted(have))})")
    need(category, REGISTRY, "step category")
    if kind is not None:
        need(kind, REGISTRY[category], f"{category} step")
    out = []
    for k in [kind] if kind is not None else sorted(REGISTRY[category]):
        methods = METHODS.get(k, {}) if category == "sync" else {}
        if method is not None:
            need(method, methods, f"{k} method")
        else:
            out.append((f"{category} {k}", _about(REGISTRY[category][k]), KEYS.get((category, k))))
        for m in [method] if method is not None else sorted(methods):
            keys = METHOD_KEYS.get((k, m))
            if method is not None and keys is not None:
                keys = {**KEYS.get((category, k), {}), **keys}
            out.append((f"{category} {k} method {m}", _about(methods[m]), keys))
    return out

def _rows(keys):
    return [(name, key.type + (f" ({', '.join(key.choices)})" if key.choices else ""), "required" if key.required else "",
             key.help) for name, key in keys.items()]

def text(category, kind=None, method=None, width=100):
    """What `rpps steps <category> [kind [method]]` prints"""
    import textwrap
    out = []
    for title, about, keys in sections(category, kind, method):
        out.append(title)
        if about:
            out += textwrap.wrap(about, width, initial_indent="  ", subsequent_indent="  ")
        if keys is None:
            out.append("  (keys not declared)")
        elif keys:
            rows = _rows(keys)
            n, t = max(len(r[0]) for r in rows), max(len(r[1]) for r in rows)
            for name, type_, need, help_ in rows:
                lead = f"    {name:<{n}}  {type_:<{t}}  "
                said = " ".join(x for x in (need and "(required)", help_) if x)
                out += textwrap.wrap(said, max(width, len(lead) + 40), initial_indent=lead,
                                     subsequent_indent=" "*len(lead)) or [lead.rstrip()]
        out.append("")
    return "\n".join(out + textwrap.wrap(COMMON_HELP, width)) + "\n"

def markdown():
    """The reference page of every step kind and sync method"""
    cell = lambda s: str(s).replace("|", "\\|").replace("<", "&lt;").replace("[", "\\[") # ("[a] [b]" is a link)
    out = ["# Profile steps", "",
           'A profile step is `{"<category>": "<kind>", ...}`, in receive order ([`rpps.profile.steps`](profile.md)). These '
           "are the kinds and sync methods and the keys they take; a key left out, or null, leaves the operator's default. "
           "`python -m rpps steps <category> <kind>` prints the same.", "", COMMON_HELP.replace("<", "&lt;"), ""]
    for category in REGISTRY:
        out += [f"## {category}", ""]
        for title, about, keys in sections(category):
            out += [f"### {title}", ""]
            if about:
                out += [cell(about), ""]
            if keys:
                out += ["| Key | Type | | |", "|---|---|---|---|"]
                out += [f"| `{n}` | {cell(t)} | {need} | {cell(h)} |" for n, t, need, h in _rows(keys)]
                out.append("")
    return "\n".join(out)
