"""Domains: the resources there are (config/<domain>/...) and their loaders (rpps._config)"""
from . import current


class Domain:
    def __init__(self, name, loaders=None):
        self.name = name
        self.loaders = {k.lower(): v for k, v in (loaders or {}).items()} # category -> loader(name, obj)

    def register(self, category, loader=None):
        """Add a category's loader: `domain.register("psk", fn)`, or as a decorator `@domain.register("psk")`"""
        def add(fn):
            self.loaders[category.lower()] = fn
            return fn
        return add(loader) if loader is not None else add

def register_domain(name, loaders=None) -> Domain:
    """Make (or get, adding `loaders` to it) the domain `name`"""
    d = current._DOMAINS.setdefault(name, Domain(name))
    for k, v in (loaders or {}).items():
        d.register(k, v)
    return d
_LAZY_DOMAINS = {"system": "rpps.analysis", "profile": "rpps.profile", "table": "rpps.profile"} # Registered by a package that loads on first use

def _ensure(domain=None):
    """Import the package that registers `domain` (every lazy one: None) if it is not in yet"""
    import importlib
    for d, module in _LAZY_DOMAINS.items():
        if (domain is None or domain == d) and d not in current._DOMAINS:
            importlib.import_module(module)

def domains():
    _ensure()
    return sorted(current._DOMAINS)
EXAMPLE = "example" # The tag of a made-up definition (a demo, a docs example): loadable by name, never a blind candidate
