"""A definition short of a key fails as a ConfigError that names it, whatever the loader would have raised"""
import copy
import warnings

import pytest

import rpps as rp
from rpps import _config
from rpps.errors import ConfigError

DOMAINS = sorted(d for d in _config.current._DOMAINS if d != "profile") # (profiles check their steps: test_check)


def refs(node, pre=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from refs(v, f"{pre}{k}/" if k else pre)
    else:
        for n in node:
            yield pre + n


@pytest.mark.parametrize("domain", DOMAINS)
def test_every_key_left_out_loads_or_is_a_config_error(domain):
    bad, seen = [], set()
    for ref in refs(_config.ls(domain)):
        if _config.find(domain, ref) is None:
            ref = ref.removeprefix(f"{domain}/")
        obj = _config.read(_config.find(domain, ref))
        obj = _config.resolve(obj, _config.examples(obj), ref)
        for k in obj:
            kind = (obj.get("base"), str(obj.get("type", obj.get("kind"))), k, *sorted(obj))
            if k in ("base", "type", "kind", "define") or kind in seen: # (one definition of each shape)
                continue
            seen.add(kind)
            short = copy.deepcopy(obj)
            del short[k]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _config.load_obj(domain, ref, short, resolved=True)
            except ConfigError:
                pass
            except Exception as e:
                bad.append(f"{ref} without {k!r}: {type(e).__name__}: {e}")
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("domain,ref,key", [("scramble", "feedthrough/v35", "register"), ("crc", "crc32c", "width"),
                                            ("sequence", "gold/gps_ca", "length"),
                                            ("interleave", "forney/isdbt_byte", "I")])
def test_the_error_names_the_definition_and_the_key(domain, ref, key):
    obj = copy.deepcopy(_config.read(_config.find(domain, ref)))
    obj = _config.resolve(obj, _config.examples(obj), ref)
    del obj[key]
    with pytest.raises(ConfigError, match=f"'{key}'"):
        _config.load_obj(domain, ref, obj, resolved=True)
