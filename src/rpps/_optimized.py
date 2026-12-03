"""What `python -m rpps optimize` measured on this machine, applied by itself

The file holds tuning values ({"rpps.parallel.settings.runner.BLOCK": 262144, ...}) and which GPU to use. It is applied
once a process, when a GPU is opened or a parallel runner made: each value is set unless the program has already changed
it. A file measured on another machine is left alone. `RPPS_OPTIMIZE=off` ignores it; `python -m rpps optimize status`
says what it does, `... clear` removes it
"""
import importlib
import json
import os
import platform
import threading

from . import _config

VERSION = 1
_LOCK = threading.Lock()
_DONE = [None] # what apply() returned, once it ran


def path():
    return _config.cache_dir() / "optimize.json"


def machine():
    """What a measurement belongs to"""
    return {"node": platform.node(), "arch": platform.machine(), "cpus": os.cpu_count()}


def enabled():
    return os.environ.get("RPPS_OPTIMIZE", "").strip().lower() not in ("off", "0", "no")


def load():
    """The saved measurement for this machine, or None"""
    try:
        obj = json.loads(path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(obj, dict) or obj.get("version") != VERSION or obj.get("machine") != machine():
        return None
    return obj


def save(obj):
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"version": VERSION, "machine": machine(), **obj}, indent=1), encoding="utf-8")
    _DONE[0] = None
    return p


def clear():
    """Remove the file; True when there was one"""
    _DONE[0] = None
    try:
        path().unlink()
        return True
    except FileNotFoundError:
        return False


def target(key):
    """(the settings class, the name) of "rpps.<package>.settings.<class>.<NAME>" """
    module, cls, name = key.rsplit(".", 2)
    if not module.startswith("rpps.") or not module.endswith("settings"):
        raise ValueError(f"{key}: not a setting")
    return getattr(importlib.import_module(module), cls), name


def apply():
    """Set the saved values, once; gives the saved object, or None when there is none to apply"""
    with _LOCK:
        if _DONE[0] is None:
            obj = load() if enabled() else None
            if obj is not None:
                for key, value in obj.get("settings", {}).items():
                    try:
                        cls, name = target(key)
                        default = obj.get("defaults", {}).get(key)
                        if getattr(cls, name) == default: # (what the program set itself stays)
                            setattr(cls, name, value)
                    except (ImportError, AttributeError, ValueError):
                        pass # (a setting of another version of RPPS)
            _DONE[0] = obj or False
        return _DONE[0] or None


def adapter_name():
    """The GPU the measurement chose, or None"""
    obj = apply()
    return obj.get("adapter") if obj else None
