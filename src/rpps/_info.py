"""What this installation is, for `python -m rpps info`: the version and where it is, the C++ kernels and the CPU
extensions they use, the machine, the GPU, the libraries, the config and the settings in force. Nothing is measured
(`python -m rpps bench` does that) and nothing is written"""
import os
import platform
import sys
from pathlib import Path

from . import _accel, _env


def _cpu():
    """The CPU's model name (as the platform gives it)"""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "hardware", "cpu model")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _installation():
    import rpps
    where = Path(rpps.__file__).resolve().parent
    checkout = (where.parents[1] / "csrc" / "rpps_native").is_dir()
    return {"version": rpps.__version__, "path": str(where), "kind": "source checkout" if checkout else "installed",
            "python": f"{platform.python_implementation()} {platform.python_version()}", "platform": platform.platform()}


def _kernels():
    native = _accel.native
    if native is None:
        why = "RPPS_NO_NATIVE is set" if _env.get("RPPS_NO_NATIVE") else "not built or not loadable"
        return {"loaded": False, "why": why}
    out = {"loaded": True, "level": native.simd(), "extensions": dict(native.cpu()), "capped_by": _env.get("RPPS_SIMD")}
    src = Path(__file__).resolve().parents[2] / "csrc" / "rpps_native"
    out["stale"] = _accel.stale(native, src)
    return out


def _machine():
    from . import _memory
    from .parallel.executor import cores
    free = _memory.available()
    out = {"cpu": _cpu(), "cpus": os.cpu_count(), "workers": int(_env.get("RPPS_THREADS", 0)) or cores(),
           "memory_free": free, "memory_cap": _env.get("RPPS_MAX_MEMORY")}
    try:
        out["memory_total"] = os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    return out


def _gpus():
    try:
        import wgpu
    except ImportError:
        return {"wgpu": None, "adapters": [], "used": None}
    try:
        adapters = [{"name": a.info["device"], "type": a.info["adapter_type"], "api": a.info["backend_type"]}
                    for a in wgpu.gpu.enumerate_adapters_sync()]
    except Exception as e:
        return {"wgpu": getattr(wgpu, "__version__", "?"), "adapters": [], "used": None, "error": f"{type(e).__name__}: {e}"}
    used = None
    try:
        gpu = _accel.gpu()
        used = None if gpu is None else (getattr(gpu, "adapter", None) or {}).get("device")
    except RuntimeError as e:
        used = f"none ({e})"
    return {"wgpu": getattr(wgpu, "__version__", "?"), "adapters": adapters, "used": used}


def _libraries():
    import numpy as np
    out = {"numpy": np.__version__}
    try:
        import pysdrlib
        out["pysdrlib"] = pysdrlib.__version__
        out["drivers"] = list(pysdrlib.devices.ls())
    except Exception as e: # (absent, or too old to say)
        out["pysdrlib"] = f"not usable ({type(e).__name__})"
    return out


def _config():
    from . import _config, _effort
    st = _config.snapshot_status()
    return {"roots": [str(r) for r in _config.roots_all()], "snapshot": st["file"] if st["exists"] else None,
            "snapshot_current": bool(st["exists"] and not any(st[w] for w in ("changed", "added", "removed"))),
            "effort": _effort.level()}


def info():
    """{"rpps", "kernels", "machine", "gpu", "libraries", "config", "environment"}: each a dict of plain values"""
    return {"rpps": _installation(), "kernels": _kernels(), "machine": _machine(), "gpu": _gpus(), "libraries": _libraries(),
            "config": _config(), "environment": {k: os.environ[k] for k in _env.VARIABLES if k in os.environ}}


def _size(n):
    return "unknown" if n is None else f"{n/2**30:.1f} GiB"


def text(d):
    """The lines `rpps info` prints for `info()`"""
    r, k, m, g, lib, c = d["rpps"], d["kernels"], d["machine"], d["gpu"], d["libraries"], d["config"]
    out = [f"RPPS {r['version']} ({r['kind']}): {r['path']}", f"  {r['python']} on {r['platform']}"]
    if k["loaded"]:
        capped = f", capped by RPPS_SIMD={k['capped_by']}" if k["capped_by"] else ""
        out.append(f"C++ kernels: loaded, {k['level']} vector paths{capped}")
        if k["stale"]:
            out.append(f"  stale: {k['stale']} (python tools/builder.py -c)")
        have = [n for n, f in k["extensions"].items() if f]
        lack = [n for n, f in k["extensions"].items() if not f]
        out.append("  CPU extensions used: " + (", ".join(have) if have else "none"))
        if lack:
            out.append("  not on this CPU: " + ", ".join(lack))
    else:
        out.append(f"C++ kernels: not loaded ({k['why']}); the Python loops run")
    cap = f", RPPS_MAX_MEMORY {m['memory_cap']}" if m["memory_cap"] else ""
    out += [f"CPU: {m['cpu']}, {m['cpus']} logical CPUs; {m['workers']} workers by default",
            f"Memory: {_size(m.get('memory_total'))} total, {_size(m['memory_free'])} available{cap}"]
    if g["wgpu"] is None:
        out.append("GPU: wgpu is not installed (pip install rpps[gpu])")
    elif not g["adapters"]:
        out.append(f"GPU: wgpu {g['wgpu']}, no adapter" + (f" ({g['error']})" if g.get("error") else ""))
    else:
        out.append(f"GPU: wgpu {g['wgpu']}; RPPS uses {g['used'] or 'none (the host)'}")
        out += [f"  {a['name']} ({a['type']}, {a['api']})" for a in g["adapters"]]
    out.append(f"Libraries: numpy {lib['numpy']}, pysdrlib {lib['pysdrlib']}")
    if lib.get("drivers"):
        out.append("  radio drivers: " + ", ".join(lib["drivers"]))
    snap = "no snapshot" if c["snapshot"] is None else ("snapshot current" if c["snapshot_current"] else "snapshot stale")
    out += [f"Config: {', '.join(c['roots'])} ({snap}); effort {c['effort']}"]
    if d["environment"]:
        out.append("Environment: " + ", ".join(f"{k}={v}" for k, v in d["environment"].items()))
    return out
