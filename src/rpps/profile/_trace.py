"""`rpps trace`: a profile's receiver run on a capture (or on what the profile transmits, `loopback`) step by step.

A receiver that finds nothing gives nothing, and the step that lost the signal is rarely the last. `trace` runs the
profile up to each step in turn and says how much each gave: the first that gives none is where to look. `until` stops at a
step (its id); the output of that step is returned too (`Trace.out`), for a look at the samples or bits themselves.

    t = rp.profile.trace("ble/adv", x, Fs=4e6, sps=4)         # a capture
    t = rp.profile.trace("btbr/header", loopback=True, clk=5)  # what it transmits
    print(t.text())
"""
import copy
import warnings
from dataclasses import dataclass, field

import numpy as np

from .. import _config
from ..base.data import Data
from ..base.types import Rep
from ..errors import ConfigError, ConfigWarning

@dataclass
class Trace:
    name: str
    rows: list = field(default_factory=list) # [{"id", "kind", "items", "unit", "note"}]
    messages: dict = field(default_factory=dict) # {kind: (found, checked)} of the whole profile
    out: object = None # what the last step run gave

    @property
    def first_empty(self):
        """The id of the first step that gave nothing (None: every one gave something, or none could be run)"""
        return next((r["id"] for r in self.rows if r["items"] == 0 and not r["note"]), None)

    def text(self):
        out = [f"trace {self.name}"]
        w = max([len(r["id"]) for r in self.rows] + [4])
        for r in self.rows:
            n = "?" if r["items"] is None else str(r["items"])
            out.append(f"  {r['id']:<{w}}  {r['kind']:<16} {n:>9} {r['unit']:<8} {r['note']}".rstrip())
        if (e := self.first_empty) is not None:
            out.append(f"  nothing came out of step {e!r}: look there (its input is what the step before it gave)")
        if self.messages:
            out.append("  messages: " + ", ".join(f"{k} {n} ({ok} passed)" for k, (n, ok) in self.messages.items()))
        return "\n".join(out)

def _size(got):
    """(items, unit) of whatever a runner gave: a block, a list of them (bursts), a dict (branches)"""
    if isinstance(got, dict):
        got = list(got.values())
    if isinstance(got, (list, tuple)):
        parts = [_size(g) for g in got]
        return sum(p[0] for p in parts), parts[0][1] if parts else ""
    x = np.asarray(got.data)
    return int(x.shape[-1]) if x.ndim else int(x.size), ("samples" if x.dtype.kind == "c" else "values" if x.dtype.kind == "f" else "bits" if x.dtype.kind == "b" else "items")

def trace(name, x=None, Fs=None, sps=None, loopback=False, until=None, noise=1e-3, **params):
    """Run the profile up to each of its steps (or `until`), on the samples `x` at `Fs` (and `sps` a symbol) or on what it
    transmits (`loopback`: its definition's "loopback" says what to send). Returns a Trace"""
    from .profile import Profile, load
    from . import _check
    p = load(name, **params)
    specs = list(p.obj["steps"])
    if until is not None and until not in [s.id for s in p.steps]:
        raise ConfigError(f"profile {name}: no step {until!r} (its steps: {', '.join(s.id for s in p.steps)})")
    if loopback:
        spec = dict(_config.read(_config.find("profile", name)).get("loopback") or {})
        baud = _check.info(name, **params).requires.get("baud")
        parts, _ = _check.send(name, {**spec.get("params", {}), **params}, spec, baud)
        if not parts:
            raise ConfigError(f"profile {name}: nothing was transmitted")
        x = np.concatenate([np.asarray(q.data).reshape(-1) for q in parts])
        Fs, sps = parts[0].Fs, parts[0].sps
        quiet = np.zeros(2048, x.dtype)
        x = np.concatenate((quiet, x, quiet))
        if x.dtype.kind in "fc" and noise:
            rng = np.random.default_rng(2)
            n = rng.standard_normal(len(x)) + (1j*rng.standard_normal(len(x)) if x.dtype.kind == "c" else 0)
            x = (x + noise*np.sqrt(np.mean(np.abs(x)**2))*n).astype(x.dtype)
    if x is None:
        raise ConfigError("trace: give samples (x and Fs) or loopback=True")
    if Fs is None:
        raise ConfigError("trace: the sample rate Fs")
    t = Trace(name)
    last = len(p.steps)
    if until is not None:
        last = [s.id for s in p.steps].index(until) + 1
    for k in range(1, last + 1):
        st = p.steps[k - 1]
        row = {"id": st.id, "kind": f"{st.category} {st.kind}", "items": None, "unit": "", "note": ""}
        t.rows.append(row)
        obj = copy.copy(dict(p.obj))
        obj["steps"] = specs[:k]
        for key in ("controls", "capture", "parallel"): # (they name steps that may be cut off)
            obj.pop(key, None) if k < len(p.steps) else None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConfigWarning)
                q = Profile(name, _config.Keys(obj.items()) if hasattr(_config, "Keys") else obj, params=_config.declared(p.obj))
                rx = q.rx()
                takes = rx.ops[0][1].takes(False) if rx.ops else None
                d = Data(np.asarray(x), Fs=Fs, sps=sps or 1, flush=True)
                rep = Rep.SAMPLES if takes is None or Rep.SAMPLES in takes else d.REP
                got = rx(d.derive(d.data, d.CAT, d.DT, rep=rep))
                if k == last:
                    t.out = got
                    if hasattr(rx, "take_messages"):
                        for m in rx.take_messages():
                            n, ok = t.messages.get(m.kind, (0, 0))
                            t.messages[m.kind] = (n + 1, ok + (m.crc_ok is not False))
            row["items"], row["unit"] = _size(got)
            if k == last and not row["items"] and t.messages:
                row["note"] = f"(no data bits: {sum(n for n, _ in t.messages.values())} messages)" # (a header alone)
        except ConfigError as e:
            row["note"] = "(made with the step after it)" # (a step that needs one after it: a preamble's waveform)
        except Exception as e:
            row["note"] = f"{type(e).__name__}: {str(e)[:70]}"
    return t
