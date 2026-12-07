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

def expected(value):
    """Bits from what a standard's sample data gives: a string of 0 and 1 (spaces and underscores ignored), "0x..." or
    "hex:..." hexadecimal (most significant bit first), a list or array of bits"""
    if isinstance(value, str):
        t = value.strip().replace(" ", "").replace("_", "")
        if t.lower().startswith(("0x", "hex:")):
            h = t.split("x", 1)[-1] if t.lower().startswith("0x") else t[4:]
            return np.array([int(b) for c in h for b in format(int(c, 16), "04b")], np.uint8)
        if set(t) - {"0", "1"}:
            raise ConfigError(f"expected bits: 0 and 1, or 0x... hexadecimal, not {value!r}")
        return np.array([int(c) for c in t], np.uint8)
    return np.asarray(value, np.uint8).reshape(-1)

def align(got, want, max_shift=64):
    """How `got` (hard bits) best matches `want`: [(errors, bits compared, shift, inverted, order)] best first over the
    orders (as is, reversed, bytes reversed within, bits reversed within each byte) and inversions; `shift` > 0: got starts
    that many bits after want's start (got has extra bits first), < 0: want's first bits are missing from got"""
    got, want = np.asarray(got, np.uint8).reshape(-1), np.asarray(want, np.uint8).reshape(-1)
    def orders(x):
        n = len(x)//8*8
        yield "as is", x
        yield "reversed", x[::-1]
        yield "each byte reversed", np.concatenate((x[:n].reshape(-1, 8)[:, ::-1].reshape(-1), x[n:]))
        yield "bytes in reverse order", np.concatenate((x[:n].reshape(-1, 8)[::-1].reshape(-1), x[n:]))
    found = []
    for name, w in orders(want):
        for inv in (False, True):
            g = got ^ 1 if inv else got
            for sh in range(-max_shift, max_shift + 1):
                a, b = (g[sh:], w) if sh >= 0 else (g, w[-sh:])
                n = min(len(a), len(b))
                if n >= max(8, min(len(w), len(got))//2):
                    found.append((int(np.count_nonzero(a[:n] != b[:n])), n, sh, inv, name))
    found.sort(key=lambda f: (f[0]/f[1], -f[1]))
    return found

@dataclass
class Trace:
    name: str
    rows: list = field(default_factory=list) # [{"id", "kind", "items", "unit", "note"}]
    messages: dict = field(default_factory=dict) # {kind: (found, checked)} of the whole profile
    out: object = None # what the last step run gave
    match: list = field(default_factory=list) # `align`'s best matches of the last step's bits with the bits expected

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
        if self.match:
            e, n, sh, inv, order = self.match[0]
            what = "matches" if e == 0 else "is nearest to"
            out.append(f"  the last step's bits {what} the expected ones: {e} errors in {n} bits, {'inverted, ' if inv else ''}"
                       f"{'shifted ' + str(sh) + ' bits, ' if sh else ''}expected taken {order}".rstrip(", "))
            if (e or inv or sh or order != "as is") and len(self.match) > 1:
                e2, n2, sh2, inv2, order2 = next((m for m in self.match if m[3] == (False) and m[4] == "as is" and m[2] == 0), self.match[1])
                out.append(f"  (as they are: {e2} errors in {n2})")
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

def _hard(got):
    """The hard bits of whatever a step gave (soft values by sign: positive is 0), a burst's one after another"""
    if isinstance(got, dict):
        got = list(got.values())
    if isinstance(got, (list, tuple)):
        return np.concatenate([_hard(g) for g in got] or [np.zeros(0, np.uint8)])
    x = np.asarray(got.data).reshape(-1)
    return (x < 0).astype(np.uint8) if x.dtype.kind == "f" else x.astype(np.uint8) & 1

def trace(name, x=None, Fs=None, sps=None, loopback=False, until=None, noise=1e-3, expect=None, **params):
    """Run the profile up to each of its steps (or `until`), on the samples `x` at `Fs` (and `sps` a symbol) or on what it
    transmits (`loopback`: its definition's "loopback" says what to send). `expect`: bits a standard's sample data gives
    (a 0/1 string, 0x hexadecimal or a list): the last step's output is matched against them, shifted, inverted or in
    another bit order, which names the mistake (Trace.match). Returns a Trace"""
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
            if k == last and expect is not None:
                t.match = align(_hard(got), expected(expect))
            if k == last and not row["items"] and t.messages:
                row["note"] = f"(no data bits: {sum(n for n, _ in t.messages.values())} messages)" # (a header alone)
        except ConfigError as e:
            row["note"] = "(made with the step after it)" # (a step that needs one after it: a preamble's waveform)
        except Exception as e:
            row["note"] = f"{type(e).__name__}: {str(e)[:70]}"
    return t
