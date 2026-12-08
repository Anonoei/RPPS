"""Whether a definition is right, said all at once: rp.profile.check, `python -m rpps check` (rpps.profile)

    r = rp.profile.check("mine/mode", loopback=True)     # a profile's name, "<resource>/<name>", or a .json file
    print(r)                                             # every error and unused key; the steps; what a loopback gave
    assert r.ok

A profile is loaded in every variant its params' choices make (rp.profile.variants), each with its receive runner built,
so mistakes only one choice reaches show too; every failed step of a variant is listed. A file is checked where it lies:
the config directory it is in (the folder holding its resource's folder) is searched first for the call.

`loopback` transmits data through the profile and receives it: how many items each step read (the first that read none
is where it stops), the messages, and how much of what was sent came out. It is a smoke test on a clean signal. A
profile says what a transmission of its own takes in "loopback" (random bytes, 4096 of them, otherwise):

    "loopback": {"params": {"centre": 0},    the params a transmission is received with (its own output, not the audio)
                 "bytes": 20,                 how much data a send (or "bits": n)
                 "frames": 8,                 how many sends
                 "data": "ts",                random (default), "ts" (188-byte packets behind 0x47) or "text" (letters)
                 "fields": {"df": 17},        every send's header fields
                 "branches": {"data": 1496},  a profile that transmits frames of branches: each branch's bits a send
                 "plan": {"ccch": 184},       or of its plan: `frames` of it in one send, each item it names (or
                                              a branch draws on) n bits
                 "rate": 4800}                with it: the data's rate

What `check` is given (params, `data_bytes`) goes over what the profile says.
"""
import contextlib
import warnings
from pathlib import Path

import numpy as np

from .. import _config
from ..base.data import Data
from ..base.types import Rep
from ..errors import ConfigError, ConfigWarning
from .catalogue import info, unreachable, variants
from .profile import load
from . import settings

class Check:
    """What `check` found. errors / warnings: strings (each with the params that give it, where not the defaults);
    steps: [{"id", "category", "kind", "takes", "gives"}] of the defaults' build (a branch's step has "branch");
    transmits: None (not a profile), True, or why not; variants: how many were loaded; loopback: what it gave (a dict:
    "samples", "bits", "recovered" (pieces found, of), "steps" [(id, items read)], "messages" {kind: (count, passed)},
    "params" (the profile's loopback ones used), "error") or None"""
    def __init__(self, ref, file=None):
        self.ref, self.file = ref, file
        self.errors, self.warnings, self.steps = [], [], []
        self.unreachable = None # Why a blind search never names it (rp.profile.unreachable): not a mistake
        self.transmits, self.variants, self.loopback = None, 0, None

    @property
    def ok(self):
        return not self.errors

    def text(self):
        out = [f"{self.ref}" + (f"  ({self.file})" if self.file else "")]
        if self.steps:
            w = max(len(s["id"]) for s in self.steps)
            out.append("steps:")
            for s in self.steps:
                where = f"  [{s['branch']}]" if s.get("branch") else ""
                out.append(f"  {s['id']:<{w}}  {s['category']} {s['kind']}: {s['takes']} -> {s['gives']}{where}")
        if self.transmits is not None:
            out.append("transmits: " + ("yes" if self.transmits is True else f"no ({self.transmits})"))
        if self.loopback is not None:
            out += _loop_text(self.loopback)
        if self.unreachable:
            out.append(f"note: a blind search never names it: {self.unreachable}")
        for kind, items in (("warning", self.warnings), ("error", self.errors)):
            out += [f"{kind}: {x}" for x in items]
        n = f"{self.variants} variant{'s' if self.variants != 1 else ''}, " if self.variants else ""
        out.append(f"{'ok' if self.ok else 'FAILED'}: {n}{len(self.errors)} errors, {len(self.warnings)} warnings")
        return "\n".join(out)

    def __str__(self):
        return self.text()

    def __repr__(self):
        return f"<Check {self.ref}: {'ok' if self.ok else 'failed'}, {len(self.errors)} errors, {len(self.warnings)} warnings>"

def check(ref, loopback=False, data_bytes=None, **params):
    """Check a definition (see module). ref: a profile's name, "<resource>/<name>", or the path of a .json file;
    params: values of its "params" (a profile's other choices are still tried); loopback: transmit data (`data_bytes` bytes a
    send, else what the profile's "loopback" says)
    through a profile and receive them. Returns a Check"""
    import rpps  # noqa: F401 (every domain registered)
    ref = str(ref)
    if ref.endswith(".json"):
        path = Path(ref).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{ref}: no such file")
        root, parts = _root_of(path)
        with _layer(root):
            return _check("/".join(parts), parts[0], "/".join(parts[1:]), path, loopback, data_bytes, params)
    domain, _, name = ref.strip("/").partition("/")
    if domain not in _config.domains() or not name or (domain != "profile" and _config.find(domain, name) is None):
        domain, name = "profile", ref.strip("/")
    file = _config.find(domain, name)
    if file is None:
        raise FileNotFoundError(f"{ref}: no definition{_config.hint(domain, name, _config.ls(domain))}")
    return _check(f"{domain}/{name}", domain, name, file, loopback, data_bytes, params)

def _root_of(path):
    """(the config directory a definition file is in, its parts below it without ".json"): the folder holding the
    resource's folder; a profile's folder first, since a family may be named like a resource"""
    for root in _config.roots():
        if path.is_relative_to(Path(root).resolve()):
            return Path(root).resolve(), path.relative_to(Path(root).resolve()).with_suffix("").parts
    found = [(d.parent, path.relative_to(d.parent).with_suffix("").parts) for d in path.parents if d.name in _config.domains()]
    found.sort(key=lambda f: f[1][0] != "profile") # (stable: else the nearest)
    if not found:
        raise ConfigError(f"{path}: not in a config directory (<dir>/<resource>/.../{path.name}, resource one of "
                          f"{_config.domains()}), so the folder can't say what it is")
    return found[0]

@contextlib.contextmanager
def _layer(root):
    """`root` searched first, for the call"""
    saved = list(_config.current._EXTRA)
    _config.current._EXTRA.insert(0, Path(root))
    try:
        yield
    finally:
        _config.current._EXTRA[:] = saved

@contextlib.contextmanager
def _noting(found, tag=""):
    """The ConfigWarnings and the error of what runs within, added to the Check `found`, once each"""
    def add(items, text):
        if not any(x == text or x.startswith(text + " (with ") for x in items):
            items.append(text + tag)
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        try:
            yield
        except (ConfigError, FileNotFoundError) as e:
            add(found.errors, str(e))
        except Exception as e: # (a mistake no loader foresaw: its type says what kind)
            add(found.errors, f"{type(e).__name__}: {e}")
    for w in got:
        if issubclass(w.category, ConfigWarning):
            add(found.warnings, str(w.message))

def _check(full, domain, name, file, loopback, n_bytes, params):
    found = Check(full, str(file))
    if domain != "profile":
        with _noting(found):
            obj = _config.read(file)
            _config.load(domain, name, params={**_config.examples(obj), **params})
        return found
    base, tries = None, [{}]
    with _noting(found):
        obj = _config.read(file)
        base = {**{k: v for k, v in _config.examples(obj).items() if v is not None}, **params}
        tries = [{k: v for k, v in t.items() if k not in params} for t in variants(name, detected=True)]
    if base is None:
        return found
    for i, t in enumerate(tries):
        values = {**base, **t}
        differs = {k: v for k, v in t.items() if i and values[k] != tries[0].get(k)}
        tag = f" (with {', '.join(f'{k}={v}' for k, v in differs.items())})" if differs else ""
        p = None
        with _noting(found, tag):
            p = load(name, **values)
            info(name, **values)
            p.rx()
        found.variants += p is not None
        if i == 0 and p is not None:
            found.steps = _steps_of(p)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConfigWarning) # (said by the load)
                    p.tx()
                found.transmits = True
            except Exception as e:
                found.transmits = str(e)
    if found.ok:
        req = _config.read(file).get("requires") or {}
        if left := [k for k in ("Fs", "bw") if req.get(k) is None]:
            found.warnings.append(f"{full}: requires says no {' or '.join(left)}: rp.profile.Decoder (rx of a signals "
                                  "file, the monitor) takes it from the samples, which may not be what the profile needs")
        with _noting(found):
            found.unreachable = unreachable(name)
    if loopback and found.ok:
        if found.transmits is not True:
            found.loopback = {"error": f"it does not transmit ({found.transmits})"}
        else:
            spec = _config.read(file).get("loopback") or {}
            if bad := sorted(set(spec) - LOOPBACK):
                found.errors.append(f"{full}: loopback takes {sorted(LOOPBACK)}, not {bad}")
            else:
                if n_bytes is not None:
                    spec = {**{k: v for k, v in spec.items() if k != "bits"}, "bytes": n_bytes}
                found.loopback = _loopback(name, {**base, **spec.get("params", {}), **params}, spec)
    return found

def _steps_of(p):
    def row(st, branch=None):
        return {"id": st.id, "category": st.category, "kind": st.kind, "takes": getattr(st.takes, "name", "?"),
                "gives": getattr(st.gives, "name", "?"), **({"branch": branch} if branch else {})}
    out = []
    for st in p.steps:
        if st.category == "branch":
            out += [row(s, name) for name, chain in st.obj.items() for s in chain]
        else:
            out.append(row(st))
    return out

# ---- loopback

LOOPBACK = {"params", "bytes", "bits", "frames", "data", "fields", "branches", "plan", "rate", "comment"}

def _data(kind, n, rng):
    """n bits to send: random, MPEG transport packets, or text"""
    if kind == "random":
        return rng.integers(0, 2, n).astype(bool)
    size = (n + 7)//8
    if kind == "ts":
        x = rng.integers(0, 256, size).astype(np.uint8)
        x[::188] = 0x47
    elif kind == "text":
        x = np.frombuffer(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ ", np.uint8)[rng.integers(0, 27, size)]
    else:
        raise ConfigError(f"loopback data is random, ts or text, not {kind!r}")
    return np.unpackbits(x)[:n].astype(bool)

def send(name, params, spec, baud):
    """(the transmitted blocks, the bits sent, in the runs a receiver gives back)"""
    rng = np.random.default_rng(1)
    tx = load(name, **params).tx()
    kind, frames = spec.get("data", "random"), int(spec.get("frames", 1))
    fields = {"fields": spec["fields"]} if "fields" in spec else {}
    branches = spec.get("branches")
    bits = int(spec["bits"]) if "bits" in spec else 8*int(spec.get("bytes", settings.check.BYTES))
    parts, sent = [], []
    if (named := spec.get("plan")) is not None: # (one send of `frames` frames of the transmitter's plan)
        uses = [n for k in range(frames) for n in tx.plan.entry(k).branches.values() if n is not None]
        data = {n: [_data(kind, int(b), rng) for _ in range(uses.count(n) if n in tx.plan.data else frames)]
                for n, b in named.items()} # (a branch's: as many as it may draw on)
        parts.append(tx(data, frames=frames, rate=spec.get("rate", baud or 1.0), **fields))
        sent += [x for n, v in data.items() for x in v[:len(v) - len(tx.chains[n].queue if n in tx.chains else ())]]
        frames = 0
    for k in range(frames):
        if branches:
            data = {b: _data(kind, int(n), rng) for b, n in branches.items()}
            sent += data.values()
            parts.append(tx(data, rate=spec.get("rate", baud or 1.0), **fields))
        else:
            x = _data(kind, bits, rng)
            sent.append(x)
            data = Data(np.packbits(x).tobytes() if bits % 8 == 0 else x, Fs=spec.get("rate", baud or 1e6), sps=1,
                        flush=k == frames - 1, **({"stream": data.stream} if k else {}))
            parts.append(tx(data, **fields))
    if hasattr(tx, "flush"): # (a burst or branch transmitter keeps what comes before the next start)
        parts.append(tx.flush())
    return [p for p in parts if p is not None and len(p)], sent

def _loopback(name, params, spec):
    out = {"samples": 0, "bits": 0, "recovered": None, "steps": [], "messages": {}, "params": spec.get("params", {}),
           "error": None}
    stage = "transmit"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConfigWarning)
            baud = info(name, **params).requires.get("baud")
            parts, sent = send(name, params, spec, baud)
            if not parts:
                out["error"] = "nothing was transmitted (give more data)"
                return out
            x = np.concatenate([np.asarray(p.data).reshape(-1) for p in parts])
            out["samples"] = len(x)
            stage = "receive"
            quiet = np.zeros(2048, x.dtype)
            air = np.concatenate((quiet, x, quiet))
            if air.dtype.kind in "fc": # (a little noise: detectors measure the floor)
                rng = np.random.default_rng(2)
                noise = rng.standard_normal(len(air)) + (1j*rng.standard_normal(len(air)) if np.iscomplexobj(air) else 0)
                air = (air + 1e-3*np.sqrt(np.mean(np.abs(x)**2))*noise).astype(x.dtype)
            rx = load(name, **params).rx()
            d = Data(air, Fs=parts[0].Fs, sps=parts[0].sps, flush=True)
            takes = rx.ops[0][1].takes(False) if rx.ops else None
            rep = Rep.SAMPLES if takes is None or Rep.SAMPLES in takes else parts[0].REP # (samples at 1 a symbol too)
            got = rx(d.derive(d.data, d.CAT, d.DT, rep=rep))
            out["steps"] = _read(rx)
            messages = rx.take_messages()
    except Exception as e:
        out["error"] = f"{stage}: {type(e).__name__}: {e}"
        return out
    for m in messages:
        n, ok = out["messages"].get(m.kind, (0, 0))
        out["messages"][m.kind] = (n + 1, ok + (m.crc_ok is not False))
    bits = _bits(got)
    out["bits"] = len(bits)
    # What came out: the runner's output, and each message's payload (a framed profile's data), apart
    have = b"\x02".join([bits.astype(np.uint8).tobytes(),
                        *(np.unpackbits(np.frombuffer(bytes(m.payload), np.uint8)).tobytes() for m in messages
                          if m.payload is not None and len(m.payload))])
    chunks = []
    for x in sent: # (a short frame's own length a piece)
        want, n = x.astype(np.uint8).tobytes(), min(settings.check.CHUNK, len(x))
        chunks += [want[i:i + n] for i in range(0, len(want) - n + 1, n)] if n >= 8 else []
    if chunks:
        out["recovered"] = (sum(c in have for c in chunks), len(chunks))
    return out

def _bits(got):
    """The hard bits of whatever a runner gave: one block, a list (bursts), or a dict (branches)"""
    if isinstance(got, dict):
        got = list(got.values())
    if isinstance(got, (list, tuple)):
        return np.concatenate([_bits(g) for g in got] or [np.zeros(0, bool)])
    x = np.asarray(got.data).reshape(-1)
    return x < 0 if x.dtype.kind == "f" else x.astype(bool) if x.dtype.kind in "bui" else np.zeros(0, bool)

def _read(rx):
    """[(step id, items it read)] of a receive runner's steps, a branch's after the trunk's; [] where it can't say (a
    burst's chains are made per burst: the last one's)"""
    out = []
    def walk(r):
        if r is None:
            return
        if hasattr(r, "slots"):
            seen = set()
            for s in r.slots:
                if s.step.id not in seen and not s.step.id.startswith("_"):
                    seen.add(s.step.id)
                    out.append((s.step.id, int(s.in_end or 0)))
        for attr in ("pre", "trunk", "last", "chain"):
            walk(getattr(r, attr, None))
        for c in (getattr(r, "chains", None) or {}).values():
            walk(c)
    walk(rx)
    return out

def _loop_text(b):
    if b.get("error"):
        return [f"loopback: {b['error']}"]
    given = "".join(f", {k}={v}" for k, v in b["params"].items())
    out = [f"loopback: {b['samples']} samples{given}, {b['bits']} items out"]
    out.append("  read by step: " + ", ".join(f"{i} {n}" for i, n in b["steps"]))
    idle = [i for i, n in b["steps"] if not n]
    if idle:
        out.append(f"  nothing reached step {idle[0]!r}")
    if b["messages"]:
        out.append("  messages: " + ", ".join(f"{k} {n} ({ok} passed)" for k, (n, ok) in b["messages"].items()))
    if b["recovered"]:
        got, of = b["recovered"]
        out.append(f"  sent data found in the output: {got} of {of} pieces")
    out.append("  (a loopback shows the profile agrees with itself, not with the standard: test it against packets written from the "
               "standard's text or sample data)")
    return out
