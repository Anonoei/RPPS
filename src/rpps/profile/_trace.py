"""`rpps trace`: a profile's receiver run on a capture (or on what the profile transmits, `loopback`) step by step.

A receiver that finds nothing gives nothing, and the step that lost the signal is rarely the last. `trace` runs the
profile up to each step in turn and says how much each gave: the first that gives none is where to look. `until` stops at a
step (its id); the output of that step is returned too (`Trace.out`), for a look at the samples or bits themselves.

A profile with branches (LTE, NR) is traced through each branch's steps too, as `branch/step` (`until="pdsch/order_d"`, or the
id alone where it is the only one): the branch is cut after the step and the others run whole, since a branch is driven by the
others' messages. A step that gives messages and no bits (a header) says how many.

    t = rp.profile.trace("ble/adv", x, Fs=4e6, sps=4)         # a capture
    t = rp.profile.trace("btbr/header", loopback=True, clk=5)  # what it transmits
    print(t.text())
"""
import copy
import warnings
from dataclasses import dataclass, field

import numpy as np

from .. import _config, _strings
from ..base.data import Data
from ..base.types import Rep
from ..errors import ConfigError, ConfigWarning
from ._check import hard_bits

_s = _strings.of(__name__)

def expected(value):
    """Bits from what a standard's sample data gives: a string of 0 and 1 (spaces and underscores ignored), "0x..." or
    "hex:..." hexadecimal (most significant bit first), a list or array of bits"""
    if isinstance(value, str):
        t = value.strip().replace(" ", "").replace("_", "")
        if t.lower().startswith(("0x", "hex:")):
            h = t.split("x", 1)[-1] if t.lower().startswith("0x") else t[4:]
            return np.array([int(b) for c in h for b in format(int(c, 16), "04b")], np.uint8)
        if set(t) - {"0", "1"}:
            raise ConfigError(_s.expected_bits_0_and_1_or(value=value))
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
    shown: dict = field(default_factory=dict) # {kind: [fields of its first messages]} (`show`)
    kept: dict = field(default_factory=dict) # {kind: [its first messages whole, as Message.to_dict]} (`show`)
    out: object = None # what the last step run gave
    why: list = field(default_factory=list) # What the first empty step says of why (its estimates), a line each
    match: list = field(default_factory=list) # `align`'s best matches of the last step's bits with the bits expected
    sent: object = None # a `loopback`'s transmitted signal, before the quiet and the noise (None: x was given)
    Fs: float = None # its sample rate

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
            out += [f"    {line}" for line in self.why]
        if self.match:
            e, n, sh, inv, order = self.match[0]
            what = "matches" if e == 0 else "is nearest to"
            out.append(f"  the last step's bits {what} the expected ones: {e} errors in {n} bits, {'inverted, ' if inv else ''}"
                       f"{'shifted ' + str(sh) + ' bits, ' if sh else ''}expected taken {order}".rstrip(", "))
            if (e or inv or sh or order != "as is") and len(self.match) > 1:
                e2, n2, sh2, inv2, order2 = next((m for m in self.match if not m[3] and m[4] == "as is" and m[2] == 0), self.match[1])
                out.append(f"  (as they are: {e2} errors in {n2})")
        if self.messages:
            out.append("  messages: " + ", ".join(f"{k} {n} ({ok} passed)" for k, (n, ok) in self.messages.items()))
        for kind, shown in self.shown.items():
            for m in shown:
                out.append(f"    {kind}: " + ", ".join(f"{k}={str(v)[:40]}" for k, v in m.items()))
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

def trace(name, x=None, Fs=None, sps=None, loopback=False, until=None, noise=1e-3, expect=None, set=None, show=0, **params):
    """Run the profile up to each of its steps (or `until`), on the samples `x` at `Fs` (and `sps` a symbol) or on what it
    transmits (`loopback`: its definition's "loopback" says what to send). `expect`: bits a standard's sample data gives
    (a 0/1 string, 0x hexadecimal or a list): the last step's output is matched against them, shifted, inverted or in
    another bit order, which names the mistake (Trace.match). `set`: {"step.key": value} changes a key of a step for this run
    alone ({"ac_wave.gate": 0.2}: try a setting without editing the profile). `show`: how many of the last step's messages
    of each kind to keep, with their fields (Trace.shown) and whole (Trace.kept). `loopback` as a dict changes what is sent
    from what the definition says: {"payload": bytes to send in each frame, "frames": how many, "fields": {header field: value}}.
    Returns a Trace"""
    from . import _check
    from .profile import Profile, load
    p = load(name, **params)
    specs = list(p.obj["steps"])
    clean = None # (what a loopback sent, before the quiet and the noise)
    if loopback:
        spec = {**(_config.read(_config.find("profile", name)).get("loopback") or {}), **(loopback if isinstance(loopback, dict) else {})}
        baud = _check.info(name, **params).requires.get("baud")
        parts = list(_check.send(name, {**spec.get("params", {}), **params}, spec, baud, []))
        if not parts:
            raise ConfigError(_s.profile_nothing_was_transmitted(name=name))
        x = np.concatenate([np.asarray(q.data).reshape(-1) for q in parts])
        Fs, sps = parts[0].Fs, parts[0].sps
        clean = x
        quiet = np.zeros(2048, x.dtype)
        x = np.concatenate((quiet, x, quiet))
        if x.dtype.kind in "fc" and noise:
            rng = np.random.default_rng(2)
            n = rng.standard_normal(len(x)) + (1j*rng.standard_normal(len(x)) if x.dtype.kind == "c" else 0)
            x = (x + noise*np.sqrt(np.mean(np.abs(x)**2))*n).astype(x.dtype)
    if x is None:
        raise ConfigError(_s.trace_give_samples_x_and_fs())
    if Fs is None:
        raise ConfigError(_s.trace_the_sample_rate_fs())
    if sps is None:
        sps = p.params.get("sps") # (the profile's, as rpps rx takes it)
    t = Trace(name)
    if clean is not None:
        t.sent, t.Fs = clean, Fs
    specs = _set(specs, set or {})
    targets = _targets(p, specs)
    names = [tg["label"] for tg in targets]
    if until is not None:
        hits = [i for i, tg in enumerate(targets) if until in (tg["label"], tg["id"])]
        if len(hits) != 1:
            raise ConfigError(_s.profile_step_its_steps(name=name, no_if_not='no' if not hits else 'several', until=until, join_names=', '.join(names)))
        last = hits[0] + 1
    else:
        last = len(targets)
    for k, tg in enumerate(targets[:last], 1):
        row = {"id": tg["label"], "kind": tg["kind"], "items": None, "unit": "", "note": ""}
        t.rows.append(row)
        obj = tg["cut"](copy.copy(dict(p.obj)), k == len(targets))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConfigWarning)
                q = Profile(name, _config.Keys(obj.items()) if hasattr(_config, "Keys") else obj, params=_config.declared(p.obj))
                rx = q.rx()
                takes = rx.ops[0][1].takes(False) if rx.ops else None
                d = Data(np.asarray(x), Fs=Fs, sps=sps or 1, flush=True)
                rep = Rep.SAMPLES if takes is None or Rep.SAMPLES in takes else d.REP
                got = rx(d.derive(d.data, d.CAT, d.DT, rep=rep))
                if tg["branch"] is not None and isinstance(got, dict):
                    got = got.get(tg["branch"], got)
                msgs = rx.take_messages() if hasattr(rx, "take_messages") else []
                if k == last:
                    t.out = got
                    for m in msgs:
                        n, ok = t.messages.get(m.kind, (0, 0))
                        t.messages[m.kind] = (n + 1, ok + (m.crc_ok is not False))
                        if show and len(t.shown.setdefault(m.kind, [])) < show:
                            t.shown[m.kind].append({"sample": m.sample, "crc_ok": m.crc_ok, **{k: v for k, v in m.fields.items()}})
                            t.kept.setdefault(m.kind, []).append(m.to_dict())
            row["items"], row["unit"] = _size(got)
            if not row["items"] and t.first_empty == row["id"]:
                t.why = _why(tg["kind"], tg["id"], got)
            if (bad := _failed(got)) is not None:
                row["note"] = f"({bad:.0%} failed to decode or check)"
            if k == last and expect is not None:
                t.match = align(hard_bits(got).astype(np.uint8), expected(expect))
            if not row["items"] and msgs: # (a header alone gives messages, no bits)
                row["note"] = f"(no data bits: {len(msgs)} messages)"
        except ConfigError as e:
            row["note"] = "(made with the step after it)" if tg["branch"] is None else f"ConfigError: {str(e)[:70]}"
        except Exception as e:
            row["note"] = f"{type(e).__name__}: {str(e)[:70]}"
    return t

def _failed(got):
    """The part of a step's output marked failed (a code's words that did not decode or check), None where none is"""
    from ..base.rpps import failed_of
    if not hasattr(got, "data"):
        return None
    mask = failed_of(got)
    if mask is None or not np.size(mask) or not np.any(mask):
        return None
    return float(np.mean(mask))

def _why_timing(e):
    best, gate = e.get("best"), e.get("gate")
    if e.get("phase") is not None or best is None or gate is None:
        return []
    if best <= 0:
        return ["no window had anything to time by: too few samples, or zeros"]
    return [f"symbol timing never started: the best symbol-rate line was {best:.2f}, under the gate {gate:g}",
            "check that the samples are at the profile's rate (sps samples a symbol); a signal with few transitions (unscrambled idle) has a weak line, and "
            "\"gate\": 0 on the step times it anyway"]

def _why_delimit(e):
    if e.get("frames") or "bits" not in e:
        return []
    if e.get("closest") is None:
        return [f"fewer bits than the {e['bits']}-bit word came in"]
    return [f"the {e['bits']}-bit word was nowhere: the closest place differs in {e['closest']} bits, {e['errors']} are allowed",
            "a word close to a match is bit errors; none near it is the wrong word, bit order or inversion, or an earlier "
            "sync locked on something else"]

def _why_frame(e):
    return [] if e.get("frames") else ["no frame was found: nothing reached the sync's threshold (or no whole frame fit)"]

def _why_find(e):
    return _why_delimit(e) if "bits" in e else _why_frame(e)

_WHY = {"sync timing": _why_timing, "sync find_word": _why_find}

def _why(kind, id_, got):
    """What a step that gave nothing says of why, from the estimates it left (stream.est)"""
    stream = getattr(got, "stream", None)
    est = getattr(stream, "est", None) or {}
    f = _WHY.get(kind)
    if f is None:
        return []
    e = est.get(id_) or next((v for k, v in est.items() if isinstance(v, dict) and f(v)), None)
    return f(e) if isinstance(e, dict) else []

_CATEGORIES = ("signal", "sync", "wave", "symbol", "code", "link", "source", "sink")

def _set(specs, changes):
    """The steps with `changes` ({"id.key": value}) made to the step that has that id (its kind where it has none: `burst.factor`;
    trunk or branch), on a copy"""
    specs = copy.deepcopy(specs)
    def steps(lst):
        for st in lst:
            yield st
            for sub in (st.get("branches") or {}).values():
                yield from steps(sub)
    for target, value in changes.items():
        sid, _, key = target.rpartition(".")
        if not sid:
            raise ConfigError(_s.trace_set_is_step_id_key(target=target))
        hit = [st for st in steps(specs) if (st.get("id") or next((v for k, v in st.items() if k in _CATEGORIES and isinstance(v, str)), None)) == sid]
        if len(hit) != 1:
            raise ConfigError(_s.trace_set_step(no_if_not='no' if not hit else 'several', sid=sid))
        hit[0][key] = value
    return specs

def _targets(p, specs):
    """[{"label", "id", "kind", "branch", "cut"}] of what trace runs in turn: each trunk step (the profile cut after it), and
    each step of each branch (that branch cut after it, the others whole: a branch is driven by the others' messages).
    `cut(obj, whole)` gives the definition with the steps after it left out, and what named them with them"""
    out = []
    k = 0 # (the definition's step: one may load as several, a find_word with the insert that puts its word back)
    for st in p.steps:
        if k and st.id == f"{p.steps[k - 1].id}.word":
            continue
        k += 1
        spec = specs[k - 1]
        if "branch" in spec and isinstance(spec.get("branches"), dict):
            for bname, bsteps in spec["branches"].items():
                for j, bs in enumerate(bsteps, 1):
                    if "id" not in bs:
                        continue
                    kind = next((f"{c} {bs[c]}" for c in ("sync", "wave", "symbol", "code", "link", "signal") if c in bs), "step")
                    out.append({"label": f"{bname}/{bs['id']}", "id": bs["id"], "kind": kind, "branch": bname,
                                "cut": lambda obj, whole, k=k, bname=bname, j=j: _cut_branch(obj, specs, k, bname, j)})
            continue
        out.append({"label": st.id, "id": st.id, "kind": f"{st.category} {st.kind}", "branch": None,
                    "cut": lambda obj, whole, k=k, n=len(specs): _cut_trunk(obj, specs, k, n)})
    return out

def _cut_trunk(obj, specs, k, n):
    obj["steps"] = specs[:k]
    for key in ("controls", "capture", "parallel"): # (they name steps that may be cut off)
        if k < n:
            obj.pop(key, None)
    return obj

def _cut_branch(obj, specs, k, bname, j):
    """The definition with branch `bname` cut after its step j, and the controls, selections and captures that name a step cut away
    left out"""
    steps = copy.deepcopy(specs[:k])
    br = steps[k - 1]
    cut = br["branches"][bname][j:]
    br["branches"][bname] = br["branches"][bname][:j]
    gone = {s["id"] for s in cut if "id" in s}
    for key in ("select", "take"):
        if key in br:
            br[key] = {b: v for b, v in br[key].items() if not (isinstance(v, dict) and v.get("step") in gone)}
    obj["steps"] = steps
    if gone:
        obj.pop("capture", None)
        obj.pop("parallel", None)
        ctl = {}
        for head, c in (obj.get("controls") or {}).items():
            if head in gone:
                continue
            c = copy.deepcopy(c)
            if isinstance(c.get("drive"), dict):
                c["drive"] = {t: v for t, v in c["drive"].items() if t not in gone}
            ctl[head] = c
        obj["controls"] = ctl
    return obj
