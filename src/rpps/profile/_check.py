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

    "loopback": {"params": {"center": 0},    the params a transmission is received with (its own output, not the audio)
                 "bytes": 20,                 how much data a send (or "bits": n)
                 "frames": 8,                 how many sends
                 "data": "ts",                random (default), "ts" (188-byte packets behind 0x47), "space" (CCSDS space
                                              packets, 7 to 512 bytes, their primary headers whole) or "text" (letters)
                 "fields": {"df": 17},        every send's header fields
                 "branches": {"data": 1496},  a profile that transmits frames of branches: each branch's bits a send
                 "plan": {"ccch": 184},       or of its plan (or counters): `frames` of it in one send, each item
                                              it names (or a branch draws on) n bits
                 "rate": 4800,                with it: the data's rate
                 "continuous": 0.05,          a transmitter that never stops (its "idle"): the sends go into one stream, this many
                                              seconds of idle before, between and after them
                 "unframed": true}            bits with no frame, so no way to tell where a byte starts (a sync that loses a
                                              number of bits not a multiple of 8 reverses octets across the cut): the
                                              data coming back misaligned is not an error

What `check` is given (params, `data_bytes`) goes over what the profile says. `fields` goes over its "fields" and each
one is compared with what the messages received say: a dict is every send's header fields (as `tx(fields=...)` takes
them), a list one dict a send, as many sends.

    r = rp.profile.check("ais/classa", loopback=True, fields=[{"mmsi": 123456789}, {"mmsi": 987654321}])

`air` sends the same transmission through a pysdrlib air (pysdrlib.air, on its samples clock: exact and repeatable) as
a receiver would hear it: after each lead of quiet in `settings.check.AIR_LEADS` and once ending with the signal, read in
blocks of `AIR_BLOCK` samples, with noise at `snr` dB (over the sample rate) and the transmitter `offset` Hz off when
given. Also when given: the carrier moving `drift` Hz/s, the signal `delay` samples (a fraction) late (the noise then
`settings.check.AIR_DELAY_SNR` dB down unless `snr` says), the two ends'
sample clocks `clock` ppm apart (the carrier is `offset`'s), and `channel`, a stage of `rpps.signal` (multipath,
fading: `rpps.signal.channel`). A receiver's output must not depend on where a signal starts or on the blocks: a run that finds less than the
plain loopback is a warning.
"""
import contextlib
import itertools
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .. import _config, _strings
from ..base.data import Data
from ..base.types import Rep
from ..errors import ConfigError, ConfigWarning
from ..math.fft import fft, ifft
from ..signal.sample.fractional import fractional_resample
from . import settings
from .catalogue import info, unreachable, variants
from .profile import load
from .runner import Runner

_s = _strings.of(__name__)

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
        self.abstract = False # A parent for other definitions to extend: only that it reads was checked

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
        if self.abstract:
            out.append("note: " + _s.abstract_parent_checked())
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

def check(ref, loopback=False, data_bytes=None, air=None, fields=None, **params):
    """Check a definition (see module). ref: a profile's name, "<resource>/<name>", or the path of a .json file;
    params: values of its "params" (a profile's other choices are still tried); loopback: transmit data (`data_bytes` bytes a
    send, else what the profile's "loopback" says)
    through a profile and receive them; air: also through a pysdrlib air, a dict ({} for the defaults: "leads", "block",
    "snr", "offset", "drift", "delay", "clock", "channel"; see the module); fields: a loopback with these header fields,
    compared with those received (see the module). Returns a Check"""
    import rpps  # noqa: F401 (every domain registered)
    ref, loopback = str(ref), loopback or air is not None or fields is not None
    if ref.endswith(".json"):
        path = Path(ref).resolve()
        if not path.is_file():
            raise FileNotFoundError(_s.no_such_file(ref=ref))
        root, parts = _root_of(path)
        with _layer(root):
            return _check("/".join(parts), parts[0], "/".join(parts[1:]), path, loopback, data_bytes, params, air, fields)
    domain, _, name = ref.strip("/").partition("/")
    if domain not in _config.domains() or not name or (domain != "profile" and _config.find(domain, name) is None):
        domain, name = "profile", ref.strip("/")
    file = _config.find(domain, name)
    if file is None:
        raise FileNotFoundError(_s.no_definition(ref=ref, config_hint_domain=_config.hint(domain, name, _config.ls(domain))))
    return _check(f"{domain}/{name}", domain, name, file, loopback, data_bytes, params, air, fields)

def _root_of(path):
    """(the config directory a definition file is in, its parts below it without ".json"): the folder holding the
    resource's folder; a profile's folder first, since a family may be named like a resource"""
    for root in _config.roots():
        if path.is_relative_to(Path(root).resolve()):
            return Path(root).resolve(), path.relative_to(Path(root).resolve()).with_suffix("").parts
    found = [(d.parent, path.relative_to(d.parent).with_suffix("").parts) for d in path.parents if d.name in _config.domains()]
    found.sort(key=lambda f: f[1][0] != "profile") # (stable: else the nearest)
    if not found:
        raise ConfigError(_s.not_in_a_config_directory_dir(path=path, path_name=path.name, config_domains=_config.domains()))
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

def _check(full, domain, name, file, loopback, n_bytes, params, air=None, fields=None):
    found = Check(full, str(file))
    with _noting(found):
        if _config.expand(file).get("abstract"): # (a parent only its children load: it has to read, and that is all there is to check)
            found.abstract = True
            return found
    if found.errors:
        return found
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
    if found.ok and found.transmits is True:
        for st in found.steps:
            if (st["category"], st["kind"]) == ("signal", "conjugate"):
                found.warnings.append(f"{full}: step {st['id']!r} (signal conjugate) is receive-only, and the profile transmits: what it "
                                      "sends is mirrored from what it receives. A loopback need not show it. Put the inversion where both "
                                      "directions have it (a constellation's mapping, a carrier's \"opposite\"), or take the transmitter out")
    if found.ok:
        req = _config.read(file).get("requires") or {}
        if left := [k for k in ("Fs", "bw") if req.get(k) is None]:
            found.warnings.append(f"{full}: requires says no {' or '.join(left)}: rp.profile.Decoder (rx of a signals "
                                  "file, the monitor) takes it from the samples, which may not be what the profile needs")
        with _noting(found):
            found.unreachable = unreachable(name)
    if loopback and found.ok:
        spec = _config.read(file).get("loopback") or {}
        sends = found.transmits
        if sends is not True and isinstance(spec, dict) and spec.get("params"): # (a transmitter's own choices)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConfigWarning)
                    load(name, **{**base, **spec["params"], **params}).tx()
                sends = True
            except Exception:
                pass
        if sends is not True:
            found.loopback = {"error": f"it does not transmit ({found.transmits})"}
        elif bad := sorted(set(spec) - LOOPBACK):
            found.errors.append(f"{full}: loopback takes {sorted(LOOPBACK)}, not {bad}")
        else:
            if n_bytes is not None:
                spec = {**{k: v for k, v in spec.items() if k != "bits"}, "bytes": n_bytes}
            if fields is not None:
                spec = {**spec, "fields": fields, **({"frames": len(fields)} if isinstance(fields, list) else {})}
            found.loopback = _loopback(name, {**base, **spec.get("params", {}), **params}, spec, air,
                                       fields is not None)
            for name_, sent_, got_, same_ in found.loopback.get("fields") or ():
                if not same_:
                    found.errors.append(f"{full}: field {name_}: sent {_values(sent_)}, "
                                        + (f"received {_values(got_)}" if got_ else "and no message received has it"))
            if found.loopback.get("error"):
                found.errors.append(f"{full}: the loopback failed: {found.loopback['error']}")
            best = found.loopback.get("recovered")
            passed = any(ok for _, ok in found.loopback["messages"].values())
            if best and best[1] and best[0] <= best[1]//2 and not passed and not spec.get("unframed"): # (the loopback's own test: most of the data, or a message)
                found.errors.append(f"{full}: the loopback got back {best[0]} of {best[1]} pieces of the data and no message passed")
            for label, r in (found.loopback.get("air") or {}).get("runs", []):
                if best and (r is None or r[0] < best[0]):
                    found.warnings.append(f"{full}: over the air, {label}: {r[0] if r else 0} of {best[1]} pieces found "
                                          f"({best[0]} without it): it depends on where the signal starts or ends, the "
                                          "blocks, or the noise")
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

AIR = {"leads", "block", "snr", "offset", "drift", "delay", "clock", "channel"}

LOOPBACK = {"params", "bytes", "bits", "frames", "data", "fields", "branches", "plan", "rate", "unframed", "continuous", "comment"}

_TEXT = np.frombuffer(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ ", np.uint8)

def _ts(size, rng):
    x = rng.integers(0, 256, size).astype(np.uint8)
    x[::188] = 0x47
    return x

# What `loopback` data can be: bytes of `size`, made from the generator
_DATA = {"ts": _ts, "space": lambda size, rng: _space_packets(size, rng),
         "text": lambda size, rng: _TEXT[rng.integers(0, 27, size)]}

def _data(kind, n, rng):
    """n bits to send: random, MPEG transport packets, space packets or text"""
    if kind == "random":
        return rng.integers(0, 2, n).astype(bool)
    if kind not in _DATA:
        raise ConfigError(_s.loopback_data_is_random_not(join_data=', '.join(_DATA), kind=kind))
    return np.unpackbits(_DATA[kind]((n + 7)//8, rng))[:n].astype(bool)

def _space_packets(size, rng):
    """`size` bytes of CCSDS space packets (CCSDS 133.0-B-2 4.1): each a primary header (version 0, telemetry, APID 0 to
    2046 (2047 is idle), unsegmented, its count, its data's length less one) and random data, 7 to 512 bytes (under 7
    bytes left: none)"""
    out, k = [], 0
    while size >= 7:
        n = size if size < 7 + 519 else int(rng.integers(7, 513)) # (a last one that fits exactly, 7 bytes at least)
        n = n if size - n >= 7 or size - n == 0 else size - 7
        apid = int(rng.integers(0, 2047))
        head = [(apid >> 8) & 0x07, apid & 0xFF, 0xC0 | ((k >> 8) & 0x3F), k & 0xFF, ((n - 7) >> 8) & 0xFF, (n - 7) & 0xFF]
        out.append(np.concatenate((np.array(head, np.uint8), rng.integers(0, 256, n - 6).astype(np.uint8))))
        size, k = size - n, (k + 1) % 16384
    return np.concatenate(out) if out else np.zeros(0, np.uint8)

def send(name, params, spec, baud, sent):
    """The transmitted blocks, one at a time as they are made (a long transmission is never all in memory unless the
    caller keeps them). `sent` is filled with the bits sent, in the runs a receiver gives back"""
    rng = np.random.default_rng(1)
    if spec.get("continuous") is not None:
        yield from _stream(name, params, spec, baud, sent, rng)
        return
    tx = load(name, **params).tx()
    kind, frames = spec.get("data", "random"), int(spec.get("frames", 1))
    given = spec.get("fields")
    fields = {"fields": given} if "fields" in spec else {}
    branches = spec.get("branches")
    bits = int(spec["bits"]) if "bits" in spec else 8*int(spec.get("bytes", settings.check.BYTES))
    payload = spec.get("payload")
    if payload is not None:
        if branches or spec.get("plan") is not None:
            raise ConfigError(_s.profile_it_transmits_data_by_branch(name=name))
        bits = 8*len(payload)
    data = None
    if (named := spec.get("plan")) is not None: # (one send of `frames` frames of the transmitter's plan)
        planned = () if tx.plan is None else tx.plan.data # (without a plan: the branch step's counters)
        uses = [n for k in range(frames) for n in tx.plan.entry(k).branches.values() if n is not None] if planned else []
        data = {n: [_data(kind, int(b), rng) for _ in range(uses.count(n) if n in planned else frames)]
                for n, b in named.items()} # (a branch's: as many as it may draw on)
        yield from _kept([tx(data, frames=frames, rate=spec.get("rate", baud or 1.0), **fields)])
        sent += [x for n, v in data.items() for x in v[:len(v) - len(tx.chains[n].queue if n in tx.chains else ())]]
        frames = 0
    for k in range(frames):
        if isinstance(given, list):
            fields = {"fields": given[k]}
        if branches:
            data = {b: _data(kind, int(n), rng) for b, n in branches.items()}
            sent += data.values()
            yield from _kept([tx(data, rate=spec.get("rate", baud or 1.0), **fields)])
        else:
            x = _data(kind, bits, rng) if payload is None else np.unpackbits(np.frombuffer(payload, np.uint8)).astype(bool)
            sent.append(x)
            data = Data(np.packbits(x).tobytes() if bits % 8 == 0 else x, Fs=spec.get("rate", baud or 1e6), sps=1,
                        flush=k == frames - 1, **({"stream": data.stream} if k else {}))
            yield from _kept(tx.blocks(data, **fields) if isinstance(tx, Runner) else [tx(data, **fields)])
    if hasattr(tx, "flush"): # (a burst or branch transmitter keeps what comes before the next start)
        yield from _kept([tx.flush()])

def _stream(name, params, spec, baud, sent, rng):
    """The sends as one stream that never stops (rpps.profile.Encoder with continuous=True): `continuous` seconds of the
    profile's idle before, between and after them"""
    from .encoder import Encoder
    enc = Encoder(name, spec.get("rate", baud or 1e6), continuous=True, **params)
    kind, gap = spec.get("data", "random"), float(spec["continuous"])
    bits = int(spec["bits"]) if "bits" in spec else 8*int(spec.get("bytes", settings.check.BYTES))
    fields = spec.get("fields")
    yield from _kept([enc.fill(seconds=gap)])
    for k in range(int(spec.get("frames", 1))):
        payload = spec.get("payload")
        x = _data(kind, bits, rng) if payload is None else np.unpackbits(np.frombuffer(payload, np.uint8)).astype(bool)
        bits = len(x)
        sent.append(x)
        yield from _kept([enc.bits(np.packbits(x).tobytes() if bits % 8 == 0 else x, fields[k] if isinstance(fields, list) else fields), enc.fill(seconds=gap)])
    yield from _kept([enc.flush()])

def _kept(parts):
    """What of a transmitter's output is samples"""
    return (p for p in parts if p is not None and len(p))

def _like(part):
    """What the receiver needs of a transmitted block besides its samples: its rate, samples a symbol and representation"""
    return SimpleNamespace(Fs=part.Fs, sps=part.sps, REP=part.REP)

def _arrays(holder, rest, quiet):
    """The transmission as flat arrays between two quiet stretches, each given up as soon as it has been taken: a
    transmission of many millions of samples is in memory a block at a time (`holder`: [the first block])"""
    yield quiet
    for p in itertools.chain(map(holder.pop, [0]), rest):
        a = np.asarray(p.data).reshape(-1)
        del p
        yield a
        del a # (given up before the next is made)
    yield quiet

def _leaves(fields):
    """A dict of header fields as (name, value), those given by step ({step: {field: value}}) by their own names"""
    for k, v in fields.items():
        if isinstance(v, dict):
            yield from _leaves(v)
        else:
            yield k, v

def _plain(v):
    """A field's value as JSON holds it, so what was sent and what was read compare"""
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).hex()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v.item() if isinstance(v, np.generic) else v

def _values(vs):
    text = ", ".join(str(v) for v in vs[:8])
    return text + (f" and {len(vs) - 8} more" if len(vs) > 8 else "")

def _same(sent, got):
    """Whether a value read is the one sent: a record may say more than was given (defaults), a text lose its padding"""
    if isinstance(sent, dict) and isinstance(got, dict):
        return all(k in got and _same(v, got[k]) for k, v in sent.items())
    if isinstance(sent, list) and isinstance(got, list):
        return len(sent) == len(got) and all(map(_same, sent, got))
    if isinstance(sent, str) and isinstance(got, str):
        return sent.rstrip() == got.rstrip()
    return bool(sent == got)

def _compared(given, messages):
    """[(field, the values sent, the values received, whether they are the same)] of each field a loopback was given.
    Received: by the first kind of message that says them as they were sent, else the first that has the field at all"""
    sends = given if isinstance(given, list) else [given]
    sent, got = {}, {}
    for f in sends:
        for k, v in _leaves(f):
            sent.setdefault(k, []).append(_plain(v))
    for m in messages:
        if m.crc_ok is not False:
            for k, v in _leaves(dict(m.fields or {})):
                if k in sent:
                    got.setdefault(k, {}).setdefault(m.kind, []).append(_plain(v))
    out = []
    for k, vs in sent.items():
        def same(have):
            if isinstance(given, list):
                return len(have) == len(vs) and all(map(_same, vs, have))
            return bool(have) and all(_same(vs[0], v) for v in have)
        kinds = list(got.get(k, {}).values())
        have = next((h for h in kinds if same(h)), kinds[0] if kinds else [])
        out.append((k, vs, have, same(have)))
    return out

def _loopback(name, params, spec, air=None, compare=False):
    out = {"samples": 0, "bits": 0, "recovered": None, "steps": [], "messages": {}, "params": spec.get("params", {}),
           "error": None, "air": None}
    stage = "transmit"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConfigWarning)
            baud = info(name, **params).requires.get("baud")
            sent = []
            parts = send(name, params, spec, baud, sent)
            first = next(parts, None)
            if first is None:
                out["error"] = "nothing was transmitted (give more data)"
                return out
            like, quiet = _like(first), np.zeros(2048, np.asarray(first.data).dtype)
            heard = _arrays([first], parts, quiet)
            del first
            if air is not None: # (the transmission again, for each run: all of it is kept)
                heard = np.concatenate(list(heard))
                x = heard[len(quiet):len(heard) - len(quiet)]
                stage = "receive"
                got, rx, _ = _receive(name, params, like, [heard], noise=1e-3, block=settings.check.BLOCK)
                out["samples"] = len(x)
                if x.dtype.kind in "fc":
                    stage = "the air"
                    out["air"] = _over_air(name, params, like, x, sent, dict(air))
            else:
                stage = "receive"
                got, rx, out["samples"] = _receive(name, params, like, heard, noise=1e-3, block=settings.check.BLOCK)
                out["samples"] -= 2*len(quiet)
            out["steps"] = _read(rx)
    except Exception as e:
        out["error"] = f"{stage}: {type(e).__name__}: {e}"
        return out
    got_out, messages = got
    for m in messages:
        n, ok = out["messages"].get(m.kind, (0, 0))
        out["messages"][m.kind] = (n + 1, ok + (m.crc_ok is not False))
    out["bits"] = len(hard_bits(got_out))
    out["recovered"] = _found(sent, got_out, messages)
    if compare:
        out["fields"] = _compared(spec["fields"], messages)
    return out

def _blocks(chunks, step):
    """(block, last) of `step` samples out of arrays of any length, the last block the short one left (step None: all in
    one). Only a block's worth is copied: a chunk of millions of samples is cut, not joined"""
    if step is None:
        yield np.concatenate([np.asarray(c) for c in chunks] or [np.zeros(0, np.complex64)]), True
        return
    held, n, prev, dtype = [], 0, None, np.complex64
    for c in chunks:
        dtype = c.dtype
        if len(c):
            held.append(c)
            n += len(c)
        while n >= step:
            take, need = [], step
            while need:
                c = held[0]
                if len(c) <= need:
                    take.append(held.pop(0))
                    need -= len(c)
                else:
                    take.append(c[:need])
                    held[0], need = c[need:], 0
            n -= step
            if prev is not None:
                yield prev, False
            prev = take[0].copy() if len(take) == 1 else np.concatenate(take) # (not a view: that holds all of its chunk)
        del c
    tail = np.concatenate(held) if held else np.zeros(0, dtype)
    if len(tail) or prev is None:
        if prev is not None:
            yield prev, False
        yield tail, True
    else:
        yield prev, True

def _receive(name, params, like, chunks, noise=0.0, block=None, seed=2):
    """((the runner's outputs, its messages), the runner, the samples read) of the samples in `chunks` (arrays), `block`
    samples a call (None: one), a little noise (`noise` of the level of the first that has any) added a call at a time:
    the detectors measure the floor"""
    sigma, level, rng = 0.0, None, np.random.default_rng(seed)
    def noisy(v):
        nonlocal sigma, level
        if noise and level is None and v.dtype.kind in "fc" and v.any():
            level = float(np.sqrt(np.mean(np.abs(v[::max(1, len(v)//(1 << 20))])**2))) # (from a million samples at most)
            sigma = noise*level
        if not sigma:
            return v
        draws = rng.standard_normal(len(v)*(2 if np.iscomplexobj(v) else 1), np.float32)
        if np.iscomplexobj(v): # (the real parts drawn first, then the imaginary)
            n = np.empty(len(v), np.complex64)
            n.real, n.imag = draws[:len(v)], draws[len(v):]
        else:
            n = draws
        n *= np.float32(sigma)
        n += v
        return n.astype(v.dtype, copy=False)
    rx = load(name, **params).rx()
    takes = rx.ops[0][1].takes(False) if rx.ops else None
    rep = Rep.SAMPLES if takes is None or Rep.SAMPLES in takes else like.REP # (samples at 1 a symbol too)
    outs, messages, stream, count = [], [], None, 0
    for x, last in _blocks(chunks, block):
        count += len(x)
        d = Data(noisy(x), Fs=like.Fs, sps=like.sps, flush=last, stream=stream)
        stream = d.stream
        outs.append(rx(d.derive(d.data, d.CAT, d.DT, rep=rep)))
        messages += rx.take_messages()
    return ((outs[0] if len(outs) == 1 else [o for o in outs if o is not None]), messages), rx, count

def _found(sent, got, messages):
    """(pieces of the sent data found in the output or the messages' payloads, of) or None"""
    have = b"\x02".join([hard_bits(got).astype(np.uint8).tobytes(),
                        *(np.unpackbits(np.frombuffer(bytes(m.payload), np.uint8)).tobytes() for m in messages
                          if m.payload is not None and len(m.payload))])
    chunks = []
    for x in sent: # (a short frame's own length a piece)
        want, n = x.astype(np.uint8).tobytes(), min(settings.check.CHUNK, len(x))
        chunks += [want[i:i + n] for i in range(0, len(want) - n + 1, n)] if n >= 8 else []
    found, at = 0, 0
    for c in chunks: # (in the order sent they are found in order: look on from the last one first)
        i = have.find(c, at)
        i = have.find(c) if i < 0 else i
        found += i >= 0
        at = i if i >= 0 else at
    return (found, len(chunks)) if chunks else None

def _over_air(name, params, like, x, sent, air):
    """The transmission through a pysdrlib air (samples clock: exact, repeatable), received in blocks with each lead of
    quiet before it and one that ends with it: {"block", "snr", "offset", "runs": [(label, (found, of) or None)]}.
    air: {"leads", "block", "snr" (dB, the signal's power over the noise's at the sample rate; None: a floor 60 dB
    down), "offset" (Hz, the transmitter's), "drift" (Hz/s), "delay" (samples), "clock" (ppm), "channel" (a stage)}"""
    from pysdrlib.air import Air
    c = settings.check
    leads, block = air.get("leads") or c.AIR_LEADS, int(air.get("block") or c.AIR_BLOCK)
    snr, offset = air.get("snr"), float(air.get("offset") or 0.0)
    if unknown := sorted(set(air) - AIR):
        raise ConfigError(_s.air_takes_not(sorted_air=sorted(AIR), unknown=unknown))
    channel = air.get("channel")
    drift, delay, clock = (float(air.get(k) or 0.0) for k in ("drift", "delay", "clock"))
    real = x.dtype.kind != "c" # (audio: the air carries it as I, the receiver takes I back)
    Fs, f0 = float(like.Fs), c.AIR_FREQ
    runs = [(f"lead {n}", n, c.AIR_TAIL) for n in leads] + [("ends with the signal", leads[-1], 0)]
    if delay and snr is None:
        snr = c.AIR_DELAY_SNR
    out = {"block": block, "snr": snr, "offset": offset, "drift": drift, "delay": delay, "clock": clock,
           "channel": None if channel is None else type(channel).__name__, "runs": []}
    level = float(np.sqrt(np.mean(np.abs(x)**2)))
    for k, (label, lead, tail) in enumerate(runs):
        total = lead + len(x) + tail
        step = c.AIR_STEP # (written a step, then heard: a ring holds 2^24 samples at most, a long transmission more)
        place = Air(f"rpps-check-{id(out)}-{k}", capacity=step + 1024)
        tx, rx_ch = place.tx_channel(Fs, f0 + offset, clock="samples"), place.rx_channel()
        whole = lambda a, b: np.concatenate((np.zeros(max(0, min(b, lead) - a), np.complex64),
                                             x[max(a - lead, 0):max(b - lead, 0)].astype(np.complex64),
                                             np.zeros(max(0, b - max(a, lead + len(x))), np.complex64)))
        try:
            heard = []
            for a in range(0, total, step):
                b = min(a + step, total)
                tx.write(whole(a, b))
                heard.append(rx_ch.receive(a, b - a, f0, Fs, "samples"))
            y = np.concatenate(heard) if heard else np.zeros(0, np.complex64)
        finally:
            tx.close()
            rx_ch.close()
        y = _impair(y, like, drift, delay, clock, channel)
        total = len(y)
        if snr is not None:
            rng = np.random.default_rng(3 + k)
            y = y + (level*10**(-snr/20)/np.sqrt(2)*(rng.standard_normal(total) + 1j*rng.standard_normal(total))).astype(np.complex64)
        y = y.real.astype(x.dtype) if real else y.astype(x.dtype)
        (got, messages), _, _ = _receive(name, params, like, [y], noise=0.0 if snr is not None else 1e-3, block=block, seed=3 + k)
        out["runs"].append((label, _found(sent, got, messages)))
    return out

def _impair(y, like, drift, delay, clock, channel):
    """What the air doesn't do, on what was heard: a carrier drifting, a fraction of a sample late, the sample clocks
    apart (a windowed sinc: linear interpolation would add a distortion no radio has) and a channel stage"""
    Fs = float(like.Fs)
    if drift:
        t = np.arange(len(y))/Fs
        y = (y*np.exp(1j*np.pi*drift*t*t)).astype(np.complex64)
    if delay: # (exactly, over the whole of it: no filter of its own for a receiver to fail on)
        keep = len(y) + max(int(np.ceil(delay)), 0) # (what ends the signal ends that much later)
        n = 1 << (keep + 64).bit_length() # (the next power of two up, with room: the delay is circular)
        y = ifft(fft(y, n)*np.exp(-2j*np.pi*np.fft.fftfreq(n)*delay))[:keep].astype(np.complex64)
    if channel is not None:
        y = np.asarray((Data(y, Fs=Fs, sps=like.sps, flush=True) + channel).data, np.complex64)
    if clock: # (the interpolator ends half its filter short of its input: quiet after, then the length that is due)
        ratio = 1 + clock*1e-6
        out = fractional_resample(np.concatenate((y, np.zeros(256, np.complex64))), ratio)
        y = np.asarray(out[:int(round(len(y)*ratio))], np.complex64)
    return y

def hard_bits(got):
    """The hard bits of whatever a runner or step gave (soft values by sign: positive is 0; integers nonzero): one block, a list
    (bursts, one after another), or a dict (branches)"""
    if isinstance(got, dict):
        got = list(got.values())
    if isinstance(got, (list, tuple)):
        return np.concatenate([hard_bits(g) for g in got] or [np.zeros(0, bool)])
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
    for name, sent, got, same in b.get("fields") or ():
        out.append(f"  field {name}: sent {_values(sent)}" + (": received" if same else
                   f": received {_values(got)}  <- differs" if got else ": no message received has it"))
    if b["recovered"]:
        got, of = b["recovered"]
        out.append(f"  sent data found in the output: {got} of {of} pieces")
    if a := b.get("air"):
        noise = "noise 60 dB down" if a["snr"] is None else f"{a['snr']:g} dB SNR"
        shift = f", the transmitter {a['offset']:g} Hz off" if a["offset"] else ""
        shift += f", drifting {a['drift']:g} Hz/s" if a["drift"] else ""
        shift += f", {a['delay']:g} samples late" if a["delay"] else ""
        shift += f", clocks {a['clock']:g} ppm apart" if a["clock"] else ""
        shift += f", through {a['channel']}" if a["channel"] else ""
        out.append(f"  over the air ({a['block']}-sample blocks, {noise}{shift}): " + ", ".join(
            f"{label} {r[0]} of {r[1]}" if r else f"{label} -" for label, r in a["runs"]))
    out.append("  (a loopback shows the profile agrees with itself, not with the standard: test it against packets written from the "
               "standard's text or sample data)")
    return out
