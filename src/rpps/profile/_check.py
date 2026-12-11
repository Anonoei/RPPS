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
                 "data": "ts",                random (default), "ts" (188-byte packets behind 0x47), "space" (CCSDS space
                                              packets, 7 to 512 bytes, their primary headers whole) or "text" (letters)
                 "fields": {"df": 17},        every send's header fields
                 "branches": {"data": 1496},  a profile that transmits frames of branches: each branch's bits a send
                 "plan": {"ccch": 184},       or of its plan (or counters): `frames` of it in one send, each item
                                              it names (or a branch draws on) n bits
                 "rate": 4800}                with it: the data's rate

What `check` is given (params, `data_bytes`) goes over what the profile says.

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
import warnings
from pathlib import Path

import numpy as np

from .. import _config
from ..base.data import Data
from ..base.types import Rep
from ..signal.sample.fractional import fractional_resample
from ..errors import ConfigError, ConfigWarning
from ..math.fft import fft, ifft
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

def check(ref, loopback=False, data_bytes=None, air=None, **params):
    """Check a definition (see module). ref: a profile's name, "<resource>/<name>", or the path of a .json file;
    params: values of its "params" (a profile's other choices are still tried); loopback: transmit data (`data_bytes` bytes a
    send, else what the profile's "loopback" says)
    through a profile and receive them; air: also through a pysdrlib air, a dict ({} for the defaults: "leads", "block",
    "snr", "offset", "drift", "delay", "clock", "channel"; see the module). Returns a Check"""
    import rpps  # noqa: F401 (every domain registered)
    ref, loopback = str(ref), loopback or air is not None
    if ref.endswith(".json"):
        path = Path(ref).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{ref}: no such file")
        root, parts = _root_of(path)
        with _layer(root):
            return _check("/".join(parts), parts[0], "/".join(parts[1:]), path, loopback, data_bytes, params, air)
    domain, _, name = ref.strip("/").partition("/")
    if domain not in _config.domains() or not name or (domain != "profile" and _config.find(domain, name) is None):
        domain, name = "profile", ref.strip("/")
    file = _config.find(domain, name)
    if file is None:
        raise FileNotFoundError(f"{ref}: no definition{_config.hint(domain, name, _config.ls(domain))}")
    return _check(f"{domain}/{name}", domain, name, file, loopback, data_bytes, params, air)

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

def _check(full, domain, name, file, loopback, n_bytes, params, air=None):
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
            found.loopback = _loopback(name, {**base, **spec.get("params", {}), **params}, spec, air)
            best = found.loopback.get("recovered")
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

LOOPBACK = {"params", "bytes", "bits", "frames", "data", "fields", "branches", "plan", "rate", "comment"}

def _data(kind, n, rng):
    """n bits to send: random, MPEG transport packets, or text"""
    if kind == "random":
        return rng.integers(0, 2, n).astype(bool)
    size = (n + 7)//8
    if kind == "ts":
        x = rng.integers(0, 256, size).astype(np.uint8)
        x[::188] = 0x47
    elif kind == "space":
        x = _space_packets(size, rng)
    elif kind == "text":
        x = np.frombuffer(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ ", np.uint8)[rng.integers(0, 27, size)]
    else:
        raise ConfigError(f"loopback data is random, ts, space or text, not {kind!r}")
    return np.unpackbits(x)[:n].astype(bool)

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
        planned = () if tx.plan is None else tx.plan.data # (without a plan: the branch step's counters)
        uses = [n for k in range(frames) for n in tx.plan.entry(k).branches.values() if n is not None] if planned else []
        data = {n: [_data(kind, int(b), rng) for _ in range(uses.count(n) if n in planned else frames)]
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

def _loopback(name, params, spec, air=None):
    out = {"samples": 0, "bits": 0, "recovered": None, "steps": [], "messages": {}, "params": spec.get("params", {}),
           "error": None, "air": None}
    stage = "transmit"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConfigWarning)
            baud = info(name, **params).requires.get("baud")
            parts, sent = send(name, params, spec, baud)
            if not parts:
                out["error"] = "nothing was transmitted (give more data)"
                return out
            pieces = [np.asarray(p.data).reshape(-1) for p in parts]
            quiet = np.zeros(2048, pieces[0].dtype)
            heard = np.concatenate([quiet, *pieces, quiet]) # (the transmission between quiet, made once)
            del pieces
            x = heard[len(quiet):len(heard) - len(quiet)]
            out["samples"] = len(x)
            stage = "receive"
            got, rx = _receive(name, params, parts, heard, noise=1e-3, block=settings.check.BLOCK)
            out["steps"] = _read(rx)
            if air is not None and x.dtype.kind in "fc":
                stage = "the air"
                out["air"] = _over_air(name, params, parts, x, sent, dict(air))
    except Exception as e:
        out["error"] = f"{stage}: {type(e).__name__}: {e}"
        return out
    got_out, messages = got
    for m in messages:
        n, ok = out["messages"].get(m.kind, (0, 0))
        out["messages"][m.kind] = (n + 1, ok + (m.crc_ok is not False))
    out["bits"] = len(_bits(got_out))
    out["recovered"] = _found(sent, got_out, messages)
    return out

def _receive(name, params, parts, x, noise=0.0, block=None, seed=2):
    """((the runner's outputs, its messages), the runner) of the samples x, `block` samples a call (None: one), a
    little noise (`noise` of x's level) added a call at a time: the detectors measure the floor"""
    sigma, rng = 0.0, np.random.default_rng(seed)
    if noise and x.dtype.kind in "fc":
        sigma = noise*float(np.sqrt(np.mean(np.abs(x[::max(1, len(x)//(1 << 20))])**2))) # (the level: from a million samples at most)
    def noisy(v):
        if not sigma:
            return v
        n = rng.standard_normal(len(v), np.float32) + (1j*rng.standard_normal(len(v), np.float32) if np.iscomplexobj(v) else 0)
        return (v + sigma*n).astype(v.dtype)
    rx = load(name, **params).rx()
    takes = rx.ops[0][1].takes(False) if rx.ops else None
    rep = Rep.SAMPLES if takes is None or Rep.SAMPLES in takes else parts[0].REP # (samples at 1 a symbol too)
    outs, messages, stream = [], [], None
    step = block or max(len(x), 1)
    for a in range(0, max(len(x), 1), step):
        d = Data(noisy(x[a:a + step]), Fs=parts[0].Fs, sps=parts[0].sps, flush=a + step >= len(x), stream=stream)
        stream = d.stream
        outs.append(rx(d.derive(d.data, d.CAT, d.DT, rep=rep)))
        messages += rx.take_messages()
    return ((outs[0] if len(outs) == 1 else [o for o in outs if o is not None]), messages), rx

def _found(sent, got, messages):
    """(pieces of the sent data found in the output or the messages' payloads, of) or None"""
    have = b"\x02".join([_bits(got).astype(np.uint8).tobytes(),
                        *(np.unpackbits(np.frombuffer(bytes(m.payload), np.uint8)).tobytes() for m in messages
                          if m.payload is not None and len(m.payload))])
    chunks = []
    for x in sent: # (a short frame's own length a piece)
        want, n = x.astype(np.uint8).tobytes(), min(settings.check.CHUNK, len(x))
        chunks += [want[i:i + n] for i in range(0, len(want) - n + 1, n)] if n >= 8 else []
    return (sum(c in have for c in chunks), len(chunks)) if chunks else None

def _over_air(name, params, parts, x, sent, air):
    """The transmission through a pysdrlib air (samples clock: exact, repeatable), received in blocks with each lead of
    quiet before it and one that ends with it: {"block", "snr", "offset", "runs": [(label, (found, of) or None)]}.
    air: {"leads", "block", "snr" (dB, the signal's power over the noise's at the sample rate; None: a floor 60 dB
    down), "offset" (Hz, the transmitter's), "drift" (Hz/s), "delay" (samples), "clock" (ppm), "channel" (a stage)}"""
    from pysdrlib.air import Air
    c = settings.check
    leads, block = air.get("leads") or c.AIR_LEADS, int(air.get("block") or c.AIR_BLOCK)
    snr, offset = air.get("snr"), float(air.get("offset") or 0.0)
    if unknown := sorted(set(air) - AIR):
        raise ConfigError(f"air takes {sorted(AIR)}, not {unknown}")
    channel = air.get("channel")
    drift, delay, clock = (float(air.get(k) or 0.0) for k in ("drift", "delay", "clock"))
    real = x.dtype.kind != "c" # (audio: the air carries it as I, the receiver takes I back)
    Fs, f0 = float(parts[0].Fs), c.AIR_FREQ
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
        y = _impair(y, parts[0], drift, delay, clock, channel)
        total = len(y)
        if snr is not None:
            rng = np.random.default_rng(3 + k)
            y = y + (level*10**(-snr/20)/np.sqrt(2)*(rng.standard_normal(total) + 1j*rng.standard_normal(total))).astype(np.complex64)
        y = y.real.astype(x.dtype) if real else y.astype(x.dtype)
        (got, messages), _ = _receive(name, params, parts, y, noise=0.0 if snr is not None else 1e-3, block=block, seed=3 + k)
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
