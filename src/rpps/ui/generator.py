"""A message composed for a profile's transmitter, as samples: the Generator view's side of the page

    g = Generator(work, allow_tx=False)
    g.form("zwave/r2")                                   # its header's fields, and the rate its transmitter starts at
    g.make("zwave/r2", 40e3, "hello", {"src": 1})        # -> the recording made (opened in the workbench to look at)
    g.sweep("zwave/r2", 40e3, "hello", {"src": "edges"}) # a frame for each value of a field (rpps tx --sweep)
    g.send(name, "hackrf", cf=868.3e6, gain="0.2")       # only where the server was started to transmit

`steps` (in transmit order, data first: `steps(name)` gives a profile's) puts a chain of your own in the profile's
place: the profile, where one is named, still gives what is about the steps (its header defaults, capture rules).
`Tap` sends what the system puts on a TAP interface, as `rpps tx --from-tap` in a process of its own.

The transmitter is `rp.profile.Encoder` (what `rpps tx` runs) and the variants are `rp.profile.fuzz`: the checks are
computed over the frame as it is sent, so a field changed is a frame that is right but for it. A profile whose frames
take more than one message (branches, a plan, whole packets, a fixed number of bits) also makes its test data: the
transmission its definition's "loopback" says, which `rpps check --loopback` receives. A recording made goes
to the work folder as SigMF, where the workbench opens it like any other. Sending is off unless `rpps serve
--allow-tx` says it may. The page has no password: with `--host 0.0.0.0` whoever reaches it can then transmit"""
import json
import re
import subprocess
import sys
import threading
from collections import deque

import numpy as np

from ..errors import ConfigError
from . import settings, work

SENTINEL = object()

def number(text):
    """A field's value as typed: a whole number (0x1f too), a number, or the text"""
    text = str(text).strip()
    for read in (lambda t: int(t, 0), float):
        try:
            return read(text)
        except ValueError:
            pass
    return text

def payload(kind, text, seed=0):
    """The bytes of data as the page says it: kind "hex" ("de ad be ef"), "text", or "random" (that many bytes)"""
    text = str(text)
    if kind == "hex":
        digits = re.sub(r"(?i)0x|[\s:,_-]", "", text)
        if len(digits) % 2 or re.search(r"[^0-9a-fA-F]", digits):
            raise ValueError("hex: pairs of hex digits, as de ad be ef")
        return bytes.fromhex(digits)
    if kind == "text":
        return text.encode()
    if kind == "random":
        n = int(work.number(text, "bytes", 0))
        if n > settings.generator.BYTES:
            raise ValueError(f"random: {settings.generator.BYTES} bytes at most")
        return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8).tobytes()
    raise ValueError(f"data is hex, text or random, not {kind!r}")

def plain(value):
    """A definition's value as JSON has it"""
    return json.loads(json.dumps(value, default=lambda o: o.item() if hasattr(o, "item") else list(o)))

def definition(name, steps):
    """The profile definition of `steps` (dicts, in transmit order) over the profile `name`'s ("": nothing under them)"""
    from .. import _config
    if not isinstance(steps, list) or not steps or not all(isinstance(s, dict) for s in steps):
        raise ValueError("a chain of one step or more")
    obj = {}
    if name:
        found = _config.find("profile", name)
        if found is None:
            raise ValueError(f"no profile {name!r}: leave it empty to build the steps alone")
        obj = plain(_config.resolve_file(found, {}, f"profile/{name}"))
        obj.pop("base", None)
    obj["steps"] = steps[::-1] # (a definition is in receive order)
    return obj

class Generator:
    def __init__(self, work_, allow_tx=False):
        self.work, self.allow_tx = work_, bool(allow_tx)
        self.made = {} # recording name -> (samples, Fs): what `send` can send, the newest few

    def steps(self, name):
        """The steps of profile `name` as transmitted: data goes in at the first, samples come out of the last"""
        from .. import _config
        found = _config.find("profile", name) if name else None
        if found is None:
            raise ValueError(f"no profile {name!r}")
        return plain(_config.resolve_file(found, {}, f"profile/{name}")["steps"])[::-1]

    def _profile(self, name, steps):
        """What is sent through: the profile `name`, or one built of `steps`"""
        if steps is None:
            if not name:
                raise ValueError("a profile, or steps of your own")
            return name
        from ..profile.profile import Profile
        from .. import _config
        obj = definition(name, steps)
        while True:
            try:
                return Profile(name or "steps", obj, params=_config.declared(obj))
            except ConfigError as e: # (what the profile says about a step since taken out goes with it)
                gone = next((k for k in ("controls", "capture") if k in obj and k in str(e)), None)
                if gone is None:
                    raise
                del obj[gone]

    def form(self, name, steps=None):
        """What a profile's transmitter takes: {"rate" (its baud, where the profile says: else None), "fields": [{"name",
        "bits"}] of its frame header, "bursts": the profile places bursts itself, "branches": its frames are of several
        kinds, so the test data is the thing to make}"""
        import rpps as rp
        rate = self._rate_of(name)
        enc = self._sends(name or "the steps", rp.profile.Encoder(self._profile(name, steps), rate or 1.0))
        try:
            fields = [{"name": f["name"], "bits": f.get("bits")} for f in enc.header().fields if isinstance(f, dict) and "name" in f]
        except Exception: # (a profile with no link header to take fields of: frames of what it is given)
            fields = []
        return {"rate": rate, "fields": fields, "bursts": bool(enc.bursts), "branches": bool(enc.branches)}

    @staticmethod
    def _rate_of(name):
        """The data rate profile `name` says, None: it says none"""
        from ..profile.catalogue import info
        try:
            return info(name).requires["baud"]
        except Exception: # (a profile whose rate is open, or none)
            return None

    @staticmethod
    def _sends(name, enc):
        """`enc`, refused where its profile ends in samples or symbols: a receive front end takes no message"""
        from ..base.types import Rep
        if (end := enc.profile.steps[-1].gives) in (Rep.SAMPLES, Rep.SYMBOLS):
            raise ValueError(f"{name}: its steps end in {end.name.lower()}, not data: there is no message to send through it")
        return enc

    def _encoder(self, name, rate, fields, gap, steps=None):
        import rpps as rp
        rate = work.rate(rate) or self._rate_of(name)
        if rate is None:
            raise ValueError("rate: the data's bits or symbols a second at the profile's first step, as 40k")
        gap = work.seconds(gap, None)
        fields = {k: number(v) for k, v in (fields or {}).items() if str(v).strip() != ""} or None
        return self._sends(name or "the steps", rp.profile.Encoder(self._profile(name, steps), rate, fields=fields, gap=gap))

    def _write(self, label, blocks, Fs, said, seconds=SENTINEL):
        """Blocks of samples into a recording of the work folder -> (its name, a line about it)"""
        from ..source import Sink
        from ..base.data import Data
        out = [np.asarray(b.data if hasattr(b, "data") else b, np.complex64) for b in blocks]
        x = np.concatenate(out) if out else np.zeros(0, np.complex64)
        if not len(x):
            raise ValueError("the profile made no samples of that")
        seconds = settings.generator.SECONDS if seconds is SENTINEL else seconds # (None: test data, held to SAMPLES)
        if seconds is not None and len(x)/Fs > seconds:
            raise ValueError(f"{len(x)/Fs:.3g} s of samples: {seconds:g} s at most")
        path = self.work.new_capture(re.sub(r"[^A-Za-z0-9]+", "_", label))
        with Sink("cf32", path, Fs=Fs) as sink:
            sink.write(Data(x, Fs=Fs))
        name = path.with_suffix(".sigmf").name
        self.made[name] = (x, Fs)
        for old in list(self.made)[:-settings.generator.KEPT]:
            del self.made[old]
        return name, f"{len(x):,} samples ({len(x)/Fs*1e3:.4g} ms) at {Fs:g} S/s{said}"

    def make(self, name, rate, kind, text, fields=None, repeat=1, gap=None, seed=0, steps=None):
        """The message through the profile's transmitter -> (the recording's name, a line about it). kind "test": the
        profile's test data instead (`text` is not read)"""
        repeat = int(work.number(repeat or 1, "repeat", 0))
        if repeat > settings.generator.REPEAT:
            raise ValueError(f"repeat: {settings.generator.REPEAT} at most")
        if kind == "test":
            if steps is not None:
                raise ValueError("test data is a profile's as it is: give the message for steps of your own")
            return self._test(name, rate, fields, repeat, gap)
        data = payload(kind, text, seed)
        try:
            return self._message(name, rate, data, fields, repeat, gap, steps)
        except (ValueError, ConfigError) as e: # (a kind, a length or a shape this message can't give)
            if steps is not None:
                raise ValueError(str(e)) from e
            raise ValueError(f'{e}. Data "the profile\'s test data" makes a transmission this profile takes') from e

    def _message(self, name, rate, data, fields, repeat, gap, steps=None):
        enc = self._encoder(name, rate, fields, gap, steps)
        if not enc.bursts:
            enc.gap = enc.gap if enc.gap is not None else settings.generator.GAP
        bits = np.unpackbits(np.frombuffer(data, np.uint8)).astype(bool)
        blocks = [enc.bits(bits, last=k == repeat - 1) for k in range(repeat)]
        if enc.bursts: # (a burst is found by the quiet around it: the recording begins and ends with some)
            quiet = np.zeros(int(round(settings.generator.GAP*enc.Fs)), np.complex64)
            blocks = [quiet, *blocks, quiet]
        name = name if steps is None else "steps"
        return self._write(f"gen-{name}", blocks, enc.Fs, f", {len(data)} bytes through {name}" + (f" ×{repeat}" if repeat > 1 else ""))

    def _test(self, name, rate, fields, repeat, gap):
        """The transmission the profile's "loopback" says, `repeat` times with `gap` of quiet between"""
        import rpps as rp
        from .. import _config
        from ..profile.catalogue import info
        spec = dict(_config.read(_config.find("profile", name)).get("loopback") or {})
        rate, gap = work.rate(rate), work.seconds(gap, None)
        if rate is not None:
            spec["rate"] = rate
        if set_ := {k: number(v) for k, v in (fields or {}).items() if str(v).strip() != ""}:
            spec["fields"] = {**spec.get("fields", {}), **set_}
        params = dict(spec.get("params", {}))
        self._sends(name, rp.profile.Encoder(name, rate or 1.0, **params))
        baud = rate or info(name, **params).requires.get("baud")
        blocks, n, Fs, cut = [], 0, None, False
        for part in rp.profile.loopback_blocks(name, params, spec, baud, []):
            Fs = part.Fs
            x = np.asarray(part.data, np.complex64)
            quiet = int(round((settings.generator.GAP if gap is None else gap)*Fs))
            room = settings.generator.SAMPLES//repeat - 2*quiet - n # (of each repeat, the quiet about it off)
            blocks.append(x[:max(room, 0)])
            n += len(blocks[-1])
            if len(x) > room:
                cut = True
                break
        if not n:
            raise ValueError(f"{name}: its test data made no samples" if not cut else
                             f"the gap and repeat leave no room in {settings.generator.SAMPLES:,} samples")
        quiet = np.zeros(quiet, np.complex64)
        said = f", the test data of {name}" + (f" ×{repeat}" if repeat > 1 else "")
        if cut:
            said += f": the start of it (the page keeps {settings.generator.SAMPLES:,} samples; rpps tx makes it all)"
        return self._write(f"gen-{name}", [quiet, *blocks]*repeat + [quiet], Fs, said, seconds=None)

    def sweep(self, name, rate, kind, text, sweeps, fields=None, fuzz=0, seed=0, gap=None, steps=None):
        """A frame for each value of the fields `sweeps` ({field: "all" | "edges" | "lo..hi" | "a,b,c"}) and `fuzz` made
        wrong at random, a quiet gap after each (rpps tx --sweep, --fuzz) -> (the recording, a line about it)"""
        import rpps as rp
        if kind == "test":
            raise ValueError("sweep and fuzz vary a message: give one as text, hex or random bytes")
        enc = self._encoder(name, rate, fields, gap, steps)
        blocks, skipped, Fs = [], 0, None
        for v in rp.profile.fuzz.variants(enc.header(), payload(kind, text, seed), sweeps or {}, int(fuzz or 0), seed):
            if len(blocks) >= settings.generator.VARIANTS:
                raise ValueError(f"more than {settings.generator.VARIANTS} variants: narrow the sweep")
            try:
                out = enc.single(v.payload, override=v.override, spoil=v.spoil)
            except ValueError: # (a value or a length the frame can't hold)
                skipped += 1
                continue
            Fs = out.meta.Fs
            quiet = np.zeros(int(round((settings.generator.GAP if enc.gap is None else enc.gap)*Fs)), np.complex64)
            if enc.bursts and not blocks: # (the first burst's quiet ahead of it, as `make` gives)
                blocks.append(np.concatenate((np.zeros(int(round(settings.generator.GAP*Fs)), np.complex64), np.asarray(out.data), quiet)))
                continue
            blocks.append(np.concatenate((np.asarray(out.data), quiet)))
        if Fs is None:
            raise ValueError("no variant could be built")
        return self._write(f"sweep-{name if steps is None else 'steps'}", blocks, Fs, f": {len(blocks)} variants" + (f", {skipped} that can't be built skipped" if skipped else ""))

    def send(self, name, radio, repeat=1):
        """The recording `name`, as made here, out of a radio `work.stream` described (device, cf, gain: all said). Where
        the server may transmit only"""
        from ..base.data import Data
        from ..source import DeviceSink
        self._may_send(radio)
        if name not in self.made:
            raise ValueError("make it first: only what this page made since the server began can be sent")
        x, Fs = self.made[name]
        repeat = int(work.number(repeat or 1, "repeat", 0))
        if repeat > settings.generator.SENDS:
            raise ValueError(f"repeat: {settings.generator.SENDS} at most")
        with DeviceSink(radio["device"], cf=radio["cf"], Fs=Fs, tx_gain=radio["gain"], bursts=True) as sink:
            for _ in range(repeat):
                sink.write(Data(x, Fs=Fs))
        return f"sent {name} ×{repeat} on {radio['device']} at {radio['cf']/1e6:.6g} MHz"

    def _may_send(self, radio):
        if not self.allow_tx:
            raise ValueError("this server does not transmit: start it with rpps serve --allow-tx")
        if radio["cf"] is None or radio["gain"] is None:
            raise ValueError("a frequency and a transmit gain, both said: nothing is assumed")

    def tap(self, tap, radio, name, rate, fields=None, steps=None, raw=True, config=()):
        """Send what the system puts on the TAP interface `tap` out of `radio` as frames of profile `name` or of
        `steps` -> a `Tap` (running). raw: a packet's bytes are a frame's data; else the profile's capture rule is undone.
        config: directories of definitions of your own. A profile that says what its transmitter sends with no data (an "idle"
        block) sends them as one stream that never stops, its idle between the packets (rpps.profile.ContinuousTx); any other
        keys up for each"""
        self._may_send(radio)
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,15}", str(tap)) or str(tap) in (".", ".."):
            raise ValueError("an interface's name: 15 letters, digits, - _ . at most")
        enc = self._encoder(name, rate, fields, None, steps) # (what is wrong with the chain is said before anything starts)
        continuous = enc.profile.continuous() # (the profile says; `rpps tx` reads it the same way)
        config = [str(d) for d in config]
        profile = name
        if steps is not None: # (the command reads a profile by name: the chain as one, in a folder of its own)
            folder = self.work.path/"chain"/"profile"/"custom"
            folder.mkdir(parents=True, exist_ok=True)
            (folder/"chain.json").write_text(json.dumps(plain(enc.profile.obj)), encoding="utf-8")
            profile, config = "custom/chain", [*config, str((self.work.path/"chain").resolve())]
        args = [profile, f"--from-tap={tap}", f"--device={radio['device']}", f"--cf={radio['cf']}", f"--gain={radio['gain']}",
                f"--rate={enc.rate}", "--report", *(["--raw-packets"] if raw else []),
                *(f"--config={d}" for d in config)]
        for k, v in (fields or {}).items():
            if str(v).strip() != "":
                args.append(f"--field={k}={v}")
        return Tap(args, {"interface": str(tap), "device": radio["device"], "cf": radio["cf"], "continuous": bool(continuous),
                          "profile": name if steps is None else "your steps"})

class Tap:
    """`rpps tx --from-tap` running: `state()` says how far it is, `stop()` ends it"""
    def __init__(self, args, about):
        self.about, self.said, self.count = about, deque(maxlen=settings.generator.SAID), {}
        self.ready, self.code, self.version, self._stopped = False, None, 0, False
        self.process = subprocess.Popen([sys.executable, "-m", "rpps", "tx", *args], stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        for line in self.process.stdout:
            try:
                said = json.loads(line)
                if not isinstance(said, dict):
                    raise ValueError
            except ValueError:
                if line.strip():
                    self.said.append(line.rstrip())
            else:
                self.ready = True
                self.count.update(said)
            self.version += 1
        self.code = self.process.wait()
        self.version += 1

    def state(self):
        """{"running", "ready" (the interface and radio are open), "packets", "bytes", "samples", "left" (packets the
        profile couldn't send), "why" (the last of them), "log" (the last lines said), "failed", and `about`; a continuous one
        too: "idle" (samples of idle sent), "dropped" (packets that came faster than it sent), "underruns" (samples of silence
        the radio sent for want of samples), "latency_ms" (the last packet's, read to sent)"""
        running = self.code is None
        lat = self.count.get("latency_s")
        return {**self.about, **{k: self.count.get(k, 0) for k in ("packets", "bytes", "samples", "left", "idle", "dropped", "underruns")},
                "latency_ms": None if lat is None else round(1000*lat),
                "why": self.count.get("why", ""), "running": running, "ready": self.ready, "log": list(self.said),
                "failed": not running and not self._stopped and self.code != 0}

    def stop(self):
        """Ask it to end (it sends what it holds and closes the radio); killed if it does not"""
        import signal
        if self.process.poll() is None:
            self._stopped = True
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(settings.work.STOP)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self._thread.join(settings.work.STOP)
