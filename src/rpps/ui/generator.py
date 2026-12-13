"""A message composed for a profile's transmitter, as samples: the Generator view's side of the page

    g = Generator(work, allow_tx=False)
    g.form("zwave/r2")                                   # its header's fields, and the rate its transmitter starts at
    g.make("zwave/r2", 40e3, "hello", {"src": 1})        # -> the recording made (opened in the workbench to look at)
    g.sweep("zwave/r2", 40e3, "hello", {"src": "edges"}) # a frame for each value of a field (rpps tx --sweep)
    g.send(name, "hackrf", cf=868.3e6, gain="0.2")       # only where the server was started to transmit

The transmitter is `rp.profile.Encoder` (what `rpps tx` runs) and the variants are `rp.profile.fuzz`: the checks are
computed over the frame as it is sent, so a field changed is a frame that is right but for it. A recording made goes
to the work folder as SigMF, where the workbench opens it like any other. Sending is off unless `rpps serve
--allow-tx` says it may: a page reached over the network could otherwise transmit, with no more than a click"""
import re

import numpy as np

from . import settings, work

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

class Generator:
    def __init__(self, work_, allow_tx=False):
        self.work, self.allow_tx = work_, bool(allow_tx)
        self.made = {} # recording name -> (samples, Fs): what `send` can send, the newest few

    def form(self, name):
        """What a profile's transmitter takes: {"rate" (its baud, where the profile says: else None), "fields": [{"name",
        "bits"}] of its frame header, "bursts": the profile places bursts itself}"""
        import importlib
        import rpps as rp
        rate = None
        try:
            rate = importlib.import_module("rpps.profile.catalogue").info(name).requires["baud"]
        except Exception: # (a profile whose rate is open, or none)
            pass
        enc = self._sends(name, rp.profile.Encoder(name, rate or 1.0))
        try:
            fields = [{"name": f["name"], "bits": f.get("bits")} for f in enc.header().fields if isinstance(f, dict) and "name" in f]
        except Exception: # (a profile with no link header to take fields of: frames of what it is given)
            fields = []
        return {"rate": rate, "fields": fields, "bursts": bool(enc.bursts)}

    @staticmethod
    def _sends(name, enc):
        """`enc`, refused where its profile ends in samples or symbols: a receive front end takes no message"""
        from ..base.types import Rep
        if (end := enc.profile.steps[-1].gives) in (Rep.SAMPLES, Rep.SYMBOLS):
            raise ValueError(f"{name}: its steps end in {end.name.lower()}, not data: there is no message to send through it")
        return enc

    def _encoder(self, name, rate, fields, gap):
        import rpps as rp
        rate = work.rate(rate) or self.form(name)["rate"]
        if rate is None:
            raise ValueError("rate: the data's bits or symbols a second at the profile's first step, as 40k")
        gap = work.seconds(gap, None)
        fields = {k: number(v) for k, v in (fields or {}).items() if str(v).strip() != ""} or None
        return self._sends(name, rp.profile.Encoder(name, rate, fields=fields, gap=gap))

    def _write(self, label, blocks, Fs, said):
        """Blocks of samples into a recording of the work folder -> (its name, a line about it)"""
        from ..source import Sink
        from ..base.data import Data
        out = [np.asarray(b.data if hasattr(b, "data") else b, np.complex64) for b in blocks]
        x = np.concatenate(out) if out else np.zeros(0, np.complex64)
        if not len(x):
            raise ValueError("the profile made no samples of that")
        if len(x)/Fs > settings.generator.SECONDS:
            raise ValueError(f"{len(x)/Fs:.3g} s of samples: {settings.generator.SECONDS:g} s at most")
        path = self.work.new_capture(re.sub(r"[^A-Za-z0-9]+", "_", label))
        with Sink("cf32", path, Fs=Fs) as sink:
            sink.write(Data(x, Fs=Fs))
        name = path.with_suffix(".sigmf").name
        self.made[name] = (x, Fs)
        for old in list(self.made)[:-settings.generator.KEPT]:
            del self.made[old]
        return name, f"{len(x):,} samples ({len(x)/Fs*1e3:.4g} ms) at {Fs:g} S/s{said}"

    def make(self, name, rate, kind, text, fields=None, repeat=1, gap=None, seed=0):
        """The message through the profile's transmitter -> (the recording's name, a line about it)"""
        data = payload(kind, text, seed)
        repeat = int(work.number(repeat or 1, "repeat", 0))
        if repeat > settings.generator.REPEAT:
            raise ValueError(f"repeat: {settings.generator.REPEAT} at most")
        enc = self._encoder(name, rate, fields, gap)
        if not enc.bursts:
            enc.gap = enc.gap if enc.gap is not None else settings.generator.GAP
        bits = np.unpackbits(np.frombuffer(data, np.uint8)).astype(bool)
        blocks = [enc.bits(bits, last=k == repeat - 1) for k in range(repeat)]
        if enc.bursts: # (a burst is found by the quiet around it: the recording begins and ends with some)
            quiet = np.zeros(int(round(settings.generator.GAP*enc.Fs)), np.complex64)
            blocks = [quiet, *blocks, quiet]
        return self._write(f"gen-{name}", blocks, enc.Fs, f", {len(data)} bytes through {name}" + (f" ×{repeat}" if repeat > 1 else ""))

    def sweep(self, name, rate, kind, text, sweeps, fields=None, fuzz=0, seed=0, gap=None):
        """A frame for each value of the fields `sweeps` ({field: "all" | "edges" | "lo..hi" | "a,b,c"}) and `fuzz` made
        wrong at random, a quiet gap after each (rpps tx --sweep, --fuzz) -> (the recording, a line about it)"""
        import rpps as rp
        enc = self._encoder(name, rate, fields, gap)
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
        return self._write(f"sweep-{name}", blocks, Fs, f": {len(blocks)} variants" + (f", {skipped} that can't be built skipped" if skipped else ""))

    def send(self, name, radio, repeat=1):
        """The recording `name`, as made here, out of a radio `work.stream` described (device, cf, gain: all said). Where
        the server may transmit only"""
        from ..base.data import Data
        from ..source import DeviceSink
        if not self.allow_tx:
            raise ValueError("this server does not transmit: start it with rpps serve --allow-tx")
        if name not in self.made:
            raise ValueError("make it first: only what this page made since the server began can be sent")
        if radio["cf"] is None or radio["gain"] is None:
            raise ValueError("a frequency and a transmit gain, both said: nothing is assumed")
        x, Fs = self.made[name]
        repeat = int(work.number(repeat or 1, "repeat", 0))
        if repeat > settings.generator.SENDS:
            raise ValueError(f"repeat: {settings.generator.SENDS} at most")
        with DeviceSink(radio["device"], cf=radio["cf"], Fs=Fs, tx_gain=radio["gain"], bursts=True,
                        **({"servers": radio["servers"]} if radio.get("servers") else {})) as sink:
            for _ in range(repeat):
                sink.write(Data(x, Fs=Fs))
        return f"sent {name} ×{repeat} on {radio['device']} at {radio['cf']/1e6:.6g} MHz"
