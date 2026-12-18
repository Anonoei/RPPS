"""What `rp.analysis.chain.Chain.search` finds in a layer, and `build`'s search after search: the part of Chain that reads"""
import functools
import json
import secrets
from typing import TYPE_CHECKING, Any

import numpy as np

from rpps._compat import StrEnum

from .. import _config, _strings, events
from . import settings
from .chain_steps import Kind, passband, turn_step, words

_s = _strings.of(__name__)

class Button(StrEnum):
    """What a thing found offers, as its item's "button" says (`build` knows them by it)"""
    ADD = "Add"
    CHECK = "Check"
    FRAMES = "Cut into frames"
    RECUT = "Cut here"
    ALIGN = "Line up"

def _good(layers):
    """The checks that passed along a chain: messages with a good one, and words a decoder could read"""
    return (sum(m.get("crc_ok") is True for m in layers[-1]["messages"])
            + sum(y["words"]["words"] - y["words"]["failed"] for y in layers if y["words"]))

def _score(layers):
    """What makes one chain better than another: checks that pass, then how far it got, then its steps"""
    last = layers[-1]
    return _good(layers), tuple(Kind).index(Kind.MESSAGES if last["messages"] else last["rep"]), len(layers)

def _rate(hz):
    from pysdrlib import units
    return units.format(float(f"{hz:.5g}"), "Bd")

class Searching:
    """Chain's searches (it runs them with its own `_run`, `_first`, `scratch`, `input` and `_bands`)"""
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...

    def _search(self, layer, mod, steps):
        """What `layer`, the one `steps` give, is"""
        if layer["messages"] and not layer["bursts"]:
            return self._search_messages(layer, steps)
        search = {Kind.SAMPLES: functools.partial(self._search_samples, half=self._band_of(steps),
                                                  band=passband(steps, self.input.Fs) if self.input.Fs else None),
                  Kind.SYMBOLS: self._search_symbols, Kind.BITS: self._search_bits}
        if layer["rep"] not in search:
            return []
        read = self._search_align(layer, steps) + self._search_messages(layer, steps) if layer["bursts"] else []
        return read + search[layer["rep"]](layer, mod)

    @staticmethod
    def mod_of(steps):
        """The constellation the steps name, last first, else QPSK"""
        for step in reversed(steps):
            if name := step.get("constellation") or (step.get("symbol") == "constellation" and step.get("name")):
                return name
        return "qpsk"

    @staticmethod
    def _item(what, steps=(), button=Button.ADD, strength="", z=None, name=None, why=None, detail=None, sps=None, drop=0,
              report=None, profile=None, offset=0.0, turns=(), analog=False):
        """One thing found. drop: steps at the chain's end that `steps` stand in for; report: text to read; profile: a
        shipped (or your own) profile that reads it (`open_found`), offset: its center in the samples searched [Hz],
        turns: the steps its symbols need ahead of the profile's"""
        return {"what": what, "steps": list(steps), "button": button, "strength": strength,
                "z": None if z is None else round(float(z), 1), "name": name, "why": why, "detail": detail, "sps": sps,
                "drop": drop, "report": report, "profile": profile, "offset": float(offset), "turns": list(turns),
                "analog": analog}

    def _band_of(self, steps):
        """Half the width of the band cut out that the layer after `steps` still holds at its center, or None: that of
        the last cut among them, unless a step after it moves the frequencies"""
        for k in range(len(steps), 0, -1):
            if (half := self._bands.get(json.dumps(steps[:k]))) is not None:
                return half
            if steps[k - 1].get("signal") in ("shift", "channelize"):
                break

    def _search_samples(self, layer, mod, half=None, band=None):
        """half: of a layer a band was cut to, half the band's width [Hz]: signals centered further off are left. band:
        what a filter left of it (`passband`): looked at alone"""
        from .. import source as sources
        from . import identify
        from .survey import survey
        from .survey.region import Region
        region = None if half is None else Region(-half, half)
        x, Fs = layer["data"], layer["Fs"]
        if not np.iscomplexobj(x):
            raise ValueError(_s.only_i_q_samples_are_searched())
        stations = self._stations(x, Fs, band)
        named = [self._item(f"FM broadcast, {c/1e3:+.1f} kHz: analog audio, nothing to receive",
                            why=_s.analog_audio_has_no_symbols(), offset=c, analog=True,
                            detail=f"stereo pilot at {p/1e3:.2f} kHz, {db:.0f} dB over its guard bands")
                 for c, p, db in stations if half is None or abs(c) <= half]
        # (keyed signals first: the signal search reads linear modulations, and splits a keyed one into pieces; a
        # station's audio is keyed by none of them)
        if found := [f for f in self._search_keyed(x, Fs, region, band)
                     if all(abs(f["offset"] - c) > settings.broadcast.REACH for c, _, _ in stations)]:
            return named + found
        found = []
        inside = None if band is None else survey(x, Fs, band=band)
        for s in identify.signals(sources.Memory(x, Fs=Fs), blind=False, seconds=len(x)/Fs, survey=inside,
                                  progress=events.callback()):
            steps, sps, why = s.symbol_steps()
            offset = getattr(s.signal, "mid", 0.0)
            if half is not None and abs(offset) > half:
                continue
            if s.analog:
                continue # (named above)
            what = ("signal" if not steps else "OFDM" if s.ofdm is not None else
                    f"{s.det.mod.upper()} at {_rate(s.det.baud)}")
            what += f", {offset/1e3:+.1f} kHz"
            if s.profile_name:
                what += f": profile {s.profile_name}"
            # (sps is of the layer searched: the file's, scaled back by what the steps so far did to the rate)
            found.append(self._item(what, steps or (), why=why, detail=s.text(), name=s.profile_name,
                                    sps=None if sps is None else round(sps*self.input.Fs/Fs, 4),
                                    profile=s.profile_name, offset=offset))
        return named + found

    @staticmethod
    def _stations(x, Fs, band=None):
        """The FM broadcast stations among the samples: [(center [Hz], pilot [Hz], dB)]"""
        from .identify.capture import _broadcast
        from .survey import survey
        if Fs < settings.broadcast.MIN_RATE:
            return []
        boxes = [s for s in survey(x, Fs, band=band) if s.width and s.width <= settings.broadcast.WIDEST]
        return _broadcast.in_samples(x, Fs, boxes) if boxes else []

    def _search_keyed(self, x, Fs, region=None, band=None):
        """The FSK and on-off keyed signals among the samples (burst.keyed), each with the steps that give its bits"""
        from .burst import keyed
        found = []
        for k in keyed(x, Fs, settings.chain.TRIES, region, band):
            t, g = k.trial, k.group
            what = (f"{t.fsk.name} at {_rate(t.fsk.baud)}" if t.fsk is not None else
                    f"on-off keying at {_rate(t.ook['rate'])}")
            what += f", {k.freq/1e3:+.1f} kHz" + (f", {len(g)} bursts" if len(g) > 1 else "")
            if t.named:
                what += f": profile {t.named}"
            found.append(self._item(what, k.steps, strength="strong" if t.crc or t.checksum or t.named else "",
                                    name=t.named, detail=str(t), sps=round(k.sps*self.input.Fs/Fs, 4),
                                    profile=t.named, offset=k.freq))
        return found

    def _search_symbols(self, layer, mod):
        from . import identify
        x = layer["data"][:settings.chain.SEARCH_SYMBOLS]
        if not np.iscomplexobj(x):
            raise ValueError(_s.only_complex_symbols_are_searched_pick())
        d = identify.symbols(x, mod)
        found = []
        if d.found:
            angle, conj = d.correction or (0.0, False)
            steps = [{"signal": "conjugate"}] if conj else []
            if turn := turn_step(float(np.degrees(angle))):
                steps.append(turn)
            turns = list(steps)
            steps += [s for s in d.steps if s.get("sync") not in ("timing", "carrier")] # (symbols have both done)
            what = f"{d.kind} {d.name} on {mod}" + (f": profile {d.profile_name}" if d.profile_name else "")
            found.append(self._item(what, steps, name=d.name, z=d.z, detail=str(d),
                                    strength="strong" if d.z >= settings.chain.STRONG else "weak",
                                    profile=d.profile_name, turns=turns))
        name = {"name": mod} if _config.find("constellation", mod) is not None else {"shape": mod}
        demap = {"symbol": "constellation", **name}
        if not d.found:
            found += self._search_turns(x, mod, demap)
        if not any(f["steps"] == [demap] for f in found):
            found.append(self._item(f"demap {mod} only", [demap]))
        return found

    def _search_turns(self, x, mod, demap):
        """Symbols no code was found in: what the bits search finds in them demapped at each turn the constellation
        can't tell apart (a scrambler or framing shows at the right one only), the most found first. An inverted
        spectrum's turns are tried too when none of those shows a code or framing"""
        from .. import symbol
        from ..base.data import Data
        from ..profile import Profile
        from . import identify
        points = np.asarray(symbol.load_or_generate(mod).points)
        same = lambda k: np.abs(points[None, :]*np.exp(2j*np.pi/k) - points[:, None]).min(axis=0).max() < 1e-3
        order = next((k for k in (8, 4, 2) if same(k)), 1)
        out, framed, sure = [], False, False
        for inverted in (False, True):
            if sure or (inverted and framed):
                break
            for k in range(order):
                steps = [{"signal": "conjugate"}] if inverted else []
                steps += ([turn_step(-360*k/order)] if k else []) + [demap]
                events.emit("trying", f"{mod} turn {k + 1} of {order}" + (", spectrum inverted" if inverted else ""),
                            done=k + 1, total=order)
                llr = Profile("chain", {"steps": [dict(s) for s in steps]}).rx()(Data(x, sps=1, flush=True))
                if not (layers := identify.bits(np.asarray(llr.data)[:settings.chain.TURN_BITS] < 0)):
                    continue
                framed |= any(h.kind not in ("scrambler", "block-blind") for h, _ in layers)
                z = max(h.z for h, _ in layers)
                how = ([" inverted"] if inverted else []) + ([f" rotated {360 - 360*k/order:g}°"] if k else [])
                what = f"demap {mod}{','.join(how)}, then " + ", ".join(f"{h.kind} {h.name}" for h, _ in layers)
                out.append(((len(layers), z), self._item(what, steps, z=z,
                                                         strength="strong" if z >= settings.chain.STRONG else "weak")))
                # (a framing or an outer code whose own checks pass: the turn, and no other needs a look)
                if any(h.kind in ("hdlc", "rs", "rs-blind") and h.z >= settings.chain.STRONG for h, _ in layers):
                    sure = True
                    break
        return [item for _, item in sorted(out, key=lambda o: o[0], reverse=True)]

    def _search_bits(self, layer, mod):
        from . import identify
        found, steps, stuck, sure = [], [], None, False
        for i, (h, g) in enumerate(identify.bits(layer["data"][:settings.chain.SEARCH])):
            files, why = identify.save([(h, g)], f"wb{secrets.token_hex(4)}", self.scratch)
            own = [] if why else json.loads(files[-1].read_text(encoding="utf-8"))["steps"]
            if why and why != "no layer is a step":
                stuck = stuck or f"{h.kind} {h.name}: {why}"
            sure |= bool(own) and h.kind != "block-blind"
            steps = steps + own # (each was found behind the ones before it: adding one adds those too)
            what = ", ".join(words(s) for s in own) or f"{h.kind} {h.name}"
            found.append(self._item(("then " if i else "") + what, [] if stuck or not own else steps,
                                    f"Add all {i + 1}" if i else Button.ADD, "strong" if h.z >= settings.chain.STRONG else "weak",
                                    h.z, str(h.name), stuck))
        # (a blind block code can be nothing but frames' constant bytes: they are looked for ahead of it)
        if sure or layer["bursts"]: # (bursts are the frames)
            return found
        return self._search_frames(layer["data"][:settings.chain.SEARCH]) + found

    def _search_frames(self, bits):
        """Frames in bits no layer was found in: behind a shipped profile's marker, else cut at what they repeat"""
        from .framing import marked, messages
        def cut_into(steps, n, **more):
            return [*steps[:-1], {**steps[-1], "message": {"kind": "frame", "bits": int(n), **more}}]
        f = marked.layer(bits)
        if f and (f.code or len(marked.markers()[f.marker]) >= settings.chain.MARKER):
            steps, n = f.steps, f.period - len(marked.markers()[f.marker])
            if f.code:
                from ..code.coding import cached
                code = cached(f"block/{f.code}").encoder
                steps, more = cut_into(steps, n*code.num//code.den, check=True), f", {f.code} inside"
            else:
                steps, more = cut_into(steps, n), ""
            return [self._item(f"frames of {f.period} bits behind {f.marker}{more}", steps, Button.FRAMES, "strong",
                               f.z, f.marker)]
        if found := messages.cut(bits):
            period, word, k = found
            step = {"sync": "find_word", "word": word, "bits": k, "length": period - k, "errors": k//16, "insert": False}
            return [self._item(f"frames of {period} bits, each starting {word} ({k} bits)",
                               cut_into([step], period - k), Button.FRAMES, "strong", name="frames")]
        return []

    def _search_align(self, layer, steps):
        """Bursts not yet lined up: the step that starts each at the word they hold (framing.messages.common_word)"""
        from .framing import messages
        if any(s.get("sync") == "find_word" for s in steps):
            return []
        rows = [np.unpackbits(np.frombuffer(bytes.fromhex(m["payload"]), np.uint8), count=m["bits"])
                for m in layer["messages"][:settings.chain.FRAMES]]
        if (word := messages.common_word(rows)) is None:
            return []
        value = int("".join("1" if b else "0" for b in word), 2)
        text = f"0x{value:0{-(-len(word)//4)}x}"
        step = {"sync": "find_word", "word": text, "bits": len(word), "errors": len(word)//16, "keep": True, "polarity": True}
        return [self._item(f"start each burst at {text} ({len(word)} bits), which they all hold", [step], Button.ALIGN, "strong")]

    def _search_messages(self, layer, steps):
        """What a layer's messages share (framing.messages.read): a report of their fields and check, and, where the
        last step cuts them out and they end in a check, the header that verifies it and names the fields"""
        from .framing import messages
        from .result import Guess
        rows = [np.unpackbits(np.frombuffer(bytes.fromhex(m["frame"] or m["payload"]), np.uint8),
                              count=m["frame_bits"] if m["frame"] else m["bits"]).astype(bool)
                for m in layer["messages"][:settings.chain.FRAMES] if m["frame"] or m["payload"]]
        if len(rows) < 4:
            return []
        m = messages.read(rows)
        fit = m.crc or m.checksum
        found = [self._item(f"{len(rows)} messages, {len(m.types)} type{'s'*(len(m.types) != 1)}, "
                            + ("no check found" if fit is None else f"check passes on {fit.hits}"),
                            report=str(m))]
        name = f"wb{secrets.token_hex(4)}"
        step = steps[-1] if steps else {}
        if fit is None and "message" in step and step.get("sync") == "find_word" and "word" in step and len(m.types) == 1 and m.types[0].fields:
            found += self._recuts(step, m.types[0], np.array(rows))
        if "message" in step and (header := m.header(f"guess/{name}")) is not None:
            fit.guess.save(name, self.scratch)
            Guess("header", header).save(name, self.scratch)
            before = {k: v for k, v in step.items() if k != "message"}
            check = f"CRC-{fit.width}" if m.crc is not None else "checksum"
            found.insert(0, self._item(f"verify the {check} and name the fields",
                                       [before, {"link": "header", "name": f"guess/{name}", "length": len(rows[0])}],
                                       Button.CHECK, "strong", name=name, drop=1))
        return found

    def _recuts(self, step, kind, rows):
        """No check ends frames cut at `step`'s word: the word may be a constant of their payload, and the frame's own
        start another of their constant fields"""
        period, out = step["bits"] + kind.length, []
        for f in sorted(kind.fields.of("constant"), key=lambda f: -f.width):
            if f.width < settings.chain.RECUT:
                continue
            held = rows[:, f.start:f.start + f.width].mean(axis=0) > 0.5 # (as most frames have it)
            value = int("".join("1" if b else "0" for b in held), 2)
            word = f"0x{value:0{-(-f.width//4)}x}"
            new = {**step, "word": word, "bits": f.width, "length": period - f.width, "errors": f.width//16,
                   "message": {"kind": "frame", "bits": period - f.width}}
            out.append(self._item(f"or start the frames at {word}", [new], Button.RECUT, drop=1))
        return out[:settings.chain.TRIES]

    def _extend(self, steps, layers, sps, mod, far, left):
        """(steps, layers, sps): the best chain that goes on from this one"""
        best = (steps, layers, sps)
        layer = layers[-1]
        if not left or layer["error"] or not (len(layer["data"]) or layer["messages"]):
            return best
        # (packets whose checks all pass: there is nothing to add)
        if layer["messages"] and not layer["bursts"] and all(m.get("crc_ok") is True for m in layer["messages"]):
            return best
        events.emit("trying", f"searching {layer['rep']} after step {len(steps)}")
        try:
            found = self._search(layer, mod or self.mod_of(steps), steps)
        except ValueError: # (real samples, levels: nothing searches them)
            return best
        if len(steps) == len(self.steps): # (the layer the search began from)
            self.analog = [f["what"] for f in found if f["analog"]] # (what `build` can say it found, where it adds nothing)
        def reached(chain):
            if _score(chain[1]) > _score(far[0][1]):
                far[0] = (list(chain[0]), list(chain[1]), chain[2])
        if layer["messages"] and not layer["bursts"]: # (packets: the end of it, but for a check found in them)
            for item in (f for f in found if f["steps"]):
                events.emit("trying", item["what"])
                new = steps[:-item["drop"]] + item["steps"]
                made = layers[:len(steps) - item["drop"] + 1]
                try:
                    made = made + [self._run(new[:k + 1], sps) for k in range(len(made) - 1, len(new))]
                except Exception:
                    continue
                result = (new, made, sps)
                if item["button"] == Button.RECUT and left > 1: # (worth it only if a check then ends them: one look)
                    result = self._extend(new, made, sps, mod, far, 1)
                if _score(result[1]) > _score(best[1]) and (item["button"] != Button.RECUT or _good(result[1])):
                    best = result
                    reached(best)
            return best
        choices = self._choices(layer["rep"], found, steps)
        if layer["bursts"]: # (a code or scrambler across bursts joined end to end means nothing: lined up, no more)
            choices = [f for f in found if f["button"] == Button.ALIGN]
        for item in choices:
            events.emit("trying", item["what"])
            new, made = list(steps), list(layers)
            at = sps if item["sps"] is None else item["sps"]
            try:
                if at != sps: # (the layers so far are of another rate)
                    made = [self._first(at), *(self._run(new[:k + 1], at) for k in range(len(new)))]
                for step in item["steps"]:
                    new.append(step)
                    made.append(self._run(new, at))
            except Exception: # (a reading that does not run is not the one)
                continue
            reached((new, made, at))
            result = self._extend(new, made, at, mod, far, left - 1)
            if _score(result[1]) > _score(best[1]):
                best = result
            if _good(result[1]):
                break
        return best

    @staticmethod
    def _choices(rep, found, steps):
        """Of what a search found, what `build` tries, the likeliest first"""
        usable = [f for f in found if f["steps"]]
        if rep == Kind.SAMPLES:
            return usable[:settings.chain.TRIES]
        if rep == Kind.SYMBOLS:
            return [f for f in usable if f["name"]] or usable[:settings.chain.TRIES]
        if frames := [f for f in usable if f["button"] in (Button.ALIGN, Button.FRAMES)]:
            return frames
        strong = [f for f in usable if f["strength"] == "strong"]
        if not strong:
            return []
        guessed = lambda ss: any(s.get("code") == "scramble" and "guess/" in s.get("name", "") for s in ss)
        if guessed(steps) and guessed(strong[-1]["steps"]): # (a second scrambler guessed on top of one: not a layer)
            return []
        return strong[-1:] # (each holds the ones before it)
