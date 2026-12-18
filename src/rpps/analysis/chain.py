"""Samples, symbols or bits and the profile steps applied to them, one layer a step: looked at, searched, built on

    c = rp.analysis.chain.Chain(x, "samples", Fs=4e6)
    c.search()                 # what the last layer is: -> c.found, each with the steps that take it on
    c.apply(0)                 # the steps of the first thing found
    c.build()                  # search after search, the readings tried against each other: -> what came of it
    c.add({"symbol": "constellation", "name": "qpsk"})
    c.move(2, 0)               # reorder; c.remove(0) takes one away, c.replace(0, step) changes one
    c.cut(rp.analysis.Region(100e3, 300e3, 2.0, 3.5))      # that band and time of the input
    c.rotate(2, 90)            # layer 2's symbols a quarter turn counterclockwise
    c.erase(0, [(600, 1100)])  # that span of layer 0's samples muted (delete=True: taken out)
    c.label(3, [{"name": "count", "start": 8, "bits": 8, "type": "counter"}], 32)   # fields of 32-bit frames named
    c.start_from("ax25/afsk1200")      # a shipped (or your own) profile's chain, to see how far the input gets
    c.open_found(0)            # the profile a search named, on the signal it found
    c.preview({"signal": "conjugate"})     # the layer a step would give, nothing changed
    c.reread(record)           # the same steps on another record (an Input: a radio recorded again)
    c.save("mine/downlink", "my_config")     # an ordinary profile (and the definitions a search guessed)
    c.trace(3, 100, 164)       # where bits 100 to 163 of layer 3 are in every layer: {0: (a, b), 1: ...}
    c.packets(4)               # layer 4's messages as capture packets (`>> rp.source.PcapSink(...)`)
    c.close()

A layer is the input after the first k steps (layer 0: as given), and is samples, symbols, bits or messages. The steps
run as a profile (rp.profile.Profile), and a search is by what the layer is: of samples `burst.keyed` (FSK, on-off
keying) then `identify.signals`; of symbols `identify.symbols`, else the bits each turn gives; of bits `identify.bits`,
else frames (`framing.marked`, then `framing.messages.cut`); of messages their fields and check
(`framing.messages.read`). What a search guesses is written to a folder of the chain's own until `save`.
`search` and `build` take `progress`, called with an rp.events.Event as they go, and every change that runs steps emits
them (`with rp.events.watching(print):`). A callback that raises stops the work: a stopped `build` keeps the furthest
chain it had run, any other change is not made.
`cut` takes an rp.analysis.Region out of samples; `rotate` turns symbols or inverts a spectrum; `erase` mutes or deletes spans of samples
as `signal erase` steps; `label` names the fields of frames and reads each by a header made of them. `rpps serve` shows a Chain in a browser.

This file is the chain and its changes; `chain_search` is what `search` and `build` find, and `chain_steps` the kinds of
layer and the steps that are said, turned and measured.
"""
import contextlib
import json
import secrets
import tempfile
import threading
import warnings
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from .. import _config, _strings, events
from ..base.types import Rep
from . import settings
from .chain_search import Searching, _good
from .chain_steps import CATEGORIES, INPUTS, Kind, turn_step, turned

_s = _strings.of(__name__)

LABELS = ("address", "length", "counter", "checksum", "data", "constant", "id", "flags") # what a named field can be said to be

def _joined(spans):
    """Spans [first, stop] (stop None: the end) sorted, those that touch or overlap made one"""
    out = []
    for a, b in sorted(spans, key=lambda s: (s[0], float("inf") if s[1] is None else s[1])):
        if out and (out[-1][1] is None or a <= out[-1][1]):
            out[-1][1] = None if out[-1][1] is None or b is None else max(out[-1][1], b)
        else:
            out.append([a, b])
    return out

def _header(fields, length):
    """(a link header definition naming `fields` of frames `length` bits long, and what it says in words); ValueError
    for a field that is badly named, overlaps another or leaves the frame"""
    import re
    entries, at, named, seen = [], 0, [], set()
    for f in sorted(fields, key=lambda f: int(f["start"])):
        name, start, bits, kind = str(f["name"]).strip(), int(f["start"]), int(f["bits"]), f.get("type") or "data"
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(_s.is_not_a_name_letters_digits(name=name))
        if name in seen:
            raise ValueError(_s.two_fields_are_called(name=name))
        if kind not in LABELS:
            raise ValueError(_s.is_none_of(kind=kind, join_labels=', '.join(LABELS)))
        if bits < 1 or start < at:
            raise ValueError(_s.bits_overlap_the_field_before(name=name, start=start, last=start + bits - 1) if bits >= 1 else _s.has_no_bits(name=name))
        if start + bits > length:
            raise ValueError(_s.ends_at_bit_the_frames_are(name=name, start_bits=start + bits, length=length))
        seen.add(name)
        if start > at:
            entries.append({"name": f"bits_{at}", "bits": start - at})
        entries.append({"name": name, "bits": bits})
        named.append(f"{name} ({kind}, bits {start} to {start + bits - 1})")
        at = start + bits
    if not named:
        raise ValueError(_s.no_field_named())
    said = ", ".join(named)
    return ({"base": "header", "type": "link", "order": "msb", "framed": True, "length": length, "fields": entries,
             "payload": f"length - {at}", "comment": f"Fields named in the rpps workbench: {said}"},
            f"named {len(named)} field{'s'*(len(named) != 1)}: {said}")

class _Places:
    """Where the items of a layer a plain runner gave are among the input's: through the position maps its slots kept
    (as a message's sample is found), less the filters' group delay"""
    def __init__(self, slots, first=0, delay=0.0, spread=1):
        self.maps = [s.map for s in slots]
        self.first, self.delay, self.spread = first, delay, spread # (the output position of item 0; input items of delay;
        # items an output item was unpacked into)

    def input(self, k):
        p = self.first + k/self.spread
        for m in reversed(self.maps):
            p = m.back(p)
        return p - self.delay

    def item(self, p):
        p += self.delay
        for m in self.maps:
            p = m.fwd(p)
        return (p - self.first)*self.spread

class _Parts:
    """Where the items of a layer of bursts joined end to end are: each burst's own lie evenly over its span of the input.
    spans: [(first, stop)] input positions, None: not known here (a layer after has the same bursts: theirs are used)"""
    def __init__(self, lengths, spans=None):
        self.edges = np.concatenate([[0], np.cumsum(lengths)])
        self.spans = spans

    def end(self, k):
        """One past the last item of the burst item k is in"""
        return int(self.edges[min(np.searchsorted(self.edges, k, side="right"), len(self.edges) - 1)])

    def input(self, k, spans):
        i = int(np.clip(np.searchsorted(self.edges, k, side="right") - 1, 0, len(spans) - 1))
        (a, b), n = spans[i], self.edges[i + 1] - self.edges[i]
        return a + (b - a)*min(max(k - self.edges[i], 0), n)/max(n, 1)

    def item(self, p, spans):
        i = next((i for i, (_, b) in enumerate(spans) if p < b), len(spans) - 1)
        (a, b), n = spans[i], self.edges[i + 1] - self.edges[i]
        return self.edges[i] + n*min(max(p - a, 0), b - a)/max(b - a, 1)

@dataclass
class Input:
    """What a chain starts from. kind: "samples", "symbols" or "bits" (0/1, uint8); Fs, sps: of samples and symbols.
    data may be a part of a record (a file): from `start`, of `total` in it, at(start, count) reading any part, `most` of
    them at a time"""
    kind: str
    data: np.ndarray
    Fs: float = None
    sps: float = None
    start: int = 0
    total: int = None
    at: object = None
    most: int = None

    def __post_init__(self):
        if self.total is None:
            self.total = len(self.data)
        if self.at is None and self.kind != "bits":
            data = self.data
            self.at = lambda start, count: data[start:start + count]

    def part(self, start, count):
        """The record from `start`, `count` of it"""
        if self.at is None:
            raise ValueError(_s.have_no_other_part(kind=self.kind))
        start = max(0, min(int(start), max(0, self.total - 1)))
        count = max(1, int(count) if self.most is None else min(int(count), self.most))
        return Input(self.kind, self.at(start, count), self.Fs, self.sps, start, self.total, self.at, self.most)

class Chain(Searching):
    """See rpps.analysis.chain. data and kind ("samples", "symbols", "bits") with Fs and sps, or an Input. Safe to call
    from several threads: one thing is done at a time (`search` reads apart). Close it (or use `with`) to drop what was
    guessed and not saved"""
    def __init__(self, data, kind=None, Fs=None, sps=None):
        if isinstance(data, Input):
            self.input = data
        else:
            if kind not in INPUTS:
                raise ValueError(_s.kind(kind=kind, join_inputs=', '.join(INPUTS)))
            kind = Kind(kind)
            if kind == "bits":
                self.input = Input(kind, np.asarray(data, np.uint8).ravel())
            else:
                if not Fs or Fs <= 0:
                    raise ValueError(_s.need_their_rate_fs(kind=kind))
                sps = 1.0 if kind == Kind.SYMBOLS else float(sps or settings.chain.SPS)
                self.input = Input(kind, np.asarray(data, np.complex64).ravel(), float(Fs), sps)
        self._record = self.input # (as it came: `look_at(None)` goes back to it)
        self.span = None          # (start, count) of the record looked at; None: as it came
        self._scratch = tempfile.TemporaryDirectory(prefix="rpps-chain-")
        self.scratch = Path(self._scratch.name)
        _config.add_config_path(self.scratch)
        self.steps = []
        self.layers = [self._first()]
        self.found = None    # what the last search found of layer len(steps), None: not searched
        self.searching = False
        self.building = False # `build` is under way: the chain is not to be changed
        self.analog = [] # what the last `build` found at its start that has nothing to receive (an FM station), in words
        self._bands = {} # steps a cut gave, as JSON -> half the width of its band [Hz]
        self.base = None # of a chain started from a profile: {"ref", "obj": its other keys, "params", "baud"}
        self.lock = threading.Lock()

    def close(self):
        """Drop what was guessed and not saved"""
        _config.remove_config_path(self.scratch)
        self._scratch.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    @contextlib.contextmanager
    def _whole(self):
        """A change made whole or not at all: stopped part way, the input and the profile are as they were (the steps
        and layers are only put in place once run)"""
        before = self.input, self.span, self.base, self.input.Fs, self.input.sps
        try:
            yield
        except BaseException:
            self.input, self.span, self.base, Fs, sps = before
            self.input.Fs, self.input.sps = Fs, sps
            raise

    def reread(self, record):
        """Another record (an Input of the same kind: a radio recorded again) in place of the input: the steps are kept
        and run on it, at the samples a symbol there were"""
        if record.kind != self.input.kind:
            raise ValueError(_s.the_chain_starts_from_not(input_kind=self.input.kind, record_kind=record.kind))
        with self.lock, self._whole():
            record.sps = self.input.sps
            self.input, self.span = record, None
            self._rebuild(self.steps, anew=True)
            self._record = record

    def set_sps(self, sps):
        """The samples a symbol of the input: every layer is made again"""
        with self.lock, self._whole():
            self.input.sps = float(sps)
            self._rebuild(self.steps, anew=True)

    @staticmethod
    def _layer(rep, data, Fs=None, sps=None, messages=(), words=None, error=None):
        return {"rep": rep, "data": data, "Fs": Fs, "sps": sps, "messages": list(messages), "words": words, "error": error,
                "note": None, "bursts": False, "places": None} # (bursts: the messages are the bursts, no step's own;
        # places: where its items are in the input (`trace`), None: not traced)

    def _first(self, sps=None):
        i = self.input
        return self._layer(i.kind, i.data, i.Fs, i.sps if sps is None else sps)

    def _rebuild(self, steps, anew=False):
        """The layers of `steps`, those from the first that fails empty (its "error" says why). The layers before the
        first step that differs are kept, unless `anew` (the input changed)"""
        same = 0
        anew = anew or len(self.layers) != len(self.steps) + 1
        if not anew:
            while (same < min(len(steps), len(self.steps)) and steps[same] == self.steps[same]
                   and not self.layers[same + 1]["error"]):
                same += 1
        layers = [self._first()] if anew else self.layers[:same + 1]
        failed = False
        for k in range(same, len(steps)):
            events.emit("trying", f"running step {k + 1}: {next((steps[k][c] for c in CATEGORIES if c in steps[k]), '?')}",
                        done=k + 1, total=len(steps))
            try:
                if failed and self.base is None: # (a profile's step may only build with those after it)
                    raise ValueError(_s.the_step_before_it_fails())
                layers.append(self._run(steps[:k + 1]))
            except Exception as e: # (whatever the library raises of an order that does not work)
                failed = True
                layers.append(self._layer(layers[-1]["rep"], np.zeros(0, np.uint8), error=str(e) or type(e).__name__))
        for k in range(same, len(steps)):
            self._say_nothing(steps[k], layers[k], layers[k + 1])
            self._say_idle(steps[k], layers[k + 1])
        if self.base is not None: # (a step that fails only until those after it are there is not an error)
            ran = max((k for k, y in enumerate(layers) if not y["error"]), default=0)
            for y in layers[:ran]:
                if y["error"]:
                    y["error"], y["note"] = None, "runs only with the steps after it"
        self.steps, self.layers, self.found = list(steps), layers, None

    @staticmethod
    def _say_nothing(step, before, after):
        """A note on a layer a step left empty without an error"""
        if after["error"] or not len(before["data"]) or len(after["data"]) or after["messages"]:
            return
        after["note"] = "gave nothing"
        if step.get("sync") == "timing": # (a rectangular pulse's |x|^2 is constant: there is no line to time by)
            after["note"] += (": no symbol timing found. Filter to the pulse shape first, or check the samples a symbol")

    @staticmethod
    def _say_idle(step, after):
        """A note on the layer of a pulse that only shapes what is transmitted: its samples are the step before's"""
        pulse = step.get("pulse") if step.get("wave") == "shape" else None
        if after["error"] or after["note"] or not isinstance(pulse, str):
            return
        found = _config.find("pulse", pulse)
        if found is not None and _config.read(found).get("kind", "symbol") != "symbol":
            after["note"] = "transmit only: a frequency pulse has no receive filter, so these are the samples before it"

    def _profile(self, steps, sps):
        from ..errors import ConfigError, ConfigWarning
        from ..profile import Profile
        steps = [dict(s) for s in steps]
        if self.base is None:
            params = {"sps": sps} if self.input.kind == Kind.SAMPLES else {}
            return Profile("chain", {"steps": steps}, params=params)
        obj = {**self.base["obj"], "steps": steps}
        with warnings.catch_warnings(): # (settings for steps this part of the chain leaves out are not mistakes)
            warnings.simplefilter("ignore", ConfigWarning)
            try:
                return Profile(self.base["ref"], dict(obj), params=self.base["params"])
            except ConfigError:
                if "controls" not in obj:
                    raise
                obj.pop("controls") # (they name a step this part of the chain leaves out, as `trace` cuts one)
                return Profile(self.base["ref"], obj, params=self.base["params"])

    def _run(self, steps, sps=None):
        """The layer `steps` give of the file (sps: instead of the input's)"""
        from ..base.data import Data
        from ..errors import ConfigWarning
        i = self.input
        sps = i.sps if sps is None else sps
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConfigWarning)
            run = self._profile(steps, sps).rx()
        if i.kind == "bits":
            data = Data(i.data.astype(bool), flush=True)
        else:
            data = Data(i.data, Fs=i.Fs, sps=sps, flush=True)
        out = run(data)
        messages = [m.to_dict() for m in run.take_messages()]
        parts = list(out.values()) if isinstance(out, dict) else out if isinstance(out, (list, tuple)) else [out]
        arrays = [np.asarray(p.data).ravel() for p in parts if getattr(p, "data", None) is not None]
        x = np.concatenate(arrays) if arrays else np.zeros(0, np.uint8)
        last = parts[-1] if parts else None
        rep, Fs, sps = Kind.BITS, None, None
        spread = 1
        if x.dtype.kind in "fc" and getattr(last, "REP", None) in (Rep.SAMPLES, Rep.SYMBOLS):
            rep, Fs, sps = last.REP.name.lower(), float(last.Fs), float(last.sps)
        else:
            if x.dtype.kind == "f": # (soft values: positive is 0)
                x = x < 0
            elif x.size and x.dtype == np.uint8 and x.max() > 1:
                x = np.unpackbits(x)
                spread = 8
            x = x.astype(np.uint8)
            if messages and not x.size:
                rep = Kind.MESSAGES
        # Bits of a chain that cuts bursts, with no step that makes messages: each burst is one
        bursts = rep == Kind.BITS and not messages and len(arrays) > 1 and any(s.get("sync") == "burst" for s in steps)
        if bursts:
            each = (a < 0 if a.dtype.kind == "f" else a.astype(bool) for a in arrays)
            messages = [{"profile": "chain", "kind": "burst", "fields": {}, "payload": np.packbits(b).tobytes().hex(),
                         "bits": len(b), "crc_ok": None, "check": None, "frame": None, "frame_bits": 0}
                        for b in each if len(b)]
        words = None
        if (errors := getattr(last, "errors", None)) is not None and np.size(errors):
            errors = np.asarray(errors).ravel()
            words = {"words": int(errors.size), "failed": int((errors < 0).sum()), "corrected": int(errors[errors > 0].sum())}
        places = self._places(run, parts, arrays, spread, rep)
        return {**self._layer(rep, x, Fs, sps, messages, words), "bursts": bursts, "places": places}

    def _places(self, run, parts, arrays, spread, rep):
        """Where the items of what `run` gave are in the input, None where its runner keeps no positions (branches,
        detects)"""
        i = self.input
        if hasattr(run, "slots"):
            if len(parts) != 1 or not arrays:
                return None
            meta = parts[0].meta
            delay = meta.delay*i.Fs if i.Fs else 0.0
            return _Places(run.slots, meta.pos, delay, spread)
        if not hasattr(run, "burst") or len(arrays) != len(parts) or not parts:
            return None
        lengths = [len(a) for a in arrays]
        if rep not in (Kind.SAMPLES, Kind.SYMBOLS): # (a burst's bits say their rate's positions, not the input's)
            return _Parts(lengths)
        spans = []
        for part, n in zip(parts, lengths):
            m = part.meta
            a, b = (m.pos/m.Fs - m.delay)*i.Fs, ((m.pos + n)/m.Fs - m.delay)*i.Fs
            if run.pre is not None:
                a, b = run.pre.to_input(a), run.pre.to_input(b)
            spans.append((a, b))
        return _Parts(lengths, spans)

    # -- where a layer's items are

    def _spans(self, layer):
        """The input spans of the bursts of a layer of bursts: its own, or those of an earlier layer of as many"""
        places = self.layers[layer]["places"]
        for y in self.layers[layer:0:-1]:
            p = y["places"]
            if isinstance(p, _Parts) and p.spans is not None and len(p.spans) == len(places.edges) - 1:
                return p.spans
        return None

    def _input_of(self, layer, k):
        """The input position of item k of a layer, None: not traced"""
        if layer == 0:
            return float(k)
        places = self.layers[layer]["places"]
        if places is None:
            return None
        if isinstance(places, _Places):
            return places.input(k)
        spans = self._spans(layer)
        return None if spans is None else places.input(k, spans)

    def _end_of(self, layer, stop):
        """The input position where the items before `stop` end: item stop - 1's, and one item's width past it (the item
        at `stop` itself may be far on, the next burst's first). None: not traced"""
        before, last, after = (self._input_of(layer, max(k, 0)) for k in (stop - 2, stop - 1, stop))
        if before is None or last is None or after is None:
            return None
        widths = [d for d in (last - before, after - last) if d > 0]
        return last + min(widths, default=0.0)

    def _item_of(self, layer, p):
        """The item of a layer at input position p, None: not traced"""
        if layer == 0:
            return float(p)
        places = self.layers[layer]["places"]
        if places is None:
            return None
        if isinstance(places, _Places):
            return places.item(p)
        spans = self._spans(layer)
        return None if spans is None else places.item(p, spans)

    def trace(self, layer, first, stop):
        """Items [first, stop) of a layer (samples, symbols or bits) where they are in every layer: {layer: (first,
        stop)}, without those it can't be traced to (messages, branches). The positions are the steps' own maps, to
        within a filter's reach at their edges; bursts joined end to end are traced by each burst's span"""
        if not 0 <= layer < len(self.layers) or not 0 <= first < stop:
            raise ValueError(_s.trace_a_layer_and_a_span())
        a, b = self._input_of(layer, first), self._end_of(layer, stop)
        return {} if a is None or b is None else self._spread(a, b)

    def _spread(self, a, b):
        """The input span [a, b) in every layer that is traced"""
        out = {}
        for k, y in enumerate(self.layers):
            if y["rep"] == Kind.MESSAGES or y["error"]:
                continue
            i, j = self._item_of(k, a), self._item_of(k, b)
            if i is None or j is None:
                continue
            n = len(y["data"])
            i, j = int(min(max(np.floor(i + 1e-6), 0), n)), int(min(max(np.ceil(j - 1e-6), 0), n))
            if j > i:
                out[k] = (i, j)
        return out

    def trace_message(self, layer, index):
        """`trace` of message `index` of a layer: from the sample its frame starts at, for as many bits as the frame
        has in the first layer of bits (what was sent; short of the whole frame where a code between made it shorter)"""
        messages = self.layers[layer]["messages"] if 0 <= layer < len(self.layers) else []
        if not 0 <= index < len(messages):
            raise ValueError(_s.trace_no_such_message())
        m = messages[index]
        a, n = m.get("sample"), m.get("frame_bits") or m.get("bits") or 0
        if a is None:
            return {}
        # a frame's length is of the bits its step read: the last bits before the layer that first holds messages (a
        # code between, as Manchester's, changed the count of those before)
        made = next((k for k in range(layer + 1) if self.layers[k]["messages"]), layer)
        for k in [*range(made - 1, -1, -1), *range(made, layer + 1)] if m.get("frame_bits") else range(layer + 1):
            y = self.layers[k]
            if y["rep"] != Kind.BITS or y["error"] or not (len(y["data"]) and n):
                continue
            i = self._item_of(k, a)
            if i is None:
                continue
            end = y["places"].end(int(i)) if isinstance(y["places"], _Parts) else len(y["data"]) # (a frame is in one burst)
            b = self._end_of(k, min(int(i) + n, end))
            if b is not None and b > a:
                return self._spread(a, b)
        return self._spread(a, a + 1)

    def packets(self, layer):
        """Layer's messages as capture packets (rpps.link.capture.Packet), by their profiles' capture rules (a message of
        no rule: exported PDU data)"""
        from ..profile import packets
        if not 0 <= layer < len(self.layers):
            raise ValueError(_s.no_such_layer())
        return packets(self.layers[layer]["messages"])

    def add(self, *steps):
        """Apply more steps; nothing changes when one is wrong"""
        with self.lock:
            new, layers = list(self.steps), list(self.layers)
            for step in steps:
                new.append(step)
                events.emit("trying", f"running step {len(new)}: {next((step[c] for c in CATEGORIES if c in step), '?')}")
                layers.append(self._run(new))
                self._say_nothing(step, layers[-2], layers[-1])
                self._say_idle(step, layers[-1])
            self.steps, self.layers, self.found = new, layers, None

    def set_steps(self, steps):
        """These steps in place of the chain's, on the whole record; nothing changes when one fails"""
        with self.lock, self._whole():
            self.look_at(None)
            self._rebuild([dict(s) for s in steps], anew=True)
            if error := next((y["error"] for y in self.layers if y["error"]), None):
                raise ValueError(error)

    def look_at(self, span):
        """The input as the part (start, count) of its record (None: as it came), at the rates it has; the layers are
        not run again"""
        if span != self.span:
            new = self._record if span is None else self._record.part(*span)
            new.Fs, new.sps = self.input.Fs, self.input.sps
            self.input, self.span = new, span

    def _follow(self, steps, was):
        """`steps` with the spans of their erase steps moved as the part of the record looked at moved from starting at
        sample `was`: a span is of the material it was drawn on, not of the first samples of whatever is looked at. A
        span wholly before the new start is dropped (and its step with the last of them)"""
        moved = self.input.start - was
        if not moved:
            return steps
        out = []
        for k, s in enumerate(steps):
            if s.get("signal") != "erase":
                out.append(s)
                continue
            ratio = self.layers[k]["Fs"]/self.input.Fs if k < len(self.layers) and self.layers[k]["Fs"] else 1.0
            by = int(round(moved*ratio))
            spans = [[max(0, a - by), None if b is None else b - by] for a, b in s["spans"] if b is None or b - by > 0]
            if spans:
                out.append({**s, "spans": spans})
        return out

    def cut(self, region, layer=0):
        """Take a Region out: its time becomes the part of the record looked at, its band steps after `layer`, in place
        of those that came after it (a band too wide to resample is left alone). A search of what that gives keeps to
        the signals in the band: its neighbors are still in the samples. -> what was done, in words"""
        if not 0 <= layer < len(self.layers) or self.layers[layer]["rep"] != "samples":
            raise ValueError(_s.only_samples_are_cut_out())
        Fs, sps = self.layers[layer]["Fs"], self.layers[layer]["sps"]
        steps, said = list(self.steps), []
        with self.lock, self._whole():
            if region.t0 is not None or region.t1 is not None:
                if any(s.get("sync") == "burst" for s in self.steps[:layer]):
                    raise ValueError(_s.after_bursts_are_cut_a_time())
                i = self.input
                start, count = region.span(i.Fs, i.total)
                if count < settings.chain.SHORTEST:
                    raise ValueError(_s.the_record_holds_s_take_samples(i_total_i=i.total / i.Fs, settings_chain_shortest=settings.chain.SHORTEST))
                was = i.start
                self.look_at((start, count))
                steps = self._follow(steps, was)
                said.append(f"{len(self.input.data)/i.Fs:.4g} s from {start/i.Fs:.4g} s")
            band = high = low = None
            if region.low is not None or region.high is not None:
                if (band := region.steps(Fs, sps)) is None:
                    if not said:
                        return "the band left whole (too wide to cut out: a search lists each signal there)"
                    said.append("the band left whole (too wide to cut out)")
                else:
                    more, new_sps, _ = band
                    steps = self.steps[:layer] + more
                    self.input.sps *= new_sps/sps
                    low, high = (-Fs/2 if region.low is None else region.low), (Fs/2 if region.high is None else region.high)
                    said.append(f"{(high - low)/1e3:.4g} kHz at {(low + high)/2e3:+.4g} kHz")
            if not said:
                return "that is all of it"
            self._rebuild(steps, anew=True)
            if (region.low is not None or region.high is not None) and band is not None:
                self._bands[json.dumps(steps)] = (high - low)/2
        return "cut out " + ", ".join(said)

    def erase(self, layer, spans, delete=False):
        """Spans of layer's samples muted (set to zero) or, with `delete`, taken out: [(first, stop)] positions among
        its samples (stop None: the end), as steps (`signal erase`) after it, in front of those that followed. A layer
        has at most one of each at its place, a mute first: spans added to it join those there, as positions among
        the samples they all are given. -> what was done, in words"""
        if not 0 <= layer < len(self.layers) or self.layers[layer]["rep"] not in (Kind.SAMPLES, Kind.SYMBOLS):
            raise ValueError(_s.only_samples_or_symbols_are_erased())
        if not spans:
            raise ValueError(_s.no_span_to_erase())
        spans = [[int(a), None if b is None else int(b)] for a, b in spans]
        if any(a < 0 or (b is not None and b <= a) for a, b in spans):
            raise ValueError(_s.a_span_is_from_a_position())
        with self.lock:
            steps = list(self.steps)
            def here(want):
                k = layer
                while k < len(steps) and steps[k].get("signal") == "erase":
                    if bool(steps[k].get("delete")) == want:
                        return k
                    k += 1
                return None
            k = here(delete)
            if k is not None:
                spans = _joined(steps[k]["spans"] + spans)
                steps[k] = {**steps[k], "spans": spans}
            else:
                spans = _joined(spans)
                mutes = here(False) if delete else None # (a delete comes after the mute there)
                at = layer + (1 if delete and mutes is not None else 0)
                steps.insert(at, {"signal": "erase", "spans": spans, **({"delete": True} if delete else {})})
            self._rebuild(steps)
            if error := next((y["error"] for y in self.layers if y["error"]), None):
                raise ValueError(error)
        return f"{'deleted' if delete else 'muted'} {len(spans)} span{'s'*(len(spans) != 1)}"

    def _rows(self, layer, length=None):
        """(the bit rows of layer's frames, their length): messages cut out (their frames, else their payloads), or bits
        in rows of `length`"""
        if not 0 <= layer < len(self.layers):
            raise ValueError(_s.no_such_layer())
        y = self.layers[layer]
        found = [m for m in y["messages"] if m["frame"] or m["payload"]]
        if found:
            rows = [np.unpackbits(np.frombuffer(bytes.fromhex(m["frame"] or m["payload"]), np.uint8))[:m["frame_bits"] if m["frame"] else m["bits"]]
                    for m in found]
            return rows, length or len(rows[0])
        if y["rep"] != Kind.BITS or not length or int(length) < 1:
            raise ValueError(_s.fields_are_named_in_messages_cut())
        bits = np.asarray(y["data"]).astype(np.uint8).reshape(-1)
        n = len(bits)//int(length)
        return list(bits[:n*int(length)].reshape(n, int(length))), int(length)

    def suggest(self, layer, length=None):
        """The fields of layer's frames as `label` takes them, from what changes between frames
        (rpps.analysis.framing.messages.suggest: constants, counters, ids, lengths, flags, the CRC or checksum, the rest
        data). -> {"fields": [...], "check": the check found in words or None, "length": the frames' length in bits}"""
        from .framing import messages
        rows, length = self._rows(layer, length)
        if len(rows) < 4:
            raise ValueError(_s.frames_it_takes_4_to_tell(len_rows=len(rows)))
        fields, check = messages.suggest(rows)
        return {"fields": fields, "check": check, "length": sum(f["bits"] for f in fields)}

    def check(self, layer, start, bits, length=None):
        """What the `bits` bits from bit `start` of layer's frames are, if a check: the CRC or checksum they carry
        (rpps.analysis.framing.messages.check_at). -> {"found": whether, "text": in words, "covers": the first bit it
        covers}"""
        from .framing import messages
        rows, _ = self._rows(layer, length)
        fit = messages.check_at(rows, int(start), int(bits))
        if fit is None:
            return {"found": False, "text": f"bits {start} to {int(start) + int(bits) - 1} are not a CRC or checksum these rows share", "covers": None}
        return {"found": True, "text": str(fit), "covers": int(fit.start)}

    def label(self, layer, fields, length=None):
        """Name the fields of layer's frames: fields [{"name", "start", "bits", "type"}] (bits from the frame's start, in
        order, not overlapping; type: what the field is, one of `LABELS`) become a link header definition, and a
        `link header` step reads each frame by it, in place of the step that cut the frames out (its "message" kept
        off), or after bits that are frames of `length` already. Bits between the fields are named `bits_<first>`; those
        after the last are the payload. -> what was done, in words"""
        if not 0 <= layer < len(self.layers):
            raise ValueError(_s.no_such_layer())
        y = self.layers[layer]
        last = self.steps[layer - 1] if layer else {}
        framed = "message" in last
        if length is None:
            rows = [m for m in y["messages"] if m["frame"] or m["payload"]]
            length = None if not rows else rows[0]["frame_bits"] if rows[0]["frame"] else rows[0]["bits"]
        if length is None or int(length) < 1:
            raise ValueError(_s.how_many_bits_long_are_the())
        length = int(length)
        if not framed and y["rep"] != Kind.BITS:
            raise ValueError(_s.fields_are_named_in_bits_or())
        header, comment = _header(fields, length)
        name = f"wb{secrets.token_hex(4)}"
        from .result import Guess
        Guess("header", header).save(name, self.scratch)
        step = {"link": "header", "name": f"guess/{name}", "length": length}
        with self.lock:
            before = self.steps, self.layers, self.found
            if framed and layer == len(self.steps): # (the step that cut them is where they are read)
                steps = [*self.steps[:-1], {k: v for k, v in last.items() if k != "message"}, step]
            else:
                steps = [*self.steps[:layer], step, *self.steps[layer:]]
            self._rebuild(steps)
            error = next((y["error"] for y in self.layers if y["error"]), None)
            if error and "gives CHANNEL" in error: # (a link takes data bits: channel bits are said to be them)
                self._rebuild([*steps[:layer], {"code": "uncoded"}, *steps[layer:]])
                error = next((y["error"] for y in self.layers if y["error"]), None)
            if error:
                self.steps, self.layers, self.found = before
                raise ValueError(error)
        return comment

    def rotate(self, layer, degrees=0.0, invert=False):
        """Turn a layer's symbols counterclockwise by `degrees` more, or invert the spectrum of its samples or symbols
        (conjugate): the step there that does it is changed (and taken out when it comes to nothing), else one is added.
        -> {"at": layer, "to": the layer that now has them, "delta": layers more}"""
        with self.lock:
            if invert:
                if not 0 <= layer < len(self.layers) or self.layers[layer]["rep"] not in (Kind.SAMPLES, Kind.SYMBOLS):
                    raise ValueError(_s.only_samples_and_symbols_are_inverted())
            elif not 0 <= layer < len(self.layers) or self.layers[layer]["rep"] != "symbols":
                raise ValueError(_s.only_symbols_are_turned())
            steps = list(self.steps)
            def does(k):
                if not 0 <= k < len(steps):
                    return False
                return steps[k].get("signal") == "conjugate" if invert else turned(steps[k]) is not None
            k = next((k for k in (layer - 1, layer) if does(k)), None)
            if invert:
                new = None if k is not None else {"signal": "conjugate"}
            else:
                new = turn_step((0.0 if k is None else turned(steps[k])) + float(degrees))
            if k is None:
                if new is None:
                    return {"at": layer, "to": layer, "delta": 0}
                steps.insert(layer, new)
                to = layer + 1
            elif new is None:
                del steps[k]
                to = k
            else:
                steps[k] = new
                to = k + 1
            delta = len(steps) - len(self.steps)
            self._rebuild(steps)
            return {"at": layer, "to": to, "delta": delta}

    def start_from(self, ref, before=()):
        """Put a profile's chain in place of this one, from the step that takes what the file holds, or (before: steps
        kept ahead of it) what those give. For samples at another rate than it expects, a resampling step goes first.
        -> what was done, in words"""
        from .. import _config
        from ..profile import info, load
        p = load(ref)
        plain = lambda v: json.loads(json.dumps(v))
        obj = plain({k: p.obj[k] for k in ("params", "defaults", "controls") if k in p.obj})
        steps = plain(list(p.obj["steps"]))
        params = _config.declared(p.obj)
        i, said = self.input, [f"opened {ref}"]
        before = [dict(s) for s in before]
        if before:
            with self.lock:
                at_layer = self.layers[len(before)] if before == self.steps[:len(before)] else self._run(before)
            kind, Fs = at_layer["rep"], at_layer["Fs"]
        else:
            kind, Fs = i.kind, i.Fs
        baud = info(ref).requires.get("baud")
        if kind == "samples":
            sps = params.get("sps")
            need = baud*sps if baud and sps else info(ref).requires.get("Fs")
        else:
            takes = (Rep.SYMBOLS,) if kind == Kind.SYMBOLS else (Rep.CHANNEL, Rep.DATA)
            at = next((k for k, s in enumerate(p.steps) if s.takes in takes), None)
            if at is None:
                raise ValueError(_s.has_no_step_that_takes(ref=ref, kind=kind))
            steps, sps, need = steps[at:], i.sps, None
            if at:
                said.append(f"from step {at + 1}, the first that takes {kind}")
        if "detect" in p.obj:
            said.append("with its default parameters (the profile detects them itself)")
        with self.lock, self._whole():
            was = self.base, i.sps, self.steps, self.layers
            if need:
                ratio = Fraction(need/Fs).limit_denominator(settings.chain.RATIO)
                if ratio.numerator and abs(float(ratio) - 1) > 1e-3:
                    steps = [{"signal": "resample", "up": ratio.numerator, "down": ratio.denominator}, *steps]
                    said.append(f"resampling {Fs:g} to {need:g} samples a second first")
            if i.kind == "samples":
                i.sps = i.Fs/baud if baud else sps or i.sps
            self.base = {"ref": ref, "obj": obj, "params": params, "baud": baud}
            self._rebuild(before + steps, anew=True)
            after = self.layers[len(before) + 1:]
            if after and all(y["error"] for y in after):
                error = after[0]["error"]
                self.base, i.sps, self.steps, self.layers = was
                raise ValueError(_s.does_not_run_on_this_file(ref=ref, error=error))
        return "; ".join(said)

    def _check(self, k):
        if not 0 <= k < len(self.steps):
            raise ValueError(_s.no_step(k=k))

    def remove(self, k):
        """Take step k (from 0) away"""
        with self.lock:
            self._check(k)
            self._rebuild(self.steps[:k] + self.steps[k + 1:])

    def move(self, k, to):
        """Step k to where step `to` is"""
        with self.lock:
            self._check(k)
            self._check(to)
            steps = list(self.steps)
            steps.insert(to, steps.pop(k))
            self._rebuild(steps)

    def replace(self, k, step):
        """Step k as `step` instead; nothing changes when it is wrong there"""
        with self.lock:
            self._check(k)
            before = self.steps, self.layers, self.found
            self._rebuild(self.steps[:k] + [step] + self.steps[k + 1:])
            if (error := self.layers[k + 1]["error"]) is not None:
                self.steps, self.layers, self.found = before
                raise ValueError(error)

    def search(self, mod=None, progress=None):
        """What the last layer is: of samples its signals, of symbols the code they carry (`mod`: their constellation),
        of bits the layers still in them. Each with the steps that take it on (kept in `found`)"""
        with self.lock:
            at, layer = len(self.steps), self.layers[-1]
            if layer["error"] or not (len(layer["data"]) or layer["messages"]):
                raise ValueError(_s.the_last_layer_is_empty_there())
        self.searching = True
        try:
            with self._reporting(progress):
                found = self._search(layer, mod or self.mod_of(self.steps), self.steps[:at])
        finally:
            self.searching = False
        with self.lock:
            if at == len(self.steps) and layer is self.layers[-1]: # (else what was searched is no longer the last layer)
                self.found = found
        return found

    @staticmethod
    def _reporting(progress):
        """Events to `progress`, or (None) to whoever already watches"""
        return contextlib.nullcontext() if progress is None else events.watching(progress)

    def preview(self, *steps, drop=0, sps=None):
        """The layer the chain would end in with `steps` added (in place of its last `drop`; sps: another samples a
        symbol of the input): run, and nothing changed. ValueError where they do not run"""
        if not steps:
            raise ValueError(_s.no_step_to_preview())
        with self.lock:
            return self._run(self.steps[:len(self.steps) - drop] + [dict(s) for s in steps], sps)

    def preview_found(self, i):
        """`preview` of the i-th thing found"""
        item = self._found(i)
        return self.preview(*item["steps"], drop=item["drop"], sps=item["sps"])

    def _found(self, i):
        if not self.found or not 0 <= i < len(self.found):
            raise ValueError(_s.nothing_of_that_number_was_found())
        return self.found[i]

    def open_found(self, i):
        """The profile of the i-th thing found, on its signal: after the steps so far, one that shifts to it (samples) or
        turns its symbols, then the profile's chain (`start_from`). -> what was done, in words"""
        item = self._found(i)
        if not item["profile"]:
            raise ValueError(_s.no_profile_was_found_to_read())
        before = list(self.steps)
        if self.layers[-1]["rep"] == Kind.SAMPLES:
            if item["offset"]:
                before.append({"signal": "shift", "freq": round(-item["offset"], 1)})
        else:
            before += item["turns"]
        return self.start_from(item["profile"], before)

    def apply(self, i):
        """The steps of the i-th thing found"""
        item = self._found(i)
        if not item["steps"]:
            raise ValueError(item['why'] or _s.no_step_comes_of_it())
        if item["drop"]:
            with self.lock:
                before = self.steps, self.layers, self.found
                self._rebuild(self.steps[:-item["drop"]] + item["steps"])
                if error := self.layers[-1]["error"]:
                    self.steps, self.layers, self.found = before
                    raise ValueError(error)
        elif item["sps"] is not None and item["sps"] != self.input.sps:
            before = self.input.sps
            self.set_sps(item["sps"]) # (the rate found: the matched filter takes it from the samples)
            try:
                self.add(*item["steps"])
            except Exception:
                self.set_sps(before)
                raise
        else:
            self.add(*item["steps"])

    def build(self, mod=None, progress=None):
        """Search layer after layer from the last one, adding what is found: where there are several readings (signals,
        turns of the symbols) they are tried, and the chain whose checks pass is kept, else the one that got furthest.
        progress: called with an rp.events.Event for each thing tried; one that raises stops the search, the furthest
        chain run so far kept. -> what came of it, in words"""
        with self.lock:
            steps, layers, sps = list(self.steps), list(self.layers), self.input.sps
        self.analog = []
        if layers[-1]["error"] or not (len(layers[-1]["data"]) or layers[-1]["messages"]):
            raise ValueError(_s.the_last_layer_is_empty_there())
        self.searching = self.building = True
        far = [(steps, layers, sps)] # (the furthest chain run yet: what a stop keeps)
        try:
            with self._reporting(progress):
                found = self._extend(steps, layers, sps, mod, far, settings.chain.DEPTH)
        except BaseException:
            self._take(steps, sps, *self._used(layers, far[0], sps))
            raise
        finally:
            self.searching = self.building = False
        added = self._take(steps, sps, *self._used(layers, found, sps))
        end = self.layers[-1]
        gave = (f"{len(end['messages'])} bursts" if end["bursts"] else
                f"{len(end['messages'])} messages, {_good([end])} with a good check" if end["messages"]
                else f"{len(end['data']):,} {end['rep']}")
        return f"added {added} step{'s'*(added != 1)}: {gave}" if added else "nothing more was found"

    @staticmethod
    def _used(was, chain, was_sps=None):
        """`chain` ((steps, layers, sps) `build` got to) without the steps at its end that give nothing, those it began with
        kept"""
        new, made, at = chain
        keep = len(made)
        while keep > len(was) and not (len(made[keep - 1]["data"]) or made[keep - 1]["messages"]):
            keep -= 1
        return chain if keep == len(made) else (new[:keep - 1], made[:keep], at) if keep > len(was) else (new[:len(was) - 1], was, was_sps if was_sps is not None else at)

    def _take(self, was, was_sps, new, made, sps):
        """Put a chain `build` made in place of the one it started from -> the steps more"""
        with self.lock:
            if self.steps != was or self.input.sps != was_sps:
                raise ValueError(_s.the_chain_was_changed_while_it())
            if sps != was_sps: # (a rate found: every layer is of it; those made are, so none is run again)
                self.input.sps = sps
            if new != was or sps != was_sps:
                self.steps, self.layers, self.found = new, made, None
        return len(new) - len(was)

    def save(self, ref, dest, comment="a chain of rpps.analysis.chain", overwrite=False):
        """Write the steps as the profile `ref` ("family/mode") in the config folder `dest`, with the definitions they
        guessed. An existing profile is kept unless `overwrite` (FileExistsError). -> the files"""
        if dest is None:
            raise ValueError(_s.nowhere_to_save_no_config_folder())
        if not self.steps:
            raise ValueError(_s.no_steps_to_save())
        if bad := next((k for k, y in enumerate(self.layers) if y["error"]), None):
            raise ValueError(_s.step_fails(bad=bad, layers_bad_error=self.layers[bad]['error']))
        if str(ref).count("/") != 1:
            raise ValueError(_s.name_it_family_mode())
        with self.lock:
            named = {s["name"] for s in self.steps if "guess/" in str(s.get("name", ""))}
            guessed = [f for f in self.scratch.rglob("*.json") if f.relative_to(self.scratch).parts[0] != "profile"
                       and any(f.with_suffix("").as_posix().endswith("/" + n) for n in named)]
            dest, obj = Path(dest), {"comment": comment}
            if self.base is not None:
                obj = {"comment": obj["comment"] + f", starting from {self.base['ref']}", **self.base["obj"]}
                if "controls" in obj and "controls" not in self._profile(self.steps, self.input.sps).obj:
                    del obj["controls"]
            elif self.input.kind == "samples":
                obj["params"] = {"sps": {"default": self.input.sps, "comment": "samples a symbol of the capture"}}
            profile = _config.save("profile", "profile", ref, {**obj, "steps": self.steps}, dest, overwrite)
            files = []
            for f in guessed:
                to = dest/f.relative_to(self.scratch)
                to.parent.mkdir(parents=True, exist_ok=True)
                to.write_bytes(f.read_bytes())
                files.append(to)
            return files + [profile]
