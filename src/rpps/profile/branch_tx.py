"""A profile's transmit side that ends in branches: every frame's branches encoded, placed in the frame, the trunk inverted

    tx = rp.profile.load("p25/tsdu").tx()
    out = tx({"nid": nid_bits, "tsbk": blocks}, rate=9600)          one frame: {branch: its bits}
    out = tx([frame0, frame1], fields=[fields0, fields1])          or several, their fields one each (a dict: all of them)
    out = tx(flush=True)                                           the end: what is held goes out, padded

A frame is {branch: bits}: what each branch's first transmit step takes (a link header's payload), through the branch's
steps inverted. `fields` is {step id: {field: value}}: a header's fields as sent, and what the receiver's sync steps
would say of the frame ({"fs": {"word": "bs_data"}}). The branch step's `select` rules, read over them, say which
branches a frame has (a branch given bits that isn't one is refused); its `take` ranges, fixed or signalled, where each
branch's items go. The controls drive the steps as their headers' fields do on receive, each frame's from its start, in
the trunk and in the branches; a sync step's entry, which has no transmit side, drives its steps with {"frame": k}.

A frame's bits are encoded as they are given, and a branch's items fill its frames in order: a frame goes out once
every branch of it has enough, so a code that spans frames, or payloads that don't come to whole frames, leave the last
ones waiting for more (or for the end). A selected branch given no bits sends what its headers make of none (a
signalling field). Frames of a plan or counters go on at the end until what the branches made is out (a block of four
bursts the last frame asked for began), a branch short of items padded with the 0 point (`points`).

The frame is the branch step's: its `take` and `select`, its `known` regions (sync words, guards, padding: items no
branch reads), its `points` and its `transmit_only` branches (rpps.profile.branch, "The whole frame"), all counted in
frame items, before the receiver's `unit` scales them. A frame is `frame` items, or, where the receiver's frames start
where a sync step drives them, that step's `period`; else it ends where its ranges do (an open one after the bits it
was given).

What a receiver can't say, the branch step's `"tx"` does (a modulation a receiver reads on an approximation is named
as it is, the receiver's way a method of its step: `{"wave": "cpm", "name": "gmsk/gsm", "receive": "laurent"}`):

    "tx": {"frame": items of a frame, a number or {"calc": over the fields}, before the receiver's `frame` (frames of
                    several lengths where the receiver reads up to one; a TDMA frame past the last burst it reads; null:
                    open frames even where the receiver's `frame` is a cap, 802.11's)
           "plan": a periodic plan (rpps.plan.periodic), its name or its definition (or, without one, the branch
                    step's "counters": frames of them, each branch in those its `select` holds for): `tx({name: bits}, frames=n)`
                    sends the next n frames of it, the bits those it names. A branch the plan doesn't place is in
                    the frames its `select` holds for; a list given by a branch's name is what it draws on, an item
                    whenever its frames take more than it has made (a block of four bursts every fourth frame of it),
                    kept from call to call; an item may be a message as the receiver gives one out ({"payload": bits,
                    "fields": {...}}, or a rpps.profile.Message), its fields its header's
           "fields": {step id: {field: expression}}: a header's field worked out from the bits each branch is given
                    (named by the branch: 802.11's LENGTH "(data + 32)//8") and the fields given (`fields["emb"]["cc"]`),
                    unless the caller gives it; a list, a value each time the header is sent in the frame (DMR's EMB
                    LCSS: "[1, 3, 3, 2, 0]")
           "values": {name: value}  constants those expressions may name too (a profile's params: {"param": "nsd"})
           "combine": "overlay"}  branches share the frame's items: those without `take` a later one's non-zero items over an
                    earlier's (each its own cells of OFDM symbols, the pilots in both); where takes overlap, the first
                    branch to place an item keeps it (802.11n's L-SIG, then HT-SIG after it, each read with the training
                    fields before them)
                    "add": those without `take` summed: branches that each give the frame's samples, their channels in
                    OFDM symbols of their own making (NR's SS/PBCH block, PDCCH and PDSCH in one slot)
           "receive_only": [branch, ...]}  branches that read again what another sends (DMR's CSBK, among the data
                    bursts' bits): given no bits, writing nothing
           "keyed": {"on": [[a, b], ...], "ramp": items, "if": expression over the fields}
                    a transmitter keyed on for parts of a frame alone (a TDMA mobile's bursts): the carrier is on over
                    the symbols of those items, its amplitude ramping up and down (raised cosine) over `ramp` items
                    outside them, and off (zero samples) elsewhere, before the first frame too. A frame `if` doesn't hold
                    for is on throughout. The output is held back by the ramp, for the next frame's to reach
"""
import logging

import numpy as np

from .. import _config
from ..base.data import Data, DataBlock
from ..base.types import Category
from ..errors import ConfigError
from . import blocks, settings
from .branch import TakeRule, Counters, signalled, take_spec, take_index, select_rules, select_holds

_log = logging.getLogger("rpps.profile")

_TX_KEYS = {"frame", "combine", "plan", "receive_only", "fields", "values", "keyed", "comment"}
_KEYED_KEYS = {"on", "ramp", "if", "comment"}
_KNOWN_KEYS = {"range", "after", "sequence", "word", "bits", "order", "scramble", "balance", "map", "symbols", "add", "ports", "args",
               "if", "comment"}


class _Fill:
    """One known region of the frame: where (range, or after a branch), when, and items(n, fields) it puts there"""
    __slots__ = ("range", "after", "when", "items", "balance", "add")


class _Chain:
    """One branch's transmit runner, its stream, and the items it gave that no frame has taken yet"""
    def __init__(self, runner, steps):
        self.runner, self.steps = runner, steps
        self.stream = None
        self.pos = 0       # input items given
        self.held = None   # np array of output items
        self.given = 0     # output items so far
        self.like = None   # a block of its output (the form of the frames)
        self.read = 0      # frames it was in
        self.claimed = 0   # output items the frames it was in take (where their takes say)
        self.queue = []    # what it is given to draw on, an item when its frames want more


class BranchTxRunner:
    """trunk: the runner of the trunk's steps inverted (None: none); chains: {name: _Chain} in receive order"""

    def __init__(self, trunk, chains, name, spec, step_id, entries, steps, period=None):
        self.trunk, self.chains, self.name = trunk, chains, name
        self.step_id, self.entries = step_id, entries
        self._trunk_ids = {st.id for st in steps}
        self._steps = {st.id: st for st in steps}
        self._steps.update({st.id: st for c in chains.values() for st in c.steps})
        self.frame = None if spec.get("frame") is None else int(spec["frame"])
        tx = dict(spec.get("tx") or {})
        if set(tx) - _TX_KEYS:
            raise ConfigError(f"{name}: the branch step's \"tx\" takes {sorted(_TX_KEYS)}, not {sorted(set(tx) - _TX_KEYS)}")
        self.length, self.combine = tx.get("frame"), tx.get("combine")
        if "frame" in tx and tx["frame"] is None: # The receiver's `frame` a cap, not a length: open frames
            self.frame = None
        elif "frame" not in tx and self.frame is None: # (frames a sync step starts: its period)
            self.length = period
        if self.combine not in (None, "overlay", "add"):
            raise ConfigError(f"{name}: \"tx\" \"combine\" is \"overlay\" or \"add\", not {self.combine!r}")
        self.points = None if spec.get("points") is None else np.asarray(spec["points"], np.complex64)
        if self.points is not None and self.points.shape != (2,):
            raise ConfigError(f"{name}: \"points\" is [a 0's item, a 1's], not {spec['points']!r}")
        self.known = [self._fill(f) for f in spec.get("known", ())]
        self.derive, self.values = dict(tx.get("fields") or {}), dict(tx.get("values") or {})
        if bad := sorted(set(self.derive) - set(self._steps)):
            raise ConfigError(f"{name}: \"tx\" \"fields\" names no step {bad}")
        self.counters = None if spec.get("counters") is None else Counters(spec["counters"], name)
        self.plan = None
        if tx.get("plan") is not None:
            self.use(tx["plan"])
        self.keyed = None if tx.get("keyed") is None else self._keyed_spec(tx["keyed"])
        self._on = []        # keyed: (first, end) items of the frames sent where the carrier is on
        self._out = None     # keyed: samples out of the trunk not given yet, and the index of the first
        self._out_at = 0
        self.receive_only = set(tx.get("receive_only", ()))
        if bad := sorted(self.receive_only - set(chains)):
            raise ConfigError(f"{name}: \"tx\" \"receive_only\" names no branch {bad}")
        self.take, self.rules = {}, {}
        for b, t in (spec.get("take") or {}).items():
            if b not in chains:
                continue
            if signalled(t):
                self.take[b] = TakeRule(t, f"{name}: take of {b!r}")
            else:
                self.take[b] = take_spec(t, f"{name}: take of {b!r}")
        for b, first in (spec.get("select") or {}).items():
            if b in chains:
                self.rules[b] = select_rules(first)
        self.frames = 0      # frames sent
        self.items = 0       # items given to the trunk
        self._open = []      # frames encoded and waiting for their items: (k, active branches, fields, items each gave)
        self._encoded = 0
        self._history = {}   # {frame: its fields}, as far back as a rule with "delay" can still ask
        self.fill_fields = {}  # {branch: the header fields its filler units carry}
        self.fills = {}      # {branch: filler unit}: what a transmitter with no data sends, between frames and at the end (idle)
        self._started, self._latched = set(), set()
        self.stream = None   # the trunk's
        self.rate = None     # items a second of a frame
        self._like = None    # the last block given to the trunk, and the rate that came out of it
        self._Fs = None

    def __repr__(self):
        return f"<BranchTxRunner {self.name}: " + ", ".join(f"{k}: {c.runner!r}" for k, c in self.chains.items()) + \
            f" | {self.trunk!r}>"

    def use(self, plan):
        """Take frames from `plan`: a periodic plan (rpps.plan.PeriodicPlan), its name, or its definition"""
        from .. import plan as _plan
        if isinstance(plan, str):
            plan = _plan.load(plan)
        elif isinstance(plan, dict):
            plan = _plan.init(f"{self.name} tx plan", {"base": "periodic", **plan})
        if not isinstance(plan, _plan.PeriodicPlan):
            raise ConfigError(f"{self.name}: a branch transmitter takes a periodic plan, not {plan!r}")
        if bad := sorted(set(plan.branches) - set(self.chains)):
            raise ConfigError(f"{self.name}: the plan names branches {bad}, not of {list(self.chains)}")
        self.plan = plan

    def _planned(self, data, count, fields):
        """The `count` frames of the plan from where the transmitter is: [{branch: bits}], their fields"""
        if self.plan is None and self.counters is None:
            raise ConfigError(f"{self.name}: frames= counts the frames of a plan (\"tx\": {{\"plan\"}}, or tx(plan=)) "
                              f"or of the branch step's \"counters\"")
        data = dict(data or {})
        named = () if self.plan is None else self.plan.data
        for b in [n for n in data if n in self.chains and n not in named]: # A branch's: drawn on as needed
            if not isinstance(data[b], list):
                raise ValueError(f"{self.name}: a branch's data is a list, drawn on as its frames want it, not {data[b]!r}")
            self.chains[b].queue += data.pop(b)
        if bad := sorted(set(data) - set(named)):
            raise ValueError(f"{self.name}: the plan takes {list(named)} (and a list for a branch "
                             f"{list(self.chains)}), not {bad}")
        frames, each = [], []
        for k in range(self._encoded, self._encoded + int(count)):
            if self.plan is None: # (frames of the counters: each branch in those its select holds for)
                frames.append({})
                each.append(dict(fields or {}))
                continue
            e = self.plan.entry(k)
            if missing := sorted({n for n in e.branches.values() if n is not None and n not in data}):
                raise ValueError(f"{self.name}: frame {k} carries {missing}: give them by name")
            frames.append({b: None if n is None else data[n] for b, n in e.branches.items()})
            given = dict(fields or {})
            each.append({s: {**e.fields.get(s, {}), **given.get(s, {})} for s in {*e.fields, *given}})
        return frames, each

    @property
    def ops(self):
        return [op for c in self.chains.values() for op in c.runner.ops] + \
            (list(self.trunk.ops) if self.trunk is not None else [])

    def __iter__(self):
        return iter(self.ops)

    # ---- one call

    def __call__(self, data=None, fields=None, rate=None, flush=False, frames=None):
        """frames: send that many frames of the plan, `data` then {name: bits} of what it carries"""
        if rate is not None:
            self.rate = float(rate)
        if frames is not None:
            data, fields = self._planned(data, frames, fields)
        if data is not None:
            frames = [data] if isinstance(data, dict) else list(data)
            each = list(fields) if isinstance(fields, (list, tuple)) else [fields]*len(frames)
            if len(each) != len(frames):
                raise ValueError(f"{self.name}: {len(frames)} frames, fields for {len(each)}")
            for given, f in zip(frames, each):
                if not isinstance(given, dict) or set(given) - set(self.chains):
                    raise ValueError(f"{self.name}: a frame is {{branch: bits}} of the branches {list(self.chains)}")
                f = dict(f or {})
                if self.counters is not None: # The frame's counters: the branch step's fields
                    f[self.step_id] = {**self.counters.transmit(self._encoded), **(f.get(self.step_id) or {})}
                f = self._derived(given, f)
                if bad := sorted(k for k in f if k not in self._steps and k != self.step_id):
                    raise ValueError(f"{self.name}: fields are {{step id: {{field: value}}}}: no step {bad}")
                self._encode(given, f)
        elif fields is not None:
            raise ValueError(f"{self.name}: fields go with their frames' data ({{}} for a frame of headers alone)")
        if flush and self.fills and self._encoded:
            self._drained()
        if flush: # What each branch's codes still hold
            for c in self.chains.values():
                if c.stream is not None:
                    self._feed(c, np.zeros(0, bool), True)
        out = []
        while self._open:
            frame = self._assemble(flush)
            if frame is None:
                break
            out.append(frame)
        if flush and self._framed():
            out += self._placed_out()
        return self._send(out, flush)

    def _held(self):
        return sum(len(c.held) for n, c in self.chains.items() if c.held is not None and n not in self.receive_only)

    def _framed(self):
        """Frames of a plan or of counters: a frame's fields are its number's"""
        return self.plan is not None or self.counters is not None

    def _next(self, fill=None, draw=False):
        """The next frame of the plan or the counters, its fields theirs, encoded with no data: nothing drawn from the
        queues unless `draw` (fill: {branch: a filler unit} drawn where a branch finds its queue empty)"""
        k = self._encoded
        fields = {} if self.plan is None else {s: dict(v) for s, v in self.plan.entry(k).fields.items()}
        if self.counters is not None:
            fields[self.step_id] = self.counters.transmit(k)
        blocks, join = {}, ()
        if self.plan is not None and fill: # (a plan's branches given nothing, but the filler's: it draws as its frames want)
            placed = self.plan.entry(k).branches
            blocks, join = {b: None for b in placed if b not in fill}, tuple(b for b in placed if b in fill)
        self._encode(blocks, self._derived({}, fields), draw=draw, fill=fill, join=join)

    def _frames_until(self, left, make, out=None):
        """Frames make() encodes while left() > 0 (out: a list they are assembled into, padded; None: they stay open for
        the caller's). Frames that bring left() no lower are kept only until a later one does: after
        `settings.branch_tx.FLUSH_FRAMES` of them in a row it gives up, and they go (an end sends no padding alone)"""
        last, still = left(), 0
        kept = (len(self._open), 0 if out is None else len(out))
        while last > 0 and still < settings.branch_tx.FLUSH_FRAMES:
            make()
            if out is not None and (frame := self._assemble(True)) is not None:
                out.append(frame)
            if (now := left()) < last:
                last, still = now, 0
                kept = (len(self._open), 0 if out is None else len(out))
            else:
                still += 1
        if last > 0:
            _log.warning("%s: the end left %d items no frame of %d more took", self.name, last, still)
            del self._open[kept[0]:]
            if out is not None:
                self.frames -= len(out) - kept[1]
                del out[kept[1]:]

    def _placed_out(self):
        """The frames after the last asked for, until what the branches hold has gone out (the rest of a block of four
        bursts), padded"""
        out = []
        self._frames_until(self._held, self._next, out)
        return out

    def flush(self):
        """What is held, ending the stream"""
        return self(flush=True)

    def feed(self, spec):
        """A running transmitter's filler (a profile's "idle": {"branches": {branch: {"unit": ...}}}, rpps.profile.idle): the
        frames' branches draw a unit of it where they would draw an item and have no packet (frames of a plan or counters),
        and, at the end, frames of it go on until what the branches' interleavers held of the data has come out
        (`held_bits`): the last frame's fields again, or, frames of a plan or counters, the next frames'"""
        from .idle import branches
        fills, fields = branches(spec, self.name)
        if bad := sorted(set(fills) - set(self.chains)):
            raise ConfigError(f"{self.name}: \"idle\" names branches {bad}, not of {list(self.chains)}")
        self.fills, self.fill_fields = fills, fields

    def queue(self, item, branch=None):
        """A packet (bits, or {"payload", "fields"}) for a branch (default: the one the idle feeds, if it is one): the next frame
        that has room for it carries it (`fill()`)"""
        self._continuous()
        if branch is None:
            if len(self.fills) != 1:
                raise ValueError(f"{self.name}: packets go to a branch {sorted(self.fills)}: say which")
            branch = next(iter(self.fills))
        if branch not in self.chains:
            raise ValueError(f"{self.name}: no branch {branch!r} ({list(self.chains)})")
        self.chains[branch].queue.append(item)

    def _continuous(self):
        if not self.fills:
            raise ConfigError(f"{self.name}: no \"idle\": it does not say what it sends with no data, so it can't go on")
        if not self._framed():
            raise ConfigError(f"{self.name}: a transmitter that never stops has frames of a plan or of counters (their fields "
                              f"are their number's); this one's are given")

    def pace(self, seconds, rate):
        """Frames to send at a time: one (a frame is the unit it can be asked for)"""
        return 1

    def fill(self, n, rate=None):
        """n frames of a transmitter that never stops, as samples: the plan's or the counters' next, the packets queued for a
        branch (`queue`) drawn into them, filler units where a branch has none. A frame that does not come out yet (a
        branch's interleaver is filling) makes the next, until one does"""
        self._continuous()
        if rate is not None:
            self.rate = float(rate)
        out = []
        for _ in range(int(n)):
            part = []
            for _ in range(settings.branch_tx.FLUSH_FRAMES):
                self._next(fill=self.fills, draw=True)
                while self._open:
                    frame = self._assemble(False)
                    if frame is None:
                        break
                    part.append(frame)
                if part:
                    break
            else:
                lacking = [n for n in self._open[0][1] if n not in self.fills
                           and self.chains[n].claimed > self.chains[n].given] if self._open else []
                raise ConfigError(f"{self.name}: {settings.branch_tx.FLUSH_FRAMES} idle frames and none came out whole: "
                                  + (f"branches {lacking} want items and \"idle\" gives them no filler" if lacking
                                     else f"are the branches {sorted(self.fills)} in the frames the plan or counters place?"))
            out += part
        return self._send(out, False)

    def queued(self):
        """Packets waiting for a frame"""
        return sum(len(c.queue) for c in self.chains.values())

    def _drained(self):
        """Filler frames until the held data of every branch the idle feeds is out (each the units a frame of data took on
        average)"""
        held = {n: self._held_items(self.chains[n]) for n in self.fills}
        names = [n for n, h in held.items() if h and self.chains[n].pos]
        if not names:
            return
        target = {n: self.chains[n].given + held[n] for n in names}
        if self._framed():
            make = lambda: self._next(fill=self.fills)
        else:
            fields = self._history[max(self._history)]
            each = {n: max(1, -(-self.chains[n].pos//(self._encoded*len(self.fills[n])))) for n in names}
            make = lambda: self._encode({n: np.tile(self.fills[n], each[n]) for n in names}, fields)
        self._frames_until(lambda: max(target[n] - self.chains[n].given for n in names), make)

    @staticmethod
    def _held_items(c):
        """The items of a chain's output its interleavers' delay lines hold at the end: their bits, at the rate of the
        steps after them"""
        held, rate = 0.0, 1.0
        for _, op in reversed(c.runner.ops):
            if bits := getattr(op, "held_bits", 0):
                held += bits*rate
            r = op.pos_rate(False)
            rate *= 1.0 if r is None else r
        return int(np.ceil(held))

    # ---- a frame's branches

    def _derived(self, given, fields):
        """fields with what "tx" "fields" works out from the bits each branch is given (the caller's stand)"""
        if not self.derive:
            return fields
        bits = {b: len(self._bits(given.get(b))) if not isinstance(given.get(b), list)
                else sum(len(self._bits(x)) for x in given[b]) for b in self.chains}
        bits = {**self.values, **bits}
        bits["fields"] = {sid: dict(v) for sid, v in fields.items() if isinstance(v, dict)} # (as given, then worked out)
        bits.update(fields.get(self.step_id) or {}) # (the frame's counters, by name)
        for sid, exprs in self.derive.items():
            given = fields.get(sid) or {}
            if isinstance(given, list): # (the caller's headers one by one: theirs)
                continue
            mine, each = dict(given), None
            for k, e in exprs.items():
                if k not in mine:
                    v = _config.evaluate(e, {**bits, **mine}, f"{self.name} tx fields {sid}.{k}")
                    if isinstance(v, (list, tuple)): # A value a header: the header sent that many times a frame
                        if each is not None and len(each) != len(v):
                            raise ConfigError(f"{self.name}: \"tx\" \"fields\" {sid}: lists of {len(each)} and {len(v)}")
                        each = [{**(each[i] if each else {}), k: x} for i, x in enumerate(v)]
                    else:
                        mine[k] = v
            fields[sid] = mine if each is None else [{**mine, **e} for e in each]
            bits["fields"][sid] = dict(mine) # (for the headers after it: L-SIG's length from HT-SIG's)
        return fields

    def _fields_of(self, sid, fields):
        """The fields of step `sid` for a frame: what its header holds unless told, the controls entry's defaults, the
        caller's"""
        out = {}
        st = self._steps.get(sid)
        given = fields.get(sid, {})
        if isinstance(given, list): # (several headers a frame: the first speaks for the frame)
            given = given[0] if given else {}
        if st is not None:
            for _, op in st.tx:
                out.update(getattr(op, "values", None) if isinstance(getattr(op, "values", None), dict) else {})
                if "failed" in (getattr(op, "publishes", None) or ()): # (a frame sent reads: "ok", as received)
                    out["ok"] = True
            out.update(st.spec.get("select") or {} if st.category == "link" else {})
        entry = self.entries.get(sid)
        if entry is not None:
            out.update({k: v for k, v in entry.defaults.items() if v is not None})
        out.update(given)
        return out

    def _rule_fields(self, rule, steps, k):
        """The fields a `select` or signalled `take` rule reads for frame k ("delay": those of a frame before)"""
        delay = rule.get("delay", 0)
        if k - delay < 0:
            return {}
        fields = self._history[k - delay]
        out = {}
        for sid in steps:
            out.update(self._fields_of(sid, fields))
        return {"age": 0, **out} if out else {}

    def _selected(self, name, k):
        out = True
        for j, rule in enumerate(self.rules.get(name, ())):
            fields = self._rule_fields(rule, [rule["step"]], k)
            here = select_holds(self.name, name, rule, fields, "when")
            if "start" in rule and (name, j) not in self._started:
                here = here and select_holds(self.name, name, rule, fields, "start")
                if here:
                    self._started.add((name, j))
            if rule.get("latch"):
                if here:
                    self._latched.add((name, j))
                here = (name, j) in self._latched
            out = out and here
        return out

    def _encode(self, blocks, fields, draw=True, fill=None, join=()):
        """Frame `fields`' branches given `blocks` (draw=False: none draws on its queue; fill: {branch: unit} drawn
        where it would; join: branches in the frame that draw, though they are not given blocks)"""
        k = self._encoded
        self._encoded += 1
        self._history[k] = fields
        delays = [r.get("delay", 0) for rules in self.rules.values() for r in rules]
        delays += [t.spec.get("delay", 0) for t in self.take.values() if isinstance(t, TakeRule)]
        oldest = (self._open[0][0] if self._open else k) - max(delays, default=0) # (frames not yet assembled ask too)
        while next(iter(self._history)) < oldest:
            del self._history[next(iter(self._history))]
        active = []
        for name in self.chains:
            if name in self.receive_only:
                if name in blocks:
                    raise ValueError(f"{self.name}: branch {name!r} only receives (\"tx\" \"receive_only\")")
                continue
            if name in self.rules:
                if not self._selected(name, k):
                    if name in blocks:
                        raise ValueError(f"{self.name}: frame {k}: bits for branch {name!r}, which its fields don't select "
                                         f"({[r['when'] for r in self.rules[name]]})")
                    continue
            elif name not in blocks and name not in self.take and name not in join:
                continue # (a branch that reads whole frames is in those it is given bits for)
            active.append(name)
        gave, blocks = {}, dict(blocks)
        for name in active:
            c = self.chains[name]
            need = self._need(name, fields, active)
            wants = name not in blocks and (need is None or c.given - c.claimed < need) # (its frames want more than it has made)
            if wants and draw and c.queue:
                blocks[name] = self._drawn(c, c.queue.pop(0), fields)
            elif wants and fill and name in fill:
                blocks[name] = self._drawn(c, {"payload": fill[name], "fields": self.fill_fields[name]}, fields) \
                    if fill is self.fills and name in self.fill_fields else fill[name]
            c.claimed += need or 0
            before = c.given
            self._run(name, blocks.get(name), fields, k)
            gave[name] = c.given - before
        self._open.append((k, active, fields, gave))

    def _drawn(self, c, item, fields):
        """What a branch draws: bits, or a message as its receiver gives one out ({"payload", "fields"}, or a
        rpps.profile.Message), its fields the branch's header's for this frame"""
        if isinstance(item, dict) and set(item) <= {"payload", "fields", "kind"} and "payload" in item:
            kind, given, bits = item.get("kind"), item.get("fields") or {}, item["payload"]
        elif all(hasattr(item, k) for k in ("kind", "fields", "payload", "bits")):
            kind, given = item.kind, item.fields
            bits = np.unpackbits(np.frombuffer(bytes(item.payload), np.uint8))[:item.bits].astype(bool) \
                if item.bits else item.payload
        else:
            return item
        if kind is None: # (the branch's last header: the one whose messages these are)
            kind = next((st.id for st in reversed(c.steps) if st.category == "link" and st.kind == "header"), None)
        if kind is None or kind not in {st.id for st in c.steps}:
            raise ValueError(f"{self.name}: a message for a header {kind!r} of {[st.id for st in c.steps]}")
        fields[kind] = {**(fields.get(kind) or {}), **given}
        return bits

    def _need(self, name, fields, active):
        """The items a frame takes of branch `name` where its fixed ranges say (None: where they don't)"""
        t = self.take.get(name)
        if t is None or isinstance(t, TakeRule):
            return None
        ranges, unit, every = t
        length = self._length(fields, active)
        if length is None and (every is not None or any(e is None for _, e in ranges)):
            return None
        idx = take_index(ranges, unit, length if length is not None else max(e for _, e in ranges), every)
        return None if idx is None else len(idx)

    def _run(self, name, block, fields, k):
        """Branch `name` on frame k's bits, its controls and its headers' fields applied from where they go in"""
        c = self.chains[name]
        pos = c.pos
        ids = {st.id for st in c.steps}
        for header, entry in self.entries.items():
            if header != self.step_id and entry.on != "rx" and ids & set(entry.drive) and (header in fields or header in self._trunk_ids):
                c.runner.inject(entry, {**self._fields_of(header, fields), "frame": k}, pos, (header, k))
        headers = {} # step id -> the fields of its headers, one a header sent
        for st in c.steps:
            op = st.tx[0][1] if st.tx else None
            if st.category == "link" and st.kind == "header" and op is not None:
                given = fields.get(st.id, {})
                headers[st.id] = [{f: v for f, v in {**(st.spec.get("select") or {}), **g}.items() if f in op.values}
                                  for g in (given if isinstance(given, list) else [given])]
        first = c.runner.slots[0].step.id if c.runner.slots else None
        many = headers.get(first, [{}])
        if bad := sorted(s for s, g in headers.items() if s != first and len(g) > 1):
            raise ValueError(f"{self.name}: branch {name!r}: only its first header ({first!r}) is sent several times a "
                             f"frame, not {bad}")
        blocks = block if isinstance(block, list) else [block] + [None]*(len(many) - 1)
        if isinstance(block, list) and len(many) == 1:
            many = many*len(blocks)
        if len(blocks) != len(many):
            raise ValueError(f"{self.name}: branch {name!r}: {len(blocks)} payloads for {len(many)} headers")
        empty = first in headers and not any(len(self._bits(b)) for b in blocks) # (no payload: the header makes the items)
        for sid, g in headers.items():
            if sid != first:
                c.runner.drive(sid, {"frame": k, **g[0]}, c.pos, ("tx", sid, k))
        for st in c.steps: # Other steps the frame's fields name: what they take as controls (802.11's scrambler seed)
            given = fields.get(st.id)
            if st.id not in headers and isinstance(given, dict) and given and st.tx:
                ops = [op for _, op in st.tx]
                # (and its definition's arguments, "args.<name>": a scrambler seeded by the frame's number)
                takes = set().union(*(set(op.CONTROLS) for op in ops)) | {k for k in given if k.startswith("args.") and len(k) > 5}
                if bad := sorted(set(given) - takes):
                    raise ValueError(f"{self.name}: step {st.id!r} takes no {bad} as a frame's field")
                now = empty or all(k_.startswith("args.") for k_ in given) # (the frame before is out: it is loaded for this one)
                c.runner.drive(st.id, dict(given), c.pos, ("tx", st.id, k), now=now)
        for i, (values, bits) in enumerate(zip(many, blocks)):
            if first in headers:
                c.runner.drive(first, {"frame": k, **values}, c.pos, ("tx", first, k, i))
            self._feed(c, self._bits(bits), False)

    @staticmethod
    def _bits(block):
        if block is None:
            block = np.zeros(0, bool)
        if isinstance(block, DataBlock):
            block = block.bits() if hasattr(block, "bits") else np.asarray(block.data)
        elif isinstance(block, (bytes, bytearray)):
            block = np.unpackbits(np.frombuffer(bytes(block), np.uint8))
        return np.asarray(block).astype(bool).reshape(-1)

    def _feed(self, c, bits, flush):
        d = Data(bits, Fs=1.0, sps=1, stream=c.stream, flush=flush)
        c.stream = d.stream
        c.pos += len(bits)
        out = c.runner(d)
        y = np.asarray(out.data)
        if len(y):
            c.like = out
            c.given += len(y)
            c.held = y if c.held is None else np.concatenate((c.held, y))

    # ---- the frame

    def _assemble(self, ending):
        """The oldest frame's items once every branch of it has enough (ending: padded), else None"""
        k, active, fields, gave = self._open[0]
        length = self._length(fields, active)
        parts, short = {}, False
        for name in active:
            c = self.chains[name]
            have = 0 if c.held is None else len(c.held)
            t = self.take.get(name)
            if t is None:
                idx = np.arange(gave[name] if length is None else length)
            elif isinstance(t, TakeRule):
                if length is None:
                    raise ConfigError(f"{self.name}: a signalled take needs the frame's length: \"tx\": {{\"frame\": ...}}")
                values = {}
                for sid in t.steps:
                    values.update(self._rule_fields({**t.spec, "step": sid}, [sid], k))
                idx, why = t.index(values, length, c.read)
                if idx is None:
                    raise ValueError(f"{self.name}: frame {k}: branch {name!r}: {why}")
            else:
                ranges, unit, every = t
                if every is not None and length is None:
                    raise ConfigError(f"{self.name}: branch {name!r}: a take with \"every\" needs the frame's length")
                if length is not None:
                    idx = take_index(ranges, unit, length, every)
                    if idx is None:
                        raise ValueError(f"{self.name}: frame {k} of {length} items is short of branch {name!r}'s ranges")
                else: # An open frame: its open range takes what the branch was given
                    fixed = sum(e - a for a, e in ranges if e is not None)
                    opens = [a for a, e in ranges if e is None]
                    if opens:
                        n = max((gave[name]//unit)*unit, fixed)
                        idx = take_index(ranges, 1, opens[0] + n - fixed) if len(opens) == 1 else None
                        if idx is None:
                            raise ConfigError(f"{self.name}: branch {name!r}: one open range a branch, or \"tx\" \"frame\"")
                    else:
                        idx = take_index(ranges, unit, max(e for _, e in ranges))
            short |= have < len(idx)
            parts[name] = idx
        if short and not ending:
            return None
        if length is None:
            ends = [int(i.max()) + 1 for i in parts.values() if len(i)]
            ends += [f.range[1] for f in self.known if f.range is not None]
            length = max(ends, default=0)
        like = next((self.chains[n].like for n in active if self.chains[n].like is not None),
                    next((c.like for c in self.chains.values() if c.like is not None), None))
        if like is None: # (nothing has come out of any branch to say what a frame is made of)
            return None
        whole = [n for n in active if n not in self.take]
        if len(whole) > 1 and self.combine is None:
            raise ConfigError(f"{self.name}: frame {k}: branches {whole} each give whole frames: \"tx\" \"combine\": "
                              f"\"overlay\" lays one over another")
        frame = np.zeros((length,) + np.asarray(like.data).shape[1:], np.asarray(like.data).dtype)
        for f in self.known:
            if f.when is not None and not self._fill_holds(f.when, fields):
                continue
            if f.range is not None:
                a, b = f.range
            else: # padding: after what the branch placed, none of it when the frame doesn't have the branch
                idx = parts.get(f.after)
                if idx is None or not len(idx):
                    continue
                a, b = int(idx.max()) + 1, length
            b = min(b, length)
            if a < b:
                got = self._filled(f.items(b - a, fields), frame.dtype)
                where = frame[a:b] if got.ndim == frame.ndim else frame[a:b, 0] # (one channel's: the first port's)
                where[...] = where + got if f.add else got
        if self.combine == "add" and (cut := [n for n in active if n in self.take]):
            raise ConfigError(f"{self.name}: \"tx\" \"combine\" \"add\" sums whole frames: branches {cut} have a take")
        placed = np.zeros(length, bool) # (overlapping takes: the first branch to place an item keeps it)
        for name, idx in parts.items():
            c = self.chains[name]
            n = len(idx)
            got = c.held[:n] if c.held is not None else frame[:0]
            if len(got):
                if self.combine == "add":
                    frame[idx[:len(got)]] += got
                elif self.combine == "overlay" and name in whole:
                    used = got != 0 # (an item of each channel apart)
                    at = idx[:len(got)]
                    frame[at] = np.where(used, got, frame[at])
                elif self.combine == "overlay":
                    at = idx[:len(got)]
                    new = ~placed[at]
                    frame[at[new]] = got[new]
                    placed[at] = True
                else:
                    frame[idx[:len(got)]] = got
            if len(got) < n and self.points is not None and frame.dtype.kind in "cf" and self.combine is None:
                frame[idx[len(got):]] = self.points[0] if frame.dtype.kind == "c" else self.points[0].real # (padded: 0s)
            c.held = None if c.held is None else c.held[len(got):]
            c.read += 1
        for f in self.known: # (worked out from the frame once everything else is in it)
            if f.balance is not None and (f.when is None or self._fill_holds(f.when, fields)) and f.range[1] <= length:
                f.balance(frame)
        self._open.pop(0)
        self.frames += 1
        return like, frame, fields

    def _length(self, fields, active):
        if self.length is None: # ("tx" "frame" first: frames of several lengths where the receiver reads up to one)
            return self.frame
        if not isinstance(self.length, dict):
            return int(self.length)
        scope = {}
        for sid in self._steps:
            scope.update(self._fields_of(sid, fields))
        return int(_config.evaluate(self.length["calc"], scope, f"{self.name} tx frame"))

    # ---- fill

    def _fill(self, spec):
        where = f"{self.name}: \"known\""
        given = [k for k in ("sequence", "word", "scramble", "balance", "map") if isinstance(spec, dict) and k in spec]
        if not isinstance(spec, dict) or set(spec) - _KNOWN_KEYS or ("range" in spec) == ("after" in spec) or len(given) != 1:
            raise ConfigError(f"{where}: {{\"range\": [a, b] or \"after\": branch, one of \"sequence\", \"word\" "
                              f"(with \"bits\"), \"scramble\", \"balance\" and \"map\" (with \"symbols\"), \"if\"}}, not {spec!r}")
        out = _Fill()
        out.when, out.after, out.balance = spec.get("if"), spec.get("after"), None
        out.add = bool(spec.get("add", False))
        if out.add and "map" not in spec:
            raise ConfigError(f"{where}: \"add\" lays a \"map\"'s cells over those of the regions before it")
        out.range = None if "range" not in spec else tuple(int(v) for v in spec["range"])
        if "balance" in spec:
            out.balance = self._balance(spec["balance"], out.range, where)
            out.items = lambda n, fields: np.zeros(n, bool)
            return out
        if out.after is not None and out.after not in self.chains:
            raise ConfigError(f"{where}: \"after\" names a branch of {list(self.chains)}, not {out.after!r}")
        if "ports" in spec and "map" not in spec:
            raise ConfigError(f"{where}: \"ports\" is of a \"map\": its cells on each transmit port")
        if "map" in spec:
            ports = int(spec.get("ports", 1))
            if ports == 1:
                out.items = self._mapped(spec, out.range, where)
            else: # A channel a port, each with its own map
                each = [self._mapped({**spec, "args": {**(spec.get("args") or {}), "ports": ports, "port": p}}, out.range, where)
                        for p in range(ports)]
                out.items = lambda n, fields: np.stack([items(n, fields) for items in each], axis=1)
            return out
        if "scramble" in spec:
            from .. import code
            ref, args = spec["scramble"], spec.get("args") or {}
            def scrambled(n, fields):
                op = code.scram.load(ref, **args) # (from its start each time)
                return np.asarray((Data(np.zeros(n, bool), flush=True) * op).data).astype(bool)
            out.items = scrambled
            return out
        if isinstance(spec.get("sequence"), dict): # A sync step's word: the one it finds in (and so sends for) the frame
            sid = spec["sequence"].get("step")
            st = self._steps.get(sid)
            if set(spec["sequence"]) != {"step"} or st is None or not {"words", "word"} & set(st.spec):
                raise ConfigError(f"{where}: {{\"step\": id}} names a step with a \"word\" or \"words\", not "
                                  f"{spec['sequence']!r}")
            words = {}
            def word(fields):
                if "words" in st.spec:
                    w = self._fields_of(sid, fields).get("word")
                    if w not in st.spec["words"]:
                        raise ValueError(f"{self.name}: step {sid!r}'s field \"word\" is one of "
                                         f"{sorted(st.spec['words'])}, not {w!r}")
                    given = st.spec["words"][w] # (a word, or {"word", "args"}; "sequence" is the name it goes by here)
                    given = given if isinstance(given, dict) else {"word": given}
                    if "sequence" in given:
                        given = {"word": given["sequence"], **{k: v for k, v in given.items() if k != "sequence"}}
                else:
                    given = {k: st.spec[k] for k in ("word", "bits", "args") if k in st.spec}
                from .steps._core import word_name
                ref = {"sequence": word_name(given), "args": given.get("args")} if word_name(given) else given
                key = str(sorted(ref.items()))
                if key not in words:
                    words[key] = self._word(ref, where, out.range)
                return words[key]
            out.items = lambda n, fields: self._cut(word(fields), n, where)
            return out
        held = self._word(spec, where, out.range)
        out.items = lambda n, fields: self._cut(held, n, where)
        return out

    @staticmethod
    def _mapped(spec, at, where):
        """items(n, fields): the known cells of a resource map as carrier values, the OFDM symbols of its frame "symbols" (an
        expression over the frame's fields; default 0), its data cells empty"""
        from .. import symbol
        m = symbol.load_map(spec["map"], **(spec.get("args") or {}))
        if at is None or m.frame is None or at[1] - at[0] != m.frame*m.n_fft:
            raise ConfigError(f"{where}: map {spec['map']!r} fills a \"range\" of one of its frames, "
                              f"{'a map with frames' if m.frame is None else f'{m.frame*m.n_fft} carrier values'}")
        number, grids = str(spec.get("symbols", 0)), {}
        def items(n, fields):
            scope = {}
            for given in fields.values():
                if isinstance(given, dict):
                    scope.update(given)
            f = int(_config.evaluate(number, scope, f"{where} symbols"))
            if f not in grids:
                g = np.zeros((m.frame, m.n_fft), np.complex64)
                for l in range(m.frame):
                    c = m.symbol(f*m.frame + l)
                    g[l, m.bins] = (c.values if m.turn is None else c.values*m.turn)*m.scale
                grids[f] = g.reshape(-1)
            return grids[f][:n]
        return items

    @staticmethod
    def _balance(spec, at, where):
        """fill(frame): the bits of the range set so that its value and those of the groups of bits in "over" sum to "total" """
        if not isinstance(spec, dict) or set(spec) != {"over", "values", "total"} or at is None:
            raise ConfigError(f"{where}: \"balance\" is {{\"over\": [a, b], \"values\": [...], \"total\": t}} with a \"range\"")
        values = np.asarray([int(v) for v in spec["values"]])
        (a, b), (c, d), total, width = at, (int(v) for v in spec["over"]), int(spec["total"]), at[1] - at[0]
        if len(values) != 1 << width or sorted(values) != list(range(len(values))) or (d - c) % width:
            raise ConfigError(f"{where}: \"balance\": \"values\" gives each word of the range's {width} bits one of 0..{(1 << width) - 1}, "
                              f"and \"over\" is whole words of them")
        weights = 1 << np.arange(width - 1, -1, -1)
        def fill(frame):
            have = values[frame[c:d].astype(np.int64).reshape(-1, width) @ weights].sum()
            word = int(np.flatnonzero(values == (total - have) % len(values))[0])
            frame[a:b] = (word & weights) != 0
        return fill

    @staticmethod
    def _word(spec, where, at):
        """A known region's items: a sequence's bits (or symbols), or a word's bits (`bits` of them, else its hex digits')"""
        if "sequence" in spec:
            from .. import sequence
            s = sequence.load(spec["sequence"], **(spec.get("args") or {}))
            held = np.asarray(s.bits if hasattr(s, "bits") else s.symbols)
        else:
            from ..sequence.word import word_bits
            w = str(spec["word"])
            bits = spec.get("bits", 4*len(w[2:]) if w.lower().startswith("0x") else None)
            if bits is None:
                raise ConfigError(f"{where}: word {w!r} needs \"bits\"")
            held = np.asarray(word_bits(w, bits, spec.get("order", "msb")))
        if at is not None and len(held) != at[1] - at[0]:
            raise ConfigError(f"{where}: range {list(at)} holds {at[1] - at[0]} items, its word {len(held)}")
        return held

    @staticmethod
    def _cut(held, n, where):
        if n > len(held):
            raise ConfigError(f"{where}: {n} items to fill from {len(held)}")
        return held[:n]

    def _fill_holds(self, when, fields):
        scope = {}
        for sid in fields:
            scope.update(self._fields_of(sid, fields))
        try:
            return bool(_config.evaluate(when, scope, f"{self.name} tx fill"))
        except ConfigError:
            return False

    def _filled(self, items, kind):
        if kind.kind == "c" and items.dtype.kind != "c":
            if self.points is None:
                raise ConfigError(f"{self.name}: \"known\": the frame holds symbols: give the branch step \"points\" "
                                  "(what a 0 and a 1 are sent as), or a sequence of symbols")
            items = self.points[np.asarray(items).astype(int)]
        return items.astype(kind)

    # ---- the trunk

    def _send(self, frames, flush):
        """The frames built, through the trunk"""
        out = []
        for i, (like, x, fields) in enumerate(frames):
            k = self.frames - len(frames) + i
            last = flush and i == len(frames) - 1
            if self.rate is None:
                raise ValueError(f"{self.name}: rate= the items a second of a frame (the trunk's first transmit step's input)")
            if self.trunk is not None:
                for header, entry in self.entries.items():
                    if header in fields or header in self._trunk_ids:
                        self.trunk.inject(entry, {**self._fields_of(header, fields), "frame": k}, self.items, (header, k),
                                          lead=True)
            if self.keyed is not None:
                on, _, when = self.keyed
                ranges = on if when is None or self._fill_holds(when, fields) else [(0, len(x))]
                self._on += [(self.items + a, self.items + min(b, len(x))) for a, b in ranges if a < len(x)]
            out.append(self._through(like, x, last))
        if flush and not frames and self.stream is not None:
            out.append(self._through(self._like, self._like.data[:0], True))
        if not out:
            return Data(np.zeros(0, np.complex64), Fs=self._Fs or self.rate or 1.0)
        out = out[0] if len(out) == 1 else blocks.join(out)
        return out if self.keyed is None else self._key(out, flush)

    # ---- keyed on and off

    def _keyed_spec(self, spec):
        where = f"{self.name}: \"tx\" \"keyed\""
        if not isinstance(spec, dict) or set(spec) - _KEYED_KEYS or "on" not in spec:
            raise ConfigError(f"{where}: {{\"on\": [[a, b], ...], \"ramp\": items, \"if\": expression}}, not {spec!r}")
        on = [tuple(int(v) for v in r) for r in spec["on"]]
        if any(len(r) != 2 or r[0] >= r[1] for r in on):
            raise ConfigError(f"{where}: \"on\" holds [first, end] ranges of a frame's items, not {spec['on']!r}")
        ramp = float(spec.get("ramp", 0))
        if ramp < 0:
            raise ConfigError(f"{where}: \"ramp\" is items, not {ramp}")
        return sorted(on), ramp, spec.get("if")

    def _items_a_symbol(self):
        """Frame items a symbol of the output: through the trunk's code and symbol steps (2 bits a 4-level symbol)"""
        rate = 1.0
        for _, op in (self.trunk.ops if self.trunk is not None else ()):
            if op.CATEGORY in (Category.CODE, Category.SYMBOL):
                r = op.pos_rate(False)
                if r is None:
                    raise ConfigError(f"{self.name}: \"tx\" \"keyed\": {op} can't say its items a symbol")
                rate *= r
        return 1.0/rate

    def _key(self, out, flush):
        """The trunk's samples keyed on and off: those the next frame's ramp can't reach any more given, the rest held"""
        x = np.asarray(out.data)
        held = x if self._out is None else np.concatenate((self._out, x))
        first = self._out_at
        Fs, sps, delay = out.meta.Fs, out.meta.sps or 1, out.meta.delay or 0.0
        per = self._items_a_symbol()
        # Item time of each sample: symbol k (items per*k on) centred at per*k, so its items span per*k -+ per/2
        when = lambda i: ((first + i)/Fs - delay)*(Fs/sps)*per + per/2
        u = when(np.arange(len(held)))
        _, ramp, _ = self.keyed
        env = np.zeros(len(held))
        for a, b in self._on:
            env = np.maximum(env, _window(u, a, b, ramp))
        n = len(held) if flush else int(np.searchsorted(u, self.items - ramp))
        self._out, self._out_at = held[n:], first + n
        lo = when(n) # (the next sample's, held or still in the trunk)
        self._on = [(a, b) for a, b in self._on if b + ramp > lo]
        meta = out.meta.fork()
        meta.pos = first
        return type(out)((held[:n]*env[:n]).astype(held.dtype), out.CAT, out.DT, dict(out.ctx), meta, out.REP)

    def _through(self, like, x, flush):
        """Items of whole frames through the trunk, `like` a branch's block saying their form"""
        self._like = like
        d = Data(np.zeros(0, bool), Fs=self.rate, sps=1, stream=self.stream, flush=flush)
        self.stream = d.stream
        meta = d.meta
        meta.pos = self.items
        d = type(like)(x, like.CAT, like.DT, dict(d.ctx), meta, like.REP)
        self.items += len(x)
        out = self.trunk(d) if self.trunk is not None else d
        self._Fs = out.meta.Fs
        return out


def _window(u, a, b, ramp):
    """1 over items [a, b), a raised cosine from 0 over the `ramp` items before a and down to 0 over those after b"""
    w = ((u >= a) & (u < b)).astype(float)
    if ramp > 0:
        up = (u >= a - ramp) & (u < a)
        w[up] = 0.5 - 0.5*np.cos(np.pi*(u[up] - (a - ramp))/ramp)
        down = (u >= b) & (u < b + ramp)
        w[down] = 0.5 + 0.5*np.cos(np.pi*(u[down] - b)/ramp)
    return w
