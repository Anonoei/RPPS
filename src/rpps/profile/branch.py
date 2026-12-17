"""A profile's receive side that fans out: one trunk, then branches that read the same blocks (rpps.profile)

    "steps": [ ...trunk steps...,
               {"branch": "channels", "order": ["pcfich", "pdcch", "pdsch"],
                "branches": {"pcfich": [...steps...], "pdcch": [...], "pdsch": [...]}}]

The branch step ends the chain. Every block the trunk gives goes through each branch, in `order`, and the runner gives
{branch name: output}. Each branch is a chain of its own (a runner, in a stream of its own, as rp.Tee's branches are), so
everything a chain does (header-driven changes at positions, re-runs, restarts) works inside one as it does in a profile.

Controls cross branches: a header in one branch may drive steps in the branches after it. Its fields' position is carried
back through its own branch to the trunk's output (the position every branch reads), and the driven branch takes the change
there, forward through its steps, before it reads the block. So a branch drives only those after it in `order` (one
before it has read the block already): the PCFICH's control format sets the PDCCH region of the same subframe, a DCI the
PDSCH's allocation.

From a branch that reads part of the frames (`take`), what a header says holds in the branches after it from just after
the header, so a header that is all its branch takes of a frame still drives the rest of that frame.

A header publishes once it has read its frame, and the driven branch reads after it only within the block they share. So
a branch step names its `frame` (items of the trunk's output in one: an LTE subframe's resource elements): the branches read
whole frames, collected from however the blocks were cut, and every header rules on a frame before the branches after it read
that frame. Without one, the branches read each block as it comes, which suits headers whose frames never span two blocks.

With a `frame`, a branch can read only part of each frame, and only some frames:

    {"branch": "burst", "frame": 132,
     "take": {"slot_type": [[49, 54], [78, 83]], "payload": [[0, 49], [83, 132]]},   items of each frame, in order
     "select": {"payload": {"step": "fs", "when": "word == 'bs_data'"}},            frames whose fields say so
     "branches": {...}}

Frames are `frame` items each, or start wherever a trunk control drives the branch step's own `frame` (a frame sync's
`{"<branch step id>": {"frame": "frame"}}`): then each runs to the next, of any length. A range's end may be null (to
the frame's end), `{"ranges": [...], "unit": 196}` keeps only whole groups of that many items (P25's TSBKs, one to
three a frame), and `{"ranges": [[0, 2]], "every": 4}` the ranges of every 4 items (the high priority bits of each cell
of hierarchical 16-QAM).

`take` gives a branch the item ranges of each frame, joined in the order given (a code split around a sync word); `select` the frames
for which an expression over the fields a step published for that frame holds (the sync word that says voice or
data, `frame % 2` for one TDMA slot of two). Such a branch counts its own positions (the items it read); changes and
messages cross over at the trunk positions they stand for.

`select` names a trunk step, or a step of a branch before this one in `order` (a slot type, a link information channel).
A rule's "and": another rule that must hold too (two headers' verdicts). "missing": true holds too where the step published nothing
for the frame (a header the frame was too short to hold: the "else" of one that fails), and "values" are constants the
expression may name beside the fields ({"antennas": {"param": "antennas"}}):

    "select": {"voice": {"step": "lich", "when": "usage == 1", "fresh": true}}

A trunk step's fields are those published last at or before the frame's start. A branch step's are those of the headers
that start before the frame ends, the last of each field winning: this frame's when its header read, else what an
earlier one said. With "fresh" (a branch's step only), only this frame's: a frame whose header did not read is not
read. The header must be read within its own frame (a branch step with `frame`, and no decoder before it that holds
bits back past the frame), or what the branch reads would depend on how the input is cut.

Beside a step's fields, `age` (unless the step publishes a field of that name) is the frames since it last published: 0
the frame it did in. So a number read now and then is counted on (a TDMA frame number from the synchronization burst's
header, read every tenth frame): "(t2 + age) % 13 != 12". A select's "start", a second expression, holds the branch
back until the first frame where both hold, from which "when" alone decides: so a code whose blocks span frames starts
at a block's first (an interleaver over four bursts: "start": "(t2 + age) % 13 % 4 == 0").

**The whole frame.** A branch step describes the frame as it is sent, so its transmitter (rpps.profile.branch_tx)
needs no description of its own: what the branches read, and what they don't:

    {"branch": "slots", "unit": {"param": "sps"},     trunk items a frame item (samples a symbol): `frame`, `take`
                                                      and `known` count frame items (symbols), whatever the trunk reads
     "points": [1, -1],                               a frame of symbols: known bits sent as these (a 0's, a 1's)
     "known": [{"range": [0, 48], "sequence": {"step": "fs"}},    the frame sync's word for the frame (the one its
                                                                  field `word` names of its `words`, or its own)
               {"range": [148, 157], "word": "0x1ff", "bits": 9},  any word or sequence ("if": over the fields)
               {"after": "data", "scramble": "additive/dvbs2_bb"}], from a branch's last item to the frame's end
     "transmit_only": ["cach"],                       branches a receiver doesn't read (a repeater's CACH), given
                                                      `take` and `select` as the others are, built only to transmit
     ...}

A known region's entry: "range" or "after", one of "sequence" (a name, or {"step": id}), "word" (with "bits"; "order"
lsb: sent least significant first), "scramble" (its sequence over zeros, from the region's start; "args"), "map" (a
resource map's known cells as carrier values: the OFDM symbols of its frame "symbols", an expression over the fields; "args":
synchronization and reference signals; "add": true lays them over the known regions before it) or "balance"
(bits worked out from the rest of the frame: {"over": [a, b], "values": [0, 1, 3, 2], "total": t} reads the frame's bits a
to b in words as wide as the range, each word's value from "values", and fills the range with the word whose value makes
the sum t mod the number of values: TETRA's phase adjustment bits), and "if", an expression over the frame's fields.
Items in no range and no known region are zeros.

**Frame counters.** A frame number that headers carry now and then (a TDMA frame number in a synchronization burst) is
counted on, and what is worked out from it named once, for both sides:

    "counters": {"fn": {"step": "sch",                              its fields give it on receive, counted on by `age`
                        "rx": "51*((t3 - t2) % 26) + t3 + 1326*t1",  (an expression over them)
                        "tx": "fn0 + k",                            k: the frames sent
                        "mod": 2715648, "values": {"fn0": {"param": "fn0"}}},
                 "t2": "fn % 26", "t3": "fn % 51"}                  the rest: expressions over those before

They are the branch step's own fields: a `select` or signalled `take` names the branch step's id ({"step": "slots",
"when": "t3 % 10 >= 2"}), read for a frame once the step has published (before, as for any step: "missing"), and on
transmit each frame has them, for `select`, `known` regions' "if" and "tx" "fields" (an SCH's fields from `fn`). A
branch reading them must run after the one whose step gives them.

A "tx" "plan"'s rule gives any step of a branch its fields for the frame: a header's values, a control the operator
takes, or an argument of the step's definition as "args.<name>", loaded again for the frame and started over (a
scrambler seeded by the subframe: {"scr": {"args.ns": {"calc": "2*sf"}}}).

**Signalled ranges.** A `take` that names a step reads the ranges that step's fields say, frame by frame (a multiplex's
sub-channel, a physical layer pipe):

    "take": {"msc": {"step": "subchannel",                       a trunk step, or a step of a branch before this one
                     "ranges": [{"count": {"param": "mode.cifs"},   `count` ranges, `i` = 0, 1, ... in their expressions
                                 "range": [{"calc": "fic + i*55296 + start*64"},
                                           {"calc": "fic + i*55296 + (start + (size if long else cus))*64"}]}],
                     "values": {"fic": {"param": "mode.fic"}},    constants the expressions may name too
                     "table": "dab/uep",                          a table whose row the fields pick: its columns too
                     "unit": 64, "fresh": false, "delay": 0}}

A range is [start, end] or {"range": [start, end], "count": n}; start, end (null: to the frame's end) and count are
numbers or {"calc": expression} over "values", the table's row and the fields, the fields winning (an "expr" or "param"
is worked out when the profile loads, a "calc" for each frame). "fields", "fresh" and "unit" are as above; the fields
of a trunk step are those at the frame's start, of a branch's step those of the headers starting before its end.
"delay": d reads frame k by the fields as they stood for frame k - d (signalling that describes the next frame: 1); the
first d frames are not read. "delay" is `select`'s too. A calc may also name "read", the frames the branch has read
before this one.

A `select` with "latch": true reads every frame from the first one its expression holds for (signalling that says where a
super frame begins, which the frames after it then follow by count: "read").

A frame whose ranges can't be worked out (a field not published yet) or don't fit it (past its end, backwards,
overlapping) is not read, and reported in the stream's control reports ({"what": "take", "step": branch, "at": the
frame's start, "why": ...}). A branch counts the items it read, so a code in it goes on from frame to frame as if the
frames not read had not been there.

**Address spaces.** Where signalling counts in addresses that skip parts of the frame (a multiplex whose pipes are numbered
from behind the signalling cells), "within" lists the frame's ranges that make the address space, in address order
(written as "ranges" are), and "ranges" then count in it (null: to the space's end). "step" may also be a list of steps,
their fields taken together (a later one's winning): a size an outer header gave, a start an inner one did. A frame is
read once each of them has said something.

**From the frame's start.** A header drives the branches after it from just after what it was read from, which is mid-frame
where its items are interleaved over the frame ahead of some of theirs. A controls entry of such a header with "at":
"frame" drives them from the start of the frame the header started in: they read that frame with what it said.

A header's repeated fields would apply their changes again at every frame: for steps whose frames don't start where the
signalling lands (a superframe), its controls entry says "on_change" (rpps.profile.control).

**Frame lengths.** A `controls` entry keyed by the branch step's own id drives steps inside the branches with each
frame's {"items": the items the branch reads of it, "frame": its count of frames read}, from the frame's first item in
that branch:

    "controls": {"split": {"drive": {"deint": {"args.n": {"calc": "items//4"}}}}}

A header in the trunk drives steps in the branches too (a DVB-S2 PLS sets the BBFRAME length of every input stream's
BBHEADER). The profile ends the trunk on an exit step, `EXIT`, that the controls drive in their place: the runner carries
the change forward through the trunk with the data as it does any, and applies it to the exit at the trunk's output
position, which is where every branch takes it.
"""
import threading

import numpy as np

from .. import _config, events
from ..errors import ConfigError
from ..base import Stage
from ..base.meta import Stream
from ..base.rpps import join_weights
from .control import field_key
from ..base import control
from .runner import Runner, Reporting
from . import settings

EXIT = "@branches" # The trunk's exit step: what the trunk's controls drive in the branches' place


class Exit(Stage):
    """The trunk's last step: passes the data through, and keeps every change applied to it with its position (the trunk's
    output position from which it holds). Its parameters are "<step id>/<parameter>" of steps in the branches"""
    def __init__(self, params):
        self.CONTROLS = {p: "live" for p in params}
        self.reset()

    def reset(self):
        self.records, self.cursor, self._pending = [], None, []

    WEIGHTS = True # (what it passes keeps its weights)
    CSI = True # (and its channel estimates)

    def __str__(self):
        return "Exit"

    def takes(self, encode=True):
        return None # (anything the trunk gives)

    def control(self, **params):
        by_step = {}
        for k, v in params.items():
            sid, _, p = k.partition("/")
            by_step.setdefault(sid, {})[p] = v
        if self.cursor is None: # Before any data: from where the first block starts
            self._pending = [*self._pending, by_step]
        else:
            self.records = [*self.records, (self.cursor, by_step)]

    def step(self, x, st, meta):
        if self._pending:
            self.records += [(meta.pos, b) for b in self._pending]
            self._pending = []
        self.cursor = meta.pos + len(x)
        return x

    def take(self):
        out, self.records = self.records, []
        return out


def take_spec(spec, where):
    """(ranges [(start, end or None)], unit, every) of a branch's `take`: a list of ranges, or {"ranges": [...],
    "unit": u, "every": n} (the ranges within each n items of the frame; None: within the frame)"""
    unit, every = 1, None
    if isinstance(spec, dict):
        if set(spec) - {"ranges", "unit", "every"} or "ranges" not in spec:
            raise ConfigError(f"{where}: take is a list of [start, end] ranges, or {{\"ranges\": [...], \"unit\": items, "
                              f"\"every\": items}}")
        unit, every, spec = int(spec.get("unit", 1)), spec.get("every"), spec["ranges"]
    ranges = []
    for r in spec:
        if not isinstance(r, (list, tuple)) or len(r) != 2:
            raise ConfigError(f"{where}: a range is [start, end] (end null: to the frame's end), not {r!r}")
        a, e = int(r[0]), None if r[1] is None else int(r[1])
        if a < 0 or (e is not None and e <= a):
            raise ConfigError(f"{where}: range {r} is empty or negative")
        ranges.append((a, e))
    if unit < 1:
        raise ConfigError(f"{where}: unit {unit}: whole groups of at least one item")
    if every is not None:
        every = int(every)
        if any(e is None or e > every for _, e in ranges):
            raise ConfigError(f"{where}: ranges within every {every} items end there, not {ranges}")
    return ranges, unit, every

_TAKE_KEYS = {"step", "ranges", "within", "values", "table", "unit", "fresh", "delay", "comment"}
_EVAL_ERRORS = (ConfigError, TypeError, ValueError, ArithmeticError, IndexError, KeyError)

def in_items(spec, where):
    """(frame, {branch: take}) of a branch step in the trunk's items: its `frame` and fixed `take` ranges, counted in
    frame items, times its "unit" (trunk items a frame item: samples a symbol)"""
    unit, take = spec.get("unit", 1), dict(spec.get("take") or {})
    if not isinstance(unit, int) or isinstance(unit, bool) or unit < 1:
        raise ConfigError(f"{where}: \"unit\" is a whole number of the trunk's items a frame item, not {unit!r}")
    frame = spec.get("frame")
    if unit == 1:
        return frame, take
    def ranges(rs):
        return [[a*unit, None if e is None else e*unit] for a, e in rs]
    out = {}
    for b, t in take.items():
        if signalled(t):
            raise ConfigError(f"{where}: take of {b!r}: a \"unit\" scales fixed ranges, not those a step says")
        if isinstance(t, dict):
            out[b] = {**t, "ranges": ranges(t.get("ranges", ())), "unit": t.get("unit", 1)*unit,
                      **({"every": t["every"]*unit} if t.get("every") is not None else {})}
        else:
            out[b] = ranges(t)
    return None if frame is None else int(frame)*unit, out

_COUNTER_KEYS = {"step", "rx", "tx", "mod", "values", "comment"}

class Counters:
    """A branch step's frame counters, both ways (see the module, "Frame counters"): one counted from a step's fields on
    receive and from the frame count `k` on transmit, and those worked out from it"""

    def __init__(self, spec, where):
        self.where = f"{where}: counters"
        if not isinstance(spec, dict) or not spec:
            raise ConfigError(f"{self.where}: {{name: {{\"step\", \"rx\", \"tx\", \"mod\"}} for the one counted, then "
                              f"name: expression for those worked out from it}}, not {spec!r}")
        base = [(n, c) for n, c in spec.items() if isinstance(c, dict)]
        if len(base) != 1 or next(iter(spec)) != base[0][0]:
            raise ConfigError(f"{self.where}: the first is the one counted ({{\"step\", \"rx\", \"tx\"}}), the rest "
                              f"expressions over it, not {list(spec)}")
        self.name, c = base[0]
        if set(c) - _COUNTER_KEYS or not {"step", "rx", "tx"} <= set(c):
            raise ConfigError(f"{self.where}: {self.name!r} takes \"step\" (whose fields count it on receive), \"rx\" "
                              f"(its value from them), \"tx\" (from k, the frames sent), \"mod\" and \"values\", not {c!r}")
        self.step, self.rx, self.tx = str(c["step"]), str(c["rx"]), str(c["tx"])
        self.mod = None if c.get("mod") is None else int(c["mod"])
        self.values = dict(c.get("values") or {})
        self.derived = [(n, str(e)) for n, e in spec.items() if n != self.name]
        self.names = [self.name] + [n for n, _ in self.derived]

    def _from(self, value):
        value = int(value)
        out = {self.name: value % self.mod if self.mod else value}
        for n, e in self.derived:
            out[n] = _config.evaluate(e, {**self.values, **out}, f"{self.where} {n}")
        return out

    def receive(self, fields):
        """The counters of a frame from what `step` published for it ({}: nothing yet): counted on by its `age`"""
        if not fields:
            return {}
        try:
            return self._from(_config.evaluate(self.rx, {**self.values, **fields}, f"{self.where} {self.name}")
                              + fields.get("age", 0))
        except _EVAL_ERRORS:
            return {}

    def transmit(self, k):
        """The counters of frame k sent"""
        return self._from(_config.evaluate(self.tx, {**self.values, "k": int(k)}, f"{self.where} {self.name}"))

def select_holds(label, name, rule, fields, key="when"):
    """Whether branch `name`'s select rule's expression (`key`) holds for these fields (`label`: the profile's, for errors)"""
    if not fields:
        return bool(rule.get("missing"))
    try:
        return bool(_config.evaluate(rule[key], {**(rule.get("values") or {}), **fields}, f"{label} select {name}"))
    except ConfigError: # a field the expression needs was not published for this frame
        return False

def select_rules(rule):
    """A `select` rule and those its "and" adds, each to hold"""
    out = [rule]
    while isinstance(out[-1], dict) and "and" in out[-1]:
        out.append(out[-1]["and"])
    return out

def signalled(spec):
    """Whether a branch's `take` reads the ranges a step's fields say"""
    return isinstance(spec, dict) and "step" in spec

class TakeRule:
    """A signalled `take` (see module): the ranges of each frame, worked out from the fields published for it"""
    def __init__(self, spec, where):
        from .control import table
        bad = set(spec) - _TAKE_KEYS
        if bad or "ranges" not in spec:
            raise ConfigError(f"{where}: a signalled take is {{\"step\": <step id>, \"ranges\": [...]}} and takes "
                              f"{sorted(_TAKE_KEYS)}; got {sorted(spec)}")
        self.spec = spec
        self.unit, self.values = int(spec.get("unit", 1)), dict(spec.get("values") or {})
        self.table = table(spec["table"]) if spec.get("table") else None
        if self.unit < 1:
            raise ConfigError(f"{where}: unit {self.unit}: whole groups of at least one item")
        self.items = self._parse(spec["ranges"], "ranges", where)
        self.within = None if spec.get("within") is None else self._parse(spec["within"], "within", where)
        steps = spec["step"]
        self.steps = [steps] if isinstance(steps, str) else list(steps)
        if not self.steps:
            raise ConfigError(f"{where}: a signalled take needs a step")

    @staticmethod
    def _parse(ranges, key, where):
        """[(start, end, count)] of a list of ranges"""
        if not isinstance(ranges, (list, tuple)) or not ranges:
            raise ConfigError(f"{where}: {key} is a list of [start, end] or {{\"range\": [start, end], \"count\": n}}")
        items = []
        for r in ranges:
            count = 1
            if isinstance(r, dict):
                if set(r) - {"range", "count"} or "range" not in r:
                    raise ConfigError(f"{where}: a repeated range is {{\"range\": [start, end], \"count\": n}}, not {r!r}")
                r, count = r["range"], r.get("count", 1)
            if not isinstance(r, (list, tuple)) or len(r) != 2 or r[0] is None:
                raise ConfigError(f"{where}: a range is [start, end] (end null: to the frame's end), not {r!r}")
            for v in (*r, count):
                if not (v is None or (isinstance(v, int) and not isinstance(v, bool))
                        or (isinstance(v, dict) and set(v) == {"calc"})):
                    raise ConfigError(f"{where}: a range's bounds and count are whole numbers or {{\"calc\": ...}}, not {v!r}")
            items.append((r[0], r[1], count))
        return items

    def index(self, fields, length, read=0):
        """(items of a frame of `length` the branch reads by these fields, None), or (None, why it can't be read).
        read: the frames the branch has read before"""
        import numpy as np
        from .. import _config
        if not fields:
            return None, "no fields yet"
        row = self.table.row(fields) if self.table is not None else None
        scope = {"read": read, **self.values, **(row or {}), **fields}
        def value(v, i):
            if isinstance(v, dict):
                v = _config.evaluate(v["calc"], scope if i is None else {**scope, "i": i}, "take")
            if v is not None and (isinstance(v, bool) or v != int(v)):
                raise ValueError(f"{v!r} is not a whole number")
            return None if v is None else int(v)
        def expand(items, size, what):
            parts = []
            for a, e, count in items:
                n = value(count, None)
                if not 0 <= n <= size:
                    raise ValueError(f"{n} ranges in {what} of {size}")
                for i in range(n):
                    first, end = value(a, i), value(e, i)
                    end = size if end is None else end
                    if not 0 <= first <= end <= size:
                        raise ValueError(f"range [{first}, {end}] of {what} of {size}")
                    parts.append(np.arange(first, end))
            return np.concatenate(parts).astype(np.int64) if parts else np.zeros(0, np.int64)
        try:
            space = None if self.within is None else expand(self.within, length, "a frame")
            idx = expand(self.items, length if space is None else len(space), "a frame" if space is None else "a space")
        except _EVAL_ERRORS as err:
            return None, str(err)
        if space is not None:
            idx = space[idx]
        idx = idx[:len(idx)//self.unit*self.unit]
        if len(np.unique(idx)) != len(idx):
            return None, "ranges overlap"
        return idx, None

def take_index(ranges, unit, length, every=None):
    """Items of a frame of `length` a branch reads: its ranges in order (an open end: to the frame's end), as many as
    make whole units; None when a range with an end is past the frame (the frame is not read). every: the ranges within
    each `every` items, of the whole ones the frame holds"""
    import numpy as np
    if every is not None:
        inner = take_index(ranges, 1, every)
        idx = (np.arange(length//every)[:, None]*every + inner[None, :]).reshape(-1)
        return idx[:len(idx)//unit*unit].astype(np.int64)
    parts = []
    for a, e in ranges:
        if e is None:
            e = length
        elif e > length:
            return None
        parts.append(np.arange(a, max(a, e)))
    idx = np.concatenate(parts) if parts else np.zeros(0, np.int64)
    idx = idx[:len(idx)//unit*unit]
    spans = sorted((a, length if e is None else e) for a, e in ranges) # (a range is itself without repeats)
    if any(b < e for (_, e), (b, f) in zip(spans, spans[1:]) if b < f) and len(np.unique(idx)) != len(idx):
        raise ConfigError(f"take ranges {ranges} overlap")
    return idx.astype(np.int64)

class Taken:
    """Positions of a branch that reads some items of each frame (`take`) of some frames (`select`): it counts the items
    it read. Each frame read is an anchor: its first position in the branch, its start in the trunk's output, its
    length and the items read"""
    def __init__(self, ranges, unit, every=None):
        self.ranges, self.unit, self.every = ranges, unit, every
        self.reset()

    def reset(self):
        self.anchors = [] # (branch position, trunk position of the frame's start, frame length, items read)
        self.count = 0    # branch items so far
        self.read = 0     # frames read so far
        self.covered = None # trunk position up to which every frame has been looked at

    def trim(self, keep):
        """Keep the newest `keep` frames' positions, once there are twice that"""
        if len(self.anchors) > 2*keep:
            del self.anchors[:-keep]

    def index(self, length):
        return take_index(self.ranges, self.unit, length, self.every)

    def add(self, start, length, idx):
        """A frame looked at; idx: the items read (None: not read)"""
        self.read += idx is not None
        if idx is not None and len(idx):
            if self.anchors and np.array_equal(self.anchors[-1][3], idx):
                idx = self.anchors[-1][3] # (most frames read the same items: one array for them)
            self.anchors.append((self.count, int(start), int(length), idx))
            self.count += len(idx)
        self.covered = int(start) + int(length)

    def to_trunk(self, b):
        import bisect
        if not self.anchors:
            return b
        k = max(bisect.bisect_right(self.anchors, b, key=lambda a: a[0]) - 1, 0)
        bp, tp, n, idx = self.anchors[k]
        off = int(round(b - bp))
        if off < 0:
            return tp
        return tp + int(idx[off]) if off < len(idx) else tp + n + (off - len(idx))

    def to_branch(self, t):
        """The branch position of trunk position t: the first item read at or after it"""
        import bisect
        if abs(t - round(t)) < 1e-6: # (a position carried through rates: an item, not a hair past it)
            t = round(t)
        k = bisect.bisect_right(self.anchors, t, key=lambda a: a[1]) - 1
        if k < 0:
            return self.anchors[0][0] if self.anchors else self.count
        bp, tp, n, idx = self.anchors[k]
        if t - tp < n:
            after = (idx >= t - tp).nonzero()[0] # (ranges may be out of order: the first read, in the branch's order)
            if len(after):
                return bp + int(after[0])
        return self.anchors[k + 1][0] if k + 1 < len(self.anchors) else bp + len(idx)

class BranchChain(Runner):
    """One branch's runner: it also hands what its headers publish for other branches to the bus, at trunk positions"""
    def __init__(self, slots, name, entries, branch, bus, profile=None):
        super().__init__(slots, name, entries, "rx", profile)
        self.branch, self.bus = branch, bus
        self.idle = None # ((position, stream), output) of the last run that read nothing and gave nothing
        self.taken = None # Taken: positions of a branch that reads part of the frames; None: the trunk's own

    def trunk_message(self, m, frames):
        """A copy of a message of this branch at trunk positions: its sample, and where the frame it is from starts (an
        inner frame's if it has one, else the last of `frames` at or before it)"""
        import bisect
        import copy
        m = copy.copy(m)
        m.sample = self.trunk_pos(m.sample)
        if m.start is not None:
            m.start = self.trunk_pos(m.start)
        else:
            i = bisect.bisect_right(frames, m.sample) - 1
            m.start = frames[i] if i >= 0 else None
        return m

    def trunk_pos(self, pos):
        return pos if self.taken is None else self.taken.to_trunk(pos)

    def branch_pos(self, pos):
        return pos if self.taken is None else self.taken.to_branch(pos)

    def _accept(self, origin, fields, at, out, span, step, group=None):
        super()._accept(origin, fields, at, out, span, step, group)
        if origin >= 0 and step in self.bus.entries:
            entry = self.bus.entries[step]
            start = at if group is None else group
            if entry.from_frame:
                first = self.trunk_pos(int(round(self.back(start, origin, 0)))) # the header's first item
                start_of = self.bus.frame_start(first)
                self.bus.post(self.branch, entry, fields, start_of)
                if span: # (holds for the frame it was read from, then goes back to the defaults: the frame's end)
                    end = next((e for a, e in reversed(self.bus.frames) if a <= first < e), None)
                    if end is not None:
                        self.bus.post(self.branch, entry, entry.revert(fields), end)
                return
            self.bus.post(self.branch, entry, fields, self._after(at, start, origin))
            if span: # Fields that hold for a span go back to the defaults after it, in the driven branches too
                self.bus.post(self.branch, entry, entry.revert(fields), self._after(at + span, start, origin))

    def _after(self, at, start, origin):
        """The trunk position from which what step `origin` published at its input position `at` holds in other branches.
        In a branch that reads part of the frames, fields that apply after the header they were read from (`start` before
        `at`) hold from just after the last item read for it, not from this branch's next item (the next frame's)"""
        b = self.back(at, origin, 0)
        t = self.trunk_pos(b)
        if self.taken is not None and start < at: # (the last item read for it, found from the header's own last item:
            t = min(t, self.trunk_pos(int(self.back(at - 1, origin, 0))) + 1) # a step that drops items may put the
            # next one far on)
        return t

    def inject_params(self, sid, params, pos, key):
        """A change from the trunk: step sid's parameters from `pos` of this branch's input"""
        if not self._remember(key):
            return
        pos = self.branch_pos(pos)
        slots = {i: dict(params) for i in self.step_slots.get(sid, [])}
        if not slots:
            return
        self._add_change(self._from_outside(key, params, pos, slots, EXIT))

    def inject(self, entry, fields, pos, key):
        """A change from another branch's header, at `pos` of this branch's input (a trunk position)"""
        super().inject(entry, fields, self.branch_pos(pos), key)


class _Bus:
    """Publications on their way from a branch's header to the branches after it"""
    def __init__(self, entries, owner):
        self.entries, self.owner = entries, owner # owner: step id -> branch name
        self.sent = None # A list: every publication goes in it too (to branches in another process: rpps.profile.pipeline)
        self.reset()

    def reset(self):
        self.queue = []
        self.frames = [] # The frames [(start, end)] being read, at trunk positions

    def frame_start(self, pos):
        """The start of the frame trunk position pos is in"""
        return next((a for a, e in reversed(self.frames) if a <= pos), pos)

    def post(self, branch, entry, fields, pos):
        targets = {self.owner[sid] for sid in entry.drive if sid in self.owner} - {branch}
        if targets:
            key = (entry.header, int(round(pos)), field_key(fields))
            self.queue.append((targets, entry, dict(fields), pos, key, branch))
            if self.sent is not None:
                self.sent.append(self.queue[-1])


class _TrunkOut:
    """What the trunk's half hands the branches' half: its output, the exit's changes, and the input's rate and time"""
    __slots__ = ("data", "exits", "input")


class _Part:
    """Half of a BranchRunner, applied as a stage (data + part) in a thread of its own (Blocks.pipelined)"""
    def __init__(self, runner, fn, name):
        self.runner, self.fn, self.name = runner, fn, name

    def __repr__(self):
        return f"<{self.runner.name}: {self.name}>"

    def __radd__(self, data):
        return self.fn(data)


class BranchRunner(Reporting):
    """trunk: the runner of the steps before the branch step (None: none), chains: {name: BranchChain} in order"""
    kinds = None # The message kinds handed out (Profile.rx(kinds=...)), None: all

    def __init__(self, trunk, chains, name, bus, order, frame=None, exit=None, owner=None, take=None, select=None,
                 step_id=None, framed=False, counters=None):
        self.trunk, self.chains, self.name, self.bus, self.order = trunk, chains, name, bus, order
        self.exit, self.owner = exit, owner or {} # The trunk's Exit (None: no control of the trunk drives a branch)
        self.frame = None if frame is None else int(frame)
        self.step_id, self.framed = step_id, bool(framed) # framed: frames start where a trunk control drives `frame`
        self.counters = counters # Counters: the frame counters, the branch step's own fields
        if self.frame is not None and self.framed:
            raise ConfigError(f"{name}: frames of a fixed `frame` length, or started by a control, not both")
        self._tlock, self._block = threading.Lock(), threading.Lock() # The trunk's state, the branches' (pipelined_parts)
        self.take, self.select = dict(take or {}), dict(select or {})
        self.take_rules = {} # branch -> TakeRule (a signalled `take`)
        self.lengths = bus.entries.get(step_id) # A controls entry of the branch step: each frame's length to the branches
        if self.lengths is not None and self.frame is None and not self.framed:
            raise ConfigError(f"{name}: frame lengths are published by a branch step with `frame`, or frames a control starts")
        self.group = list(order) # The branches this runner runs (all, but in a process of rpps.profile.pipeline) ...
        self.upstream = {} # ... and what a step of one run elsewhere published: step id -> [(fields, trunk position)]
        self.take_from = {} # branch -> the branch whose step its signalled `take` reads (none: the trunk's)
        self.select_from = {} # (branch, rule's place) -> the branch whose step that `select` rule reads (none: trunk's)
        self._start()
        if (self.take or self.select) and self.frame is None and not self.framed:
            raise ConfigError(f"{name}: `take` and `select` read parts of frames: the branch step needs `frame`, or a "
                              f"control that drives its `frame`")
        for b in list(self.take) + list(self.select):
            if b not in self.chains:
                raise ConfigError(f"{name}: take / select name branch {b!r}, not one of {list(self.chains)}")
        for b in self.chains:
            if b not in self.take and b not in self.select:
                continue
            spec = self.take.get(b, [[0, None]])
            if signalled(spec):
                rule = self.take_rules[b] = TakeRule(spec, f"{name}: take of {b!r}")
                self.chains[b].taken = Taken(None, rule.unit)
                continue
            ranges, unit, every = take_spec(spec, f"{name}: take of {b!r}")
            if self.frame is not None:
                idx = take_index(ranges, unit, self.frame, every)
                if idx is None or not len(idx):
                    raise ConfigError(f"{name}: take of {b!r}: ranges within a frame of {self.frame}")
            self.chains[b].taken = Taken(ranges, unit, every)
        for b, first in list(self.select.items()):
            rules = self.select[b] = select_rules(first)
            keys = {"step", "when", "start", "fresh", "delay", "latch", "missing", "values", "and", "comment"}
            for j, rule in enumerate(rules):
                if not isinstance(rule, dict) or not {"step", "when"} <= set(rule) <= keys:
                    raise ConfigError(f"{name}: select of {b!r} is {{\"step\": <step id>, \"when\": <expression of its "
                                      f"fields>}}, with \"start\": an expression the first frame read must satisfy, "
                                      f"\"fresh\": true for a branch's step read in this frame only, \"delay\": frames, "
                                      f"\"latch\": true to read every frame from the first that holds, \"missing\", "
                                      f"\"values\" and \"and\": another rule")
                self._source(rule, b, "select", self.select_from, (b, j))
        for b, rule in self.take_rules.items():
            for sid in rule.steps:
                self._source({**rule.spec, "step": sid}, b, "take", self.take_from.setdefault(b, {}), sid)

    def _start(self):
        self._next = None # The input position the next block starts at
        self.held = None # Trunk output short of a whole frame
        self._starts = [] # Frame starts a control gave (trunk output positions), not yet used
        self.frame_at = [] # Where the frames given to the branches start, for their messages
        self._input, self._said = (1.0, 0.0, None), ()
        self._pending = [] # Trunk changes for branches that read part of the frames, until their frame has been looked at
        self.upstream.clear()

    def reset(self):
        """Ready for a new stream: the trunk's and every branch's Runner.reset, and what passes between them dropped"""
        with self._block, self._tlock:
            if self.trunk is not None:
                self.trunk.reset()
            if self.exit is not None:
                self.exit.reset()
            for chain in self.chains.values():
                chain.reset()
                chain.idle = None
                if chain.taken is not None:
                    chain.taken.reset()
            self.bus.reset()
            self._start()
        return self

    def _source(self, rule, b, what, found, key):
        """Check the step a `select` or signalled `take` of branch b reads; a branch's is put in `found[key]`"""
        sid, delay = rule["step"], rule.get("delay", 0)
        if sid == self.step_id: # (its counters: from the step that gives them)
            if self.counters is None:
                raise ConfigError(f"{self.name}: {what} of {b!r}: the branch step {sid!r} has no \"counters\"")
            sid = self.counters.step
        if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
            raise ConfigError(f"{self.name}: {what} of {b!r}: \"delay\" is a number of frames, 0 or more, not {delay!r}")
        if self.trunk is not None and sid in self.trunk.step_slots:
            if rule.get("fresh"):
                raise ConfigError(f"{self.name}: {what} of {b!r}: \"fresh\" is for a branch's step ({sid!r} is the trunk's, "
                                  f"whose fields hold from where they are published)")
            return
        names = list(self.chains)
        src = next((n for n in names if sid in self.chains[n].step_slots), None)
        if src is None or names.index(src) >= names.index(b):
            why = "no such step" if src is None else f"in branch {src!r}, which does not run before it (order {names})"
            raise ConfigError(f"{self.name}: {what} of {b!r}: {sid!r}: {why}: a step of the trunk, or of a branch before {b!r}")
        found[key] = src

    def __repr__(self):
        return f"<BranchRunner {self.name}: {self.trunk!r} | " + ", ".join(f"{k}: {v!r}" for k, v in self.chains.items()) + ">"

    @property
    def ops(self):
        return list(self.trunk.ops) if self.trunk is not None else []

    def _call(self, data, fields=None):
        if fields is not None:
            raise ConfigError(f"{self.name}: fields are for transmitting")
        return self._branches(self._trunk(data))

    def gap(self, data):
        """Whether samples were lost before this block (a radio's overrun moves its position on)"""
        return self._next is not None and len(data) > 0 and data.meta.timed and data.meta.pos > self._next

    def start_over(self, stream):
        """What follows lost samples is not the signal that was being read: every step forgets its state and the receiver
        acquires again, from the new positions. The frames decoded before are kept for `take_messages()`. Carrying on
        instead would need every step's positions to cross the gap alike, which steps that pick cells out of a grid can't"""
        self._said = [*self._said, *self._new_messages()]
        ops = {slot.op for slot in self.trunk.slots} if self.trunk is not None else set()
        for held in (stream.states, stream.out_pos, stream.in_pos):
            for key in [k for k in held if k is self or k in ops or (isinstance(k, tuple) and k and k[0] is self)]:
                del held[key]
        stream.control = None
        self.reset()

    def pipelined_parts(self):
        """The runner in two, for Blocks.pipelined to give each a thread: the trunk, then the branches. The branches read
        what the trunk carries back (positions, its control log) under its lock, once it is done with a block"""
        def trunk(data):
            with events.using(self._listener):
                return self._trunk(data)
        branches = lambda item: self._reported(lambda: self._branches(item))
        return _Part(self, trunk, "trunk"), _Part(self, branches, "branches")

    def _trunk(self, data):
        """The trunk's half: its output, and the changes its exit kept for the branches"""
        if self.gap(data):
            self.start_over(data.meta.stream)
        if len(data):
            self._next = data.meta.pos + len(data)
        item = _TrunkOut()
        item.input = (data.meta.Fs or 1.0, data.meta.cf, data.meta.stream.t0)
        with self._tlock:
            item.data = self.trunk(data) if self.trunk is not None else data
            item.exits = self.exit.take() if self.exit is not None else []
        return item

    def _branches(self, item):
        """The branches' half: every branch reads the trunk's output, in order"""
        with self._block:
            return self._read(item)

    def _read(self, item):
        self._input, data = item.input, item.data
        for pos, by_step in item.exits:
            for sid, params in by_step.items():
                if sid == self.step_id: # The branch step's own controls
                    if "frame" in params: # a frame starts here
                        self._starts.append(int(round(pos)))
                    continue
                if self.owner[sid] not in self.group:
                    continue
                key = (EXIT, sid, int(round(pos)), field_key(params))
                chain = self.chains[self.owner[sid]]
                if chain.taken is not None: # (placed once its frame has been looked at)
                    self._pending.append((chain, sid, params, pos, key))
                else:
                    chain.inject_params(sid, params, pos, key)
        frames = []
        if self.frame is not None or self.framed:
            data, frames = self._frames(data)
            if frames:
                self.frame_at += [a for a, _ in frames]
                if len(self.frame_at) > 2*settings.runner.FRAMES:
                    del self.frame_at[:-settings.runner.FRAMES]
        self.bus.frames = frames
        parent = data.meta.stream
        subs = parent.states.get(self)
        if subs is None: # The branches' streams, made when the runner first runs in this stream (as rp.Tee's)
            subs = parent.states[self] = {k: Stream(parent.src_Fs) for k in self.chains}
            for s in subs.values():
                s.t0 = parent.t0
        out = {}
        for name in self.group:
            chain = self.chains[name]
            src = data
            if chain.taken is not None: # (once the branches its `select` and `take` read have run)
                src, read = self._part(name, data, frames, subs)
                self._release(chain)
            else:
                read = [(a, e - a) for a, e in frames]
            if self.lengths is not None:
                self._lengths(chain, read, data.meta.stream.states.setdefault((self, "frames", name), [0]))
            for targets, entry, fields, pos, key, frm in self.bus.queue:
                if name in targets and name in self.group: # (a branch drives only those after it: the profile checks)
                    self.chains[name].inject(entry, fields, pos, key)
            if not len(src.data) and not data.meta.flush and chain.idle is not None and chain.idle[0] == (src.meta.pos, data.meta.stream):
                out[name] = chain.idle[1] # (nothing to read, as last time: its chain would give that again)
                continue
            meta = src.meta.fork()
            meta.state = data.meta.state.copy()
            meta.op = data.meta.state.copy()
            meta.stream, meta.gen, meta.flush = subs[name], subs[name].gen, data.meta.flush
            piece = type(data)(src.data, data.CAT, data.DT, dict(data.ctx), meta, data.REP)
            piece.weights, piece.csi = src.weights, src.csi
            out[name] = got = self.chains[name](piece)
            chain.idle = None if len(src.data) or data.meta.flush or len(got) else ((src.meta.pos, data.meta.stream), got)
        self.bus.queue = [q for q in self.bus.queue if q[3] >= data.meta.pos + len(data)] # (kept: positions ahead)
        return out

    def _new_messages(self):
        """The frames the trunk and every branch decoded since the last call, placed in the stream given (a branch's
        positions are the trunk's output, carried back through it)"""
        with self._block, self._tlock:
            Fs, cf, t0 = self._input
            out = list(self.trunk.take_messages()) if self.trunk is not None else []
            for chain in self.chains.values():
                for m in chain.take_messages():
                    out.append(self.message_placed(chain, m, Fs, cf, t0))
        return sorted((m for m in out if self.kinds is None or m.kind in self.kinds), key=lambda m: m.sample)

    def message_placed(self, chain, m, Fs, cf, t0):
        """A branch's message in the stream the runner was given, with where its frame starts there"""
        m = chain.trunk_message(m, self.frame_at)
        back = self.trunk.to_input if self.trunk is not None else (lambda k: k)
        return m.placed(back(m.sample), Fs, cf, t0, start=None if m.start is None else back(m.start))

    def _release(self, chain):
        """The trunk's changes for a branch reading part of the frames, those whose frame has been looked at"""
        still = []
        for item in self._pending:
            c, sid, params, pos, key = item
            if c is chain and c.taken.covered is not None and pos < c.taken.covered:
                c.inject_params(sid, params, pos, key)
            else:
                still.append(item)
        self._pending = still

    def _part(self, name, data, frames, subs):
        """Branch `name`'s items of the frames [(start, end)] in data, at its own positions (`take`, `select`), and the
        frames read [(start, items)]; every frame is looked at once"""
        import numpy as np
        chain = self.chains[name]
        t = chain.taken
        x = np.asarray(data.data)
        read = [True]*len(frames)
        for j, rule in enumerate(self.select.get(name, ())):
            source = [(rule["step"], self.select_from.get((name, j)))]
            fields = self._fields(("select", name, j), rule, source, frames, data, subs)
            here = [select_holds(self.name, name, rule, f) for f in fields]
            if "start" in rule: # Nothing until the first frame where it holds too
                state = data.meta.stream.states.setdefault((self, "start", name, j), [False])
                for k, f in enumerate(fields):
                    if not state[0]:
                        state[0] = here[k] = here[k] and select_holds(self.name, name, rule, f, "start")
            if rule.get("latch"):
                held = data.meta.stream.states.setdefault((self, "latch", name, j), [False])
                for k, r in enumerate(here):
                    held[0] = held[0] or r
                    here[k] = held[0]
            read = [r and h for r, h in zip(read, here)]
        rule = self.take_rules.get(name)
        if rule is not None:
            sources = [(sid, self.take_from.get(name, {}).get(sid)) for sid in rule.steps]
            fields = self._fields(("take", name), rule.spec, sources, frames, data, subs)
        t.trim(settings.runner.FRAMES)
        first, pieces, taken = t.count, [], []
        for k, ((f, e), r) in enumerate(zip(frames, read)):
            idx = None
            if r and rule is None:
                idx = t.index(e - f)
            elif r:
                idx, why = rule.index(fields[k], e - f, t.read)
                if idx is None:
                    control.of(data.meta.stream).reports.append({"what": "take", "step": name, "at": int(f), "why": why})
            t.add(f, e - f, idx)
            if idx is not None and len(idx):
                pieces.append(x[f - data.meta.pos + idx])
                taken.append((f, idx))
        meta = data.meta.fork()
        meta.pos = first
        sub = np.concatenate(pieces) if pieces else x[:0]
        out = type(data)(sub, data.CAT, data.DT, dict(data.ctx), meta, data.REP)
        for side in ("weights", "csi"):
            v = getattr(data, side)
            if v is not None:
                w = [v[a - data.meta.pos + i] for a, i in taken]
                setattr(out, side, np.concatenate(w) if w else v[:0])
        return out, [(a, len(i)) for a, i in taken]

    def _lengths(self, chain, read, count):
        """The frames a branch reads [(start, items)] to the steps the branch step's controls entry drives in it"""
        for start, items in read:
            fields = {"items": int(items), "frame": count[0]}
            chain.inject(self.lengths, fields, start, (self.lengths.header, chain.branch, int(start)))
            count[0] += 1

    def _fields(self, key, rule, sources, frames, data, subs):
        """The fields that decide each of `frames` for a `select` rule or a signalled `take` (key): those of its steps
        as they stood for the frame, or, "delay": d, for the frame d before it ({}: none), with their `age`. sources:
        [(step id, the branch it is in, None: the trunk's)], several's fields taken together (their age: the stalest's)"""
        each = []
        for sid, src in sources:
            counted = sid == self.step_id and self.counters is not None
            if counted: # The branch step's counters: worked out from what their step published, and its age
                sid = self.counters.step
            # A cursor into the log, the frames counted, and the frame of the last publication
            at = data.meta.stream.states.setdefault((self, *key, sid), {"i": 0, "fields": {}, "frame": 0, "at": 0})
            one = {**rule, "step": sid}
            if src is not None:
                rows = self._branch_fields(one, self.chains[src], frames, subs[src], at)
            else:
                with self._tlock: # (the trunk's maps and log, as far as it has come: past every frame here)
                    rows = self._trunk_fields(one, frames, data, at)
            if counted:
                rows = [(self.counters.receive({**f, "age": k - a}) if f else {}, a)
                        for k, (f, a) in enumerate(rows, at["frame"])]
            each.append(rows)
            at["frame"] += len(frames)
        out = [({k: v for f, _ in row for k, v in f.items()}, min(a for _, a in row)) if all(f for f, _ in row) else ({}, 0)
               for row in zip(*each)]
        st = data.meta.stream.states.setdefault((self, *key), {"late": [], "frame": 0})
        delay = rule.get("delay", 0)
        if delay:
            q = st["late"] + out
            out = ([None]*max(delay - len(st["late"]), 0) + q[:max(len(q) - delay, 0)])[:len(frames)]
            st["late"] = q[-delay:]
        first, st["frame"] = st["frame"], st["frame"] + len(out)
        aged = []
        for k, (f, at) in enumerate((f if f else ({}, 0) for f in out), first):
            aged.append({"age": k - at, **f} if f else {}) # (a published field of the name wins)
        return aged

    def _branch_fields(self, rule, chain, frames, stream, st):
        """What a step of an earlier branch published (stream: that branch's) for each frame: the fields of the headers that
        start before a frame's end (carried to trunk positions), or "fresh": within it"""
        sid = rule["step"]
        here = chain.branch in self.group
        if here:
            log = stream.control.log if stream.control is not None else []
        else: # (run elsewhere: what it published came with the block)
            log = self.upstream.setdefault(sid, [])
        dropped = getattr(log, "dropped", 0)
        i = min(max(st["i"] - dropped, 0), len(log)) # (a re-run in that branch rewrites the log's end)
        out = []
        for k, (start, end) in enumerate(frames, st["frame"]):
            now = {}
            while i < len(log):
                e = log[i]
                said = e if not here else self._placed(chain, sid, e) if e["step"] == sid else None
                if said is not None:
                    fields, q = said
                    if q >= end:
                        break
                    st["fields"].update(fields)
                    st["at"] = k
                    if q >= start:
                        now.update(fields)
                i += 1
            out.append((dict(now if rule.get("fresh") else st["fields"]), st["at"]))
        st["i"] = dropped + i
        return out

    @staticmethod
    def _placed(chain, sid, e):
        """(fields, trunk position) of a log entry of step `sid` of a branch"""
        slot = chain.step_slots[sid][0]
        return e["fields"], chain.trunk_pos(int(round(chain.back(e.get("group", e["at"]), slot, 0))))

    def _trunk_fields(self, rule, frames, data, st):
        """What a trunk step published for each frame: last at or before its start, carried back to that step's input"""
        sid = rule["step"]
        slot = self.trunk.step_slots[sid][0]
        ctl = data.meta.stream.control
        log = ctl.log if ctl is not None else []
        dropped = getattr(log, "dropped", 0)
        i = max(st["i"] - dropped, 0)
        out = []
        for k, (start, _) in enumerate(frames, st["frame"]):
            p = self.trunk.back(start, len(self.trunk.slots), slot) # the frame's start at the publisher's input
            while i < len(log): # the step's fields published at or before it, the last of each winning
                e = log[i]
                if e["step"] == sid:
                    if e["at"] > p + 1e-6:
                        break
                    st["fields"].update(e["fields"])
                    st["at"] = k
                i += 1
            out.append((dict(st["fields"]), st["at"]))
        st["i"] = dropped + i
        return out

    def _frames(self, data):
        """The whole frames of what the trunk gave so far (the end of the stream: all of it), and where each is
        [(start, end)]: every `frame` items, or from each start a control gave to the next"""
        import numpy as np
        if self.held is not None and len(self.held):
            meta = self.held.meta.fork()
            x = np.concatenate((np.asarray(self.held.data), np.asarray(data.data)))
            w = join_weights([(self.held.weights, len(self.held)), (data.weights, len(data))])
            csi = [d.csi for d in (self.held, data) if len(d)]
            data = type(data)(x, data.CAT, data.DT, dict(data.ctx), meta, data.REP)
            data.weights = w
            if csi and all(c is not None for c in csi):
                data.csi = np.concatenate(csi)
        x = np.asarray(data.data)
        pos0, end = data.meta.pos, data.meta.pos + len(x)
        if self.frame is not None:
            n = len(x)//self.frame
            frames = [(pos0 + i*self.frame, pos0 + (i + 1)*self.frame) for i in range(n)]
            cut = end if data.flush else pos0 + n*self.frame
            if data.flush and cut > pos0 + n*self.frame:
                frames.append((pos0 + n*self.frame, end))
        else:
            starts = sorted(set(p for p in self._starts if p >= pos0))
            frames = [(a, b) for a, b in zip(starts, starts[1:]) if b <= end]
            if data.flush and starts and starts[-1] < end:
                frames.append((starts[-1], end))
            cut = end if data.flush else (starts[-1] if starts else end) # (an open frame waits; before any start: none)
            self._starts = [p for p in starts if p >= cut]
        n = cut - pos0
        meta = data.meta.fork()
        meta.pos = cut
        self.held = type(data)(x[n:], data.CAT, data.DT, dict(data.ctx), meta, data.REP)
        out = type(data)(x[:n], data.CAT, data.DT, dict(data.ctx), data.meta, data.REP)
        if data.weights is not None:
            self.held.weights, out.weights = data.weights[n:], data.weights[:n]
        if data.csi is not None:
            self.held.csi, out.csi = data.csi[n:], data.csi[:n]
        return out, frames

    def __radd__(self, data):
        return self(data)
