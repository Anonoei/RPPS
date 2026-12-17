"""Header-driven control: the control path that runs back up a chain

Headers set what follows: DVB-S2 PLS (modulation, LDPC rate, pilots, frame length, per frame), the 802.11b PLCP (payload
rate, mid-packet), length fields (802.15.4, BLE, ADS-B), the P25 NID, adaptive links. The change has to land at the right
place without losing lock:

1. **Publish with a position.** A step calls `rp.base.control.publish(meta, op, fields, at=, out=, span=)`: `at` is the
   absolute input position the fields apply from, `out` where that falls in this call's output, `span` how long they
   hold. A frame sync publishes `{"frame": k}` at each start. A step that drops or inserts items reports
   `rp.base.control.anchor(meta, op, at, out)`. Everything lands in `stream.control` (`log`, `fields(step)`, `reports`,
   `rerun`, `buffer`); a long stream keeps the newest of the log and reports (`rpps.profile.settings.runner.LOG`).
2. **Map fields to parameters.** `controls`, keyed by the publishing step's id, says which steps take which parameters,
   usually through a table (below). The loader refuses unknown steps or parameters, ambiguous ids, and parameters a step
   does not declare.
3. **Change at a position.** A **live** change keeps state (constellation, puncturing, LDPC rate, frame length; taken
   through `control(**params)`), a **restart** rebuilds from the position (interleaver depth, a Viterbi's constraint
   length, FFT size). QPSK to BPSK changes the constellation and the carrier estimator's power, not the timing. What the
   last frame left in a step is dropped and reported, never joined to the next.
4. **Positions translate** between representations through each step's rate and delay; that is why every block carries
   its absolute position. A change for a later step travels with the data like a tag.
5. **Late changes re-run.** A change for a step before its publisher is carried back through the position maps, and the
   runner re-runs from a checkpoint (`rpps.profile.runner`). A change whose data has left the buffer is not applied
   backwards: the frames are dropped and reported. Standards that announce ahead (DVB-S2) never re-run.

**Transmit:** each frame's fields come from the caller (`fields=`, one dict or one per frame), else the entry's
`schedule`, else its defaults; `frame` gives the items one frame takes ("call": a frame a call), counted at the first
step's input, or at `frame_step`'s (where a link layer before it frames itself). A header step that publishes drives the steps after it (the 802.11b
PLCP builder switches the rate where its payload starts); the caller's fields drive only up to their header, but for
those the header doesn't have (a section's PID, for the transport packets after it). Each layer may have its own
framer (DVB-S2 SI: a section a call, BBFRAMEs of the transport packets those make): then `fields=` is
{header: fields} of each.

A header step (a physical header, a link header) and a frame sync publish what they decoded, with the absolute stream
position it applies from. A profile's `controls` maps those fields, through an optional table, to parameters of other
steps; a runner changes each parameter at the matching position of that step's input.

What operators call (`publish`, `anchor`, both directions) is rpps.base.control.

The profile side (`"controls"` in a profile, keyed by the header step's id):

    "controls": {
      "pls": {"table": "dvbs2/modcod", "key": "modcod",           a table resource: one row per key value (a list of
                                                                    tables: the fields pick a row of each, the first's wins)
              "default": {"modcod": 4, "pilots": 1},              field values before any header, and after a span
              "values": {"cells": {"expr": "mode.cells"}},        constants a "calc" may name too (the fields win)
              "define": {"rate": "rate/1024", "ninfo": "n*rate"},  names worked out from the fields and row, in order (each may
                                                                    use those before it), for a "calc" to use
              "schedule": [{"modcod": 4}, {"modcod": 12}],        transmit: the fields of each frame in turn
              "frame": {"calc": "kbch - 80"},                     transmit: items a frame, at the first step ("call": a
                                                                  frame a call)
              "frame_step": "ts",                                 transmit: the step whose input `frame` counts instead
              "counts": {"vc_count": 16777216},                   transmit: fields that count the frames, 0, 1, ... modulo
                                                                  each (unless the frame's fields give it)
              "reach": 64,                                        how far back (header input items) a field can apply
              "hold": true,                                       no change at the end of the payload: the values stay until the
                                                                  next header says others (a change there may fall inside a block)
              "delay": {"calc": "4*(sf - 2)"},                    steps before the header change this many header-input
                                                                  items after the frame's start, not at its payload's
                                                                  (LoRa: the header shares its first block with the payload)
              "on_change": true,                                  drive only when a value differs from the last driven
                                                                  (at first: from the one the step is built with)
              "at": "frame",                                      later branches take it from their frame's start
              "on": "tx",                                         this entry drives only when transmitting ("rx", "both": default)
              "drive": {"map": {"name": "constellation"},         step id -> {parameter: source}: a field, a column of
                        "ldpc": {"name": "ldpc"},                   the key's row, or {"calc": ...} over both (with
                                                                    "on": "tx" or "rx", in that direction only)
                        "plscram": {"length": {"calc": "slots*90 + pilots*((slots - 1)//16)*36"}}}}}

A "calc" is an expression (as `{"expr": ...}` takes) worked out when the fields arrive; an "expr" or a "param" in a profile
is worked out when it is loaded, from the profile's parameters (a schedule of `{"modcod": {"param": "modcod"}}`).

Signalling sent over and over (a multiplex's configuration, repeated several times a second) applies its changes at
every repeat: a code starts a frame there, a framed header too. Where the repeats don't land on the driven steps' frame
starts, "on_change": true drives only when a value differs from the one this entry drove last, or, before it has driven
one, from what the step was built with (each repeat that says the same is ignored; a change drives all its values). Each branch of a profile compares what drives its own steps.

An expression that can't be worked out from a publication (a field it doesn't carry, an index past its list) leaves its
parameter alone.

A step's parameters are fixed unless controlled. Each step declares how it takes a change, per parameter (`Step.controls`):
LIVE (in place, keeping its state) or RESTART (rebuilt from the position: what was in flight is discarded and reported).
A parameter it does not declare cannot be controlled, and the loader refuses a profile that tries. A change applied to a
step marks a frame start for it, so frame-scoped steps (a header remover, a pilot remover) restart their frame there.

**A burst's own chain:** the entry of a burst or search step may also load the steps after it per burst, `"params":
{profile parameter: source}` (rpps.profile.burst).

**Load arguments:** a step that loads a definition (a code, scrambler, sequence, link definition; a "class" step's class)
also takes any argument of that load, as "args.<key>" ("params.<key>" for a constellation):

    "drive": {"scr": {"args.channel": "channel"},
              "deint": {"args.depth": {"calc": "blocks*8"}}}

The step's own "args" hold until a header says otherwise. A new value builds the step again from the position (a
RESTART: the definition's loads are cached, positions go on through the new operator's rate); a value that is the one
in use changes nothing (a header repeating itself every frame), except that a step whose "name" is a live parameter (a
block code) still starts a frame there. With load arguments in use, a new "name" builds the step again too. The key must
be one the definition declares (checked on loading, unless "name" is driven too); a value the definition refuses is
reported ("refused") on receive, the step staying as it was, and raised transmitting. Not in a parallel region.

A `symbol carriers` step takes "args.<key>" of its resource map, and "map", another map's name (a RESTART, as a
convolutional code's "name": the new map's symbol 0 from the position).
"""
import bisect
import copy
import functools
import re

from .. import _config
from ..errors import ConfigError
from .. import _strings
_s = _strings.of(__name__)

LIVE, RESTART = "live", "restart"

# ---- Tables

class Table:
    """A table resource: rows of named columns, looked up by the key fields

        {"base": "table", "comment": "...", "key": "modcod",                 or a list of key columns
         "columns": ["modcod", "constellation", "ldpc"],
         "rows": [[4, "psk/qpsk", "ldpc/dvbs2_64800_1_2"], ...]}

    only: {field: value}: the rows apply only where the fields have these values (a field not given counts as its value),
        e.g. DVB-S2's MODCODs, and not a DVB-S2X header's (its "s2x" bit set): no row then
    """
    def __init__(self, name, key, columns, rows, only=None):
        self.name = name
        self.only = dict(only or {})
        self.key = [key] if isinstance(key, str) else list(key)
        self.columns = list(columns)
        missing = [k for k in self.key if k not in self.columns]
        if missing:
            raise ConfigError(_s.table_key_is_not_a_column(name=name, missing=missing, columns=self.columns))
        self.rows = {}
        for r in rows:
            if len(r) != len(self.columns):
                raise ConfigError(_s.table_row_has_values_for_columns(name=name, r=r, len_r=len(r), len_columns=len(self.columns)))
            d = dict(zip(self.columns, r))
            self.rows[tuple(_norm(d[k]) for k in self.key)] = d

    def row(self, fields):
        """The row the fields' key values pick, or None (a key field missing, or no such row)"""
        if any(k not in fields or fields[k] is None for k in self.key):
            return None
        if any(_norm(fields.get(k, v)) != _norm(v) for k, v in self.only.items()):
            return None
        return self.rows.get(tuple(_norm(fields[k]) for k in self.key))

    def __repr__(self):
        return f"<Table {self.name}: {len(self.rows)} rows by {self.key}>"

    @staticmethod
    def load(name, obj):
        for k in ("key", "columns", "rows"):
            if k not in obj:
                raise ConfigError(_s.table_needs(name=name, k=k))
        return Table(name, obj["key"], obj["columns"], obj["rows"], obj.get("only"))

def _norm(v):
    return int(v) if isinstance(v, bool) else v

_PLAIN = frozenset((int, str, bool, float, type(None)))

def field_key(fields):
    """Field values as a hashable key (what has been published once): a repeated or nested group's lists and dicts too"""
    if type(fields) is dict: # (almost always: plain values by name, which need no walk)
        for v in fields.values():
            if type(v) not in _PLAIN:
                break
        else:
            return tuple(sorted(fields.items()))
    def freeze(v):
        if isinstance(v, dict):
            return tuple((k, freeze(v[k])) for k in sorted(v, key=str))
        if hasattr(v, "tolist"):
            v = v.tolist()
        if isinstance(v, (list, tuple)):
            return tuple(freeze(x) for x in v)
        return frozenset(v) if isinstance(v, set) else bytes(v) if isinstance(v, bytearray) else v
    return freeze(fields)

# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_config.declare_definition("table", {"columns": "list! the columns", "rows": "list! the rows", "key": "str|list the columns looked up", "only": "dict"})

DOMAIN = _config.register_domain("table", {"table": Table.load})

@functools.lru_cache(maxsize=None)
def table(name):
    """Load a table resource by name: `rp.profile.table("dvbs2/modcod")`"""
    return _config.load("table", name)

# ---- Controls entries

_NA = object()

class Entry:
    """One entry of a profile's `controls`: the fields of one header step and the parameters they drive (see module)"""
    def __init__(self, header, obj, where):
        self.header = header
        if not isinstance(obj, dict) or ("drive" not in obj and "params" not in obj):
            raise ConfigError(_s.controls_needs_drive_step_id(where=where, header=header))
        names = obj.get("table") or []
        tables = [table(n) for n in ([names] if isinstance(names, str) else names)]
        self.table = tables[0] if tables else None
        self.more = tables[1:] # (tables of other keys: the fields pick a row of each)
        self.define = dict(obj.get("define", {})) # {name: expression}, in order: each may use the ones before it
        self.defaults = dict(obj.get("default", {}))
        self.constants = dict(obj.get("values", {}))
        self.schedule = [dict(f) for f in obj.get("schedule", [])]
        self.frame = obj.get("frame")
        self.frame_step = obj.get("frame_step") # transmit: the step whose input `frame` counts (None: the first)
        self.counts = {k: int(m) for k, m in obj.get("counts", {}).items()} # transmit: fields that count the frames
        self.reach = obj.get("reach")
        self.on = obj.get("on", "both")
        self.on_change = bool(obj.get("on_change", False))
        self.hold = bool(obj.get("hold", False))
        self.delay = obj.get("delay") # items after a frame's start at which a change reaches the steps before the header
        if self.on not in ("rx", "tx", "both"):
            raise ConfigError(_s.one_of(what=f"{where}: controls[{header!r}] 'on'", choices=('rx', 'tx', 'both'), got=self.on))
        self.drive = {sid: dict(ps) for sid, ps in obj.get("drive", {}).items()}
        self.params = dict(obj.get("params", {})) # {profile parameter: source}: a burst step's (rpps.profile.burst)
        if obj.get("at") not in (None, "frame"):
            raise ConfigError(_s.controls_at_is_frame_not(where=where, header=header, obj_at=obj['at']))
        self.from_frame = obj.get("at") == "frame" # Drives later branches from the frame's start (rpps.profile.branch)
        # The fields `values` can read: every name its sources and definitions say, and the columns its tables are picked by
        self._ready()

    def _ready(self):
        """What `values` keeps, for `drive` as it is"""
        said = set(re.findall(r"[A-Za-z_]\w*", repr(self.drive) + repr(self.define)))
        for t in ([self.table] if self.table is not None else []) + self.more:
            said.update(t.key)
            said.update(t.only or ())
        self._reads = tuple(sorted(said))
        self._values = {} # (the fields read, direction) -> what `values` gave

    def driving(self, drive):
        """This entry with another `drive`: what it works out is its own"""
        e = copy.copy(self)
        e.drive = drive
        e._ready()
        return e

    def __repr__(self):
        return f"<Entry {self.header} -> {sorted(self.drive)}>"

    def names(self, fields):
        """The entry's constants, fields and the columns of their row, fields first; and the row (None without a table or
        a key)"""
        known = {**self.constants, **fields} # (the constants say which rows a table's `only` allows, as fields do)
        row = self.table.row(known) if self.table is not None else None
        rows = {}
        for t in self.more:
            rows.update(t.row(known) or {})
        names = {**self.constants, **rows, **(row or {}), **fields}
        for k, expr in self.define.items():
            try:
                names[k] = _config.evaluate(expr, names, f"controls {self.header} define {k}")
            except (ConfigError, TypeError, IndexError, KeyError, ValueError, ArithmeticError):
                pass # (a name it needs is not among these fields: what uses it is left alone)
        return names, row

    def values(self, fields, direction=None):
        """{step id: {parameter: value}} these fields set, and the row they picked (None: none). A parameter whose source
        the fields don't give is left alone, so a change that carries only some fields changes only what they drive; so is
        one whose source drives only the other direction ({"calc": ..., "on": "tx"})

        Worked out once for each set of values of the fields it reads (a header says the same few over and over): what is
        given is shared, to be copied before it is changed"""
        try:
            at = (direction, tuple((k, type(v), v) for k in self._reads if (v := fields.get(k, _NA)) is not _NA))
            got = self._values.get(at)
        except TypeError: # (a list among them)
            at = got = None
        if got is not None:
            return got
        names, row = self.names(fields)
        out = {}
        for sid, ps in self.drive.items():
            for p, src in ps.items():
                if direction is not None and isinstance(src, dict) and src.get("on", "both") not in ("both", direction):
                    continue
                v = self._value(src, names, fields)
                if v is not _NA:
                    out.setdefault(sid, {})[p] = v
        if at is not None:
            if len(self._values) >= 4096:
                self._values.clear()
            self._values[at] = (out, row)
        return out, row

    def load_values(self, fields):
        """{profile parameter: value} these fields give ("params"): what a burst's own chain is loaded with"""
        names, _ = self.names(fields)
        out = {p: self._value(src, names, fields) for p, src in self.params.items()}
        return {p: v for p, v in out.items() if v is not _NA and v is not None}

    @staticmethod
    def _value(src, names, fields):
        if isinstance(src, str):
            return names[src] if src in names else _NA
        if isinstance(src, dict) and "calc" in src:
            try:
                return _config.evaluate(src["calc"], names, "controls")
            except (ConfigError, TypeError, IndexError, KeyError, ValueError, ArithmeticError):
                return _NA # A name it needs is not among these fields, or a value no row or list has
        return src # A constant

    def delayed(self, fields):
        """Where after its frame's start the change is made, in the header's input items (None: at the payload's start)"""
        if self.delay is None:
            return None
        v = self._value(self.delay, self.names(fields)[0], fields)
        if v is _NA or v is None:
            raise ConfigError(_s.controls_delay_not_given_by_fields(header=self.header, delay=self.delay, fields=fields))
        return int(v)

    def frame_items(self, fields):
        """Transmit: items of the first step one frame takes, from `frame` (None: one frame per call)"""
        if self.frame is None or self.frame == "call":
            return None
        v = self._value(self.frame, self.names(fields)[0], fields)
        if v is _NA or v is None:
            raise ConfigError(_s.controls_frame_not_given_by_fields(header=self.header, frame=self.frame, fields=fields))
        return int(v)

    def revert(self, fields):
        """The default values of these fields: what holds after a span"""
        return {k: self.defaults.get(k) for k in fields}

def source_names(src):
    """The names a drive's source reads: a field's, or those of its "calc" (none: a constant)"""
    if isinstance(src, str):
        return {src}
    if isinstance(src, dict) and "calc" in src:
        return set(re.findall(r"[A-Za-z_]\w*", str(src["calc"])))
    return set()

def parse(obj, steps, where):
    """The controls section of a profile, checked against its steps: {header step id: Entry}

    Every step it names must exist once, and every parameter it drives must be one the step can take, live or restart"""
    if not obj:
        return {}
    by_id = {}
    for st in steps:
        by_id.setdefault(st.id, []).append(st)
    def one(sid, what):
        hits = by_id.get(sid, [])
        if len(hits) != 1:
            raise ConfigError(_s.controls_step_ids(where=where, what=what, sid=sid, no_such_step='no such step' if not hits else 'several steps have that id', sorted_by_id=sorted(by_id)))
        return hits[0]
    out = {}
    for header, e in obj.items():
        one(header, "header")
        entry = Entry(header, e, where)
        for sid, ps in entry.drive.items():
            st = one(sid, "drives")
            for p in ps:
                how = st.takes_change(p)
                if how not in (LIVE, RESTART):
                    also = f", and {st.loads}.<key>" if st.loads else ""
                    raise ConfigError(_s.controls_drives_which_cannot_take_it(where=where, header=header, sid=sid, p=p, st_category=st.category, st_kind=st.kind, sorted_st_controls=sorted(st.controls) or 'no controlled parameters', also=also))
        out[header] = entry
    _check_args(out, by_id, where)
    return out

def _check_args(entries, by_id, where):
    """A load argument driven must be one the definition declares, where the definition is known: its name not driven too"""
    driven = {(sid, p) for e in entries.values() for sid, ps in e.drive.items() for p in ps}
    for sid, p in sorted(driven):
        st = by_id[sid][0]
        if not st.is_load_arg(p) or st.source is None or (sid, "name") in driven:
            continue
        file = st.source(st.spec)
        if file is None:
            continue
        have = _config.declared(_config.read(file))
        if p.partition(".")[2] not in have:
            raise ConfigError(_s.controls_drive_but_its_definition_takes(where=where, sid=sid, p=p, sorted_have_or=sorted(have) or 'no parameters'))

# ---- Positions through a step

_IN, _OUT = (lambda x: x[0]), (lambda x: x[1])

class PosMap:
    """How a step's input positions become its output positions: anchors (input, output, rate), from which the output
    advances `rate` items per input item. A step gets one when it first runs, one at every change applied to it (its rate
    may change), and one wherever it reports that it dropped or inserted items. `gaps`: those used backward only"""
    __slots__ = ("a", "gaps", "r0")
    def __init__(self, anchors=None, r0=1.0, gaps=None):
        self.a = list(anchors or [])
        self.gaps = list(gaps or [])
        self.r0 = float(r0) if r0 else 1.0 # Before any anchor: positions scale by the step's rate from 0, as its first
        # output is placed (a stream that does not start at 0: a burst at its place in a capture)

    def copy(self):
        return PosMap([list(x) for x in self.a], self.r0, [list(x) for x in self.gaps])

    def __bool__(self):
        return bool(self.a)

    def trim(self, keep):
        """Keep the newest `keep` anchors, once there are twice that (positions before them follow the first kept)"""
        for a in (self.a, self.gaps):
            if len(a) > 2*keep:
                del a[:-keep]

    def cut(self, i):
        """Forget the anchors after input position i (they came from a pass that is being re-run)"""
        self.a = [x for x in self.a if x[0] <= i]
        self.gaps = [x for x in self.gaps if x[0] <= i]

    def add(self, i, o, rate, back=False):
        """An anchor; one at the same input position is replaced (what a step reports wins over what was worked out). One
        on the line already there (a change that kept the rate: every header's) changes nothing and is not kept, so a long
        stream's map stays as short as its rate changes. back: an anchor `back` alone uses"""
        if back:
            self.gaps.insert(bisect.bisect_left(self.gaps, i, key=_IN), [i, o, rate])
            return
        k = bisect.bisect_left(self.a, i, key=_IN)
        if k < len(self.a) and self.a[k][0] == i:
            self.a[k] = [i, o, rate]
            return
        if k and rate == self.a[k - 1][2] and o == self.a[k - 1][1] + (i - self.a[k - 1][0])*rate:
            return
        self.a.insert(k, [i, o, rate])

    def rate_at(self, i):
        k = bisect.bisect_right(self.a, i, key=_IN) - 1
        return self.a[max(k, 0)][2] if self.a else 1.0

    def fwd(self, i):
        """Output position of input position i"""
        if not self.a:
            return i*self.r0
        k = max(bisect.bisect_right(self.a, i, key=_IN) - 1, 0)
        a = self.a[k]
        return a[1] + (i - a[0])*a[2]

    def before(self, i):
        """Output position where what comes of input position i begins: past the output of the input before it, so ahead
        of anything inserted at i"""
        k = bisect.bisect_left(self.a, i, key=_IN) - 1
        if k < 0:
            return i*self.r0
        a = self.a[k]
        return a[1] + (i - a[0])*a[2]

    def back(self, o):
        """Input position of output position o"""
        if not self.a:
            return o/self.r0
        k = max(bisect.bisect_right(self.a, o, key=_OUT) - 1, 0)
        a = self.a[k]
        g = bisect.bisect_right(self.gaps, o, key=_OUT) - 1
        if g >= 0 and self.gaps[g][1] >= a[1]: # (a later anchor of both ways supersedes it)
            a = self.gaps[g]
        return a[0] + (o - a[1])/a[2] if a[2] else a[0]

def rate_of(op, how):
    """Output items per input item of an operator, in the direction it runs (how: "+" stage, "/" decode, "*" encode).
    From the operator's `pos_rate(decode)`; None when it can't say (the runner measures it)"""
    r = op.pos_rate(how != "*")
    return None if r is None else float(r)
