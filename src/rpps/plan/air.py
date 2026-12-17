"""Plans from what a forward link says: a definition (`"base": "builder"`, config/plan/<family>/<name>.json) maps the
tables a forward link carries onto the plan model, and its clock reference packets onto the capture

    b = rp.plan.builder("dvbrcs2/forward")
    for m in forward.take_messages():   # the forward profile's messages: tables, clock reference packets, frame starts
        b.feed(m)
    b.plan                              # rp.plan.Plan, its assignments those of the tables seen
    b.clock(t)                          # the network clock at sample t of the forward capture (the packets, fitted)
    b.tables(plan, superframes=[...])   # transmit: [(protocol, PDU)] of a plan's tables
    b.reference(ncr)                    # transmit: (protocol, PDU) of one clock reference

The definition:

    "clock": 27e6                       the plan's ticks a second
    "tables": {"header": "rcs2_table",  the header (config/header/link) that reads each table PDU; its messages' `kind`,
               "kind": "table",         the field naming the table and each table's value of it, the protocol the PDUs
               "id": "table_id",        go in on transmit, and the head fields on transmit (expressions over
               "ids": {"sct": 160, ...},network_id and version)
               "protocol": 130,
               "tx": {"interactive_network_id": "network_id", ...}}
    "sections": {"tx_types": {...}, "frame_types": {...}, "sequences": {...}, "assignments": {...}}
    "reference": {...}                  the clock (below)

A section maps a table onto the plan definition's key of the same name (rpps.plan's model, as `rp.plan.load` reads it):

    {"table": "bct", "each": "tx_types",    the table, and the list in it whose items are the section's entries (none:
     "if": "tx_format_class == 1",          the whole table is one); only the items the expression holds for
     "rx": {"id": "tx_type", "btus": "tx_block_size", "fields": {"bits": "payload_size*8"}},
     "tx": {"tx_type": "id", "tx_block_size": "btus", "payload_size": "bits//8"},
     "defaults": {"bits": 0}}

`rx` is the entry as a template: a string is an expression over the item's fields (its groups' fields too, by name: a
sized group's, a nested group's; the enclosing items' as well), a number itself, a list each of its own, and
{"each": "<a list of the item>", "rx": template} a list of that list's items. tx_types, frame_types and sequences are
keyed by the entry's "id"; "optional" lists names of the table that an item may lack (a field present only in one
variant of it): a value whose expression uses a name the item does not have is left out of the entry. An assignments entry is {sequence, superframe, frame, offset, slots: [[id, tx type]]}, and
"count_bits" says how many of the superframe count's bits the table carries (counted on from the sequence's count).
`tx` is the reverse: table fields from expressions over the entry (nested keys dotted: `btu.duration`; a list's
element `it` when not an object), with {"each": "<a list of the entry>", "tx": {...}} making a list. An enum field is
set by name (`"modulation_scheme.name": "constellation"`) and a field the header's `tx` computes (a loop count) is left
out. `defaults` fill names an entry or item lacks, both ways. On transmit a tx type's `word` (a sequence name) is there
as its bits (`[]` when it has none).

The clock reference: packets of the network clock, each the clock at a frame start (an event) `lag` events before the
one whose frame carries it:

    "reference": {"kind": "gse", "if": "protocol == 129", "protocol": 129, "header": "rcs2_ncr",
                  "rx": "base*300 + ext", "tx": {"base": "(value//300) % (1 << 33)", "ext": "value % 300"},
                  "wrap": "(1 << 33)*300", "events": "pls", "lag": 2}

`field` reads the packet from a field of the message instead of its payload, `match` takes only messages with those
field values, and `valid` only packets its expression holds for, over the packet as `header` reads it.
The builder pairs each packet (a message of `kind` the `if` holds for; its payload read by `header`, `rx` its value)
with the event (messages of kind `events`) `lag` before the last one at or before it, and fits clock = a + b * sample by
least squares, the `wrap` undone.
"""
import ast

import numpy as np

from .. import _config
from ..errors import ConfigError
from . import Plan, COUNT_MOD
from . import settings
from .. import _strings
_s = _strings.of(__name__)

SECTIONS = ("tx_types", "frame_types", "sequences", "assignments")
_ABSENT = object()


def _bytes(bits):
    bits = np.asarray(bits, bool)
    return np.packbits(np.concatenate((bits, np.zeros(-len(bits) % 8, bool)))).tobytes()

def _scope(item, outer=None):
    """The names an expression over a table item sees: its scalars, its groups' (nested, by name), the enclosing items'"""
    out = dict(outer or {})
    def walk(d):
        groups = []
        for k, v in d.items():
            if isinstance(v, dict):
                groups.append(v)
            elif not isinstance(v, list):
                out[k] = v
        for g in groups: # (the item's own fields first, then its groups')
            for k, v in g.items():
                if not isinstance(v, (dict, list)):
                    out.setdefault(k, v)
            walk({k: v for k, v in g.items() if isinstance(v, dict)})
    walk(item)
    return out

def _lists(item):
    """The lists of an item and of its groups, by name"""
    out = {}
    for k, v in item.items():
        if isinstance(v, list):
            out[k] = v
        elif isinstance(v, dict):
            for kk, vv in _lists(v).items():
                out.setdefault(kk, vv)
    return out

def _dotted(entry, prefix=""):
    """An entry's values by dotted name (`btu.duration`), its lists whole"""
    out = {}
    for k, v in entry.items():
        if isinstance(v, dict) and k != "fields":
            out.update(_dotted(v, f"{prefix}{k}."))
        elif isinstance(v, dict): # (a tx type's fields: by their own names)
            out.update(v)
        else:
            out[f"{prefix}{k}"] = v
    return out


class Builder:
    """A plan and a clock from a forward link's messages (see the module). `plan` is None until every keyed section's
    table is in"""
    def __init__(self, name, obj):
        self.name = name
        self.ticks = float(obj.get("clock", 1.0))
        t = obj.get("tables") or {}
        for need in ("header", "kind", "id", "ids"):
            if need not in t:
                raise ConfigError(_s.plan_builder_tables_needs(name=name, need=need))
        self.table = t
        self.sections = dict(obj.get("sections") or {})
        bad = set(self.sections) - set(SECTIONS)
        if bad:
            raise ConfigError(_s.plan_builder_sections_are_not(name=name, sections=SECTIONS, sorted_bad=sorted(bad)))
        for k, s in self.sections.items():
            if s.get("table") not in t["ids"]:
                raise ConfigError(_s.plan_builder_section_reads_table_not(name=name, k=k, s_get_table=s.get('table'), sorted_t_ids=sorted(t['ids'])))
            if k != "assignments" and "each" not in s:
                raise ConfigError(_s.plan_builder_section_needs_each_the(name=name, k=k))
        self.ref = obj.get("reference")
        self._schema = self._ref_schema = None
        self.tables_in = {}                     # {table: content}, the last of each
        self.assigned = []                      # assignment tables' contents, in order
        self.events, self.packets = [], []      # sample of each event; (sample, clock value) of each packet
        self._plan, self._fit = None, None

    @staticmethod
    def load(name, obj):
        return Builder(name, obj)

    def __repr__(self):
        return f"<plan Builder {self.name}: tables {sorted(self.tables_in)}, {len(self.packets)} clock reference(s)>"

    def _eval(self, e, scope, what):
        return _config.evaluate(e, scope, f"plan builder {self.name}: {what}")

    @property
    def schema(self):
        if self._schema is None:
            self._schema = _header_schema(self.table["header"])
        return self._schema

    # ---- receive

    def feed(self, m):
        """Take one message of the forward link's: a table, a clock reference packet or an event"""
        f = m.fields
        r = self.ref
        if m.kind == self.table["kind"] and self.table["id"] in f:
            if m.crc_ok is False:
                return
            names = {v: k for k, v in self.table["ids"].items()}
            tab = names.get(f[self.table["id"]])
            content = (f.get("payload") or {}).get(tab)
            if tab is None or content is None:
                return
            if any(s["table"] == tab for k, s in self.sections.items() if k == "assignments"):
                self.assigned.append(content)
                del self.assigned[:-settings.air.KEPT]
                if self._plan is not None:
                    self._assign(self._plan, content)
            else:
                self.tables_in[tab], self._plan = content, None
        elif r is not None:
            if m.kind == r.get("events"):
                self.events.append(m.sample)
                del self.events[:-settings.air.KEPT]
            data = self._ref_bytes(m)
            if data is not None:
                self.packets.append((m.sample, self.value(data)))
                del self.packets[:-settings.air.KEPT]
                self._fit = None

    def _ref_bytes(self, m):
        """A message's clock reference bytes, None when it is not a reference packet"""
        r, f = self.ref, m.fields
        if m.kind != r["kind"] or m.crc_ok is False or any(f.get(k) != v for k, v in r.get("match", {}).items()):
            return None
        if "if" in r and not self._eval(r["if"], {k: v for k, v in f.items() if not isinstance(v, (dict, list))}, "reference if"):
            return None
        data = f.get(r["field"]) if "field" in r else m.payload
        if not data:
            return None
        if "valid" in r and not self._eval(r["valid"], _scope(self._ref_parse(data)), "reference valid"):
            return None
        return data

    def _ref_parse(self, data):
        return self.ref_schema.parse(np.unpackbits(np.frombuffer(bytes(data), np.uint8)).astype(bool))[0]

    # ---- the clock

    @property
    def ref_schema(self):
        if self._ref_schema is None:
            if self.ref is None:
                raise ConfigError(_s.plan_builder_no_clock_reference(name=self.name))
            self._ref_schema = _header_schema(self.ref["header"])
        return self._ref_schema

    def value(self, payload):
        """The clock value of one reference packet's payload"""
        return self._eval(self.ref["rx"], _scope(self._ref_parse(payload)), "reference rx")

    def pairs(self):
        """(sample of the event, clock value) of each reference packet: the event `lag` before the one carrying it"""
        ev = np.sort(np.asarray(self.events, dtype=np.float64))
        lag, out = int(self.ref.get("lag", 0)), []
        for s, v in self.packets:
            k = int(np.searchsorted(ev, s, side="right")) - 1 # (the event whose frame carries the packet)
            if k - lag >= 0:
                out.append((ev[k - lag], v))
        return out

    def fit(self):
        """(a, b): clock = a + b * forward sample, least squares over the pairs (the clock's wrap undone); None with
        fewer than two"""
        if self._fit is None:
            pr = self.pairs()
            if len(pr) < 2:
                return None
            x = np.array([p[0] for p in pr])
            y = np.array([p[1] for p in pr], dtype=np.float64)
            if "wrap" in self.ref:
                y = np.unwrap(y, period=float(self._eval(self.ref["wrap"], {}, "reference wrap")))
            b, a = np.polyfit(x, y, 1)
            self._fit = (a, b)
        return self._fit

    def clock(self, sample):
        """The clock at a forward capture sample (a time the return capture shares: its first sample's clock is the plan's
        origin there)"""
        fit = self.fit()
        return None if fit is None else fit[0] + fit[1]*sample

    # ---- the plan

    @property
    def plan(self):
        need = {s["table"] for k, s in self.sections.items() if k != "assignments"}
        if self._plan is None and need <= set(self.tables_in):
            self._plan = Plan.load(self.name, self.definition())
            for t in self.assigned:
                self._assign(self._plan, t)
        return self._plan

    def definition(self):
        """The plan definition (rpps.plan's model) of the tables in, without assignments"""
        out = {"base": "plan", "clock": self.ticks}
        for key, s in self.sections.items():
            if key == "assignments" or s["table"] not in self.tables_in:
                continue
            out[key] = {}
            for e in self._rx(s, self.tables_in[s["table"]]):
                if "id" not in e:
                    raise ConfigError(_s.plan_builder_section_s_rx_gives(name=self.name, v_key=key))
                out[key][str(int(e.pop("id")))] = e
        return out

    def _rx(self, s, content):
        """A section's entries of one table's content"""
        top = _scope(content) # (defaults only for what neither the item nor its groups say)
        items = [(content, {})] if "each" not in s else [(it, top) for it in content.get(s["each"], [])]
        out = []
        for it, outer in items:
            sc = _scope(it, outer) if outer else top
            absent = set(s.get("optional", ())) - set(sc)
            sc = {**s.get("defaults", {}), **sc}
            if "if" in s and not self._eval(s["if"], sc, f"{s['table']} if"):
                continue
            out.extend(_flat(self._template(s["rx"], it, sc, s, absent)))
        return out

    def _template(self, t, item, sc, s, absent=frozenset()):
        if isinstance(t, dict) and "each" in t:
            lst = _lists(item).get(t["each"])
            if lst is None:
                raise ConfigError(_s.plan_builder_has_no_list(name=self.name, s_table=s['table'], t_each=t['each']))
            return [self._template(t["rx"], x, {**s.get("defaults", {}), **_scope(x, sc)}, s) for x in lst]
        if isinstance(t, dict):
            out = {k: self._template(v, item, sc, s, absent) for k, v in t.items()}
            return {k: v for k, v in out.items() if v is not _ABSENT}
        if isinstance(t, list):
            return [self._template(v, item, sc, s, absent) for v in t]
        if isinstance(t, str):
            if absent and absent & {n.id for n in ast.walk(ast.parse(t, mode="eval")) if isinstance(n, ast.Name)}:
                return _ABSENT # (a name this item may lack: the entry goes without the value)
            return self._eval(t, sc, f"{s['table']} rx")
        return t

    def _assign(self, plan, content):
        s = self.sections["assignments"]
        bits = s.get("count_bits")
        frames = {} # {(sequence, count, frame): {slot: (id, tx type)}}: a frame's entries together
        for e in self._rx(s, content):
            # (an entry naming no sequence is for each: DVB-RCS's TBTP says the superframe count alone)
            seqs = [plan.sequences.get(int(e["sequence"]))] if "sequence" in e else plan.sequences.values()
            for seq in seqs:
                if seq is None:
                    continue
                count = int(e["superframe"])
                if bits: # (the table's low bits: the sequence's count, onwards)
                    count = seq.count + (count - seq.count) % (1 << int(bits))
                slots = frames.setdefault((seq.id, count, e["frame"]), {})
                for i, x in enumerate(e["slots"], e.get("offset", 0)):
                    if x is not None:
                        slots[i] = tuple(x)
        for (sid, count, frame), slots in frames.items():
            if slots:
                lo = min(slots)
                plan.assign(sid, count, frame, [slots.get(i) for i in range(lo, max(slots) + 1)], lo)

    # ---- transmit

    def tables(self, plan, network_id=1, version=0, superframes=()):
        """[(protocol, PDU bytes)] of a plan's tables: each keyed section's, then the assignments' of each (sequence,
        superframe count) in `superframes` that the plan has assignments for. With `"payload_only"` in the definition's
        tables the PDUs are the header's payload alone (a section's content, for a profile that writes the header)"""
        d = plan.definition()
        head = {k: self._eval(v, {"network_id": network_id, "version": version}, "tables tx") if isinstance(v, str) else v
                for k, v in (self.table.get("tx") or {}).items()}
        proto = int(self.table.get("protocol", 0))
        contents = {}
        for key, s in self.sections.items():
            if key == "assignments":
                continue
            entries = [{"id": int(k), **v} for k, v in d.get(key, {}).items()]
            if key == "tx_types":
                for e in entries:
                    e["word"] = _word(e.get("fields", {}).get("word"))
            if key == "frame_types":
                for e in entries: # (`slots`: how many the sections make, which a table may say)
                    e["slots"] = sum(int(x[1]) + 1 for x in e.get("sections", ()))
            contents.setdefault(s["table"], {})[s["each"]] = [self._tx(s["tx"], e, s) for e in entries]
        out = [self._pdu(t, contents[t], head) for t in self.table["ids"] if t in contents]
        s = self.sections.get("assignments")
        for seq, count in superframes if s else ():
            given = plan.assignments.get((int(seq), int(count) % COUNT_MOD))
            if not given:
                continue
            e = {"sequence": int(seq), "superframe": int(count) % COUNT_MOD,
                 "frames": [{"frame": f, "offset": off, "slots": [None if x is None else list(x) for x in items], "runs": _runs(off, items)}
                            for f, (off, items) in sorted(given.items())]}
            out.append(self._pdu(s["table"], self._tx(s["tx"], e, s), head))
        return [(proto, pdu) for pdu in out]

    def _pdu(self, table, content, head):
        values = {**head, self.table["id"]: self.table["ids"][table], table: content}
        if not self.table.get("payload_only"):
            return _bytes(self.schema.build(values))
        first = [{"name": self.table["id"], "bits": 8}] # (what the payload's conditions read, cut off again)
        return _bytes(_header_schema(self.table["header"], first).build(values))[1:]

    def _tx(self, t, entry, s):
        """Table fields of one entry (a list's element: `it`, when not an object)"""
        sc = {**s.get("defaults", {}), **(_dotted(entry) if isinstance(entry, dict) else {"it": entry})}
        out = {}
        for k, v in t.items():
            if isinstance(v, dict) and "each" in v:
                lst = entry.get(v["each"], []) if isinstance(entry, dict) else []
                out[k] = [self._tx(v["tx"], x, s) for x in lst]
            elif isinstance(v, dict):
                out[k] = self._tx(v, entry, s)
            elif isinstance(v, str):
                out[k] = self._eval(v, sc, f"{s['table']} tx")
            else:
                out[k] = v
        return _nested(out)

    def reference(self, value):
        """(protocol, PDU bytes) of the clock reference packet of a clock value"""
        r = self.ref
        if r is None:
            raise ConfigError(_s.plan_builder_no_clock_reference(name=self.name))
        v = {k: self._eval(e, {"value": int(round(value))}, "reference tx") if isinstance(e, str) else e
             for k, e in r["tx"].items()}
        return int(r.get("protocol", 0)), _bytes(self.ref_schema.build(v))


def _flat(x):
    """A template's entries: one, or nested lists of them in one list"""
    return [e for v in x for e in _flat(v)] if isinstance(x, list) else [x]

def _runs(offset, items):
    """An assignment's slots as blocks of consecutive slots with one holder and type"""
    out = []
    for i, x in enumerate(items, offset):
        if x is None:
            continue
        last = out[-1] if out else None
        if last and last["offset"] + last["count"] == i and (last["id"], last["tx"]) == tuple(x):
            last["count"] += 1
        else:
            out.append({"offset": i, "count": 1, "id": x[0], "tx": x[1]})
    return out

def _nested(fields):
    """Table fields with dotted group names (`tx_format.lm.payload_size`) as nested groups"""
    out = {}
    for k, v in fields.items():
        parts = k.split(".")
        if len(parts) > 1 and parts[-1] == "name": # (an enum field by name: `modulation_scheme.name`)
            parts = parts[:-2] + [f"{parts[-2]}.name"]
        d = out
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return out

def _word(name):
    """A sequence's bits by name ([] for none)"""
    if not name:
        return []
    from ..sequence import load as seq
    return [int(b) for b in np.asarray(seq(name).bits, bool)]

def _header_schema(name, fields=None):
    from ..link.fields import Schema
    obj = _config.read(_config.find("header", name, "link"))
    return Schema((fields or obj["fields"]) + (obj.get("payload_fields") or []), obj.get("order", "msb"), f"header {name}", obj.get("groups"))
