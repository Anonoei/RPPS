"""Header compression against stored contexts ("type": "context" in config/compression): a full packet stores its header
under a context id; a compressed one carries only flags and what changed, and the header is rebuilt from the stored one

    {"type": "context",
     "given": {"ppp": 33},                  what a layer before says of each packet (rpps.link.compression)
     "contexts": 16,                        context ids are 0 to this minus 1
     "header": [{"name": "ihl", "at": 4, "bits": 4},        the header's fields: where (bits from the packet's start, an
                {"name": "seq", "at": "32*ihl + 32", "bits": 32}],     expression over the fields before) and how wide
     "length": "4*(ihl + data_offset)",     the header's bytes
     "valid": "version == 4",               what a full packet's header must satisfy, as rebuilt
     "codes": {"delta": [{"prefix": "00000000", "bits": 16},     number codes: forms tried in order. A form with a
                         {"bits": 8, "min": 1}]},                 prefix is taken when the bits start with it; one
                                            without when its value is at least `min`. "offset" is added to the value
     "types": {...},                        the packet types (below); a packet of none passes through as it is
     "update": [...],                       fields worked out once a compressed packet's items are applied (below)
     "verify": [...],                       checks a rebuilt packet must pass (below)
     "lost": "toss",                        what loss distrusts: "toss", compressed packets until one that names its
                                            context (or a full one); "all" (default), every context until refreshed; "keep", nothing (the
                                            types catch up by a sequence number of their own)
     "tx": {...}}                           how to compress (below); without it the definition only decompresses

**Prefix and outer ids.** A full packet may start with fields of its own, before the header: "prefix", a list of
{"name", "bits", "tx": an expression} in whole bytes together. They are read into the expressions' variables (a
sequence number to keep) and taken off; sent, each is its "tx". A context id a layer before says (a flow id in the
link's header) is not in the packet: "cid": {"value": "flow"} in a compressed type, the full type's "cid" the same
given value, and "cid": "flow" in "tx" so contexts are numbered by it.

**Headers whose shape the context says** (tags or an IP version named only by the full packet): a full type's
"layout", {name: expression} over its prefix and the given values, is kept as kept_<name>, and a field's "at",
"length", "valid" and "update" see the kept_* variables. "hold": an expression over the same; while it is true the
header bytes of the context's packet before, past this one's header, stay in the context (a fragment without the
transport header). A compressed type's "emit" is how many of the header's bytes are given out (all without it).

**Full packets that are not the header** (ROHC's IR): a full type with "build" (the header's bytes, an expression over
its prefix, layout and given values) and "items". The header starts as zeros and the items fill it, as a compressed
type's do; then "update", and the checks. Sent, the items are read off the packet, with `"tx"` `"vars"` as for a
compressed one.

**Lead.** An octet (or more) that may stand before any packet, ahead of what tells its type (ROHC's Add-CID):
`"lead": {"name": "add", "if": "first >= 0xe1 and first <= 0xef", "bits": 8, "tx": "0xe0 + flow", "tx_if": "flow"}`.
It is read into `name` (0 without it) and taken off before the types are tried; sent, `tx` while `tx_if` holds.

**Names.** Fields, flags, variables, prefix fields and given values are one set of names to the expressions, with
`first`, `size`, `length`, `data`, `old_data`, `cid`, `last` and kept_/old_/d_: a header field named as any of those is
refused when the definition loads.

**Types**, the first whose `if` holds (over the given values, `first`: the packet's first byte, and `size`: its
bytes). A full one:

    {"if": "ppp == 0x2f", "full": {"cid": "protocol",      the context id: over the header's fields as received
                                     "restore": {"protocol": 6},    fields then set to these (over the same)
                                     "keep": {"n": "0"}},    context variables, read as kept_n
     "gives": {"ppp": 33}}                  what is then true of the packet given out (published)

A compressed one, read from the packet's start in this order:

    {"if": "ppp == 0x2d",
     "flags": ["_r", "c", "s"],             bits, a variable each
     "cid": {"if": "c", "bits": 8},         the context id; without it (or "if" false) the last packet's
     "let": {"special": "s and w"},         variables worked out
     "items": [...],                        applied in order, then bits to the next whole byte are passed over
     "require": "n == (kept_n + 1) % 16",   else the context is distrusted and the packet dropped ("sequence")
     "keep": {"n": "n"},                    context variables from then on
     "gives": {"ppp": 33}}

An item is skipped when its "if" is false (with "else": v it applies v instead of reading). It reads a number (a "code",
else "bits", else the field's width) unless it has a "value" (an expression), then:

    {"field": "checksum"}                   sets a header field
    {"field": "seq", "op": "add", "code": "delta"}    adds to it, modulo the field's width
    {"var": "n", "bits": 4}                 a variable
    {"bytes": ["40", "length"], "size": "4*n"}     the header's bytes from one place to another are replaced by `size`
                                            bytes of the packet, on a byte (options, a list that changed length).
                                            Sent, they are the new header's `size` bytes from the first place

Expressions see the flags and variables, the header's fields as they are by then, the given values, `kept_*`, `cid`, and
`old_data`: the payload bytes of the context's packet before. The packet's bytes after the items are its payload.

**Update**, over the header's fields, `size` (the rebuilt packet's bytes), `length` (its header's) and `data` (its
payload's): {"field": "total_length", "value": "size"}, or a check computed over byte ranges of the header with the field
zero: {"field": "ip_checksum", "check": "internet16", "over": [["0", "4*ihl"]]} (a config/crc name). One with an "if"
is left alone while that is false.

**Verify** (compressed packets): {"check": "internet16", "parts": [{"bytes": ["12", "20"]}, {"value": "protocol",
"bits": 16}, {"bytes": ["4*ihl", "size"]}], "if": "protocol == 6"}: the check over the parts, byte ranges of the packet
and values (a pseudo header), must come out 0; else the context is distrusted and the packet dropped ("check"). A check
carried in the packet says where: `"equals": "crc"`, a variable, prefix field or expression the result must be. A part
{"received": ["0", "used"]} is bytes of the packet as it arrived, lead and all, `used` of them before the payload.
`"distrust": false`: a packet that fails is dropped and the context stays as it was (formats that check every header).

**tx**:

    {"if": "protocol == 6 and not syn",   packets compressed at all (others pass as they are, with "other"'s values)
     "other": {"ppp": 33},
     "flow": ["source", "destination"],     the fields that tell one context from another
     "full": "uncompressed", "compressed": "compressed",     the types sent
     "sends": {"uncompressed": {"ppp": 47}, "compressed": {"ppp": 45}},      published with each
     "set": {"protocol": "cid"},            fields a full packet is sent with
     "vars": {"n": "(kept_n + 1) % 16"},    the variables a compressed packet reads
     "flags": {"c": "cid != last", "s": "d_seq != 0"},       evaluated in order; one not listed is 0
     "full_when": "s and w",                send a full packet instead
     "special": [{"if": "...", "set": {"s": 1}}],          the first that holds changes flags
     "checks": {"crc": 0}}                  names that are sent as the result of a check: the index in "verify" to compute,
                                            or a list of them, the first whose "if" holds

"compressed" may be a list of types, tried in turn: the first whose packet rebuilds the header is sent ("when":
{type: expression} leaves one out while its expression is false).

tx expressions see the packet's fields, `old_<field>` (the context's), `d_<field>` (the change, modulo its width),
`data`, `old_data`, `length`, `cid`, `last` (the last context sent, -1 at first), the vars and `kept_*`. A value its code
can't hold, or a compressed packet that would not rebuild the header exactly, is sent full: so a field that is not sent
needs no rule. Context ids are the free ones in turn, then the least recently used.

**Refresh.** A compressor that sends a context's full packet again now and then, so a receiver that joined late or lost
one catches up: `"refresh"` in "tx", either limit or both, counted for each context from its last full packet.
`{"packets": 256}`: every 256th packet of the context is full. `{"clock": "ticks", "after": 4000}`: the first packet of
the context once the given value "ticks" is 4000 or more past what it was at the full one (a clock is what the caller, or
a layer before, says: it is under "given" and set as a control). Receiving needs nothing of it.

Shipped: `vj_ppp` and `vj_slip` (RFC 1144, Van Jacobson TCP/IP)."""
from ..errors import ConfigError
from .compression import Compression

KEYS = ("contexts", "header", "length", "valid", "codes", "types", "update", "verify", "lost", "lead", "tx")
TYPE_KEYS = {"if", "full", "flags", "cid", "let", "items", "require", "keep", "gives", "emit"}
FULL_KEYS = {"cid", "restore", "keep", "prefix", "layout", "hold", "build"}
RESERVED = {"first", "size", "length", "data", "old_data", "cid", "last", "used"} # What expressions see besides the definition's names
RESERVED_STARTS = ("kept_", "old_", "d_")

class _Drop(Exception):
    """A packet that can't be rebuilt: why, and the context to distrust"""
    def __init__(self, why, cid=None, distrust=False, explicit=False):
        super().__init__(why)
        self.why, self.cid, self.distrust, self.explicit = why, cid, distrust, explicit

class _Bits:
    """Bits of bytes, read from the start"""
    def __init__(self, data):
        self.v, self.n, self.at = int.from_bytes(data, "big"), 8*len(data), 0

    def peek(self, n):
        return None if self.at + n > self.n else (self.v >> (self.n - self.at - n)) & ((1 << n) - 1)

    def read(self, n):
        v = self.peek(n)
        if v is None:
            raise _Drop("invalid")
        self.at += n
        return v

class HeaderCompression(Compression):
    """Context header compression by a definition (see module): `packet * op` compresses, `bits / op` decompresses.
    `est[id]` also counts the types received or sent"""

    def __init__(self, name, spec):
        self._init(name, spec, KEYS)
        for k in ("contexts", "header", "length", "types"):
            if k not in spec:
                raise ConfigError(f"compression {name}: needs {k!r}")
        self.contexts = int(spec["contexts"])
        self.header = []
        for f in spec["header"]:
            if set(f) - {"name", "at", "bits", "comment"} or not {"name", "at", "bits"} <= set(f):
                raise ConfigError(f"compression {name}: a header field takes name, at and bits, not {f}")
            if any(f["name"] == n for n, _, _ in self.header):
                raise ConfigError(f"compression {name}: two header fields are named {f['name']!r}")
            self.header.append((f["name"], f["at"], int(f["bits"])))
        self.width = {n: b for n, _, b in self.header}
        # Only then do positions need the kept variables (a merge of the scope for each look at the header)
        self.shaped = any("kept_" in str(x) for x in (*(at for _, at, _ in self.header), spec["length"]))
        self.length, self.valid = spec["length"], spec.get("valid", 1)
        self.codes = {k: list(v) for k, v in (spec.get("codes") or {}).items()}
        self.types = {k: dict(v) for k, v in spec["types"].items()}
        for k, t in self.types.items():
            if set(t) - TYPE_KEYS or "if" not in t or (("build" in t["full"]) != ("items" in t) if "full" in t else "items" not in t):
                raise ConfigError(f"compression {name}: type {k!r} takes if, and full or items (with {sorted(TYPE_KEYS)})")
            if "full" in t:
                pre = t["full"].get("prefix", ())
                if set(t["full"]) - FULL_KEYS or "cid" not in t["full"]:
                    raise ConfigError(f"compression {name}: type {k!r}: full takes cid, and {sorted(FULL_KEYS - {'cid'})}")
                if any(set(f) - {"name", "bits", "tx", "comment"} or not {"name", "bits"} <= set(f) for f in pre) \
                        or sum(int(f["bits"]) for f in pre) % 8:
                    raise ConfigError(f"compression {name}: type {k!r}: a prefix is fields of name, bits and tx, whole bytes together")
            c = t.get("cid")
            if c is not None and (set(c) - {"if", "bits", "value"} or ("bits" in c) == ("value" in c)):
                raise ConfigError(f"compression {name}: type {k!r}: cid takes bits (read from the packet) or a value (given)")
            for item in t.get("items", ()):
                if "bytes" in item and "full" in t:
                    raise ConfigError(f"compression {name}: type {k!r}: a built header has a fixed length: no bytes items")
                if "bytes" in item:
                    if set(item) - {"bytes", "size", "if"} or "size" not in item or len(item["bytes"]) != 2:
                        raise ConfigError(f"compression {name}: bad item {item}: bytes takes [from, to], size and if")
                    continue
                if ("field" in item) == ("var" in item) or item.get("op", "set") not in ("set", "add") \
                        or set(item) - {"field", "var", "op", "code", "bits", "value", "if", "else"}:
                    raise ConfigError(f"compression {name}: bad item {item}")
                if "field" in item and item["field"] not in self.width:
                    raise ConfigError(f"compression {name}: item {item}: no header field {item['field']!r}")
                if "code" in item and item["code"] not in self.codes:
                    raise ConfigError(f"compression {name}: item {item}: no code {item['code']!r}")
        self.update, self.verify = list(spec.get("update", [])), list(spec.get("verify", []))
        self._update_text = str(self.update)
        self.shaped = self.shaped or "kept_" in self._update_text
        from .serial import load
        self._checks = {c: load(f"crc/{c}").encoder for c in {u["check"] for u in self.update + self.verify if "check" in u}}
        self.check_name = self.verify[0]["check"] if self.verify else None
        self.on_loss = spec.get("lost", "all")
        if self.on_loss not in ("toss", "all", "keep"):
            raise ConfigError(f"compression {name}: lost is toss, all or keep, not {self.on_loss!r}")
        self.lead = spec.get("lead")
        if self.lead is not None and (set(self.lead) - {"name", "if", "bits", "tx", "tx_if", "comment"}
                                      or not {"name", "if", "bits"} <= set(self.lead) or int(self.lead["bits"]) % 8):
            raise ConfigError(f"compression {name}: lead takes name, if, bits (whole bytes), tx and tx_if")
        self.tx = spec.get("tx")
        self._check_names(spec)
        if self.tx is not None:
            for k in ("flow", "full", "compressed"):
                if k not in self.tx:
                    raise ConfigError(f"compression {name}: tx needs {k!r}")
            self._check_refresh(name)
            c = self.tx["compressed"]
            self.tx_types = [c] if isinstance(c, str) else list(c)
            if "full" not in self.types.get(self.tx["full"], {}) or not self.tx_types \
                    or any("full" in self.types.get(k, {"full": 0}) for k in self.tx_types):
                raise ConfigError(f"compression {name}: tx names a full type and a compressed type")

    def _check_refresh(self, name):
        r = self.tx.get("refresh")
        if r is None:
            return
        where = f"compression {name}: tx refresh"
        if not isinstance(r, dict) or not r or set(r) - {"packets", "clock", "after", "comment"} or ("clock" in r) != ("after" in r):
            raise ConfigError(f"{where}: takes \"packets\", and \"clock\" with \"after\", not {r!r}")
        for k in ("packets", "after"):
            if k in r and int(r[k]) < 1:
                raise ConfigError(f"{where}: {k} is 1 or more, not {r[k]!r}")
        if "clock" in r and r["clock"] not in self.values:
            raise ConfigError(f"{where}: clock {r['clock']!r} is a value under \"given\" ({sorted(self.values)})")

    def _check_names(self, spec):
        """A header field shares the expressions' names with what else they see: one of those would hide it"""
        others = {}
        for k in spec.get("given") or {}:
            others.setdefault(k, "a given value")
        if self.lead:
            others.setdefault(self.lead["name"], "the lead")
        for kind, t in self.types.items():
            for f in (t.get("full") or {}).get("prefix", ()):
                others.setdefault(f["name"], f"a prefix field of type {kind!r}")
            for k in t.get("flags", ()):
                others.setdefault(k, f"a flag of type {kind!r}")
            for k in t.get("let") or {}:
                others.setdefault(k, f"a \"let\" of type {kind!r}")
            for item in t.get("items", ()):
                if "var" in item:
                    others.setdefault(item["var"], f"a variable of type {kind!r}")
        for k in (self.tx or {}).get("vars") or {}:
            others.setdefault(k, "a tx variable")
        for n in self.width:
            if n in RESERVED or n.startswith(RESERVED_STARTS):
                raise ConfigError(f"compression {self.name}: header field {n!r}: expressions already have {n!r} "
                                  f"({', '.join(sorted(RESERVED))}, and names starting {', '.join(RESERVED_STARTS)}); rename the field")
            if n in others:
                raise ConfigError(f"compression {self.name}: header field {n!r} is also {others[n]}: expressions would see "
                                  f"that and not the field; rename one")

    # ---- the header

    def _at(self, packet, name, values, env):
        """A field's bit position, None when the packet ends before it does"""
        for n, at, bits in self.header:
            if n == name:
                try:
                    a = self._ev(at, {**env, **values} if env and self.shaped else values)
                except ConfigError: # (it stands on a field the packet ended before)
                    return None
                return a if 0 <= a and a + bits <= 8*len(packet) else None

    def _fields(self, packet, env=None):
        """The header fields the packet holds: {name: value}. env: the kept variables positions may stand on"""
        values = {}
        look = dict(env) if env and self.shaped else values
        for n, at, bits in self.header:
            try:
                a = self._ev(at, look)
            except ConfigError:
                continue
            if 0 <= a and a + bits <= 8*len(packet):
                last = (a + bits + 7) >> 3
                values[n] = look[n] = (int.from_bytes(packet[a >> 3:last], "big") >> (8*last - a - bits)) & ((1 << bits) - 1)
        return values

    def _set(self, header, name, v, env=None):
        """Set a field in `header` (a bytearray)"""
        a = self._at(header, name, self._fields(header, env), env)
        if a is None:
            raise _Drop("invalid")
        bits = self.width[name]
        first, last = a >> 3, (a + bits + 7) >> 3
        shift = 8*last - a - bits
        mask = (1 << bits) - 1
        whole = int.from_bytes(header[first:last], "big")
        whole = whole & ~(mask << shift) | ((int(v) & mask) << shift)
        header[first:last] = whole.to_bytes(last - first, "big")

    def _scope(self, scope, header=None):
        """The variables of an expression: the header's fields as they are, under the packet's own names"""
        return scope if header is None else {**self._fields(header, scope), **scope}

    def _length(self, header, env=None):
        try:
            fields = self._fields(header, env)
            n = self._ev(self.length, {**env, **fields} if env and self.shaped else fields)
        except ConfigError:
            return None
        return n if 0 <= n <= len(header) else None

    def _apply_update(self, header, size, length, env):
        more = {"size": size, "length": length, "data": size - length}
        if "kept_" not in self._update_text:
            env = {}
        for u in self.update:
            if "if" in u and not self._ev(u["if"], {**env, **self._fields(header, env), **more}):
                continue
            if "check" in u:
                code = self._checks[u["check"]]
                self._set(header, u["field"], 0, env)
                scope = {**env, **self._fields(header, env), **more}
                covered = b"".join(bytes(header[self._ev(a, scope):self._ev(b, scope)]) for a, b in u["over"])
                self._set(header, u["field"], code.compute(covered), env)
            else:
                v = self._ev(u["value"], {**env, **self._fields(header, env), **more})
                if not 0 <= v < 1 << self.width[u["field"]]:
                    raise _Drop("invalid")
                self._set(header, u["field"], v, env)

    def _check_value(self, v, packet, s, raw):
        parts = []
        for p in v["parts"]:
            if "bytes" in p:
                parts.append(packet[self._ev(p["bytes"][0], s):self._ev(p["bytes"][1], s)])
            elif "received" in p:
                parts.append(raw[self._ev(p["received"][0], s):self._ev(p["received"][1], s)])
            else:
                n = (int(p["bits"]) + 7)//8
                parts.append((self._ev(p["value"], s) & ((1 << 8*n) - 1)).to_bytes(n, "big"))
        return self._checks[v["check"]].compute(b"".join(parts))

    def _verified(self, packet, scope, raw, cid):
        """True: the checks that apply passed; None: none applies. One that fails drops the packet"""
        ran = None
        for v in self.verify:
            s = {**scope, **self._fields(packet, scope), "size": len(packet)}
            if not self._ev(v.get("if", 1), s):
                continue
            if self._check_value(v, packet, s, raw) != self._ev(v.get("equals", 0), s):
                if v.get("distrust", True):
                    raise _Drop("check", cid, True, True)
                raise _Drop("check")
            ran = True
        return ran

    # ---- codes

    def _decode_number(self, r, code):
        for form in self.codes[code]:
            prefix = form.get("prefix", "")
            if prefix:
                if r.peek(len(prefix)) != int(prefix, 2):
                    continue
                r.read(len(prefix))
            elif (r.peek(form["bits"]) or 0) < form.get("min", 0):
                continue
            return r.read(form["bits"]) + form.get("offset", 0)
        raise _Drop("invalid")

    def _encode_number(self, v, code):
        """The shortest bits (a string) that read back as v, or None"""
        best = None
        for form in self.codes[code]:
            raw = v - form.get("offset", 0)
            if not 0 <= raw < 1 << form["bits"]:
                continue
            s = form.get("prefix", "") + format(raw, f"0{form['bits']}b")
            if best is not None and len(s) >= len(best):
                continue
            r = _Bits(int(s + "0"*(-len(s) % 8), 2).to_bytes((len(s) + 7)//8, "big"))
            try:
                if self._decode_number(r, code) == v and r.at == len(s):
                    best = s
            except _Drop:
                pass
        return best

    # ---- receive

    def _new(self, encode):
        if encode:
            return {"ctx": {}, "flows": {}, "use": [], "last": None} # contexts, flow -> id, ids least recently used first
        return {"ctx": {}, "last": None, "toss": False} # id -> (header, payload bytes, kept variables)

    def _lost(self, st):
        s = st["state"]
        if "toss" in s and self.on_loss != "keep":
            st["state"] = {**s, "toss": True} if self.on_loss == "toss" else {**s, "ctx": {}, "last": None}

    def _type_of(self, packet, values):
        scope = {**values, "first": packet[0] if packet else 0, "size": len(packet)}
        for k, t in self.types.items():
            if self._ev(t["if"], scope):
                return k, t, scope
        return None, None, scope

    def _receive(self, s, packet, values, check=True):
        """A packet as it arrived against the state `s`: (type name, type, header + payload, cid, context entry, checked),
        type None: it is of no type. Raises _Drop"""
        raw = packet
        if self.lead is not None:
            lead, scope = 0, {**values, "first": packet[0] if packet else 0, "size": len(packet)}
            if self._ev(self.lead["if"], scope):
                n = int(self.lead["bits"])//8
                lead, packet = int.from_bytes(packet[:n], "big"), packet[n:]
            values = {**values, self.lead["name"]: lead}
        kind, t, scope = self._type_of(packet, values)
        if t is None:
            return None, None, raw, None, None, None
        try:
            if "full" in t:
                out, cid, entry, checked = self._full(t, packet, scope, s, raw, check)
            else:
                out, cid, entry, checked = self._compressed(t, packet, scope, s, raw, check)
        except _Drop as e:
            e.kind = kind
            raise
        return kind, t, out, cid, entry, checked

    def _rx(self, st, packet, values, events):
        s = st["state"]
        try:
            kind, t, out, cid, entry, checked = self._receive(s, packet, values)
        except _Drop as e:
            kind = e.kind
            if e.cid is not None: # Distrusted or not, it is the context the packets without an id go on with
                ctx = {k: v for k, v in s["ctx"].items() if not (e.distrust and k == e.cid)}
                st["state"] = {"ctx": ctx, "last": e.cid, "toss": s["toss"] and not e.explicit}
            if e.why in ("invalid", "context id"):
                self._lost(st)
            gives = {**values, **(self.types[kind].get("gives") or {})}
            return None, {"type": kind, **({} if e.cid is None else {"cid": e.cid})}, gives, e.why
        if t is None:
            return packet, {"type": "pass"}, dict(values), None
        gives = {**values, **(t.get("gives") or {})}
        # (a full packet, or a compressed one rebuilt, ends the tossing: a tossed one never gets this far)
        st["state"] = {"ctx": {**s["ctx"], cid: entry}, "last": cid, "toss": False}
        return out, {"type": kind, "cid": cid, **({"checked": True} if checked else {})}, gives, None

    def _layout(self, spec, scope):
        return {f"kept_{k}": self._ev(e, scope) for k, e in (spec.get("layout") or {}).items()}

    def _items(self, t, r, packet, header, scope):
        """Apply a type's items to `header` (a bytearray) and `scope` (its variables)"""
        for item in t["items"]:
            applies = bool(self._ev(item["if"], self._scope(scope, header))) if "if" in item else True
            if "bytes" in item:
                if applies:
                    where = {**self._scope(scope, header), "length": len(header)}
                    a, b, n = (self._ev(e, where) for e in (*item["bytes"], item["size"]))
                    if r.at % 8 or not 0 <= a <= b <= len(header) or n < 0 or r.at + 8*n > r.n:
                        raise _Drop("invalid")
                    header[a:b] = packet[r.at//8:r.at//8 + n]
                    r.at += 8*n
                continue
            if not applies:
                if "else" not in item:
                    continue
                v = self._ev(item["else"], self._scope(scope, header))
            elif "value" in item:
                v = self._ev(item["value"], self._scope(scope, header))
            elif "code" in item:
                v = self._decode_number(r, item["code"])
            else:
                v = r.read(int(item["bits"]) if "bits" in item else self.width[item["field"]])
            v = int(v)
            if "var" in item:
                scope[item["var"]] = v
            else:
                if item.get("op") == "add":
                    v += self._fields(header, scope)[item["field"]]
                self._set(header, item["field"], v, scope)

    def _full(self, t, packet, scope, s, raw, check):
        spec = t["full"]
        r = _Bits(packet)
        if spec.get("prefix"):
            scope = {**scope, **{f["name"]: r.read(int(f["bits"])) for f in spec["prefix"]}}
        env = self._layout(spec, scope)
        checked = None
        if "build" in spec:
            header = bytearray(self._ev(spec["build"], {**scope, **env}))
            scope = {**scope, **env}
            self._items(t, r, packet, header, scope)
            data = packet[(r.at + 7)//8:]
            self._apply_update(header, len(header) + len(data), len(header), scope)
            packet = bytes(header) + data
            scope["used"] = len(raw) - len(data)
            if check:
                checked = self._verified(packet, scope, raw, None)
        else:
            packet = packet[r.at//8:]
        got = self._fields(packet, env)
        try:
            names = {**env, **got, **scope}
            cid = self._ev(spec["cid"], names)
            before = s["ctx"].get(cid)
            if before is not None: # What the context held, for a full packet that does not say all of it
                env = {**before[2], **env}
            names = {**names, **env}
            header = bytearray(packet)
            for name, expr in (spec.get("restore") or {}).items():
                self._set(header, name, self._ev(expr, names), env)
            n = self._length(header, env)
            if n is None or not 0 <= cid < self.contexts:
                raise _Drop("invalid" if n is None else "context id")
            if not self._ev(self.valid, {**env, **self._fields(header, env), **scope}):
                raise _Drop("invalid")
            data = bytes(header[n:])
            header = header[:n]
            fields = {**self._fields(header, env), **scope, **env, "cid": cid}
            kept = {**self._layout(spec, scope),
                    **{f"kept_{k}": self._ev(e, fields) for k, e in (spec.get("keep") or {}).items()}}
            held = bytes(header)
            if before is not None and self._ev(spec.get("hold", 0), fields):
                held += before[0][n:]
        except ConfigError:
            if len(got) == len(self.header): # (not a short packet: the definition is wrong)
                raise
            raise _Drop("invalid") from None
        return bytes(header) + data, cid, (held, len(data), kept), checked

    def _compressed(self, t, packet, scope, s, raw, check):
        r = _Bits(packet)
        scope = dict(scope)
        for name in t.get("flags", ()):
            scope[name] = r.read(1)
        spec = t.get("cid")
        explicit = spec is not None and bool(self._ev(spec.get("if", 1), scope))
        if explicit:
            cid = self._ev(spec["value"], scope) if "value" in spec else r.read(int(spec["bits"]))
            if not 0 <= cid < self.contexts:
                raise _Drop("context id")
        else:
            if s.get("toss"):
                raise _Drop("tossed")
            cid = s["last"]
        entry = None if cid is None else s["ctx"].get(cid)
        if entry is None:
            raise _Drop("no context", cid, explicit=explicit)
        header, old_data, kept = bytearray(entry[0]), entry[1], entry[2]
        scope.update(kept, cid=cid, old_data=old_data)
        try:
            for name, expr in (t.get("let") or {}).items():
                scope[name] = self._ev(expr, self._scope(scope, header))
            self._items(t, r, packet, header, scope)
            data = packet[(r.at + 7)//8:]
            scope["used"] = len(raw) - len(data)
            if "require" in t and not self._ev(t["require"], self._scope(scope, header)):
                raise _Drop("sequence", cid, True)
            given = len(header)
            if "emit" in t:
                given = self._ev(t["emit"], self._scope(scope, header))
                if not 0 <= given <= len(header):
                    raise _Drop("invalid")
            self._apply_update(header, given + len(data), given, scope)
            kept = {**kept, **{f"kept_{k}": self._ev(e, self._scope(scope, header)) for k, e in (t.get("keep") or {}).items()}}
        except _Drop as e: # The sender's context has moved on: this one is not to be trusted
            raise _Drop(e.why, cid, True, explicit) from None
        out = bytes(header[:given]) + data
        checked = self._verified(out, scope, raw, cid) if check else None
        return out, cid, (bytes(header), len(data), kept), checked

    # ---- transmit

    def _tx(self, st, packet, values, events):
        if self.tx is None:
            raise ConfigError(f"compression {self.name}: the definition has no \"tx\": it only decompresses")
        tx, s = self.tx, st["state"]
        spec = self.types[tx["full"]]["full"]
        env = {}
        if spec.get("layout"): # A prefix field the layout stands on is what its "tx" gives
            first = dict(values)
            for f in spec.get("prefix", ()):
                try:
                    first[f["name"]] = self._ev(f.get("tx", 0), first)
                except ConfigError:
                    pass
            env = self._layout(spec, first)
        got = self._fields(packet, env)
        other = {**values, **(tx.get("other") or {})}
        try:
            ok = bool(self._ev(tx.get("if", 1), {**values, **env, **got, "size": len(packet)}))
            n = self._length(packet, env) if ok else None
            ok = n is not None and bool(self._ev(self.valid, {**values, **env, **got, "size": len(packet)}))
            flow = tuple(got[f] for f in tx["flow"]) if ok else None
        except (ConfigError, KeyError):
            if len(got) == len(self.header):
                raise
            ok = False # (shorter than its header)
        if not ok:
            return packet, {}, other, None
        header, data = packet[:n], packet[n:]
        if "cid" in tx: # A flow is one of its id's
            named = self._ev(tx["cid"], {**values, **got})
            if not 0 <= named < self.contexts:
                return packet, {}, other, None
            flow = (named, *flow)
        cid = s["flows"].get(flow)
        out = None
        if cid is not None and "lost" not in events and not self._due(s, cid, values):
            out = self._compress(s, cid, header, data, values)
        if cid is None and "cid" in tx:
            cid = named
        elif cid is None:
            free = sorted(set(range(self.contexts)) - set(s["flows"].values()))
            cid = free[0] if free else s["use"][0]
        if out is None and "build" in spec:
            kind = tx["full"]
            out = self._build(s, cid, header, data, values, env)
            if out is None: # Nothing this definition sends rebuilds it
                return packet, {}, other, None
            out, entry = out
        elif out is None:
            kind = tx["full"]
            h = bytearray(header)
            held = s["ctx"].get(cid)
            scope = {**{f"kept_{k}": 0 for k in (spec.get("keep") or {})}, **values, **got, "cid": cid,
                     **(held[2] if held else {}), **env}
            sent = [(f, self._ev(f.get("tx", 0), scope)) for f in spec.get("prefix", ())]
            scope.update({f["name"]: v for f, v in sent})
            for name, expr in (tx.get("set") or {}).items():
                self._set(h, name, self._ev(expr, scope), env)
            kept = {**env, **{f"kept_{k}": self._ev(e, scope) for k, e in (spec.get("keep") or {}).items()}}
            whole = header
            if held is not None and self._ev(spec.get("hold", 0), scope):
                whole += held[0][n:]
            entry = (whole, len(data), kept)
            pre = "".join(format(v & ((1 << int(f["bits"])) - 1), f"0{int(f['bits'])}b") for f, v in sent)
            out = self._lead_of(scope) + int(pre or "0", 2).to_bytes(len(pre)//8, "big") + bytes(h) + data
        else:
            out, entry, kind = out
        flows = {k: v for k, v in s["flows"].items() if v != cid}
        st["state"] = {"ctx": {**s["ctx"], cid: entry}, "flows": {**flows, flow: cid},
                       "use": [c for c in s["use"] if c != cid] + [cid], "last": cid}
        if "refresh" in tx: # {context: (its packets since the full one, the clock at the full one)}
            fresh = s.get("fresh") or {}
            since, at = fresh.get(cid, (0, 0))
            now = (0, values.get(tx["refresh"].get("clock"), 0)) if kind == tx["full"] else (since + 1, at)
            st["state"]["fresh"] = {**fresh, cid: now}
        gives = {**values, **(tx.get("sends", {}).get(kind) or {})}
        return out, {"type": kind, "cid": cid}, gives, None

    def _due(self, s, cid, values):
        """Whether the next packet of context `cid` is to be a full one (tx "refresh")"""
        spec = self.tx.get("refresh")
        got = (s.get("fresh") or {}).get(cid) if spec else None
        if got is None:
            return False
        since, at = got
        if "packets" in spec and since + 1 >= int(spec["packets"]):
            return True
        return "after" in spec and values[spec["clock"]] - at >= int(spec["after"])

    def _lead_of(self, scope):
        lead = self.lead
        if lead is None or "tx" not in lead or not self._ev(lead.get("tx_if", 1), scope):
            return b""
        return self._ev(lead["tx"], scope).to_bytes(int(lead["bits"])//8, "big")

    def _item_bits(self, t, bits, scope, header, new):
        """`bits` (a string) with a type's items after it as they are sent, or None: the type can't say this header"""
        for item in t["items"]:
            if "bytes" in item:
                if self._ev(item.get("if", 1), scope):
                    where = {**scope, "length": len(header)}
                    a, size = self._ev(item["bytes"][0], where), self._ev(item["size"], where)
                    if len(bits) % 8 or not (0 <= a and 0 <= size and a + size <= len(header)):
                        return None
                    bits += "".join(format(b, "08b") for b in header[a:a + size])
                continue
            if "value" in item or ("if" in item and not self._ev(item["if"], scope)): # (a value is not sent)
                continue
            if "var" in item:
                v = scope[item["var"]]
            else:
                v = scope[f"d_{item['field']}"] if item.get("op") == "add" else new[item["field"]]
            if "code" in item:
                got = self._encode_number(v, item["code"])
                if got is None:
                    return None
                bits += got
            else:
                w = int(item["bits"]) if "bits" in item else self.width[item["field"]]
                if not 0 <= v < 1 << w:
                    return None
                bits += format(int(v), f"0{w}b")
        return bits + "0"*(-len(bits) % 8)

    def _made(self, s, kind, header, data, scope, values, make):
        """A packet of type `kind` from make(scope) -> bytes or None, its checks filled in, if it rebuilds header + data:
        (the packet, the context entry after it), else None"""
        checks = self.tx.get("checks") or {}
        scope = {**scope, **dict.fromkeys(checks, 0)}
        out = make(scope)
        if out is None:
            return None
        if checks:
            whole = header + data
            for name, which in checks.items():
                lead = len(self._lead_of(scope))
                at = {**scope, **self._fields(whole, scope), "size": len(whole), "used": len(out) - len(data),
                      "first": out[lead] if len(out) > lead else 0}
                if self.lead is not None:
                    at[self.lead["name"]] = int.from_bytes(out[:lead], "big")
                for i in [which] if isinstance(which, int) else which:
                    v = self.verify[i]
                    if self._ev(v.get("if", 1), at):
                        scope[name] = self._check_value(v, whole, at, out)
                        break
            out = make(scope)
        sent = {**values, **(self.tx.get("sends", {}).get(kind) or {})}
        try:
            got, _, back, _, entry, _ = self._receive({"ctx": s["ctx"], "last": s["last"], "toss": False}, out, sent,
                                                      check=bool(checks))
        except _Drop:
            return None
        return (out, entry) if got == kind and back == header + data else None

    def _build(self, s, cid, header, data, values, env):
        """(a full packet built of items, the context entry after it), or None"""
        tx, t = self.tx, self.types[self.tx["full"]]
        spec = t["full"]
        new = self._fields(header, env)
        held = s["ctx"].get(cid)
        scope = {**{f"kept_{k}": 0 for k in (spec.get("keep") or {})}, **values, **new, **(held[2] if held else {}), **env,
                 "data": len(data), "length": len(header), "cid": cid}
        for name, expr in (tx.get("full_vars") or {}).items():
            scope[name] = self._ev(expr, scope)

        def make(scope):
            pre, inner = "", dict(scope)
            for f in spec.get("prefix", ()):
                v = inner[f["name"]] if f["name"] in (tx.get("checks") or {}) else self._ev(f.get("tx", 0), inner)
                inner[f["name"]] = v
                pre += format(v & ((1 << int(f["bits"])) - 1), f"0{int(f['bits'])}b")
            bits = self._item_bits(t, pre, inner, header, new)
            return None if bits is None else self._lead_of(inner) + int(bits or "0", 2).to_bytes(len(bits)//8, "big") + data
        return self._made(s, tx["full"], header, data, scope, values, make)

    def _compress(self, s, cid, header, data, values):
        """(the compressed packet, the context entry after it, its type), or None: send it full"""
        tx = self.tx
        old, old_data, kept = s["ctx"][cid]
        new, before = self._fields(header, kept), self._fields(old, kept)
        base = {**values, **new, **{f"old_{k}": v for k, v in before.items()},
                **{f"d_{k}": (v - before[k]) % (1 << self.width[k]) for k, v in new.items() if k in before},
                **kept, "data": len(data), "old_data": old_data, "length": len(header), "cid": cid,
                "last": -1 if s["last"] is None else s["last"]}
        for name, expr in (tx.get("vars") or {}).items():
            base[name] = self._ev(expr, base)
        for kind in self.tx_types:
            t = self.types[kind]
            if not self._ev((tx.get("when") or {}).get(kind, 1), base):
                continue
            scope = dict(base)
            flags = {name: 0 for name in t.get("flags", ())}
            for name, expr in (tx.get("flags") or {}).items():
                flags[name] = int(bool(self._ev(expr, {**scope, **flags})))
            scope.update(flags)
            if self._ev(tx.get("full_when", 0), scope):
                return None
            for rule in tx.get("special", ()):
                if self._ev(rule["if"], scope):
                    scope.update({k: int(v) for k, v in rule["set"].items()})
                    break
            head = "".join(str(scope[name]) for name in t.get("flags", ()))
            spec = t.get("cid")
            if spec is not None and self._ev(spec.get("if", 1), scope):
                if "value" not in spec:
                    head += format(cid, f"0{int(spec['bits'])}b")
            elif cid != s["last"]:
                return None
            for name, expr in (t.get("let") or {}).items():
                scope[name] = self._ev(expr, scope)

            def make(scope, t=t, head=head):
                bits = self._item_bits(t, head, scope, header, new)
                return None if bits is None else self._lead_of(scope) + int(bits or "0", 2).to_bytes(len(bits)//8, "big") + data
            made = self._made(s, kind, header, data, scope, values, make)
            if made is not None:
                return (*made, kind)
        return None
