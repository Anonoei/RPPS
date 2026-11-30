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
                                            context (or a full one); "all" (default), every context until refreshed
     "tx": {...}}                           how to compress (below); without it the definition only decompresses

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

Expressions see the flags and variables, the header's fields as they are by then, the given values, `kept_*`, `cid`, and
`old_data`: the payload bytes of the context's packet before. The packet's bytes after the items are its payload.

**Update**, over the header's fields, `size` (the rebuilt packet's bytes), `length` (its header's) and `data` (its
payload's): {"field": "total_length", "value": "size"}, or a check computed over byte ranges of the header with the field
zero: {"field": "ip_checksum", "check": "internet16", "over": [["0", "4*ihl"]]} (a config/crc name).

**Verify** (compressed packets): {"check": "internet16", "parts": [{"bytes": ["12", "20"]}, {"value": "protocol",
"bits": 16}, {"bytes": ["4*ihl", "size"]}], "if": "protocol == 6"}: the check over the parts, byte ranges of the packet
and values (a pseudo header), must come out 0; else the context is distrusted and the packet dropped ("check").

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
     "special": [{"if": "...", "set": {"s": 1}}]}          the first that holds changes flags

tx expressions see the packet's fields, `old_<field>` (the context's), `d_<field>` (the change, modulo its width),
`data`, `old_data`, `length`, `cid`, `last` (the last context sent, -1 at first), the vars and `kept_*`. A value its code
can't hold, or a compressed packet that would not rebuild the header exactly, is sent full: so a field that is not sent
needs no rule. Context ids are the free ones in turn, then the least recently used.

Shipped: `vj_ppp` and `vj_slip` (RFC 1144, Van Jacobson TCP/IP)."""
from .. import _config
from ..errors import ConfigError
from .compression import Compression

KEYS = ("contexts", "header", "length", "valid", "codes", "types", "update", "verify", "lost", "tx")
TYPE_KEYS = {"if", "full", "flags", "cid", "let", "items", "require", "keep", "gives"}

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
            self.header.append((f["name"], f["at"], int(f["bits"])))
        self.width = {n: b for n, _, b in self.header}
        self.length, self.valid = spec["length"], spec.get("valid", 1)
        self.codes = {k: list(v) for k, v in (spec.get("codes") or {}).items()}
        self.types = {k: dict(v) for k, v in spec["types"].items()}
        for k, t in self.types.items():
            if set(t) - TYPE_KEYS or "if" not in t or ("full" in t) == ("items" in t):
                raise ConfigError(f"compression {name}: type {k!r} takes if, and full or items (with {sorted(TYPE_KEYS)})")
            clash = set(t.get("flags", ())) & set(self.width)
            if clash:
                raise ConfigError(f"compression {name}: flags {sorted(clash)} are header fields' names")
            for item in t.get("items", ()):
                if ("field" in item) == ("var" in item) or item.get("op", "set") not in ("set", "add") \
                        or set(item) - {"field", "var", "op", "code", "bits", "value", "if", "else"}:
                    raise ConfigError(f"compression {name}: bad item {item}")
                if "field" in item and item["field"] not in self.width:
                    raise ConfigError(f"compression {name}: item {item}: no header field {item['field']!r}")
                if "code" in item and item["code"] not in self.codes:
                    raise ConfigError(f"compression {name}: item {item}: no code {item['code']!r}")
        self.update, self.verify = list(spec.get("update", [])), list(spec.get("verify", []))
        from .serial import load
        self._checks = {c: load(f"crc/{c}").encoder for c in {u["check"] for u in self.update + self.verify if "check" in u}}
        self.check_name = self.verify[0]["check"] if self.verify else None
        self.on_loss = spec.get("lost", "all")
        if self.on_loss not in ("toss", "all"):
            raise ConfigError(f"compression {name}: lost is toss or all, not {self.on_loss!r}")
        self.tx = spec.get("tx")
        if self.tx is not None:
            for k in ("flow", "full", "compressed"):
                if k not in self.tx:
                    raise ConfigError(f"compression {name}: tx needs {k!r}")
            if "full" not in self.types.get(self.tx["full"], {}) or "items" not in self.types.get(self.tx["compressed"], {}):
                raise ConfigError(f"compression {name}: tx names a full type and a compressed type")

    # ---- the header

    def _at(self, packet, name, values):
        """A field's bit position, None when the packet ends before it does"""
        for n, at, bits in self.header:
            if n == name:
                try:
                    a = self._ev(at, values)
                except ConfigError: # (it stands on a field the packet ended before)
                    return None
                return a if 0 <= a and a + bits <= 8*len(packet) else None

    def _fields(self, packet):
        """The header fields the packet holds: {name: value}"""
        values = {}
        for n, at, bits in self.header:
            try:
                a = self._ev(at, values)
            except ConfigError:
                continue
            if 0 <= a and a + bits <= 8*len(packet):
                last = (a + bits + 7) >> 3
                values[n] = (int.from_bytes(packet[a >> 3:last], "big") >> (8*last - a - bits)) & ((1 << bits) - 1)
        return values

    def _set(self, header, name, v):
        """Set a field in `header` (a bytearray)"""
        a = self._at(header, name, self._fields(header))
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
        return scope if header is None else {**self._fields(header), **scope}

    def _length(self, header):
        try:
            n = self._ev(self.length, self._fields(header))
        except ConfigError:
            return None
        return n if 0 <= n <= len(header) else None

    def _apply_update(self, header, data):
        size = len(header) + data
        for u in self.update:
            if "check" in u:
                code = self._checks[u["check"]]
                self._set(header, u["field"], 0)
                scope = {**self._fields(header), "size": size, "length": len(header), "data": data}
                covered = b"".join(bytes(header[self._ev(a, scope):self._ev(b, scope)]) for a, b in u["over"])
                self._set(header, u["field"], code.compute(covered))
            else:
                scope = {**self._fields(header), "size": size, "length": len(header), "data": data}
                v = self._ev(u["value"], scope)
                if not 0 <= v < 1 << self.width[u["field"]]:
                    raise _Drop("invalid")
                self._set(header, u["field"], v)

    def _verified(self, packet, scope):
        """True: the checks that apply passed; None: none applies; False: one failed"""
        ran = None
        for v in self.verify:
            s = {**scope, **self._fields(packet), "size": len(packet)}
            if not self._ev(v.get("if", 1), s):
                continue
            parts = []
            for p in v["parts"]:
                if "bytes" in p:
                    parts.append(packet[self._ev(p["bytes"][0], s):self._ev(p["bytes"][1], s)])
                else:
                    n = (int(p["bits"]) + 7)//8
                    parts.append((self._ev(p["value"], s) & ((1 << 8*n) - 1)).to_bytes(n, "big"))
            if self._checks[v["check"]].compute(b"".join(parts)) != 0:
                return False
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
        if "toss" in s:
            st["state"] = {**s, "toss": True} if self.on_loss == "toss" else {**s, "ctx": {}, "last": None}

    def _type_of(self, packet, values):
        scope = {**values, "first": packet[0] if packet else 0, "size": len(packet)}
        for k, t in self.types.items():
            if self._ev(t["if"], scope):
                return k, t, scope
        return None, None, scope

    def _rx(self, st, packet, values, events):
        kind, t, scope = self._type_of(packet, values)
        if t is None:
            return packet, {"type": "pass"}, dict(values), None
        s = st["state"]
        gives = {**values, **(t.get("gives") or {})}
        try:
            if "full" in t:
                out, cid, entry = self._full(t, packet, scope)
                checked = None
            else:
                out, cid, entry, checked = self._compressed(t, packet, scope, s)
        except _Drop as e:
            if e.cid is not None: # Distrusted or not, it is the context the packets without an id go on with
                ctx = {k: v for k, v in s["ctx"].items() if not (e.distrust and k == e.cid)}
                st["state"] = {"ctx": ctx, "last": e.cid, "toss": s["toss"] and not e.explicit}
            if e.why in ("invalid", "context id"):
                self._lost(st)
            return None, {"type": kind, **({} if e.cid is None else {"cid": e.cid})}, gives, e.why
        # (a full packet, or a compressed one rebuilt, ends the tossing: a tossed one never gets this far)
        st["state"] = {"ctx": {**s["ctx"], cid: entry}, "last": cid, "toss": False}
        return out, {"type": kind, "cid": cid, **({"checked": True} if checked else {})}, gives, None

    def _full(self, t, packet, scope):
        spec = t["full"]
        got = self._fields(packet)
        try:
            raw = {**got, **scope}
            cid = self._ev(spec["cid"], raw)
            header = bytearray(packet)
            for name, expr in (spec.get("restore") or {}).items():
                self._set(header, name, self._ev(expr, raw))
            n = self._length(header)
            if n is None or not 0 <= cid < self.contexts:
                raise _Drop("invalid" if n is None else "context id")
            if not self._ev(self.valid, {**self._fields(header), **scope}):
                raise _Drop("invalid")
            data = bytes(header[n:])
            header = header[:n]
            kept = {f"kept_{k}": self._ev(e, {**self._fields(header), **scope, "cid": cid})
                    for k, e in (spec.get("keep") or {}).items()}
        except ConfigError:
            if len(got) == len(self.header): # (not a short packet: the definition is wrong)
                raise
            raise _Drop("invalid") from None
        return bytes(header) + data, cid, (bytes(header), len(data), kept)

    def _compressed(self, t, packet, scope, s, check=True):
        r = _Bits(packet)
        scope = dict(scope)
        for name in t.get("flags", ()):
            scope[name] = r.read(1)
        spec = t.get("cid")
        explicit = spec is not None and bool(self._ev(spec.get("if", 1), scope))
        if explicit:
            cid = r.read(int(spec["bits"]))
            if cid >= self.contexts:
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
        for name, expr in (t.get("let") or {}).items():
            scope[name] = self._ev(expr, self._scope(scope, header))
        try:
            for item in t["items"]:
                applies = bool(self._ev(item["if"], self._scope(scope, header))) if "if" in item else True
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
                        v += self._fields(header)[item["field"]]
                    self._set(header, item["field"], v)
            data = packet[(r.at + 7)//8:]
            if "require" in t and not self._ev(t["require"], self._scope(scope, header)):
                raise _Drop("sequence", cid, True)
            self._apply_update(header, len(data))
            kept = {**kept, **{f"kept_{k}": self._ev(e, self._scope(scope, header)) for k, e in (t.get("keep") or {}).items()}}
        except _Drop as e: # The sender's context has moved on: this one is not to be trusted
            raise _Drop(e.why, cid, True, explicit) from None
        out = bytes(header) + data
        checked = self._verified(out, scope) if check else None
        if checked is False:
            raise _Drop("check", cid, True, explicit)
        return out, cid, (bytes(header), len(data), kept), checked

    # ---- transmit

    def _tx(self, st, packet, values, events):
        if self.tx is None:
            raise ConfigError(f"compression {self.name}: the definition has no \"tx\": it only decompresses")
        tx, s = self.tx, st["state"]
        got = self._fields(packet)
        other = {**values, **(tx.get("other") or {})}
        try:
            ok = bool(self._ev(tx.get("if", 1), {**values, **got, "size": len(packet)}))
            n = self._length(packet) if ok else None
            ok = n is not None and bool(self._ev(self.valid, {**values, **got, "size": len(packet)}))
            flow = tuple(got[f] for f in tx["flow"]) if ok else None
        except (ConfigError, KeyError):
            if len(got) == len(self.header):
                raise
            ok = False # (shorter than its header)
        if not ok:
            return packet, {}, other, None
        header, data = packet[:n], packet[n:]
        cid = s["flows"].get(flow)
        out = None
        if cid is not None and "lost" not in events:
            out = self._compress(s, cid, header, data, values)
        if cid is None:
            free = sorted(set(range(self.contexts)) - set(s["flows"].values()))
            cid = free[0] if free else s["use"][0]
        if out is None:
            kind = tx["full"]
            spec = self.types[kind]["full"]
            h = bytearray(header)
            scope = {**values, **got, "cid": cid}
            for name, expr in (tx.get("set") or {}).items():
                self._set(h, name, self._ev(expr, scope))
            kept = {f"kept_{k}": self._ev(e, scope) for k, e in (spec.get("keep") or {}).items()}
            entry = (header, len(data), kept)
            out = bytes(h) + data
        else:
            kind = tx["compressed"]
            out, entry = out
        flows = {k: v for k, v in s["flows"].items() if v != cid}
        st["state"] = {"ctx": {**s["ctx"], cid: entry}, "flows": {**flows, flow: cid},
                       "use": [c for c in s["use"] if c != cid] + [cid], "last": cid}
        gives = {**values, **(tx.get("sends", {}).get(kind) or {})}
        return out, {"type": kind, "cid": cid}, gives, None

    def _compress(self, s, cid, header, data, values):
        """(the compressed packet, the context entry after it), or None: send it full"""
        tx, t = self.tx, self.types[self.tx["compressed"]]
        old, old_data, kept = s["ctx"][cid]
        new, before = self._fields(header), self._fields(old)
        if len(old) != len(header):
            return None
        scope = {**values, **new, **{f"old_{k}": v for k, v in before.items()},
                 **{f"d_{k}": (v - before[k]) % (1 << self.width[k]) for k, v in new.items() if k in before},
                 **kept, "data": len(data), "old_data": old_data, "length": len(header), "cid": cid,
                 "last": -1 if s["last"] is None else s["last"]}
        for name, expr in (tx.get("vars") or {}).items():
            scope[name] = self._ev(expr, scope)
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
        bits = "".join(str(scope[name]) for name in t.get("flags", ()))
        spec = t.get("cid")
        if spec is not None and self._ev(spec.get("if", 1), scope):
            bits += format(cid, f"0{int(spec['bits'])}b")
        elif cid != s["last"]:
            return None
        for name, expr in (t.get("let") or {}).items():
            scope[name] = self._ev(expr, scope)
        for item in t["items"]:
            if ("if" in item and not self._ev(item["if"], scope)) or "value" in item:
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
                bits += format(v, f"0{w}b")
        bits += "0"*(-len(bits) % 8)
        out = int(bits or "0", 2).to_bytes(len(bits)//8, "big") + data
        # As the receiver will rebuild it, or it goes full
        kind, rt, rscope = self._type_of(out, {**values, **(tx.get("sends", {}).get(tx["compressed"]) or {})})
        if kind != tx["compressed"]:
            return None
        try:
            back, _, entry, _ = self._compressed(t, out, rscope, {"ctx": s["ctx"], "last": s["last"], "toss": False},
                                                 check=False)
        except _Drop:
            return None
        return (out, entry) if back == header + data else None
