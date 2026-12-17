"""Fields: what a frame's bits say, as a definition (link headers, frame payloads, a profile step's messages)

A schema is a list of fields, read in order from the bits (most significant bit first unless `order` says otherwise):

    {"name": "length", "bits": 8}                              an unsigned integer
    {"name": "alt", "bits": 12, "signed": true,                two's complement; value = raw*scale + offset
     "scale": 25, "offset": -1000}
    {"name": "type", "bits": 4, "order": "lsb",                bits least significant first; `enum` adds "type.name"
     "enum": {"0": "ADV_IND", "2": "ADV_NONCONN_IND"}}
    {"name": "data", "type": "bytes", "bytes": "length - 1"}   bytes (a count or an expression over the fields before, or
                                                               "*": the group's whole bytes left; on build, the value's);
                                                               "reverse": true for an address sent low octet first
    {"name": "call", "type": "text", "bytes": 6, "shift": 1}   ASCII, each byte shifted right `shift` bits (AX.25), stripped;
                                                               "encoding": "prefixed": a first byte names the character set (EN 300 468 annex A);
                                                               "order": "lsb" on a bytes or text field: each byte sent
                                                               least significant bit first (the field's own key only)
    {"name": "freq", "type": "bcd", "bits": 32, "scale": 10}   BCD digits, then scale/offset; "mjd": a date ("2026-11-26"),
                                                               "time": BCD pairs ("12:34:56", 16 bits "12:34")
    {"name": "interval", "bits": 16, "endian": "little"}       the bytes sent low first (a multiple of 8 bits)
    {"name": "pid", "bits": 8, "if": "(control & 1) == 0"}     only if the expression holds over the fields before (per
                                                               frame; a definition's "when" is decided at load, by params)
    {"name": "pcr", "from": 48, "bits": 33}                    at a bit position (from the start of the schema or group)
    {"name": "ads", "fields": [...], "repeat": "*"}             a group: a dict; repeated: a list. repeat: a count, an
    {"name": "addr", "fields": [...], "until": "ext == 1"}      expression, or "*" (until the bits end); until: after each
                                                               element, stop when its fields make the expression true
    {"name": "fmt", "fields": [...], "bytes": "fmt_length"}     a sized group: exactly that many bytes (the rest skipped;
                                                               padded with zeros on build); with "repeat": "*" a list
                                                               filling them (its bytes are there for len() on build)
    {"name": "pipes", "fields": [...], "repeat": "n",          the first element of a repeated group whose fields have these
     "pick": {"match": {"id": 3}, "prefix": "pipe_"}}          values is also given field by field, under the prefix
                                                               ("pipe_start"), for what can't search a list (none: no
                                                               such names; a definition's param gives the value)
    {"name": "descs", "group": "descriptor", ...}              the definition's "groups": {"descriptor": [...]} as fields
    {"name": "code", "value": "3*hi + lo"}                     no bits: worked out from the fields before (on build from those
                                                               built, unless given: a later field's "if" may use it)
    {"name": "stuff", "align": 8}                              stuffing bits to a multiple of 8 from the group's start
    {"name": "count", "bits": 8, "tx": "len(items) - 1"}       on build, when not given: from the group's values (its lists
                                                               and a sized group's bytes are there for len())

Expressions are the definitions' (rpps._config.evaluate) over the fields read so far (a group's own first, then its
parents') and `left`, the bits not yet read. A field's `bits` may be an expression too.

parse(bits) gives (values, bits used) and raises Short when the bits end before the schema does (a header waiting for
the rest of its bits); build(values) gives the bits (transmit), fields not given taken from their "tx", else their
"default", else 0; an enum field may be given by name (`"mod.name": "psk/qpsk"`), a uint by its bits (a sequence of 0/1).
"""
import numpy as np

from .. import _config
from ..errors import ConfigError
from .. import _strings
_s = _strings.of(__name__)

class Short(Exception):
    """The bits ended before the schema did"""

KEYS = {"name", "bits", "from", "order", "signed", "scale", "offset", "enum", "type", "bytes", "reverse", "shift",
        "if", "fields", "value", "repeat", "until", "default", "tx", "align", "comment", "group", "encoding", "pick", "endian"}

# ---- A field's value by its type, from the wire and to it: (decode, encode). An integer type's decode(raw, n bits, field)
# -> (value, the number an "enum" names, or None) and encode(value, field) -> raw; a byte type's decode(data, field) ->
# value and encode(value, field) -> (data, the pad byte)

def _number(raw, n, f):
    if f.get("signed") and n and raw >> (n - 1):
        raw -= 1 << n
    return (raw*f["scale"] + f.get("offset", 0) if "scale" in f else raw + f.get("offset", 0)), raw

def _number_raw(v, f):
    return round((v - f.get("offset", 0))/f["scale"]) if "scale" in f else int(v) - f.get("offset", 0)

def _time_text(raw, n, f):
    return ":".join(f"{_from_bcd(raw >> s & 0xFF):02d}" for s in range(n - 8, -1, -8)), None

def _time_raw(v, f):
    raw = 0
    for x in ([int(x) for x in v.split(":")] if isinstance(v, str) else [int(v)]):
        raw = raw << 8 | _to_bcd(x)
    return raw

def _bytes_value(data, f):
    return data[::-1] if f.get("reverse") else data

def _bytes_data(v, f):
    data = bytes.fromhex(v) if isinstance(v, str) else bytes(v)
    return (data[::-1] if f.get("reverse") else data), b"\0"

def _text_value(data, f):
    if f.get("encoding") == "prefixed":
        return prefixed_text(data).rstrip(" \0")
    sh = int(f.get("shift", 0))
    return bytes(c >> sh for c in data).decode("ascii", "replace").rstrip(" \0")

def _text_data(v, f):
    if f.get("encoding") == "prefixed":
        return (v if isinstance(v, bytes) else prefixed_bytes(str(v))), b"\0"
    sh = int(f.get("shift", 0))
    return bytes((c << sh) & 0xFF for c in str(v).encode("ascii")), bytes([(32 << sh) & 0xFF])

INTEGERS = {"uint": (_number, _number_raw), # Sized in bits
            "bcd": (lambda raw, n, f: _number(_from_bcd(raw), n, f), lambda v, f: _to_bcd(_number_raw(v, f))),
            "mjd": (lambda raw, n, f: (mjd_date(raw), None), lambda v, f: mjd_of(v) if isinstance(v, str) else int(v)),
            "time": (_time_text, _time_raw)}
BYTES = {"bytes": (_bytes_value, _bytes_data), "text": (_text_value, _text_data)} # Sized in bytes

class Schema:
    def __init__(self, fields, order="msb", name="fields", groups=None):
        self.name, self.order = name, order
        if order not in ("msb", "lsb"):
            raise ConfigError(_s.one_of(what=f"{name}: order", choices=('msb', 'lsb'), got=order))
        self.fields = _expand([dict(f) for f in fields], dict(groups or {}), name, ())
        for f in self._all(self.fields):
            bad = set(f) - KEYS
            if "name" not in f or bad:
                raise ConfigError(_s.a_field_needs_a_name_and(name=name, sorted_keys=sorted(KEYS), f=f))
            if "align" in f:
                if set(f) - {"name", "align", "if", "comment"} or not isinstance(f["align"], int) or f["align"] < 1:
                    raise ConfigError(_s.field_an_align_field_takes_a(name=name, f_name=f['name']))
                continue
            if "value" in f:
                if set(f) - {"name", "value", "if", "comment"}:
                    raise ConfigError(_s.field_a_value_field_takes_its(name=name, f_name=f['name']))
                continue
            pick = f.get("pick")
            if pick is not None and ("fields" not in f or "repeat" not in f and "until" not in f or "bytes" in f
                                     or set(pick) != {"match", "prefix"} or not isinstance(pick["match"], dict)):
                raise ConfigError(_s.field_pick_is_a_repeated_group(name=name, f_name=f['name']))
            if "fields" in f and "bytes" in f and ("until" in f or f.get("repeat", "*") != "*"):
                raise ConfigError(_s.field_a_sized_group_bytes_repeats(name=name, f_name=f['name']))
            kind = f.get("type", "uint")
            if kind not in (*INTEGERS, *BYTES):
                raise ConfigError(_s.field_type_is_bytes_or_text(name=name, f_name=f['name'], join_integers=', '.join(INTEGERS), kind=kind))
            if "fields" not in f and kind in INTEGERS and "bits" not in f:
                raise ConfigError(_s.field_needs_bits(name=name, f_name=f['name']))
            if kind in ("time", "mjd") and ("scale" in f or "offset" in f or "enum" in f):
                raise ConfigError(_s.field_takes_no_scale_offset_or(name=name, f_name=f['name'], kind=kind))
            if f.get("encoding", "ascii") not in ("ascii", "prefixed") or ("encoding" in f and kind != "text"):
                raise ConfigError(_s.field_encoding_ascii_or_prefixed_is(name=name, f_name=f['name']))
            if kind not in INTEGERS and "bytes" not in f and "fields" not in f:
                raise ConfigError(_s.field_needs_bytes(name=name, f_name=f['name'], kind=kind))
            if f.get("order", order) not in ("msb", "lsb"):
                raise ConfigError(_s.field_order_is_msb_or_lsb(name=name, f_name=f['name']))

    @staticmethod
    def _all(fields):
        for f in fields:
            yield f
            if "fields" in f:
                yield from Schema._all(f["fields"])

    @property
    def top(self):
        """The names of the top-level fields"""
        return [f["name"] for f in self.fields]

    def _leading(self):
        """(bits, fields) ahead of the first field whose size or presence the bits themselves say"""
        n = 0
        for k, f in enumerate(self.fields):
            if "value" in f and "if" not in f:
                continue
            if "fields" in f or "if" in f or "from" in f or "align" in f:
                return n, k
            bits = f.get("type", "uint") in INTEGERS
            size = f.get("bits") if bits else f.get("bytes")
            if not isinstance(size, int):
                return n, k
            n += size if bits else 8*size
        return n, len(self.fields)

    @property
    def lead_bits(self):
        """Bits every frame of the schema has: its fields ahead of the first conditional, repeated or sized one"""
        return self._leading()[0]

    @property
    def fixed_bits(self):
        """Bits of the schema when every field has a fixed size and none is conditional or repeated, else None"""
        n, k = self._leading()
        return n if k == len(self.fields) else None

    # ---- receive

    def parse(self, bits, scope=None):
        """(values, bits used) of the schema read from `bits`; raises Short when they end first"""
        b = np.asarray(bits).astype(bool).reshape(-1)
        vals, used = self._group(self.fields, b, 0, dict(scope or {}))
        return vals, used

    def spans(self, bits, scope=None):
        """[(name, first bit, bits)] of the fields `parse` reads from `bits`, in the order read: a group's as
        "group.field", a repeated group's as "group[0].field". Those read before the bits end, when they end first"""
        b = np.asarray(bits).astype(bool).reshape(-1)
        seen: list = []
        try:
            self._group(self.fields, b, 0, dict(scope or {}), seen)
        except Short:
            pass
        return seen

    def _eval(self, e, scope, at, n):
        if isinstance(e, (int, float)) and not isinstance(e, bool):
            return e
        return _config.evaluate(e, {**scope, "left": n - at}, self.name)

    def _group(self, fields, b, start, outer, seen=None, path=""):
        vals, at = {}, start
        for f in fields:
            # (the fields before as a scope only for a field with an expression to evaluate over them)
            plain = "if" not in f and "from" not in f and "fields" not in f and (
                isinstance(f.get("bits"), int) or isinstance(f.get("bytes"), int) or f.get("bytes") == "*")
            scope = None if plain else {**outer, **_flat(vals)}
            if "if" in f and not self._eval(f["if"], scope, at, len(b)):
                continue
            if "value" in f:
                vals[f["name"]] = self._eval(f["value"], scope, at, len(b))
                continue
            if "from" in f:
                at = start + int(self._eval(f["from"], scope, at, len(b)))
            name = f["name"]
            if "align" in f:
                at += -(at - start) % f["align"]
                if at > len(b):
                    raise Short(at)
                continue
            if "fields" in f:
                if "bytes" in f: # (a sized group: its bits only)
                    end = at + 8*int(self._eval(f["bytes"], scope, at, len(b)))
                    if end > len(b):
                        raise Short(end)
                    if "repeat" in f: # A list filling the bytes
                        items = []
                        while at < end:
                            item, nxt = self._group(f["fields"], b[:end], at, scope, seen, f"{path}{name}[{len(items)}].")
                            if nxt <= at:
                                raise ConfigError(_s.repeats_without_reading_any_bits(name=self.name, name_2=name))
                            items.append(item)
                            at = nxt
                        vals[name] = items
                    else:
                        vals[name], _ = self._group(f["fields"], b[:end], at, scope, seen, f"{path}{name}.")
                    at = end
                    continue
                if "repeat" not in f and "until" not in f:
                    vals[name], at = self._group(f["fields"], b, at, scope, seen, f"{path}{name}.")
                    continue
                rep = f.get("repeat")
                count = None if rep in (None, "*") else int(self._eval(rep, scope, at, len(b)))
                items = []
                while count is None or len(items) < count:
                    if count is None and "until" not in f and at >= len(b):
                        break # "*": to the end of the bits
                    item, at = self._group(f["fields"], b, at, scope, seen, f"{path}{name}[{len(items)}].")
                    items.append(item)
                    if "until" in f and self._eval(f["until"], {**scope, **_flat(item)}, at, len(b)):
                        break
                    if len(items) > len(b) + 1:
                        raise ConfigError(_s.repeats_without_reading_any_bits(name=self.name, name_2=name))
                vals[name] = items
                pick = f.get("pick")
                if pick:
                    hit = next((x for x in items if all(x.get(k) == v for k, v in pick["match"].items())), None)
                    vals.update({pick["prefix"] + k: v for k, v in (hit or {}).items()})
                continue
            kind = f.get("type", "uint")
            if kind in INTEGERS:
                n = int(self._eval(f["bits"], scope, at, len(b)))
            elif f["bytes"] == "*":
                n = (len(b) - at)//8*8
            else:
                n = 8*int(self._eval(f["bytes"], scope, at, len(b)))
            if n < 0:
                raise ValueError(_s.is_bits_long(name=self.name, name_2=name, n=n))
            if at + n > len(b):
                raise Short(at + n)
            if seen is not None:
                seen.append((path + name, at, n))
            seg = b[at:at + n]
            at += n
            if kind in INTEGERS:
                if f.get("endian") == "little": # (bytes sent low first: the integer's own order within each)
                    seg = seg.reshape(-1, 8)[::-1].reshape(-1)
                order = f.get("order", self.order)
                vals[name], number = INTEGERS[kind][0](_integer(seg, order == "lsb"), n, f)
                if "enum" in f and number is not None:
                    vals[f"{name}.name"] = f["enum"].get(str(number))
            else:
                data = np.packbits(seg.astype(np.uint8), bitorder="little" if f.get("order") == "lsb" else "big").tobytes()
                vals[name] = BYTES[kind][0](data, f)
        return vals, at

    # ---- transmit

    def build(self, values, scope=None):
        """The bits of these values (see the module for fields not given); scope: values expressions may name too"""
        out = []
        self._build(self.fields, dict(values or {}), dict(scope or {}), out)
        return np.concatenate(out).astype(bool) if out else np.zeros(0, bool)

    def _build(self, fields, values, outer, out):
        scope, first = dict(outer), len(out)
        for f in fields:
            name = f["name"]
            if "if" in f and not _config.evaluate(f["if"], {**scope, "left": 0}, self.name):
                continue
            if "value" in f:
                scope[name] = values[name] if name in values else _config.evaluate(f["value"], {**scope, "left": 0}, self.name)
                continue
            if "from" in f:
                raise ConfigError(_s.a_schema_with_from_positions_is(name=self.name))
            if "align" in f:
                n = sum(len(x) for x in out[first:])
                out.append(np.zeros(-n % f["align"], bool))
                continue
            if "fields" in f:
                if "bytes" in f: # (a sized group, or a list filling its bytes)
                    bits = self._sized(f, values, scope)
                    nb = int(_config.evaluate(f["bytes"], {**scope, "left": 0}, self.name)) if isinstance(f["bytes"], str) else f["bytes"]
                    if len(bits) > 8*nb:
                        raise ValueError(_s.is_bits_more_than_its_bytes(name=self.name, name_2=name, len_bits=len(bits), nb=nb))
                    out.append(np.concatenate((bits, np.zeros(8*nb - len(bits), bool))))
                    continue
                v = values.get(name, [] if ("repeat" in f or "until" in f) else {})
                for item in (v if isinstance(v, list) else [v]):
                    self._build(f["fields"], dict(item), scope, out)
                continue
            kind = f.get("type", "uint")
            if name in values:
                v = values[name]
            elif "tx" in f:
                v = _config.evaluate(f["tx"], self._tx_scope(fields, values, scope), self.name)
            elif "enum" in f and f"{name}.name" in values:
                back = {str(k): int(r) for r, k in f["enum"].items()}
                key = str(values[f"{name}.name"])
                if key not in back:
                    raise ConfigError(_s.has_no_value_named(name=self.name, name_2=name, v_key=key, sorted_back=sorted(back)))
                v = back[key]
            else:
                v = f.get("default", 0 if kind in INTEGERS else b"")
            if kind in INTEGERS:
                n = int(_config.evaluate(f["bits"], {**scope, "left": 0}, self.name)) if isinstance(f["bits"], str) else f["bits"]
                if isinstance(v, (list, tuple, np.ndarray)): # (its bits)
                    seq = np.asarray(v).astype(bool).reshape(-1)
                    if len(seq) != n:
                        raise ValueError(_s.is_bits_given(name=self.name, name_2=name, n=n, len_seq=len(seq)))
                    out.append(seq)
                    scope[name] = int("".join("1" if x else "0" for x in seq) or "0", 2)
                    continue
                raw = INTEGERS[kind][1](v, f)
                raw &= (1 << n) - 1
                idx = np.arange(n) if f.get("order", self.order) == "lsb" else np.arange(n - 1, -1, -1)
                bits = np.array([(raw >> int(i)) & 1 for i in idx], dtype=bool)
                out.append(bits.reshape(-1, 8)[::-1].reshape(-1) if f.get("endian") == "little" else bits)
                scope[name] = v
            else:
                data, pad = BYTES[kind][1](v, f)
                if f["bytes"] != "*":
                    nb = f["bytes"] if isinstance(f["bytes"], int) else int(_config.evaluate(f["bytes"], {**scope, "left": 0}, self.name))
                    data = data[:nb].ljust(nb, pad)
                out.append(np.unpackbits(np.frombuffer(data, np.uint8),
                                         bitorder="little" if f.get("order") == "lsb" else "big").astype(bool))
                scope[name] = v

    def _sized(self, f, values, scope):
        """A sized group's bits, built (unpadded); a list filling its bytes: its items'"""
        part = []
        v = values.get(f["name"], [] if "repeat" in f else {})
        for item in (v if "repeat" in f else [v]):
            self._build(f["fields"], dict(item), scope, part)
        return np.concatenate(part).astype(bool) if part else np.zeros(0, bool)

    def _tx_scope(self, fields, values, scope):
        """What a field's "tx" sees: the fields so far, the group's values given (lists too), its groups' lists (empty when
        not given) and its sized groups' bytes"""
        env = {**{k: v for k, v in values.items() if not isinstance(v, dict)}, **scope, "left": 0}
        for g in fields: # (a prefixed text's bytes, for its length)
            if g.get("encoding") == "prefixed" and isinstance(values.get(g["name"]), str):
                env[g["name"]] = prefixed_bytes(values[g["name"]])
        for g in fields:
            if "fields" not in g or ("if" in g and not _config.evaluate(g["if"], env, self.name)):
                continue
            if "bytes" in g:
                bits = self._sized(g, values, scope)
                env[g["name"]] = np.packbits(np.concatenate((bits, np.zeros(-len(bits) % 8, bool)))).tobytes()
            elif "repeat" in g or "until" in g:
                env.setdefault(g["name"], [])
        return env

_DIGITS = bytes.maketrans(b"\x00\x01", b"01")

def _integer(bits, lsb):
    """The unsigned integer of a bool array, the first most significant (lsb: least), of any length"""
    s = bits.tobytes().translate(_DIGITS)
    return int(s[::-1] if lsb else s, 2) if s else 0

def _flat(vals):
    """The values a later expression can name: a group's scalars (lists and dicts are not numbers)"""
    return {k: v for k, v in vals.items() if not isinstance(v, (list, dict))}

def _expand(fields, groups, name, seen):
    """The fields with each `"group": g` given the definition's groups[g] as its fields"""
    for f in fields:
        if "group" in f:
            g = f.pop("group")
            if "fields" in f or g not in groups:
                raise ConfigError(_s.field_group_is_not_one_of(name=name, f_get_name=f.get('name'), g=g, sorted_groups=sorted(groups)))
            if g in seen:
                raise ConfigError(_s.group_contains_itself(name=name, g=g))
            f["fields"] = _expand([dict(x) for x in groups[g]], groups, name, seen + (g,))
        elif "fields" in f:
            f["fields"] = _expand([dict(x) for x in f["fields"]], groups, name, seen)
    return fields

def _from_bcd(raw):
    """The decimal number of BCD digits (a digit above 9 counted as it is)"""
    v, scale = 0, 1
    while raw:
        v, raw, scale = v + (raw & 15)*scale, raw >> 4, scale*10
    return v

def _to_bcd(v):
    out, sh = 0, 0
    for d in reversed(str(int(v))):
        out, sh = out | int(d) << sh, sh + 4
    return out

def mjd_date(mjd):
    """A Modified Julian Date as an ISO date (EN 300 468 annex C)"""
    import datetime
    return (datetime.date(1858, 11, 17) + datetime.timedelta(days=int(mjd))).isoformat()

def mjd_of(date):
    """The Modified Julian Date of an ISO date"""
    import datetime
    return (datetime.date.fromisoformat(date) - datetime.date(1858, 11, 17)).days

def prefixed_text(data):
    """A prefixed string (as EN 300 468 annex A): a first byte below 0x20 names its table (latin-1 stands in for ISO 6937, the
    default); emphasis codes go, 0x8A is a line break"""
    data = bytes(data)
    if not data:
        return ""
    b0, codec = data[0], "latin-1"
    if 1 <= b0 <= 0x0B:
        codec, data = f"iso8859_{b0 + 4}", data[1:]
    elif b0 == 0x10 and len(data) >= 3:
        codec, data = f"iso8859_{data[2]}", data[3:]
    elif b0 == 0x11:
        return data[1:].decode("utf-16-be", "replace")
    elif b0 == 0x15:
        return data[1:].decode("utf-8", "replace")
    elif b0 < 0x20:
        data = data[1:]
    data = bytes(c for c in data.replace(b"\x8a", b"\n") if not 0x80 <= c <= 0x9F)
    try:
        return data.decode(codec, "replace")
    except LookupError:
        return data.decode("latin-1")

def prefixed_bytes(text):
    """A prefixed string's bytes: as they are when printable ASCII, else UTF-8 after its table byte (0x15)"""
    if all(0x20 <= ord(c) < 0x7F for c in text):
        return text.encode("ascii")
    return b"\x15" + text.encode("utf-8")
