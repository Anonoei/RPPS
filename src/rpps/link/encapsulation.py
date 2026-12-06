"""PDUs encapsulated in variable length packets that fill frames, fragmented where they don't fit, by a definition

    {"link": "encapsulation", "name": "gse", "keep": {"protocol": [130]}}      receive: the PDUs with those values

A frame holds packets one after the other, then padding to its end; a packet never crosses into the next frame, so a
PDU too long for what is left is sent in fragments (config/encapsulation/<name>.json, `rpps.link.load_encapsulation`):

    "header": [{"name": "s", "bits": 1}, ...],     every packet's fixed header, most significant bit first (whole bytes)
    "padding": "s == 0 and e == 0 and lt == 0",    a header that says the rest of the frame is padding
    "length": "length",                            the header field with the bytes that follow the header
    "first": "s == 1", "last": "e == 1",           whether a packet starts and ends its PDU
    "id": {"bytes": 1, "when": "first == 0 or last == 0"},       the fragments' common number, first after the header
    "total": {"bytes": 2, "when": "first == 1 and last == 0"},   next: the bytes of the PDU's fields and data
    "fields": [{"name": "protocol", "bytes": 2},   the PDU's own fields, at its start: integers, or "type": "hex" bytes;
               {"name": "label", "bytes": "[6, 3, 0, 0][lt]", "type": "hex", "reuse": "lt == 3"}],  "reuse": the last one's
    "check": "crc32_mpeg2",                        a fragmented PDU's CRC, after its data, over "total", fields and data
    "tx": {"s": "first", "e": "last", "lt": "..."} the header's other fields to send: expressions over `first`, `last`
                                                   (0 or 1) and `<field>_bytes` (the PDU's fields' lengths)

Expressions over a packet see its header's fields; after "padding", "first" and "last", also `first` and `last`.

Receiving takes each frame (its start where a profile's header says one starts: the step's `frame` control); every whole
PDU is a message (kind: the step's id; its fields and `length`), a fragmented one whose check fails a failed message. The
PDUs whose fields have the `keep` values (all: none given) come out, each published as a frame of its own ({"frame": k,
its integer fields, "pdu_bits"}) so the steps after (a table's header) read each by itself. A PDU sent whole has no
check of its own: its crc_ok is None.

Transmitting a stream of frames is the operator's `pack(pdus, size)`: the PDUs across frames of `size` bytes, each
padded to its end (what a profile's header then frames). `*` refuses: a Data does not say where its PDUs are.
"""
import numpy as np

from .. import _config
from ..base import Digital, dtype
from ..base.rpps import Pipe
from ..base.types import Category, Rep
from ..base.control import publish, anchor, emit
from ..errors import ConfigError

KEYS = ("header", "padding", "length", "first", "last", "id", "total", "fields", "check", "tx")


class Definition:
    """An encapsulation's packets (see the module)"""
    def __init__(self, name, obj):
        self.name = name
        missing = [k for k in ("header", "padding", "length", "first", "last", "id", "total", "fields") if k not in obj]
        if missing:
            raise ConfigError(f"encapsulation {name}: needs {missing}")
        self.header = [(f["name"], int(f["bits"])) for f in obj["header"]]
        bits = sum(b for _, b in self.header)
        if bits % 8 or obj["length"] not in dict(self.header):
            raise ConfigError(f"encapsulation {name}: the header is whole bytes, one field of them the \"length\"")
        self.head_bytes, self.length = bits//8, obj["length"]
        self.longest = (1 << dict(self.header)[self.length]) - 1
        self.padding, self.first, self.last = obj["padding"], obj["first"], obj["last"]
        self.id, self.total, self.fields = dict(obj["id"]), dict(obj["total"]), [dict(f) for f in obj["fields"]]
        self.tx = dict(obj.get("tx") or {})
        self.check = _config.load_ref(f"crc/{obj['check']}").encoder if obj.get("check") else None
        self.check_name = obj.get("check")
        self.check_bytes = 0 if self.check is None else (self.check.width + 7)//8

    def value(self, expr, values):
        return _config.evaluate(str(expr), values, f"encapsulation {self.name}")

    def read_header(self, raw):
        word = int.from_bytes(raw, "big")
        out, left = {}, 8*self.head_bytes
        for name, bits in self.header:
            left -= bits
            out[name] = (word >> left) & ((1 << bits) - 1)
        return out

    def write_header(self, values):
        word = 0
        for name, bits in self.header:
            word = (word << bits) | (int(values.get(name, 0)) & ((1 << bits) - 1))
        return word.to_bytes(self.head_bytes, "big")

    def crc(self, data):
        return int(self.check.compute(bytes(data))).to_bytes(self.check_bytes, "big")

    def split(self, header, data, last):
        """(the PDU's fields, its payload) of a PDU's bytes; `last`: the fields a "reuse" takes again"""
        fields, at = {}, 0
        for f in self.fields:
            n = int(self.value(f["bytes"], header))
            raw = data[at:at + n]
            at += n
            if "reuse" in f and self.value(f["reuse"], header):
                raw = last.get(f["name"], b"")
            elif "reuse" in f and raw:
                last[f["name"]] = raw
            fields[f["name"]] = raw.hex() if f.get("type") == "hex" else int.from_bytes(raw, "big")
        return fields, data[at:]


# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_config.declare_definition("encapsulation", {"header": "list! every packet's fields", "padding": "str! the padding's header", "length": "str! the length field",
    "first": "str! a PDU starts", "last": "str! it ends", "id": "dict! the fragments' number", "total": "dict! the PDU's bytes",
    "fields": "list! the PDU's own fields", "check": "str a fragmented PDU's CRC", "tx": "dict the header's fields to send"})

DOMAIN = _config.register_domain("encapsulation", {"encapsulation": Definition})

def load_encapsulation(name):
    """An encapsulation by name (config/encapsulation): `rp.link.load_encapsulation("gse")`"""
    return name if isinstance(name, Definition) else _config.load("encapsulation", name)


class Encapsulation(Pipe):
    """PDUs in packets that fill frames (see the module)"""
    STREAM_FLAGS = ("_start",)
    CATEGORY = Category.LINK
    CONTROLS = {"frame": "live"} # A frame starts here: what is left of the last is padding
    EMITS = True

    def __init__(self, definition, keep=None, name=None):
        self.spec = load_encapsulation(definition)
        self.keep = {k: set(v) for k, v in (keep or {}).items()}
        unknown = set(self.keep) - {f["name"] for f in self.spec.fields}
        if unknown:
            raise ConfigError(f"encapsulation {self.spec.name}: \"keep\" names {sorted(unknown)}, not a PDU's field")
        self.name = name or self.spec.name.split("/")[-1]
        self.check_name = self.spec.check_name
        self._start = True

    def __str__(self):
        return f"Encapsulation({self.spec.name}{', ' + str({k: sorted(v) for k, v in self.keep.items()}) if self.keep else ''})"

    def takes(self, encode):
        return {Rep.DATA, Rep.PACKETS}

    def pos_rate(self, decode):
        return None # (PDUs of varying length, measured)

    def control(self, frame=None):
        self._start = True

    def encode(self, data):
        raise ConfigError(f"encapsulation {self.spec.name}: transmitting is `pack(pdus, size)` (packets fill each frame)")

    def pack(self, pdus, size, ids=None):
        """Frames of `size` bytes carrying the PDUs [(payload bytes, {field: value})] in packets: whole where they fit,
        else fragmented (the first fragment as long as the frame allows, the rest in the next ones), every frame padded
        with zeros. ids: the fragments' numbers in turn (default 0, 1, 2...)"""
        spec = self.spec
        frames, cur = [], bytearray()
        def room():
            return size - len(cur)
        def close():
            nonlocal cur
            frames.append(bytes(cur) + bytes(size - len(cur)))
            cur = bytearray()
        def head(first, last, widths, body):
            values = {"first": int(first), "last": int(last), **widths}
            out = {k: spec.value(e, values) for k, e in spec.tx.items()}
            out[spec.length] = len(body)
            return spec.write_header(out) + body
        count = 0
        for data, given in pdus:
            data, widths, fields = bytes(data), {}, b""
            for f in spec.fields:
                v = given.get(f["name"])
                if f.get("type") == "hex":
                    raw = bytes(v or b"")
                else:
                    raw = int(v).to_bytes(int(spec.value(f["bytes"], {})), "big")
                widths[f"{f['name']}_bytes"] = len(raw)
                fields += raw
            body = fields + data
            if len(body) > spec.longest:
                raise ValueError(f"encapsulation {spec.name}: a PDU over {spec.longest} bytes with its fields")
            h = spec.head_bytes
            if room() < h + len(fields) + 1: # (no room for this packet's header and a byte: the next frame)
                close()
            if h + len(body) <= room():
                cur += head(True, True, widths, body)
                continue
            if spec.check is None:
                raise ValueError(f"encapsulation {spec.name}: a PDU that does not fit a frame, and no \"check\" to fragment")
            total = len(body).to_bytes(int(spec.total["bytes"]), "big")
            rest = body + spec.crc(total + body)
            first = True
            number = (ids[count % len(ids)] if ids else count) % (1 << 8*int(spec.id["bytes"]))
            number = int(number).to_bytes(int(spec.id["bytes"]), "big")
            count += 1
            while rest:
                lead = number + (total if first else b"")
                if room() < h + len(lead) + 1:
                    close()
                n = min(len(rest), room() - h - len(lead), spec.longest - len(lead))
                cur += head(first, n == len(rest), widths, lead + rest[:n])
                rest, first = rest[n:], False
                if rest:
                    close()
        if cur or not pdus:
            close()
        return frames

    def _state(self, ctx):
        key = (self, "rx")
        st = ctx.get(key)
        if st is None:
            st = ctx[key] = {"buf": np.zeros(0, bool), "pos": None, "frags": {}, "k": 0, "last": {}}
        return st

    def decode(self, data):
        spec = self.spec
        ctx = dict(data.ctx)
        st = dict(self._state(ctx))
        ctx[(self, "rx")] = st
        x = np.asarray(data.bits()).astype(bool)
        est = data.meta.stream.est.setdefault(self.name, {"pdus": 0, "crc_failed": 0, "lost": 0})
        if self._start or st["pos"] is None: # A new frame: what the last left was padding
            self._start = False
            st["buf"], st["pos"] = x[:0], data.meta.pos
        st["buf"] = np.concatenate((st["buf"], x))
        h = 8*spec.head_bytes
        out, n_out = [], 0
        while True:
            buf = st["buf"]
            if len(buf) < h:
                break
            header = spec.read_header(np.packbits(buf[:h]).tobytes())
            if spec.value(spec.padding, header): # The rest of the frame
                st["buf"], st["pos"] = buf[:0], st["pos"] + len(buf)
                break
            end = h + 8*header[spec.length]
            if len(buf) < end:
                break
            body = np.packbits(buf[h:end]).tobytes()
            at = st["pos"]
            st["buf"], st["pos"] = buf[end:], st["pos"] + end
            pdu = self._packet(st, header, body, est, data.meta, at)
            if pdu is None:
                continue
            fields, payload, start, ok = pdu
            est["pdus"] += 1
            bits = np.unpackbits(np.frombuffer(payload, np.uint8)).astype(bool)
            emit(data.meta, self, self.name, {**fields, "length": len(payload)}, bits, ok, start)
            if all(fields[k] in v for k, v in self.keep.items()):
                publish(data.meta, self, {"frame": st["k"], **{k: v for k, v in fields.items() if isinstance(v, int)},
                                          "pdu_bits": len(bits)}, at=start, out=n_out)
                anchor(data.meta, self, start, n_out)
                st["k"] += 1
                out.append(bits)
                n_out += len(bits)
        y = np.concatenate(out) if out else np.zeros(0, bool)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.DATA) # (PDUs: data a header after it reads)

    def _packet(self, st, header, body, est, meta, at):
        """(fields, payload, start position, ok) of the PDU this packet ends, or None. ok: True for one put together from
        fragments whose check passed; None for one sent whole, so a message's crc_ok never claims a check that didn't run"""
        spec = self.spec
        flags = {**header, "first": int(bool(spec.value(spec.first, header))), "last": int(bool(spec.value(spec.last, header)))}
        number, total = None, None
        if spec.value(spec.id["when"], flags):
            n = int(spec.id["bytes"])
            number, body = int.from_bytes(body[:n], "big"), body[n:]
        if spec.value(spec.total["when"], flags):
            n = int(spec.total["bytes"])
            total, body = body[:n], body[n:]
        last = st["last"] = dict(st["last"])
        if flags["first"] and flags["last"]:
            fields, payload = spec.split(header, body, last)
            return fields, payload, at, None
        if flags["first"]:
            st["frags"] = {**st["frags"], number: {"total": total, "data": body, "at": at, "header": header}}
            return None
        f = st["frags"].get(number)
        if f is None: # A fragment whose start was not seen
            est["lost"] += 1
            return None
        f = {**f, "data": f["data"] + body}
        st["frags"] = {k: v for k, v in st["frags"].items() if k != number}
        if not flags["last"]:
            st["frags"][number] = f
            return None
        n = spec.check_bytes
        data, crc = f["data"][:len(f["data"]) - n], f["data"][len(f["data"]) - n:]
        if len(data) != int.from_bytes(f["total"], "big") or (n and spec.crc(f["total"] + data) != crc):
            est["crc_failed"] += 1
            emit(meta, self, self.name, {"length": len(data)}, None, False, f["at"])
            return None
        fields, payload = spec.split(f["header"], data, last)
        return fields, payload, f["at"], True if n else None
