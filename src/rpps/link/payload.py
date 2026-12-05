"""Payload compression ("type": "deflate" or "lzs" in config/compression): each packet's bytes compressed, alone or with
a history kept from packet to packet

    {"type": "deflate", "wrap": "raw",      DEFLATE (RFC 1951) bare, in "zlib" (RFC 1950) or "gzip" (RFC 1952) wrapping
     "window": 15, "level": 6,
     "flush": "sync",                       how a packet's end is made: "sync" (an empty stored block; the stream goes
                                            on) or "finish" (the stream ends; each packet with no history is one)
     "end": false}                          the packet must hold the stream's end, and so its check (zlib, gzip)
    {"type": "lzs"}                         LZS (rpps.link.lzs)

and for either:

     "tail": "0x0000ffff",                  bytes left off every compressed packet: put back before decompressing, taken
                                            off compressing
     "history": false,                      true: copies reach into the packets before
     "max": 65536,                          the most bytes a packet may decompress to: more drops it
     "given": {...},                        what a layer before says of each packet (rpps.link.compression)
     "fields": [...],                       a header of whole bytes before the data (rpps.link.fields)
     "compressed": "p == 253",              packets that are compressed (default: all)
     "raw": {"if": "p == 33", "start": 0,   packets sent as they are that are still the stream's: given from byte
             "history_from": 0},            `start` (default: after the fields); with a history, their bytes from
                                            `history_from` (default: start) go into it
                                            Packets neither compressed nor raw pass through as they are
     "check": {"crc": "lcb", "at": "end"},  a config/crc check over the decompressed bytes, at the packet's end or right
                                            after the fields ("start")
     "count": "seq", "modulo": 256,         a compressed packet's sequence number, which raw ones advance too
     "first": 1,                            the number a stream starts with: another means its start was missed
     "reset": "ra == 1",                    the history was cleared before this packet (also: control(reset=1))
     "tx": {...}                            how to compress (below)

Expressions see the given values, the fields, `size` (the packet's bytes) and `b0`, `b1` (its first bytes).

**Trust.** With a history, a packet that fails (corrupt, too large, its check, a count that skips, control(lost=1))
leaves the history untrusted: packets are dropped ("untrusted") until a reset. Without one each packet stands
alone.

**tx**:

    {"if": "protocol < 16384",              packets compressed (others pass; a raw one when `raw` is defined)
     "history_from": "1 if b0 == 0 else 0", the packet's bytes from here are compressed (the leading ones are not kept)
     "fields": {"seq": "n % 256"},          the header of a compressed packet, over the given values, size, b0, b1, `n`
                                            (packets of the stream so far, plus `first`) and `reset` (1: history cleared)
     "raw_fields": {...},                   a raw packet's header; without it raw packets go as they are
     "expand": false,                       send a packet raw (or pass it) when compressing doesn't make it smaller
     "restart": true,                       a reset starts the count again at `first`
     "sends": {"compressed": {...}, "raw": {...}, "pass": {...}}}      published with each

Shipped: `deflate_raw` (a datagram each: RFC 2394, IPComp), `deflate_zlib`, `deflate_gzip`, `deflate_ppp` (RFC 1979),
`lzs_raw` (RFC 2395), `lzs_ppp` (RFC 1974, sequence numbers), `lzs_ppp_dcp` (RFC 1967)."""
import zlib

import numpy as np

from ..errors import ConfigError
from . import lzs
from .compression import Compression
from .fields import Schema, Short

KEYS = ("wrap", "window", "level", "flush", "end", "tail", "history", "max", "fields", "compressed", "raw", "check",
        "count", "modulo", "first", "reset", "tx")

class _Deflate:
    """DEFLATE over zlib. A state is a zlib object (copied before use) or None: nothing yet"""
    def __init__(self, name, spec, history):
        wrap, window = spec.get("wrap", "raw"), int(spec.get("window", 15))
        if wrap not in ("raw", "zlib", "gzip") or not 9 <= window <= 15:
            raise ConfigError(f"compression {name}: wrap is raw, zlib or gzip, window 9 to 15")
        self.wbits = {"raw": -window, "zlib": window, "gzip": 16 + window}[wrap]
        self.level, self.end, self.history = int(spec.get("level", 6)), bool(spec.get("end", False)), history
        flush = spec.get("flush", "sync")
        if flush not in ("sync", "finish") or (history and flush == "finish"):
            raise ConfigError(f"compression {name}: flush is sync or finish (a history needs sync)")
        self.flush = zlib.Z_SYNC_FLUSH if flush == "sync" else zlib.Z_FINISH
        self.raw = wrap == "raw"
        self.checks = self.end and not self.raw # (the wrapping's own check, read at the stream's end)

    def decompress(self, data, state, limit):
        """(bytes, why not, the state after)"""
        d = zlib.decompressobj(self.wbits) if state is None else state.copy()
        try:
            out = d.decompress(data, limit + 1)
        except zlib.error:
            return None, "corrupt", state
        if len(out) > limit or d.unconsumed_tail:
            return None, "too large", state
        if self.end and not d.eof:
            return None, "truncated", state
        return out, None, d if self.history and not d.eof else None

    def add(self, data, state):
        """The state after bytes that went uncompressed: a stored block of them (RFC 1979), between two packets"""
        if not self.raw:
            raise ConfigError("compression: a history takes uncompressed packets only with \"wrap\": \"raw\"")
        d = zlib.decompressobj(self.wbits) if state is None else state.copy()
        for i in range(0, len(data), 65535):
            piece = data[i:i + 65535]
            n = len(piece).to_bytes(2, "little")
            d.decompress(b"\0" + n + bytes(x ^ 0xFF for x in n) + piece)
        return d

    def compress(self, data, state):
        """(bytes, the state after)"""
        c = zlib.compressobj(self.level, zlib.DEFLATED, self.wbits) if state is None else state.copy()
        out = c.compress(data) + c.flush(self.flush)
        return out, c if self.history else None

class _Lzs:
    """LZS. A state is the history bytes or None"""
    checks = False
    def __init__(self, name, spec, history):
        self.history = history

    def decompress(self, data, state, limit):
        out, why = lzs.decompress(data, state or b"", limit)
        if why is not None:
            return None, why, state
        return out, None, self.add(out, state) if self.history else None

    def add(self, data, state):
        return ((state or b"") + data)[-lzs.WINDOW:]

    def compress(self, data, state):
        return lzs.compress(data, state or b""), self.add(data, state) if self.history else None

class PayloadCompression(Compression):
    """Payload compression by a definition (see module): `packet * op` compresses, `bits / op` decompresses"""

    def __init__(self, name, spec):
        self._init(name, spec, KEYS)
        self.CONTROLS = {**self.CONTROLS, "reset": "live"}
        self.history = bool(spec.get("history", False))
        self.algorithm = (_Deflate if spec["type"] == "deflate" else _Lzs)(name, spec, self.history)
        t = spec.get("tail", "0x")
        self.tail = bytes.fromhex(t[2:] if t.startswith("0x") else t)
        self.max = int(spec.get("max", 65536))
        self.fields = Schema(spec.get("fields", []), "msb", f"compression {name} fields")
        self.compressed, self.raw = spec.get("compressed", 1), spec.get("raw")
        if self.raw is not None and (set(self.raw) - {"if", "start", "history_from", "history"} or "if" not in self.raw):
            raise ConfigError(f"compression {name}: raw takes if, start, history_from and history")
        check = spec.get("check")
        self.check, self.check_at = None, None
        if check:
            from .serial import load
            self.check = load(f"crc/{check['crc']}").encoder
            self.check_at, self.check_name = check.get("at", "end"), check["crc"]
            if self.check_at not in ("start", "end"):
                raise ConfigError(f"compression {name}: a check is at the start or the end")
        self.count = spec.get("count")
        self.modulo = int(spec.get("modulo", 0)) or 1 << 32
        self.first, self.reset = spec.get("first"), spec.get("reset")
        self.tx = spec.get("tx", {})

    def control(self, frame=None, length=None, lost=None, reset=None, **given):
        super().control(frame, length, lost, **given)
        if reset:
            self._events = self._events | {"reset"}

    # ---- state: {"h": the algorithm's history, "ok": trusted, "n": the next count, "new": nothing seen yet}

    def _new(self, encode):
        return {"h": None, "ok": True, "n": None, "new": True}

    def _lost(self, st):
        if self.history:
            st["state"] = {"h": None, "ok": False, "n": None, "new": False}

    def _scope(self, packet, values):
        return {**values, "size": len(packet), "b0": packet[0] if packet else 0, "b1": packet[1] if len(packet) > 1 else 0}

    # ---- receive

    def _rx(self, st, packet, values, events):
        scope = self._scope(packet, values)
        try:
            got, used = self.fields.parse(np.unpackbits(np.frombuffer(packet, np.uint8)), scope) if self.fields.fields \
                else ({}, 0)
        except (Short, ValueError):
            self._lost(st)
            return None, {}, {}, "invalid"
        fields = {k: v for k, v in got.items() if not isinstance(v, (list, dict))}
        scope.update(fields)
        start = (used + 7)//8
        compressed = bool(self._ev(self.compressed, scope))
        raw = not compressed and self.raw is not None and bool(self._ev(self.raw["if"], scope))
        gives = dict(values)
        if not (compressed or raw):
            if "reset" in events:
                self._events = self._events | {"reset"} # (for the next packet that is the stream's)
            return packet, {"type": "pass"}, gives, None
        fields = {"type": "compressed" if compressed else "raw", **fields}
        c = dict(st["state"])
        def store():
            st["state"] = c
        if "reset" in events or (self.reset is not None and self._ev(self.reset, scope)):
            c = {"h": None, "ok": True, "n": None, "new": False}
        if self.count is not None and self.history:
            try:
                n = self._ev(self.count, scope)
            except ConfigError: # (a raw packet without a number)
                if compressed:
                    raise
                n = None
            if n is None: # It advances the count all the same
                n = c["n"] if c["n"] is not None else self.first if c["new"] else None
                c["n"] = None if n is None else (n + 1) % self.modulo
            else:
                skipped = (c["n"] is not None and n != c["n"]) or (c["new"] and self.first is not None and n != self.first)
                c["n"] = (n + 1) % self.modulo
                if skipped:
                    c.update(ok=False, new=False)
                    store()
                    return None, fields, gives, "sequence"
        c["new"] = False
        if raw:
            a = self._ev(self.raw.get("start", start), scope)
            if self.history and c["ok"] and self.raw.get("history", True):
                c["h"] = self.algorithm.add(packet[self._ev(self.raw.get("history_from", a), scope):], c["h"])
            store()
            return packet[a:], fields, gives, None
        if not c["ok"]:
            store()
            return None, fields, gives, "untrusted"
        w = 0 if self.check is None else (self.check.width + 7)//8
        body = packet[start:]
        sent = b""
        if w:
            if len(body) < w:
                body, why = b"", "truncated"
            sent, body = (body[:w], body[w:]) if self.check_at == "start" else (body[-w:], body[:-w])
        out, why, h = self.algorithm.decompress(body + self.tail, c["h"], self.max)
        if why is None and w and self.check.to_bytes(self.check.compute(out)) != sent:
            why = "check"
        if why is not None:
            c["ok"] = not self.history
            store()
            return None, fields, gives, why
        c["h"] = h
        store()
        if w or self.algorithm.checks:
            fields["checked"] = True
        return out, fields, gives, None

    # ---- transmit

    def _tx(self, st, packet, values, events):
        c, tx = st["state"], self.tx
        reset = c["new"] or "reset" in events or "lost" in events
        n = (self.first or 0) if c["new"] or (reset and tx.get("restart")) else c["n"]
        h = None if reset else c["h"]
        scope = {**self._scope(packet, values), "n": n, "reset": int(reset)}
        a = self._ev(tx.get("history_from", 0), scope)
        plain = packet[a:]
        def done(kind, out, history):
            if kind != "pass": # (a packet that passes is not the stream's: nothing moves)
                st["state"] = {"h": history, "ok": True, "n": (n + 1) % self.modulo, "new": False}
            return out, {"type": kind}, {**values, **((tx.get("sends") or {}).get(kind) or {})}, None
        if not self._ev(tx.get("if", 1), scope) or len(plain) > self.max:
            return done("pass", packet, h)
        body, after = self.algorithm.compress(plain, h)
        if self.tail and body.endswith(self.tail):
            body = body[:-len(self.tail)]
        if self.check is not None:
            sent = self.check.to_bytes(self.check.compute(plain))
            body = sent + body if self.check_at == "start" else body + sent
        out = self._header(tx.get("fields"), scope) + body
        if len(out) < len(packet) or tx.get("expand", True):
            return done("compressed", out, after)
        if self.raw is None:
            return done("pass", packet, h)
        if "raw_fields" in tx:
            packet = self._header(tx["raw_fields"], scope) + packet
        # The receiver adds a raw packet to its history, or not: the compressor's goes the same way
        return done("raw", packet, after if self.raw.get("history", True) else h)

    def _header(self, exprs, scope):
        if not self.fields.fields:
            return b""
        bits = self.fields.build({k: self._ev(e, scope) for k, e in (exprs or {}).items()})
        return np.packbits(np.asarray(bits, np.uint8)).tobytes()
