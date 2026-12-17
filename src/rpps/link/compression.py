"""Packet compression as link operators (config/compression, `{"link": "compression", "name": ...}`): header compression
against stored contexts (rpps.link.context) and payload compression (rpps.link.payload). Decoding decompresses, encoding
compresses, one packet of bytes at a time

    op = rp.link.load("compression/vj_ppp")
    op.control(ppp=0x2F)                        # what the header before says of the next packets (the definition's "given")
    out = rp.Data(packet) * op                  # compress; `bits / op` decompresses

**Packets.** Until a control gives a `length`, each call's data is one packet (as `packet * frame` is one frame). From
then on a packet starts at each control that gives `frame` or `length`, and is taken once its `length` bits have arrived,
however they are cut: a profile's header drives it ({"drive": {"id": {"frame": "bits", "length": "bits", ...}}}). A
packet cut short by the next or by the end of the stream is lost.

**Given.** A definition's `"given": {name: default}` are what a layer before says of a packet (a protocol number that
tells a compressed packet from a full one): controls of the step, and variables of the definition's expressions.

**Loss.** `control(lost=1)` says packets were lost before the next one; a packet a decoder before could not decode, or
that does not parse, says so too. What each operator then distrusts is its definition's.

**Checks.** A message's crc_ok is True only where a check ran on the packet given out (a header definition's "verify",
a payload's "check" or its stream's own), else None: nothing was checked. `check` names it.

**Status, never an exception.** A packet that can't be given back is dropped: its message has crc_ok False and
"dropped" (why) among its fields, and `est[id]` counts "packets", "dropped" and, per reason, "dropped.<reason>". Packets
given out are published as frames ({"frame", "packet_bits"}, and what the definition says is now true of them) for a step
after, and emitted as messages (kind: the step's id). Streams keep their state in the data's `ctx`.

State lives in the operator's stream; one operator both ways keeps the two directions apart."""
import numpy as np

from ..base import Digital, dtype
from ..base.rpps import Pipe, failed_of
from ..base.types import Category, Rep
from ..base.control import publish, anchor, emit
from .. import _config
from ..errors import ConfigError
from .. import _strings
_s = _strings.of(__name__)

class Compression(Pipe):
    """The shared part of the packet compression operators (see module): packets, controls, state and reporting.
    A subclass gives `_new(encode)` (a stream's state) and `_rx` / `_tx` (one packet)"""
    CATEGORY = Category.LINK
    EMITS = True
    check_name = None

    def _init(self, name, spec, keys):
        bad = set(spec) - set(keys) - {"type", "comment", "ref", "tags", "given", "params", "base"}
        if bad:
            raise ConfigError(_s.unknown_keys(where=f"compression {name}", bad=sorted(bad), known=sorted(keys)))
        self.name = name
        given = spec.get("given") or {}
        if {"frame", "length", "lost", "reset"} & set(given):
            raise ConfigError(_s.compression_given_may_not_name_frame(name=name))
        self.values = {k: int(v) for k, v in given.items()}
        self.CONTROLS = {"frame": "live", "length": "live", "lost": "live", **{k: "live" for k in self.values}}
        self.frame_len = None
        self._start = False
        self._events = set() # "lost", "reset": for the next packet

    def __str__(self):
        return f"{type(self).__name__}({self.name})"

    def takes(self, encode):
        return {Rep.DATA, Rep.PACKETS}

    def pos_rate(self, decode):
        return None # Packets change length: measured

    def control(self, frame=None, length=None, lost=None, **given):
        unknown = set(given) - set(self.values)
        if unknown:
            raise ConfigError(_s.compression_no_parameter_given(name=self.name, sorted_unknown=sorted(unknown), sorted_values=sorted(self.values)))
        self.values = {**self.values, **{k: int(v) for k, v in given.items() if v is not None}}
        if length is not None:
            self.frame_len = int(length)
        if frame is not None or length is not None:
            self._start = True
        if lost:
            self._events = self._events | {"lost"}

    def _ev(self, expr, scope):
        if isinstance(expr, int):
            return expr
        return _config.evaluate(str(expr), scope, f"compression {self.name}")

    def encode(self, data):
        """`packet * op`: compress"""
        return self._run(data, True)

    def decode(self, data):
        """`bits / op`: decompress"""
        return self._run(data, False)

    def _run(self, data, enc):
        ctx = dict(data.ctx)
        key = (self, "tx" if enc else "rx")
        st = ctx.get(key)
        st = dict(st) if st is not None else {"open": None, "k": 0, "state": self._new(enc)}
        ctx[key] = st
        x = np.asarray(data.bits()).astype(bool).reshape(-1)
        failed = failed_of(data)
        bad = np.zeros(len(x), bool) if failed is None else np.asarray(failed, bool).reshape(-1)
        pos = data.meta.pos
        name = self.name if not enc else f"{self.name}.tx"
        est = data.meta.stream.est.setdefault(name, {"packets": 0, "dropped": 0})
        out = [] # (position, bytes, what is now true of it)

        def packet(bits, failed_, at, values, events):
            if len(bits) % 8 or failed_:
                why = "failed" if failed_ else "invalid"
                self._lost(st)
                self._drop(data.meta, est, why, bits, at, {})
                return
            p = np.packbits(bits).tobytes()
            if enc:
                got = self._tx(st, p, values, events)
            else:
                if "lost" in events:
                    self._lost(st)
                got = self._rx(st, p, values, events)
            out_bytes, fields, gives, why = got
            checked = fields.pop("checked", False)
            if why is not None:
                self._drop(data.meta, est, why, bits, at, fields)
                return
            est["packets"] += 1
            y = np.unpackbits(np.frombuffer(out_bytes, np.uint8)).astype(bool)
            if not enc:
                emit(data.meta, self, None, fields, y, True if checked else None, at)
            out.append((at, y, gives))

        def cut_short():
            o = st["open"]
            if o is not None:
                st["open"] = None
                self._lost(st)
                self._drop(data.meta, est, "cut short", o["bits"], o["at"], {})

        if self.frame_len is None: # No lengths: this call's data is the packet
            if len(x):
                events, self._events = self._events, set()
                packet(x, bool(bad.any()), pos, self.values, events)
        else:
            if self._start:
                self._start = False
                cut_short()
                events, self._events = self._events, set()
                st["open"] = {"bits": x[:0], "failed": False, "at": pos, "n": self.frame_len, "values": dict(self.values),
                              "events": events}
            o = st["open"]
            if o is not None:
                take = max(0, min(len(x), o["n"] - len(o["bits"])))
                o = st["open"] = {**o, "bits": np.concatenate((o["bits"], x[:take])),
                                  "failed": o["failed"] or bool(bad[:take].any())}
                if len(o["bits"]) >= o["n"]:
                    st["open"] = None
                    packet(o["bits"], o["failed"], o["at"], o["values"], o["events"])
            if data.flush:
                cut_short()
        n_out, ys = 0, []
        for at, y, gives in out:
            publish(data.meta, self, {"frame": st["k"], "packet_bits": len(y), **gives}, at=at, out=n_out)
            anchor(data.meta, self, at, n_out)
            st["k"] += 1
            ys.append(y)
            n_out += len(y)
        y = np.concatenate(ys) if ys else np.zeros(0, bool)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.DATA if enc else Rep.PACKETS)

    def _drop(self, meta, est, why, bits, at, fields):
        est["dropped"] += 1
        key = f"dropped.{why}"
        est[key] = est.get(key, 0) + 1
        emit(meta, self, None, {**fields, "dropped": why}, bits, False, at)

    # ---- a subclass's. A stream's state is a dict whose values are replaced, never changed in place (a runner that
    # re-runs a stretch of stream keeps the state it had)

    def _new(self, encode):
        raise NotImplementedError

    def _lost(self, st):
        """Packets were lost before this point"""

    def _rx(self, st, packet, values, events):
        """(bytes out or None, message fields, published values, why dropped or None); the field "checked": True where a
        check passed on the bytes out"""
        raise NotImplementedError

    def _tx(self, st, packet, values, events):
        raise NotImplementedError

    @staticmethod
    def load(name, obj):
        t = obj.get("type")
        if t == "context":
            from .context import HeaderCompression
            return HeaderCompression(name, obj)
        if t in ("deflate", "lzs"):
            from .payload import PayloadCompression
            return PayloadCompression(name, obj)
        raise ConfigError(_s.one_of(what=f"compression {name}: type", choices=('context', 'deflate', 'lzs'), got=t))
