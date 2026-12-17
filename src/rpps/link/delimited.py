"""Records behind checked delimiters: one frame holds several, each preceded by a short header that gives its length and
checks itself, so a damaged delimiter costs its record and the next one is found again (an aggregate of frames)

    {"link": "split", "id": "psdu",
     "skip": 16,                      bits at a frame's start before the records (a service field)
     "order": "lsb",                  each byte's bits sent least ("lsb") or most ("msb", default) significant first
     "delimiter": {"fields": [...],                      the delimiter (rpps.link.fields, fixed sizes),
                   "crc": "crc8_ieee80211n",             a crc definition over them, sent after them,
                   "after": [{"name": "signature", "bits": 8}],      and fields after the check
                   "match": "signature == 78"},          what a delimiter must also satisfy (over its fields)
     "length": "length",              a record's length in bytes, over the delimiter's fields (0: nothing follows)
     "align": 4,                      delimiters start a multiple of this many bytes from where the records start
     "check": "crc32_ieee",           each record's last bits: the check of the rest
     "bits": 8000,                    the records' area in bits (a controlled parameter; else to the frame's end)
     "delimited": true,               false (controlled): the area is one record, with no delimiter
     "pad_last": false,               transmitting, the last record too is padded to `align` (802.11ac and ah)
     "trailer": 6}                    transmitting, zero bits after the records (802.11's tail); a `pad_to` control
                                      pads them on to a multiple (its symbols)

A frame starts where a control applies (`frame`, `bits` or `delimited`: a profile's `controls`), else at the stream's
first bit, and ends after `bits` of records, at the next frame start or at the stream's end. In it a delimiter is read
at each aligned offset: one that checks, matches and whose record fits the area gives its record, and the next delimiter
follows it (rounded up to `align`); otherwise the offset `align` further is tried. Every record is a message (the step's
id) with its delimiter's fields and "index", its payload without the check, and crc_ok (None without a check); the good
ones come out, one after another, bytes most significant bit first. Counted in stream.est[id]: records, failed, skipped
(offsets that held no delimiter).

Transmitting, a frame's bits (a call's, from a frame start) are one record: the skipped bits (zeros), then its delimiter
(`length` a field's name: the record's bytes with its check; the other fields their "default" or "tx"), the record,
its check, the trailer and the pad. A delimiter whose `match` the fields built fail is refused.
"""
from types import SimpleNamespace

import numpy as np

from .. import _config
from ..base import Digital, dtype
from ..base.rpps import Pipe
from ..base.types import Category, Rep
from ..base.control import anchor, emit
from ..errors import ConfigError
from .fields import Schema

KEYS = {"link", "id", "comment", "skip", "order", "delimiter", "length", "align", "check", "bits", "delimited", "trailer", "pad_last"}
DELIMITER_KEYS = {"fields", "crc", "after", "match", "comment"}

class Delimited(Pipe):
    """Records behind checked delimiters (see module)"""
    CATEGORY = Category.LINK
    EMITS = True
    CONTROLS = {"frame": "live", "bits": "live", "delimited": "live", "pad_to": "live"}

    def __init__(self, spec, name="delimited"):
        from .serial import load
        if bad := sorted(set(spec) - KEYS):
            raise ConfigError(f"link delimited {name}: unknown keys {bad}; it takes {sorted(KEYS)}")
        self.name = name
        self.skip, self.align = int(spec.get("skip", 0)), 8*int(spec.get("align", 1))
        self.lsb = spec.get("order", "msb") == "lsb"
        if spec.get("order", "msb") not in ("msb", "lsb") or self.skip < 0 or self.align < 8:
            raise ConfigError(f"link delimited {name}: order is msb or lsb, skip 0 or more, align 1 or more")
        d = spec.get("delimiter")
        if not isinstance(d, dict) or "fields" not in d or set(d) - DELIMITER_KEYS or "length" not in spec:
            raise ConfigError(f"link delimited {name}: needs \"length\" and a \"delimiter\" with \"fields\" "
                              f"(takes {sorted(DELIMITER_KEYS)})")
        order = "lsb" if self.lsb else "msb"
        self.fields = Schema(d["fields"], order, f"delimited {name} fields")
        self.after = Schema(d.get("after", []), order, f"delimited {name} after")
        if self.fields.fixed_bits is None or self.after.fixed_bits is None:
            raise ConfigError(f"link delimited {name}: a delimiter's fields have fixed sizes")
        self.crc = load(f"crc/{d['crc']}").encoder if d.get("crc") else None
        self.match, self.length = d.get("match"), str(spec["length"])
        self.size = self.fields.fixed_bits + (self.crc.width if self.crc else 0) + self.after.fixed_bits
        self.check_name = spec.get("check")
        self.check = load(f"crc/{self.check_name}").encoder if self.check_name else None
        self.bits = None if spec.get("bits") is None else int(spec["bits"])
        self.delimited = bool(spec.get("delimited", True))
        self.trailer, self.pad_to = int(spec.get("trailer", 0)), None
        self.pad_last = bool(spec.get("pad_last", False))
        self._start = False

    def __str__(self):
        return f"Delimited({self.name})"

    def takes(self, encode):
        return {Rep.DATA, Rep.PACKETS}

    def pos_rate(self, decode):
        return None if decode else 1.0

    def control(self, frame=None, bits=None, delimited=None, pad_to=None):
        if pad_to is not None:
            self.pad_to = int(pad_to)
        if bits is not None:
            self.bits = int(bits)
        if delimited is not None:
            self.delimited = bool(delimited)
        self._start = True

    def encode(self, data):
        x = np.asarray(data.bits() if hasattr(data, "bits") else data.data).astype(bool).reshape(-1)
        out = []
        if len(x) or self._start:
            self._start = False
            sent = self._bytes(x) # (the bits as sent: the check is over these)
            if self.check is not None:
                sent = np.concatenate((sent, self.check.field(sent)))
            head = np.zeros(0, bool)
            if self.delimited:
                if len(sent) % 8 or not self.length.isidentifier():
                    raise ValueError(f"link delimited {self.name}: a record of whole bytes, its length a field's "
                                     f"name to transmit (not {self.length!r}, {len(sent)} bits)")
                head = self.fields.build({self.length: len(sent)//8})
                if self.crc is not None:
                    head = np.concatenate((head, self.crc.field(head)))
                head = np.concatenate((head, self.after.build({})))
                if self._delimiter(head) is None:
                    raise ConfigError(f"link delimited {self.name}: the delimiter built doesn't match {self.match!r}: "
                                      "give its fields a \"default\"")
            fill = -(len(head) + len(sent)) % self.align if self.pad_last and self.delimited else 0
            body = np.concatenate((np.zeros(self.skip, bool), head, sent, np.zeros(fill, bool)))
            n = len(body) + self.trailer
            out = [body, np.zeros(self.trailer + (-n % self.pad_to if self.pad_to else 0), bool)]
        y = np.concatenate(out) if out else np.zeros(0, bool)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, dict(data.ctx), rep=Rep.DATA)

    def _frame(self, base):
        """The state of a frame starting at position `base`: `held` bits from offset `low`, `at` the next offset to read"""
        return SimpleNamespace(held=np.zeros(0, bool), base=base, low=0, at=self.skip, index=0)

    def decode(self, data):
        ctx = dict(data.ctx)
        old = ctx.get((self, "rx"))
        st = SimpleNamespace(**vars(old)) if old is not None else self._frame(data.meta.pos)
        x = np.asarray(data.bits()).astype(bool).reshape(-1)
        out = SimpleNamespace(bits=[], n=0)
        est = data.meta.stream.est.setdefault(self.name, {"records": 0, "failed": 0, "skipped": 0})
        if self._start: # A new frame from this block's first bit: what the last one left is read to its end first
            self._start = False
            self._read(st, data.meta, out, est, True)
            st = self._frame(data.meta.pos)
        st.held = np.concatenate((st.held, x))
        self._read(st, data.meta, out, est, data.flush)
        ctx[(self, "rx")] = st
        y = np.concatenate(out.bits) if out.bits else np.zeros(0, bool)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.PACKETS)

    def _read(self, st, meta, out, est, last):
        """What can be decided of the frame's held bits; last: no more of this frame comes"""
        end = None if self.bits is None else self.skip + self.bits
        while True:
            n = min(st.at - st.low, len(st.held))
            st.held, st.low = st.held[n:], st.low + n
            if st.low < st.at: # (skipped bits that have not all come)
                return
            if end is not None and st.at >= end:
                st.held = st.held[:0] # (past the area: the frame's padding)
                st.low = st.at
                return
            have = len(st.held) if end is None else min(len(st.held), end - st.at)
            ended = last or (end is not None and st.at + have >= end)
            if not self.delimited: # The area is one record
                if ended and have >= 8:
                    n = have - have % 8
                    self._record(st, meta, out, est, {}, 0, n)
                    st.at += have
                    continue
                return
            if have < self.size:
                return
            fields = self._delimiter(st.held[:self.size])
            n = None
            if fields is not None:
                n = 8*int(_config.evaluate(self.length, fields, f"delimited {self.name} length"))
                if n < 0 or (end is not None and st.at + self.size + n > end):
                    n = None
            if n is not None and have < self.size + n:
                if not ended:
                    return
                n = None # (cut off by the frame's end)
            if n is None:
                est["skipped"] += 1
                st.at += self.align
                continue
            if n:
                self._record(st, meta, out, est, fields, self.size, n)
            st.at += -(-(self.size + n)//self.align)*self.align

    def _delimiter(self, bits):
        """A delimiter's fields, or None where it is none"""
        a = self.fields.fixed_bits
        w = self.crc.width if self.crc else 0
        if w and not np.array_equal(self.crc.field(bits[:a]), bits[a:a + w]):
            return None
        fields = {**self.fields.parse(bits[:a])[0]}
        if self.after.fixed_bits:
            fields.update(self.after.parse(bits[a + w:])[0])
        if self.match is not None and not _config.evaluate(self.match, fields, f"delimited {self.name} match"):
            return None
        return fields

    def _record(self, st, meta, out, est, fields, head, n):
        """The record of `n` bits after `head` delimiter bits at the held bits' start: a message, given out if good"""
        whole = st.held[:head + n]
        sent = whole[head:]
        ok, w = None, 0
        if self.check is not None:
            w = self.check.width
            if n < w:
                ok, w = False, 0
            else:
                ok = bool(np.array_equal(self.check.field(sent[:-w]), sent[-w:]))
        body = self._bytes(sent[:len(sent) - w])
        at = st.base + st.at
        parts = {"payload": (head, len(body))}
        if head:
            parts["header"] = (0, head)
        if w:
            parts["fcs"] = (head + len(body), w)
        emit(meta, self, None, {**fields, "index": st.index}, body, ok, at, frame=self._bytes(whole), parts=parts)
        st.index += 1
        if ok is False:
            est["failed"] += 1
            return
        est["records"] += 1
        anchor(meta, self, at + head, out.n)
        out.bits.append(body)
        out.n += len(body)

    def _bytes(self, bits):
        """Bits as sent to bytes most significant bit first"""
        if not self.lsb:
            return bits
        whole = len(bits)//8*8
        return np.concatenate((bits[:whole].reshape(-1, 8)[:, ::-1].reshape(-1), bits[whole:]))
