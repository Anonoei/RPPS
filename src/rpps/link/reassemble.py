"""Messages split across frames: fragments that each say where they belong, joined back into messages

    {"link": "reassemble", "id": "message",
     "params": [...], "defaults": {...},          what a header before it gives (as rpps.link.packets)
     "unit": 48,                                  bits of a fragment: a frame holds one after another (`slot`: which one,
                                                  from 0). Without it a frame's data is one fragment
     "fields": [...],                             a fragment's header, read from its start (rpps.link.fields)
     "data": {"from": "8", "bits": "8*n"},        the bits it adds (default: all after its fields)
     "active": "type == 4",                       fragments that take part at all (others are passed over)
     "channel": "vcid", "count": "fn", "modulo": 64,  streams kept apart, and their running counts
     ...how a message is told apart, below...
     "message": "msg_id",                         the message a fragment belongs to: another's drops the open one
     "length": "8*bytes",                         the message's bits, from its first fragment: complete there, cut to it
     "set": {"address": "8*high + slot//2"},      fields worked out from the first fragment, in order
     "check": "crc16_x25",                        a config/crc check over the whole message, its last bits
     "decoder": "bch/pocsag",                     a decoder before it that reports failures: a message none of whose
                                                  fragments failed is good (crc_ok True)
     "resync": true,                              with `count` and `last`: after a skip the channel's fragments are passed
                                                  over through the next `last`, so the tail of a message whose start was
                                                  lost is not one of its own (fragments that only say "more follow")
     "failed": "keep",                            a fragment that decoder failed: "skip" (default) or "keep"
     "max": 524288,                               bits a message may grow to
     "tx": {...}}                                 how it transmits, below

Expressions see the params, `slot`, and the fragment's fields (a group's own are not seen); `first`, `last` and `end`
also see `held`, the fragments the open message holds (0: none is open), for a numbering that its last fragment leaves
(M17 packets: `"first": "eof == 0 and n == 0 or eof == 1 and held == 0"`).

**Flags** (`first`, `last`, `end`, and `length`; at least one of them):

- `first`: this fragment starts a message. Without it, any fragment starts one when none is open.
- `last`: this fragment ends the open one, and is part of it.
- `end`: this fragment ends the open one and is not part of it (an idle word). Looked at first.

A message with no `last` and no `length` ends only where something else begins: at the next `first`, at an `end`, or
when the stream ends (a paging message: from its address word to the next address or idle word). With either, a `first`
or `end` while one is open means its end was lost: it is dropped.

**Segments** (`index`: the fragment's number from 0; `segments`: how many make the message):

    "index": "fn", "segments": "ft + 1", "order": "rising"

`"order": "rising"` (default) takes them 0, 1, 2...: one missing or out of place drops the message. `"any"` takes them
in whatever order until all are there (a message sent round and round, joined from wherever reception began); two
messages' segments can then mix, so give it a `message` id, a `count` or a `check`. A segment already held, its data
the same, is a duplicate; other data in its place starts a new message. The message's fields and `length` are segment
0's.

**Loss.** A fragment `count` (a frame or sequence number, `modulo` its range) that skips drops the channel's open
message; fragments of one frame may share a count. The same count and fragment again is a duplicate, passed over.
A fragment the decoder before failed (its `failed` mask) is as if never received ("skip": in flags mode every open
message is dropped, since whose it was is unknown), or, "keep", its data joins the open message (which is then bad:
crc_ok False) while it starts and ends nothing; its count is not read (taken as the next frame's). What was dropped, left over at the end or longer than `max` is counted:
`est[id]` has "fragments", "messages", "lost" (messages dropped), "duplicate", "orphan" (fragments of no open message),
"invalid" (too short for their fields or data, or a segment number out of range), "failed_fragments", "check_failed".

Every message is emitted (rpps.profile.message; kind: the step's id) at the place of its first fragment received, with
that fragment's fields and params, the `set` values, `channel` and `fragments` (how many); its payload the joined data,
the check taken off (parts: payload, fcs). crc_ok: the check's verdict; False with a failed fragment; True with a
`decoder` and none failed; else None. Messages not False come out, one after another, each published as a frame
({"frame", "message_bits"}) for a step after it (a link header that reads the joined message). A check that fails drops
the message from the output only.

A frame starts at each control (`frame`; `length`: its bits), so a step before it drives it: a frame sync, or a header
that gives the `params`. With a `unit`, fragments are taken as they arrive; without, the frame once it is whole (its
`length`), else at the next frame start. Bits before the first frame are passed over.

**Transmit** (`*`) cuts each message to fragments: its check appended, `split` bits each, every fragment its fields
(their `"tx"` expressions see `i`, the fragment from 0, `n`, how many, `bits`, the data it carries, `k`, the fragments its
channel has sent before it (a running count: `"tx": "k % 128"`), and the params: M17
packets' `"eof": "1 if i == n - 1 else 0"`) with its data placed at `data` `from` (over the fields, which then only hold
its place), padded to the data's bits and to the unit. What the fields' tx make of `index`, `segments`, `first` and
`last` is checked against the fragment's place. A message ends where the next frame starts (a control: a call with
params), at the end, or once it fills a fixed number of fixed segments. The step's `"tx"`:

    "tx": {"split": 20,               data bits a fragment carries, the last fewer (default: data bits)
           "tail": 128,               a last fragment of fewer bits than this goes with the one before it
           "frames": true,            a frame start is published with each fragment ({"frame", "fragment_bits"}), for a
                                      header after it whose frames they are
           "head": true,              the first fragment carries fields alone (POCSAG's address codeword): a message of
                                      no bits is that alone
           "cycle": true,             a message a frame, of which one fragment goes: the k-th message's segment
                                      k mod segments (M17's LICH: the link setup round and round)
           "fill": {"fields": {"flag": 0, "code": 1003832}},  a fragment where no message's is, its fields (or
                                      {"word", "bits"}: all of it); an `end` goes after each message only something
                                      else ends
           "place": "slot//2 == address % 8",     where a message's first fragment may go (`slot`, of the frame):
                                      filler until it holds
           "frame": 336}              bits a frame: filled at each frame start (a control's `frame`) from where the
                                      last began, and at the end (to a whole number of frames without frame starts) Shipped: `pocsag/paging` (address and message codewords of POCSAG batches). Packets a pointer finds in a stream of frames are another step: rpps.link.packets.
"""
import numpy as np

from ..base import Digital, dtype
from ..base.rpps import failed_of
from ..base.types import Rep
from ..base.control import publish, anchor, emit
from ..errors import ConfigError
from .fields import Schema, Short
from .packets import Framed

KEYS = {"link", "id", "comment", "params", "defaults", "unit", "fields", "data", "active", "channel", "count", "modulo",
        "first", "last", "end", "index", "segments", "order", "message", "length", "set", "check", "decoder", "failed", "max",
        "resync", "tx"}
TX_KEYS = {"split", "tail", "frames", "cycle", "head", "fill", "place", "frame", "comment"}

class Reassemble(Framed):
    """Messages joined from fragments (see module): `bits / Reassemble(spec)`, frames started by `control(frame=...)`"""
    KIND = "reassemble"
    STREAM_FLAGS = ("_start", "_new_frame")

    def __init__(self, spec, name="reassemble"):
        spec = dict(spec)
        bad = set(spec) - KEYS
        where = f"link reassemble {name}"
        if bad:
            raise ConfigError(f"{where}: unknown keys {sorted(bad)}; it takes {sorted(KEYS)}")
        self._framed(spec, name)
        self.unit = None if spec.get("unit") is None else int(spec["unit"])
        if self.unit is not None and self.unit < 1:
            raise ConfigError(f"{where}: a unit is a positive number of bits")
        self.fields = Schema(spec.get("fields", []), "msb", f"reassemble {name} fields")
        data = dict(spec.get("data", {}))
        if set(data) - {"from", "bits"}:
            raise ConfigError(f"{where}: data takes from and bits, not {sorted(set(data) - {'from', 'bits'})}")
        self.data_from, self.data_bits = data.get("from"), data.get("bits")
        self.active, self.message, self.length = spec.get("active"), spec.get("message"), spec.get("length")
        self.first, self.last, self.end = spec.get("first"), spec.get("last"), spec.get("end")
        self.index, self.segments = spec.get("index"), spec.get("segments")
        flags = [k for k in ("first", "last", "end") if k in spec]
        if (self.index is None) != (self.segments is None):
            raise ConfigError(f"{where}: segments are told by both \"index\" and \"segments\"")
        if self.index is not None and flags:
            raise ConfigError(f"{where}: a message is told by index and segments, or by flags, not both ({flags})")
        if self.index is None and not flags and self.length is None:
            raise ConfigError(f"{where}: needs a way to tell messages apart: first, last, end or length, or index and segments")
        self.order = spec.get("order", "rising")
        self.resync = bool(spec.get("resync"))
        if self.resync and (self.last is None or "count" not in spec):
            raise ConfigError(f"{where}: resync passes fragments over from a skipped count to the next last: it needs count and last")
        if self.order not in ("rising", "any") or ("order" in spec and self.index is None):
            raise ConfigError(f"{where}: order (of segments, with index) is \"rising\" or \"any\"")
        self.failed = spec.get("failed", "skip")
        if self.failed not in ("skip", "keep"):
            raise ConfigError(f"{where}: failed is \"skip\" or \"keep\", not {self.failed!r}")
        self.set = dict(spec.get("set", {}))
        self.max = int(spec.get("max", 8*65536))
        self.check = None
        if spec.get("check"):
            from .serial import load
            self.check = load(f"crc/{spec['check']}").encoder
        self.decoder = spec.get("decoder")
        self.check_name = spec.get("check") or self.decoder
        tx = dict(spec.get("tx") or {})
        if set(tx) - TX_KEYS:
            raise ConfigError(f"{where}: \"tx\" takes {sorted(TX_KEYS)}, not {sorted(set(tx) - TX_KEYS)}")
        self.split, self.cycle, self.head = tx.get("split", self.data_bits), bool(tx.get("cycle")), bool(tx.get("head"))
        self.fill, self.place, self.tx_frame = tx.get("fill"), tx.get("place"), tx.get("frame")
        self.tail, self.tx_frames = tx.get("tail"), bool(tx.get("frames"))
        if self.tx_frames and (self.unit is not None or self.cycle or self.fill is not None):
            raise ConfigError(f"{where}: \"tx\" \"frames\" gives each fragment a frame of its own: not with unit, cycle or fill")
        if self.cycle and self.index is None:
            raise ConfigError(f"{where}: \"tx\" \"cycle\" sends segments round and round: it needs index and segments")
        if self.fill is not None and not (set(self.fill) == {"fields"} or set(self.fill) == {"word", "bits"}):
            raise ConfigError(f"{where}: \"tx\" \"fill\" is {{\"fields\": {{...}}}} or {{\"word\", \"bits\"}}, not {self.fill}")
        self._new_frame = False
        if self.tx_frame is not None and self.unit is None:
            raise ConfigError(f"{where}: \"tx\" \"frame\" counts units: give the unit")

    def __str__(self):
        return f"Reassemble({self.name})"

    def control(self, frame=None, length=None, **params):
        super().control(frame, length, **params)
        if frame is not None:
            self._new_frame = True # (transmitting: the frame before is filled to its units)

    def pos_rate(self, decode):
        return None # Messages of varying length: measured

    # ---- transmit

    def encode(self, data):
        ctx = dict(data.ctx)
        key = (self, "tx")
        st = ctx.get(key)
        st = dict(st) if st is not None else {"buf": np.zeros(0, bool), "open": False, "messages": 0, "slot": 0,
                                               "values": None}
        ctx[key] = st
        x = np.asarray(data.bits()).astype(bool).reshape(-1)
        out = []
        if self._start: # A frame starts: the message before it is over, another begins
            self._start = False
            out += self._ended(st)
            if self._new_frame: # (and a frame: the one before filled to its units)
                self._new_frame = False
                out += self._frame_filled(st)
                st["frame_at"] = st["slot"]
            st["open"], st["values"] = True, dict(self.values)
        if len(x) and not st["open"]:
            st["open"], st["values"] = True, dict(self.values)
        st["buf"] = np.concatenate((st["buf"], x))
        whole = self._whole(st["values"] or self.values)
        if whole is not None and len(st["buf"]) >= whole:
            if len(st["buf"]) > whole:
                raise ValueError(f"link reassemble {self.name}: a message of {len(st['buf'])} bits, more than the "
                                 f"{whole} its segments hold")
            out += self._ended(st)
        if data.flush:
            out += self._ended(st)
            out += self._frame_filled(st)
        if self.tx_frames:
            n_out = 0
            for frag in out:
                k = st["frames"] = st.get("frames", -1) + 1
                publish(data.meta, self, {"frame": k, "fragment_bits": len(frag)}, at=data.meta.pos, out=n_out)
                anchor(data.meta, self, data.meta.pos, n_out)
                n_out += len(frag)
        y = np.concatenate(out) if out else np.zeros(0, bool)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.DATA)

    def _frame_filled(self, st):
        """Filler to the end of the frame: from where the last frame began, or on to a whole number of them"""
        per, out = self._per(self.values), []
        if not per:
            return out
        at = st.get("frame_at")
        end = st["slot"] + (-st["slot"] % per) if at is None else at + per
        if st["slot"] > end:
            raise ValueError(f"link reassemble {self.name}: a frame of {per} units given {st['slot'] - at}")
        while st["slot"] < end:
            out.append(self._filler(st, self.values))
        return out

    def _per(self, values):
        return None if self.tx_frame is None else int(self._ev(self.tx_frame, values))//self.unit

    def _whole(self, values):
        """A message's bits where its segments are a fixed number of fixed size (none: it ends at a frame or the end)"""
        if self.index is None or self.head:
            return None
        try:
            n, size = int(self._ev(self.segments, values)), int(self._ev(self.split, values))
        except ConfigError:
            return None
        return n*size - (0 if self.check is None else self.check.width)

    def _ended(self, st):
        bits, k, opened, vals = st["buf"], st["messages"], st["open"], st["values"]
        st["buf"], st["open"] = bits[:0], False
        if not len(bits) and not (opened and self.head):
            return []
        st["messages"] += 1
        out = []
        chan = 0
        if self.channel is not None:
            try:
                chan = self._ev(self.channel, vals)
            except ConfigError: # (a field its "tx" fixes: one count)
                pass
        sent = st.get("sent", {})
        frags = self._fragments(bits, vals, sent.get(chan, 0))
        st["sent"] = {**sent, chan: sent.get(chan, 0) + len(frags)}
        if self.cycle:
            frags = [frags[k % len(frags)]]
        if self.place is not None: # Filler until the first fragment's place
            while not self._ev(self.place, self._scope(frags[0][1], st, vals)):
                out.append(self._filler(st, vals))
                if len(out) > (self._per(vals) or 1 << 16):
                    raise ConfigError(f"link reassemble {self.name}: no slot holds \"place\" {self.place}")
        out += [f for f, _ in frags]
        st["slot"] += len(frags)
        if self.fill is not None and self.end is not None and self.last is None and self.length is None:
            out.append(self._filler(st, vals)) # (a message that only something else ends: an end after it)
        return out

    def _scope(self, values, st, vals):
        per = self._per(vals)
        return {**values, "slot": st["slot"] % per if per else st["slot"]}

    def _filler(self, st, vals):
        """A fragment of the "fill" fields, no data, where no message's is"""
        where = f"link reassemble {self.name}"
        if self.fill is None:
            raise ConfigError(f"{where}: transmitting needs \"tx\" \"fill\": the fields of a fragment where none is")
        scope = {k: v for k, v in vals.items() if not isinstance(v, (list, dict))}
        if "word" in self.fill:
            from ..sequence.word import word_bits
            frag = np.asarray(word_bits(self.fill["word"], self.fill["bits"], "msb")).astype(bool)
        else:
            frag = self.fields.build(dict(self.fill["fields"]), scope)
        if self.end is not None:
            values, _ = self.fields.parse(frag, scope)
            if not self._ev(self.end, {**scope, **values, "held": 0}):
                raise ConfigError(f"{where}: \"tx\" \"fill\" {self.fill} is not an end ({self.end})")
        st["slot"] += 1
        return self._padded(frag)

    def _padded(self, frag):
        if self.unit is None:
            return frag
        if len(frag) > self.unit:
            raise ConfigError(f"link reassemble {self.name}: a fragment of {len(frag)} bits, more than the unit's {self.unit}")
        return np.concatenate((frag, np.zeros(self.unit - len(frag), bool)))

    def _fragments(self, message, vals, before=0):
        """[(fragment, its values)]: the message cut to fragments, the check appended, its data placed, the fields their
        "tx" (over `i`, `n`: the fragment and how many, `bits`: its data), padded to the unit"""
        where = f"link reassemble {self.name}"
        if self.split is None:
            raise ConfigError(f"{where}: \"tx\" \"split\" (data bits a fragment carries) is needed to transmit")
        if self.check is not None:
            message = np.concatenate((message, self.check.field(message)))
        size = int(self._ev(self.split, vals))
        cuts = [message[a:a + size] for a in range(0, len(message), size)]
        if self.tail is not None and len(cuts) > 1 and len(cuts[-1]) < int(self._ev(self.tail, vals)):
            cuts[-2:] = [np.concatenate(cuts[-2:])]
        if self.head: # (the first fragment holds fields alone)
            cuts = [message[:0]] + cuts
        out, n = [], len(cuts)
        for i, part in enumerate(cuts):
            scope = {**{k: v for k, v in vals.items() if not isinstance(v, (list, dict))}, "i": i, "n": n,
                     "bits": len(part), "k": before + i}
            head = self.fields.build({}, scope)
            values, _ = self.fields.parse(head, scope)
            values = {**scope, **{k: v for k, v in values.items() if not isinstance(v, (list, dict))}}
            start = len(head) if self.data_from is None else int(self._ev(self.data_from, values))
            want = len(part) if self.data_bits is None else int(self._ev(self.data_bits, values))
            if want < len(part) or (self.head and i == 0 and want):
                raise ConfigError(f"{where}: fragment {i} of {n} carries {want} bits by its fields, given {len(part)}")
            if self.index is not None and (int(self._ev(self.index, values)), int(self._ev(self.segments, values))) != (i, n):
                raise ConfigError(f"{where}: fragment {i} of {n}: its fields' \"tx\" say index {self.index} and segments "
                                  f"{self.segments} otherwise")
            for flag, when in (("first", i == 0), ("last", i == n - 1)):
                expr = getattr(self, flag)
                if expr is not None and bool(self._ev(expr, {**values, "held": i})) != when:
                    raise ConfigError(f"{where}: fragment {i} of {n}: its fields' \"tx\" make {flag} ({expr}) {not when}")
            part = np.concatenate((part, np.zeros(want - len(part), bool)))
            frag = np.concatenate((head, np.zeros(max(0, start + want - len(head)), bool)))
            frag[start:start + want] = part
            out.append((self._padded(frag), values))
        return out

    # ---- frames

    def decode(self, data):
        ctx = dict(data.ctx)
        key = (self, "rx")
        st = ctx.get(key)
        st = dict(st) if st is not None else {"frame": None, "buf": np.zeros(0, bool), "bad": np.zeros(0, bool), "pos": 0,
                                               "slot": 0, "used": 0, "n": 0, "chans": {}, "k": 0, "anchored": None}
        ctx[key] = st
        x = np.asarray(data.bits()).astype(bool).reshape(-1)
        failed = failed_of(data)
        bad = np.zeros(len(x), bool) if failed is None else np.asarray(failed, bool).reshape(-1)
        est = data.meta.stream.est.setdefault(self.name, dict.fromkeys(
            ("fragments", "messages", "lost", "duplicate", "orphan", "invalid", "failed_fragments", "check_failed"), 0))
        out = []
        if self._start: # A frame starts here: the last one, short or not, is done
            self._start = False
            self._close(st, est, data.meta, out)
            st["frame"], st["buf"], st["bad"] = (dict(self.values), self.frame_len), x[:0], bad[:0]
            st["pos"], st["slot"], st["used"], st["n"] = data.meta.pos, 0, 0, st["n"] + 1
        if st["frame"] is not None:
            n = st["frame"][1]
            take = len(x) if n is None else max(0, min(len(x), n - st["used"]))
            st["used"] += take
            st["buf"] = np.concatenate((st["buf"], x[:take]))
            st["bad"] = np.concatenate((st["bad"], bad[:take]))
            u = self.unit
            while u is not None and len(st["buf"]) >= u:
                self._fragment(st, st["buf"][:u], bool(st["bad"][:u].any()), st["pos"], est, data.meta, out)
                st["buf"], st["bad"] = st["buf"][u:], st["bad"][u:]
                st["pos"], st["slot"] = st["pos"] + u, st["slot"] + 1
            if n is not None and st["used"] >= n:
                self._close(st, est, data.meta, out)
            elif n is None and u is None and len(st["buf"]) > self.max: # No message fits it
                est["invalid"] += 1
                st["frame"], st["buf"], st["bad"] = None, x[:0], bad[:0]
        if data.flush:
            self._close(st, est, data.meta, out)
            for ch in st["chans"].values(): # What is open: complete if only an end would have said so
                if self.index is None and self.last is None and self.length is None:
                    self._complete(ch, est, data.meta, out)
                else:
                    self._lose(ch, est)
        n_out, ys = 0, []
        for at, bits in out:
            publish(data.meta, self, {"frame": st["k"], "message_bits": len(bits)}, at=at, out=n_out)
            # (messages of several channels end out of order: positions only move forward)
            st["anchored"] = at if st["anchored"] is None else max(at, st["anchored"])
            anchor(data.meta, self, st["anchored"], n_out)
            st["k"] += 1
            ys.append(bits)
            n_out += len(bits)
        y = np.concatenate(ys) if ys else np.zeros(0, bool)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.PACKETS)

    def _close(self, st, est, meta, out):
        """The open frame is over: without units, what it holds is its fragment (with them, a part of one is dropped)"""
        if st["frame"] is not None and self.unit is None and len(st["buf"]):
            self._fragment(st, st["buf"], bool(st["bad"].any()), st["pos"], est, meta, out)
        st["frame"], st["buf"], st["bad"] = None, st["buf"][:0], st["bad"][:0]

    # ---- fragments

    def _fragment(self, st, bits, bad, at, est, meta, out):
        values = {**st["frame"][0], "slot": st["slot"]}
        try:
            got, used = self.fields.parse(bits, {k: v for k, v in values.items() if not isinstance(v, (list, dict))})
            fields = {k: v for k, v in got.items() if not isinstance(v, (list, dict))}
        except (Short, ValueError, ConfigError):
            est["failed_fragments" if bad else "invalid"] += 1
            if bad:
                self._unknown(st, est)
            return
        values.update(fields)
        if not bad and self.active is not None and not self._ev(self.active, values):
            return
        keep = bad and self.failed == "keep"
        if bad:
            est["failed_fragments"] += 1
            if not keep:
                self._unknown(st, est)
                return
            if self.active is not None and not self._ev(self.active, values):
                return
        else:
            est["fragments"] += 1
        start = used if self.data_from is None else int(self._ev(self.data_from, values))
        n = len(bits) - start if self.data_bits is None else int(self._ev(self.data_bits, values))
        if start < 0 or n < 0 or start + n > len(bits):
            est["invalid"] += 1
            return
        part = bits[start:start + n]
        key = self._ev(self.channel, values) if self.channel is not None else 0
        ch = st["chans"].get(key)
        if ch is None:
            ch = st["chans"][key] = {"key": key, "open": None, "count": None, "frame": None, "prev": None}
        sig = (np.packbits(part).tobytes(), len(part), tuple(sorted(fields.items())))
        if self.count is not None:
            if keep: # Its count can't be trusted: taken to be the next
                if ch["count"] is not None and ch["frame"] != st["n"]:
                    ch["count"] = (ch["count"] + 1) % (self.modulo or (1 << 32))
            else:
                c = int(self._ev(self.count, values))
                if ch["count"] is not None:
                    d = self._step(ch["count"], c)
                    if d != 1 and not (d == 0 and ch["frame"] == st["n"]):
                        if d == 0 and sig == ch["prev"]:
                            est["duplicate"] += 1
                            return
                        self._lose(ch, est)
                        ch["skip"] = self.resync
                ch["count"] = c
            ch["frame"] = st["n"]
        if ch.get("skip"):
            est["orphan"] += 1
            ch["skip"] = not self._ev(self.last, {"held": 0, **values})
            return
        repeated, ch["prev"] = sig == ch["prev"], sig
        if self.index is not None:
            self._segment(ch, values, fields, part, repeated, keep, at, est, meta, out)
        else:
            self._flagged(ch, values, fields, part, keep, at, est, meta, out)

    def _new(self, ch, values, at):
        m = ch["open"] = {"at": at, "fields": {}, "parts": {}, "size": 0, "count": 0, "bad": False, "total": None,
                          "segments": None, "id": None if self.message is None else self._ev(self.message, values)}
        return m

    def _head(self, m, values, fields):
        """What the first fragment says of its message: its fields, params, the `set` values and the length"""
        values = dict(values)
        shown = {**{p: values[p] for p in self.params}, **fields}
        for name, expr in self.set.items():
            values[name] = shown[name] = self._ev(expr, values)
        m["fields"] = shown
        if self.length is not None:
            m["total"] = int(self._ev(self.length, values))

    def _add(self, m, i, part, bad):
        m["parts"][i] = part
        m["size"] += len(part)
        m["count"] += 1
        m["bad"] = m["bad"] or bad

    def _flagged(self, ch, values, fields, part, bad, at, est, meta, out):
        m = ch["open"]
        values = {"held": 0 if m is None else m["count"], **values} # (a field or param of that name wins)
        if bad: # Its flags can't be trusted: its data joins what is open
            if m is None:
                est["orphan"] += 1
                return
        else:
            open_ended = self.last is None and self.length is None
            if self.end is not None and self._ev(self.end, values):
                if open_ended:
                    self._complete(ch, est, meta, out)
                else:
                    self._lose(ch, est)
                return
            starts = m is None if self.first is None else bool(self._ev(self.first, values))
            if m is not None and not starts and self.message is not None and self._ev(self.message, values) != m["id"]:
                self._lose(ch, est)
                m = None
            if starts:
                if m is not None:
                    if open_ended:
                        self._complete(ch, est, meta, out)
                    else:
                        self._lose(ch, est)
                m = None
            if m is None:
                if not starts and self.first is not None:
                    est["orphan"] += 1
                    return
                m = self._new(ch, values, at) # (without `first`: another message's id starts it too)
                self._head(m, values, fields)
        self._add(m, m["count"], part, bad)
        if m["size"] > self.max:
            self._lose(ch, est)
        elif m["total"] is not None and m["size"] >= m["total"]:
            self._complete(ch, est, meta, out)
        elif not bad and self.last is not None and self._ev(self.last, values):
            if m["total"] is not None: # Ended short of its length
                self._lose(ch, est)
            else:
                self._complete(ch, est, meta, out)

    def _segment(self, ch, values, fields, part, repeated, bad, at, est, meta, out):
        i, n = int(self._ev(self.index, values)), int(self._ev(self.segments, values))
        if not 0 <= i < n:
            est["invalid"] += 1
            return
        m = ch["open"]
        ident = None if self.message is None or bad else self._ev(self.message, values)
        if repeated and n > 1 and self.count is None: # The fragment just taken, again
            est["duplicate"] += 1
            return
        if m is not None:
            held = m["parts"].get(i)
            if not bad and (n != m["segments"] or m["id"] not in (None, ident)):
                self._lose(ch, est)
                m = None
            elif held is not None:
                if np.array_equal(held, part):
                    est["duplicate"] += 1
                    return
                self._lose(ch, est)
                m = None
        if self.order == "rising" and i != (0 if m is None else m["count"]):
            self._lose(ch, est)
            m = None
            if i:
                est["orphan"] += 1
                return
        if m is None:
            m = self._new(ch, values, at)
            m["segments"] = n
        if not bad:
            m["id"] = ident # (one a failed segment opened learns it here)
        if i == 0: # The message's fields and length are segment 0's
            self._head(m, values, fields)
        self._add(m, i, part, bad)
        if m["size"] > self.max:
            self._lose(ch, est)
        elif m["count"] == n:
            self._complete(ch, est, meta, out)

    # ---- messages

    def _unknown(self, st, est):
        """A fragment lost to a failed decode: in flags mode whose it was is unknown, so every open message is dropped"""
        if self.index is None:
            for ch in st["chans"].values():
                self._lose(ch, est)

    def _lose(self, ch, est):
        if ch["open"] is not None:
            est["lost"] += 1
            ch["open"] = None

    def _complete(self, ch, est, meta, out):
        m = ch["open"]
        if m is None:
            return
        parts = [m["parts"][i] for i in sorted(m["parts"])]
        bits = np.concatenate(parts) if parts else np.zeros(0, bool)
        if m["total"] is not None:
            if not 0 <= m["total"] <= len(bits):
                self._lose(ch, est)
                return
            bits = bits[:m["total"]]
        ch["open"] = None
        w = 0 if self.check is None else self.check.width
        if len(bits) < w:
            est["check_failed"] += 1
            w, ok = 0, False
        elif w:
            ok = not m["bad"] and bool(np.array_equal(self.check.field(bits[:-w]), bits[-w:]))
            est["check_failed"] += not ok
        else:
            ok = False if m["bad"] else True if self.decoder else None
        payload = bits[:len(bits) - w]
        fields = {**m["fields"], **({"channel": ch["key"]} if self.channel is not None else {}), "fragments": m["count"]}
        where = {"payload": (0, len(payload)), **({"fcs": (len(payload), w)} if w else {})}
        emit(meta, self, None, fields, payload, ok, m["at"], frame=bits, parts=where)
        if ok is not False:
            est["messages"] += 1
            out.append((m["at"], payload))
