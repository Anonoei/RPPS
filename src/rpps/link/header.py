"""Link headers: fields, a CRC, and the payload they announce (rpps.profile.control)

A definition, config/header/link/<name>.json, `rp.link.load("header/ieee80211b_plcp")`:

    {"base": "header", "type": "link", "comment": "...", "ref": "...",
     "order": "lsb",                                      field bits sent least ("lsb") or most ("msb") significant first
     "payload_fields": [...],                             what the payload says, for its message (rpps.link.fields), read
                                                          with the header's fields in scope: Message.fields["payload"]
     "payload_order": "lsb",                              the payload's bytes sent least significant bit first (BLE, 802.11);
                                                          out (and in, transmitting) come bytes most significant bit first,
                                                          as everywhere else. Default "msb": the payload as sent
     "fields": [{"name": "signal", "bits": 8},               (a schema: rpps.link.fields; conditional, repeated and
                                                          expression-sized fields make a header read as it comes)
                {"name": "length", "bits": 16,
                 "tx": "(bits*10 + signal - 1)//signal"},   transmit: its value from the payload's bits and the other
                ...],                                         fields (an expression, as "expr" takes, worked out per frame);
                                                              else the controlled value, its "default", or 0
     "crc": "crc16_genibus",                              a crc definition over the field bits, sent after them
                                                          ({"crc": ..., "args": {...}}: with the definition's params)
     "fcs": "crc24_ble",                                  a crc definition over header and payload, sent after the payload;
                                                          {"crc": ..., "if": "ssi == 1"}: only on frames whose fields say so;
                                                          "args": {...}: the definition's params (a connection's CRC init);
                                                          "over": "payload": over the payload alone (an 802.11 SERVICE
                                                          field before the checked frame; "skip": 80: leaving out its
                                                          first 80 bits, a DV packet's voice field); "select": [positions]
                                                          (a list, or {"each": .., "n": N}): only these payload bits, in this order
                                                          (DECT's X-field: 16 of each 64 scrambled bits); "sent": true: the check
                                                          is over the payload as whitened on the wire, not the plain one;
                                                          "mask": bits XORed onto the check as sent; "free": "rnti": the mask is not
                                                          known, but read from the FCS as the field `rnti`, and the frame is good
                                                          where "valid" (an expression over the fields and "with": {name: number})
                                                          holds (LTE's DCI to a C-RNTI nobody gave)
     "blocks": {"crc": "crc16_en13757", "bytes": [16]},   the payload is blocks of data bytes, each followed by its CRC (Wireless M-Bus
                                                          frame A: 16 bytes, the last shorter; the first block, the fields,
                                                          has the header's `crc`): `bytes` the blocks' sizes in order, the last one
                                                          repeated; "header": true: the first block's CRC is over the header's
                                                          fields too (frame B: [116, 255]: the fields and up to 116 bytes under
                                                          one CRC, then the rest under another).
                                                          `payload` counts the bits on the wire, the CRCs too; what comes out is
                                                          the data alone, the frame given when every block passes (else
                                                          `fcs_failed`), its message's crc_ok their verdict and "blocks_ok" each
                                                          block's. Transmitting, the payload is the data: the CRCs are put in
                                                          (a `tx` field counts "bits" of data)
     "payload": "length*signal//10",                      receive: payload bits after the header, from the fields (and
                                                          `length`, a framed header's frame length: "length - 48 - 32*ocf")
     "payload": {"until": "c == 3 or c == 23",            or units read until one the expression holds for (c: its value, most
                 "max": 222, "unit": 8,                   significant bit first; that unit is the payload's last), at most
                 "parity": "odd", "end": 3},              "max" of them; "parity": each unit's first bit (in its value: its top bit) a
                                                          parity bit over the rest, set transmitting and cleared in the payload given
                                                          out (a message keeps it); "end": transmitting, the unit added
                                                          after a payload whose last unit does not end it (ACARS's text to ETX)
     "postamble": {"word": "0x7F", "bits": 8},            transmit: known bits after the FCS (ACARS's DEL)
     "whiten": "lora_whiten",                             a sequence XORed onto the payload alone (not the header or the FCS), from
                                                          its first bit: the payload is whitened as sent, the FCS is over the plain one;
                                                          {"name": "ble_whiten", "args": {"channel": 37}} loads it with arguments
     "valid": "mcs < 29", "with": {"limit": 10},          a header whose fields the expression does not hold for failed (a mask
                                                          or a code that says nothing: an RNTI read, not known)
     "payload_valid": "length == bytes",                   an expression over the fields, the payload's fields and "with"'s numbers, held
                                                          by a good frame: a payload that says what the header cannot (a length
                                                          field the profile tried, with no FCS to say which)
     "failed": "keep",                                    a payload the code under it could not decode all of still comes
                                                          out, its message failed (crc_ok False); default "drop"
     "trailer": 6,                                        transmitting, zero bits after the frame (802.11's tail); a
                                                          `pad_to` control pads them on to a multiple (its symbols)
     "preamble": {"ones": 128, "word": "0xF3A0", "bits": 16},   transmit: sent before the header (in `order`; "zeros": as
                                                          "ones", 802.11b's short SYNC); "sequence": a
                                                          word definition of any length, its bits as they are (after the rest)
     "framed": true,                                      frames of `length` bits (a controlled parameter: DVB-S2 Kbch),
                                                          the payload padded to fill them
     "length": 96}                                        framed: the frame length until a control sets one (fixed blocks)

Receiving, each frame starts where a profile applies a change (a delimiter before it publishes frame starts), or, framed,
`length` bits after the last. The header's fields, with "bits" (the payload's length), are published from the payload's
first bit for the payload's length, and {"frame_bits": header + payload} from the frame's first bit (rp.base.control.publish),
so a profile can drive the rate of the payload and the length of the frame. A header whose CRC fails is counted, and its
frame dropped; so is a frame whose FCS fails (`fcs_failed`); units of a payload ended by a unit whose parity bit
disagrees are counted (`parity_failed`), the FCS still the frame's verdict. Out come the payloads. Every frame is also emitted as a
message (rpps.profile.message) from its first bit: its fields, its payload, and crc_ok (the FCS's verdict, else the
header CRC's, else None); a failed one too (crc_ok False, the fields as far as they were read). `select` ({field: value}) keeps only
the frames whose fields have those values: the others are used up, counted (`skipped`), and neither given nor published
(one of a DVB-S2 multistream's input streams by its ISI). `where`, an expression over the fields and `values`, keeps
those it holds for, the same way (a service's frames by the position counters they carry:
{"where": "(cb_fb - first) % period < count", "values": {...}}).

A profile step may ask for more of what a receiving header knows ("publish", a list):

    {"link": "header", "id": "l1", "name": "...", "publish": ["failed", "payload"]}

    "failed"   a header that does not read publishes {"ok": false} (its CRC failed, or the code under it did), from where
               its payload would start; the fields of one that does carry "ok": true. A `select` or a control can then
               say "else": {"step": "sig", "when": "not ok", "fresh": true} reads the frames whose header failed
    "payload"  at the frame's end, once the check has ruled, a second publication: what `payload_fields` read of the
               payload, and "ok" (the verdict, as the message's crc_ok, true without a check). A failed frame publishes
               {"ok": false} alone. The fields apply from the first bit after the frame; for a `select` or a signalled
               `take` (rpps.profile.branch) they belong to the frame the header started in. A header field of the same
               name is replaced

A failed header's other fields are never published, and a frame not among `select`'s publishes nothing.
Transmitting, a frame starts at each change a profile applies: its fields are the controlled values; framed, its payload
is what `payload` says (the rest padded; one naming a field worked out from the payload: `length` minus the header),
else everything until the next frame start (one frame per call). The fields are published from the payload's first bit,
and {"frame_bits": the frame's bits} from the frame's first bit after the preamble, so the steps after the header can
restart per frame (a whitening sequence, a sync marker) where a profile's controls say so.
"""
import ast
from enum import Enum
from types import SimpleNamespace

import numpy as np

from .. import _config
from ..base import Digital, dtype
from ..base.rpps import Pipe, FRAME, failed_of, frame_pieces
from ..base.types import Category, Rep
from ..errors import ConfigError
from ..base.control import publish, anchor, emit

class Mode(Enum):
    """Where a stream is in a frame: HEADER (reading it), PAYLOAD (a counted length), UNITS (ended by a unit), FCS (the check),
    DROP (a failed frame's payload, used up), SKIP (between frames)"""
    HEADER, PAYLOAD, UNITS, FCS, DROP, SKIP = range(6)

FIRST = object() # (the start at the stream's start: truthy)

class Header(Pipe):
    STREAM_FLAGS = ("_start",)
    CATEGORY = Category.LINK
    SCOPE, SCOPE_NEEDS = FRAME, ("length",) # A frame's own header and payload, when a control gives its length
    EMITS = True # Every frame, good or failed, is a message (rpps.profile.message)

    def __init__(self, name, fields, order="msb", crc=None, payload=None, preamble=None, framed=False, fcs=None,
                 payload_order="msb", payload_fields=None, groups=None, whiten=None, blocks=None):
        from .fields import Schema
        self.name = name
        if payload_order not in ("msb", "lsb"):
            raise ConfigError(f"header {name}: payload_order is msb or lsb, not {payload_order!r}")
        self.payload_lsb = payload_order == "lsb"
        self.whiten = None
        if whiten is not None:
            from .. import sequence
            self.whiten = sequence.load(whiten) if isinstance(whiten, str) else sequence.load(whiten["name"], **whiten.get("args", {}))
        self.schema = Schema(fields, order, f"header {name}", groups) # (rpps.link.fields: optional, repeated, sized by expression)
        self.fields = self.schema.fields
        self.payload_schema = None if not payload_fields else Schema(payload_fields, "msb", f"header {name} payload", groups)
        self.order = order
        if isinstance(crc, dict): # {"crc": name, "args": {...}}: the definition's params, as the FCS takes them
            if set(crc) - {"crc", "args"} or "crc" not in crc:
                raise ConfigError(f"header {name}: crc is a crc name or {{\"crc\": ..., \"args\": {{...}}}}, not {crc}")
            crc = _crc(crc["crc"], crc.get("args"))
        self.crc = None if crc is None else crc if not isinstance(crc, str) else _crc(crc)
        self.fcs_if = None # An expression over the fields: the frames that carry the FCS (None: all)
        self.fcs_header = True # The FCS covers the header too
        self.fcs_skip = 0
        self.fcs_sent = False # The check is over the payload as whitened
        self.fcs_select = None # Payload bit positions the check covers (None: the payload, less `skip`)
        fcs_args = None
        self.fcs_with = {}
        self.pvalid = None # An expression over the payload's fields too: a frame it does not hold for failed
        self.valid, self.valid_with = None, {} # An expression over the fields: a header whose fields it does not hold for failed
        self.fcs_free = self.fcs_valid = None # A mask that is a field (an RNTI): read from the FCS, and the frame good where `valid` holds
        mask = None # Bits XORed onto the FCS as sent (a check that says something by it: LTE's PBCH tells its ports so)
        if isinstance(fcs, dict):
            if set(fcs) - {"crc", "args", "if", "over", "skip", "select", "sent", "mask", "free", "valid", "with"} or "crc" not in fcs or fcs.get("over", "frame") not in ("frame", "payload"):
                raise ConfigError(f"header {name}: fcs is a crc name or {{\"crc\": ..., \"args\": ..., \"if\": ..., "
                                  f"\"over\": \"frame\" | \"payload\", \"mask\": bits or a number, \"free\": a field name, \"valid\": an expression, \"with\": {name: number it may use}}}, not {fcs}")
            fcs_args = fcs.get("args")
            mask = fcs.get("mask")
            free, self.fcs_valid = fcs.get("free"), fcs.get("valid")
            if free is not None and (mask is not None or not isinstance(free, str)):
                raise ConfigError(f"header {name}: fcs \"free\" names the field the mask is read into (and takes no \"mask\")")
            if self.fcs_valid is not None and free is None:
                raise ConfigError(f"header {name}: fcs \"valid\" says when a free mask is plausible: it needs \"free\"")
            self.fcs_free = free
            self.fcs_with = dict(fcs.get("with") or {})
            self.fcs_header = fcs.get("over", "frame") == "frame"
            self.fcs_skip = int(fcs.get("skip", 0)) # Bits at the start of the payload the check leaves out (a DV packet's voice field)
            self.fcs_sent = bool(fcs.get("sent", False))
            if self.fcs_sent and (self.fcs_header or whiten is None):
                raise ConfigError(f"header {name}: fcs \"sent\" is a check over a whitened payload alone: it needs \"over\": \"payload\" and `whiten`")
            if fcs.get("select") is not None:
                if self.fcs_header or self.fcs_skip:
                    raise ConfigError(f"header {name}: fcs \"select\" picks payload bits: it needs \"over\": \"payload\" and no \"skip\"")
                self.fcs_select = np.asarray(fcs["select"], np.int64)
                if self.fcs_select.ndim != 1 or (len(self.fcs_select) and self.fcs_select.min() < 0):
                    raise ConfigError(f"header {name}: fcs \"select\" is a list of payload bit positions, 0 or more")
            if self.fcs_skip < 0 or (self.fcs_skip and self.fcs_header):
                raise ConfigError(f"header {name}: fcs \"skip\" is a count of payload bits, for a check \"over\": \"payload\"")
            if framed and fcs.get("if") is not None:
                raise ConfigError(f"header {name}: a framed header's FCS is on every frame")
            fcs, self.fcs_if = fcs["crc"], fcs.get("if")
        self.fcs = None if fcs is None else _crc(fcs, fcs_args)
        self.fcs_bits = 0 if self.fcs is None else self.fcs.width
        self._affine = {} # (message bits -> the FCS as a matrix, `passes`)
        self.fcs_mask = None
        if mask is not None:
            w = self.fcs_bits
            bits = [(int(mask) >> (w - 1 - i)) & 1 for i in range(w)] if isinstance(mask, int) else list(mask)
            if len(bits) != w:
                raise ConfigError(f"header {name}: the fcs mask is {w} bits (as long as the check), not {len(bits)}")
            self.fcs_mask = np.array(bits, bool)
        self.check_name = fcs or crc # The check behind a message's crc_ok (Message.check)
        self.until = None # A payload of units ended by one (see the module)
        if isinstance(payload, dict):
            if set(payload) - {"until", "unit", "max", "end", "parity"} or not {"until", "max"} <= set(payload) \
                    or payload.get("parity") not in (None, "odd", "even"):
                raise ConfigError(f"header {name}: a payload ended by a unit is {{\"until\": an expression over c, \"max\": "
                                  f"units, \"unit\": bits, \"end\": c, \"parity\": \"odd\" | \"even\"}}, not {payload}")
            self.until = SimpleNamespace(expr=str(payload["until"]), unit=int(payload.get("unit", 8)), max=int(payload["max"]),
                                         end=payload.get("end"), parity=payload.get("parity"))
            value_bits = self.until.unit - (1 if self.until.parity else 0)
            if not 0 < value_bits <= 16:
                raise ConfigError(f"header {name}: a payload's units are 1 to 16 bits (a parity bit more), not {self.until.unit}")
            where = f"header {name} payload until" # (the units that end it, looked up rather than worked out each time)
            self.until.ends = np.array([bool(_config.evaluate(self.until.expr, {"c": c}, where))
                                        for c in range(1 << value_bits)])
            if (self.payload_lsb and self.until.unit != 8) or whiten is not None or framed:
                raise ConfigError(f"header {name}: a payload ended by a unit is not framed or whitened, its units bytes "
                                  f"when sent least significant bit first")
            payload = None
        self.payload = payload
        self.framed = bool(framed)
        self.blocks = None # Blocks of data each followed by a CRC (see the module)
        if blocks is not None:
            if not isinstance(blocks, dict) or not {"crc", "bytes"} <= set(blocks) <= {"crc", "bytes", "header"} \
                    or not isinstance(blocks.get("header", False), bool) or not isinstance(blocks["bytes"], list) or not blocks["bytes"] \
                    or not all(isinstance(b, int) and b > 0 for b in blocks["bytes"]):
                raise ConfigError(f"header {name}: blocks is {{\"crc\": a crc name, \"bytes\": [block sizes], \"header\": bool}}, not {blocks}")
            if blocks.get("header") and crc is not None:
                raise ConfigError(f"header {name}: blocks \"header\" puts the fields under the first block's CRC: it takes no `crc`")
            if fcs is not None or whiten is not None or framed or self.until is not None or self.payload_lsb or payload is None:
                raise ConfigError(f"header {name}: blocks need a `payload` length on the wire, and take no fcs, whiten, framed, "
                                  f"payload_order or units")
            self.blocks = SimpleNamespace(crc=_crc(blocks["crc"]), sizes=[8*b for b in blocks["bytes"]], header=blocks.get("header", False))

        # Transmitting a framed header, its payload takes what `payload` says, unless that names a field worked out from
        # the payload (DVB-S2's DFL): then the frame's room
        names = set() if payload is None or isinstance(payload, (int, float)) else \
            {n.id for n in ast.walk(ast.parse(str(payload), mode="eval")) if isinstance(n, ast.Name)}
        self.payload_given = payload is not None and not names & {f["name"] for f in self.fields if "tx" in f}
        self.crc_bits = self.crc.width if self.crc is not None else 0
        self.field_bits = self.schema.fixed_bits # None: the header's size follows its fields (read as they come)
        self.lead_bits = self.schema.lead_bits
        self._last = (None, None) # (the bits `_read` read last, and what it made of them)
        self.header_bits = None if self.field_bits is None else self.field_bits + self.crc_bits
        from .. import sequence
        self.postamble = np.zeros(0, bool) # Transmitting: known bits after the FCS (`load`)
        self.preamble = np.zeros(0, dtype=bool) if not preamble else np.concatenate((
            np.ones(int(preamble.get("ones", 0)), dtype=bool), np.zeros(int(preamble.get("zeros", 0)), dtype=bool),
            self._value_bits(preamble["word"], int(preamble["bits"])) if "word" in preamble else np.zeros(0, bool),
            np.asarray(sequence.load(preamble["sequence"]).bits, dtype=bool) if "sequence" in preamble else np.zeros(0, bool)))
        self.values = {f["name"]: f.get("default", 0) for f in self.fields if "value" not in f} # (a computed field has none until given)
        self.length = None
        self.select = None # {field: value}: the frames kept (see the module)
        self.where = None  # (expression, values): the frames it holds for are kept
        self.publishes = frozenset() # What more it publishes receiving: "failed", "payload" (see the module)
        self._start = FIRST
        self.keep_failed = False # A payload the code under it failed comes out all the same, its message failed
        self.trailer, self.pad_to = 0, None # Transmitting: zeros after the frame, then to a multiple of pad_to bits
        self.override, self.spoil = {}, False # Transmitting wrong frames on purpose (rpps.profile.fuzz): `Encoder` sets them
        self.CONTROLS = {"frame": "live", "length": "live", "pad_to": "live", **{f["name"]: "live" for f in self.fields}}

    def __str__(self):
        return f"Header:{self.name}"

    def takes(self, encode):
        # Receiving packets too: a header inside a frame's payload (an HDLC frame's own header, after `{"link": "framing"}`)
        return {Rep.DATA, Rep.PACKETS}

    def pos_rate(self, decode):
        if decode or not self.framed or not self.length or self.header_bits is None:
            return 1.0
        room = self.length - self.header_bits - self.fcs_bits # (none: a frame of its header alone, out of no payload)
        return self.length/room if room else 1.0

    # ---- control

    def control(self, frame=None, length=None, pad_to=None, **fields):
        """A frame starts here (receive and transmit); length: its bits, framed; pad_to: transmitting, the frame and its
        trailer padded with zeros to a multiple of this; fields: transmit values"""
        if length is not None and "length" in self.values and not self.framed: # (a field of that name: 802.11's SIGNAL)
            fields["length"], length = length, None
        unknown = set(fields) - {f["name"] for f in self.fields}
        if unknown:
            raise ConfigError(f"header {self.name}: no field {sorted(unknown)}")
        if length is not None:
            self.length = int(length)
        if pad_to is not None:
            self.pad_to = int(pad_to)
        self.values = {**self.values, **{k: v for k, v in fields.items() if v is not None}}
        self._start = True

    def kernel(self, params, how):
        """The batch decoder of a framed header of fixed size with a known frame length, its payload as sent, no FCS and no
        `select` (rpps.link.kernels.HeaderDecode); None otherwise (the frames go through the operator one at a time)"""
        if how != "/":
            return None
        if params:
            self.control(**params)
        if not (self.framed and self.length and self.header_bits is not None and self.fcs is None and not self.select and self.where is None
                and not self.payload_lsb and not self.publishes):
            return None
        from .kernels import HeaderDecode
        return HeaderDecode(self, self.length)

    # ---- bits

    def _value_bits(self, v, n):
        v = int(v, 0) if isinstance(v, str) else int(v)
        idx = np.arange(n) if self.order == "lsb" else np.arange(n - 1, -1, -1)
        return ((v >> idx) & 1).astype(bool)

    def _value(self, bits):
        b = np.asarray(bits, dtype=np.int64)
        w = 1 << (np.arange(len(b)) if self.order == "lsb" else np.arange(len(b) - 1, -1, -1))
        return int(b @ w)

    def _read(self, bits):
        """Schema.parse of a header's bits, the last kept: a frame's length and its fields are read of the same ones"""
        key = bits.tobytes()
        last = self._last # (read once: another thread may replace it)
        if last[0] != key:
            last = self._last = (key, self.schema.parse(bits))
        vals, used = last[1]
        return dict(vals), used

    def _header_size(self):
        """Transmitting, the header's bits, CRC included: a header whose fields size it, at the values it has now"""
        return self.header_bits if self.header_bits is not None else len(self.build(self._tx_values(0)))

    def need(self, bits):
        """The header's bits, CRC included, as far as these first bits of it say (more once more of it is read)"""
        if self.header_bits is not None:
            return self.header_bits
        if len(bits) < self.lead_bits: # (all a frame has, at once: not a field at a time, parsed each time)
            return self.lead_bits + self.crc_bits
        from .fields import Short
        try:
            return self._read(bits)[1] + self.crc_bits
        except Short as e:
            return e.args[0] + self.crc_bits

    def parse(self, bits):
        """(fields, CRC ok) of a header's bits"""
        bits = np.asarray(bits).astype(bool)
        out, i = self._read(bits)
        ok = True
        if self.crc is not None:
            ok = bool(np.array_equal(self.crc.field(bits[:i]), bits[i:i + self.crc.width])) # (a definition's "pad" too)
        if ok and self.valid is not None:
            ok = bool(_config.evaluate(self.valid, {**self.valid_with, **{k: v for k, v in out.items() if not isinstance(v, (list, dict))}},
                                       f"header {self.name} valid"))
        return out, ok

    def payload_ok(self, fields, body):
        """False where `payload_valid` does not hold of the frame's fields and its payload's"""
        if self.pvalid is None:
            return True
        vals = self.payload_values(body, fields)
        if vals is None:
            return False
        scope = {**self.valid_with, **{k: v for k, v in {**fields, **vals}.items() if not isinstance(v, (list, dict))}}
        return bool(_config.evaluate(self.pvalid, scope, f"header {self.name} payload_valid"))

    def payload_values(self, payload, fields=None):
        """What `payload_fields` reads of a payload (bytes most significant bit first), the header's `fields` in scope;
        None when it doesn't fit"""
        if self.payload_schema is None or payload is None:
            return None
        from .fields import Short
        try:
            return self.payload_schema.parse(payload, {k: v for k, v in (fields or {}).items() if not isinstance(v, (list, dict))})[0]
        except (Short, ValueError, ConfigError):
            return None

    def _emit(self, meta, fields, body, ok, at, held=None, tail=None, wire=None):
        fields, frame, parts = self.said(fields, body, ok, held, tail, wire)
        emit(meta, self, None, fields, body, ok, at, frame=frame, parts=parts)

    def said(self, fields, body, ok, held=None, tail=None, wire=None):
        """(fields, frame, parts) of a frame's message: its payload's own fields with the header's, and the whole frame as
        on the wire, its header's and FCS's bits each byte in the order sent (`order`, `payload_order`). body: the payload
        (bytes most significant bit first), held / tail: the header's and FCS's bits, wire: the payload as sent where that is
        not the body (blocks' CRCs among it)"""
        vals = self.payload_values(body, fields) if ok is not False else None
        frame = parts = None
        if held is not None:
            h = self.wire_order(held, self.order == "lsb")
            t = self.wire_order(tail, self.payload_lsb) if tail is not None and len(tail) else np.zeros(0, bool)
            sent = np.asarray(body if wire is None else wire, bool)
            frame = np.concatenate((h, sent, t))
            parts = {"header": (0, len(h)), "payload": (len(h), len(sent))}
            if len(t):
                parts["fcs"] = (len(h) + len(sent), len(t))
        return fields if vals is None else {**fields, "payload": vals}, frame, parts

    def _kept(self, fields):
        expr, values = self.where
        return bool(_config.evaluate(expr, {**values, **fields}, f"header {self.name} where"))

    @staticmethod
    def wire_order(bits, lsb):
        """Bits sent least significant first in each byte, as bytes most significant bit first (a last part byte kept)"""
        bits = np.asarray(bits).astype(bool)
        if not lsb:
            return bits
        whole = len(bits)//8*8
        return np.concatenate((bits[:whole].reshape(-1, 8)[:, ::-1].reshape(-1), bits[whole:]))

    def build(self, values):
        """A header's bits for these field values"""
        bits = self.schema.build(values)
        if self.crc is not None:
            bits = np.concatenate((bits, self.crc.field(bits)))
        return bits

    def _white(self, bits, at):
        """Bits XORed with the whitening sequence from payload bit `at` (the payload as sent, and plain: its own inverse)"""
        bits = np.asarray(bits).astype(bool)
        if self.whiten is None or not len(bits):
            return bits
        return bits ^ np.asarray(self.whiten.bits(len(bits), at)).astype(bool)

    def _bytes_order(self, bits):
        """The payload between the order it is sent in and bytes most significant bit first (its own inverse); a last
        part byte, which a byte-wise payload never has, stays as it is"""
        if not self.payload_lsb or not len(bits):
            return bits
        bits = np.asarray(bits).astype(bool)
        whole = len(bits)//8*8
        return np.concatenate((bits[:whole].reshape(-1, 8)[:, ::-1].reshape(-1), bits[whole:]))

    def _tx_values(self, nbits):
        if unknown := set(self.override) - {f["name"] for f in self.fields}:
            raise ConfigError(f"header {self.name}: no field {sorted(unknown)}")
        v = {**self.values, **self.override} # (an override is sent as it is, a worked-out field's too)
        for f in self.fields:
            if "tx" in f and f["name"] not in self.override:
                v[f["name"]] = int(_config.evaluate(f["tx"], {**v, "bits": nbits}, f"header {self.name}"))
                w = f.get("bits")
                if isinstance(w, int) and not 0 <= v[f["name"]] < 1 << w:
                    raise ValueError(f"header {self.name}: a payload of {nbits} bits makes {f['name']} "
                                     f"{v[f['name']]}, more than its {w} bits hold")
        return v

    # ---- a payload ended by a unit

    def _unit_value(self, bits):
        """A unit's value (most significant bit first), its parity bit, the first, left out"""
        b = np.asarray(bits, np.int64)[1 if self.until.parity else 0:]
        return int(b @ (1 << np.arange(len(b) - 1, -1, -1))) if len(b) else 0

    def _ends(self, c):
        return bool(self.until.ends[c])

    def _parity_ok(self, unit):
        """Whether a unit's bits (its parity bit with them) have the parity the payload says"""
        return int(np.count_nonzero(unit)) % 2 == (1 if self.until.parity == "odd" else 0)

    def _plain(self, body):
        """The payload given out: each unit's parity bit cleared"""
        if self.until is None or not self.until.parity or not len(body):
            return body
        u = np.array(body, bool).reshape(-1, self.until.unit)
        u[:, 0] = False
        return u.reshape(-1)

    def _units_tx(self, x):
        """Transmitting: the payload's units, `end` after them unless the last ends it, each unit's parity bit set"""
        u = self.until
        if len(x) % u.unit:
            raise ValueError(f"header {self.name}: a payload of {len(x)} bits is not whole units of {u.unit}")
        units = np.array(x, bool).reshape(-1, u.unit)
        ends = [self._ends(self._unit_value(r)) for r in units]
        if any(ends[:-1]):
            raise ValueError(f"header {self.name}: a payload ends at its last unit, not before (unit {ends.index(True)})")
        if not ends or not ends[-1]:
            if u.end is None:
                raise ValueError(f"header {self.name}: a payload ends with a unit `until` holds for (no \"end\" to add)")
            n = u.unit - (1 if u.parity else 0)
            units = np.vstack((units, (int(u.end) >> np.arange(u.unit - 1, -1, -1)) & 1)).astype(bool)
            units[-1, :u.unit - n] = False
        if len(units) > u.max:
            raise ValueError(f"header {self.name}: a payload of {len(units)} units, more than its {u.max}")
        if u.parity:
            units[:, 0] = (units[:, 1:].sum(axis=1) + (1 if u.parity == "odd" else 0)) % 2 == 1
        return units.reshape(-1)

    def payload_bits(self, fields):
        """The payload's bits: the `payload` expression over the fields (and `length`, a framed header's frame length)"""
        if self.payload is None:
            return None
        scope = {**fields, "length": self.length} if self.length is not None else fields
        return int(_config.evaluate(self.payload, scope, f"header {self.name}"))

    def _masked(self, check, fields=None):
        """The FCS as sent: the check sequence with the mask XORed on (a free mask: the field's value)"""
        check = np.asarray(check, bool)
        if self.fcs_free is not None:
            w = len(check)
            v = int((fields or {}).get(self.fcs_free, 0))
            return check ^ np.array([(v >> (w - 1 - i)) & 1 for i in range(w)], bool)
        return check if self.fcs_mask is None else check ^ self.fcs_mask

    def frame_fcs(self, fields):
        """The FCS bits this frame carries (`fcs` with an "if": only some frames do)"""
        if self.fcs is None or (self.fcs_if is not None and not _config.evaluate(
                self.fcs_if, {k: v for k, v in fields.items() if not isinstance(v, (list, dict))}, f"header {self.name}")):
            return 0
        return self.fcs_bits

    def screens(self, n):
        """Whether `passes` says of n bits, a frame each, which could check: a header of fixed size and its FCS, nothing
        after them but a payload of fixed size, the check over both (or all payload)"""
        p = self._fixed_payload()
        return (self.fcs is not None and self.fcs_if is None and self.crc is None and not self.framed and not len(self.preamble)
                and self.fcs_free is None and not self.fcs_skip and self.fcs_select is None and self.header_bits is not None and p is not None and self.whiten is None
                and (not p or self.fcs_header or not self.header_bits) and n == self.header_bits + p + self.fcs_bits)

    def _covered(self, payload):
        """The payload bits a check over the payload alone covers"""
        if self.fcs_sent:
            payload = self._white(payload, 0)
        if self.fcs_select is None:
            return payload[self.fcs_skip:]
        if len(self.fcs_select) and self.fcs_select.max() >= len(payload):
            raise ValueError(f"header {self.name}: fcs select reaches payload bit {int(self.fcs_select.max())} of {len(payload)}")
        return payload[self.fcs_select]

    def _fixed_payload(self):
        """The payload's bits where the definition says a number of them, else None"""
        v = str(self.payload)
        return int(v) if v.isdigit() else None

    def passes(self, rows):
        """Of rows of bits (W, n; `screens(n)`; LLRs are decided, as `decode` does), which have the FCS their message asks for"""
        k = self.header_bits + self._fixed_payload()
        got = self._affine.get(k)
        if got is None: # (a CRC is affine in its message: its check of no bits, and what each bit adds to it)
            zero = np.asarray(self.fcs.field(np.zeros(k, bool)), bool)
            G = np.array([np.asarray(self.fcs.field(row), bool) ^ zero for row in np.eye(k, dtype=bool)], np.float32).reshape(k, len(zero))
            got = self._affine[k] = (G, zero)
        G, zero = got
        rows = np.asarray(rows)
        rows = rows < 0 if rows.dtype.kind == "f" else rows.astype(bool)
        check = ((rows[:, :k].astype(np.float32) @ G).astype(np.int64) & 1).astype(bool) ^ zero
        return (self._masked(check) == rows[:, k:]).all(axis=1)

    # ---- receive

    def publish_also(self, what):
        """Publish more while receiving (a profile step's "publish": see the module)"""
        what = frozenset([what] if isinstance(what, str) else what)
        if what - {"failed", "payload"}:
            raise ConfigError(f"link header {self.name}: publish is \"failed\" and \"payload\", not {sorted(what)}")
        if "payload" in what and self.payload_schema is None and self.fcs is None:
            raise ConfigError(f"link header {self.name}: publish \"payload\" is for a header with payload_fields or an fcs")
        names = self.schema.top + (self.payload_schema.top if self.payload_schema is not None else [])
        if what and "ok" in names:
            raise ConfigError(f"link header {self.name}: publish uses the name \"ok\", which is one of its fields")
        self.publishes = what

    def _failed_header(self, meta, st, hb, n_out):
        if "failed" in self.publishes:
            publish(meta, self, {"ok": False}, at=st.start + hb, out=n_out, group=st.start)

    def _after(self, meta, st, body, ok, at, n_out):
        """The second publication of a frame: its payload's fields, once its check has ruled (at: its end)"""
        if "payload" in self.publishes:
            vals = self.payload_values(body, st.fields) if ok else None
            publish(meta, self, {**(vals or {}), "ok": bool(ok)}, at=at, out=n_out, group=st.start)

    def _state(self, ctx, enc):
        key = (self, "tx" if enc else "rx")
        st = ctx.get(key)
        st = SimpleNamespace(**vars(st)) if st is not None else SimpleNamespace(
            mode=Mode.HEADER, held=np.zeros(0, bool), start=None, left=0, frame_left=None, pend=np.zeros(0, bool), pend_pos=None,
            body=np.zeros(0, bool), tail=np.zeros(0, bool), fields=None, part=np.zeros(0, bool), fb=self.fcs_bits)
        ctx[key] = st
        return st

    def decode_frames(self, data, starts):
        """`decode` with a frame starting at each of `starts` (items)"""
        return self.decode(data, starts)

    def decode(self, data, starts=()):
        ctx = dict(data.ctx)
        st = self._state(ctx, False)
        x = data.bits() if hasattr(data, "bits") else np.asarray(data.data)
        x = np.asarray(x).astype(bool)
        pos0 = data.meta.pos
        est = data.meta.stream.est.setdefault(self.name, {"frames": 0, "crc_failed": 0, "last": None})
        est.setdefault("fec_failed", 0)
        est.setdefault("fcs_failed", 0)
        est.setdefault("skipped", 0)
        est.setdefault("parity_failed", 0)
        failed = failed_of(data) # What the decoders before could not decode: those frames are dropped
        out, n_out = [], 0
        if self._start:
            self._start = False
            self._restart(st, pos0)
        for a, end, new in frame_pieces(len(x), starts):
            if new:
                self._restart(st, pos0 + a)
            i = a
            while i < end:
                if (self.framed and self.length and st.frame_left is not None and st.frame_left <= 0
                        and (st.mode == Mode.SKIP or (st.mode == Mode.HEADER and not len(st.held)))):
                    self._restart(st, pos0 + i) # Framed: the next frame follows this one (once this one is read)
                if st.mode == Mode.HEADER:
                    need = self.need(st.held)
                    if len(st.held) < need: # (a header whose fields size it: what is read so far says how much more)
                        take = min(need - len(st.held), end - i)
                        st.held = np.concatenate((st.held, x[i:i + take]))
                        i += take
                        self._used(st, take)
                        if len(st.held) < need:
                            break
                        if len(st.held) < self.need(st.held): # (what it read says there is more)
                            continue
                    fields, ok = self.parse(st.held) # (now: the block may end with the header)
                    hb = len(st.held)
                    if not ok:
                        est["crc_failed"] += 1
                        emit(data.meta, self, None, fields, None, False, st.start)
                        self._failed_header(data.meta, st, hb, n_out)
                        st.mode = Mode.SKIP
                        continue
                    n = self.payload_bits(fields)
                    fb = st.fb = self.frame_fcs(fields)
                    if self.framed and self.length:
                        n = min(n if n is not None else self.length, self.length - hb - self.fcs_bits)
                    st.bad = False
                    if failed is not None and not self.keep_failed and failed[max(a, i - hb):min(end, i + (n or 0) + fb)].any():
                        est["fec_failed"] += 1 # The code under it failed: its header passing its CRC proves nothing about the data
                        emit(data.meta, self, None, fields, None, False, st.start)
                        if not failed[max(a, i - hb):i].any():
                            # Only the payload failed, perhaps for want of what this header says (a decoder before still at
                            # another rate): said to the steps before (out None: nothing of it follows), a re-run decodes it
                            publish(data.meta, self, {**fields, **({"bits": n} if n is not None else {})}, at=st.start + hb,
                                    span=n, group=st.start)
                            if n is not None:
                                publish(data.meta, self, {"frame_bits": hb + n + fb}, at=st.start, span=hb + n + fb, group=st.start)
                        self._failed_header(data.meta, st, hb, n_out)
                        st.mode, st.left = (Mode.DROP if n is not None else Mode.SKIP), (n or 0) + fb
                        continue
                    if (self.select and any(fields.get(k) != v for k, v in self.select.items())) \
                            or (self.where is not None and not self._kept(fields)):
                        est["skipped"] += 1 # Not one of the frames kept
                        st.mode, st.left = (Mode.DROP if n is not None else Mode.SKIP), (n or 0) + fb
                        continue
                    if not fb:
                        est["frames"] += 1
                    est["last"] = fields
                    at = st.start + hb
                    said = {**fields, **({"bits": n} if n is not None else {}), **({"ok": True} if "failed" in self.publishes else {})}
                    publish(data.meta, self, said, at=at, out=n_out, span=n, group=st.start)
                    st.said_at = (at, n) # (a free mask is published here when the FCS has said it)
                    if n is not None: # (a payload ended by a unit: its frame's bits once it ends)
                        publish(data.meta, self, {"frame_bits": hb + n + fb}, at=st.start, out=None, span=hb + n + fb, group=st.start)
                    anchor(data.meta, self, at, n_out)
                    st.mode, st.left, st.body, st.fields, st.part = Mode.PAYLOAD if n is not None else Mode.UNITS, n, np.zeros(0, bool), fields, np.zeros(0, bool)
                    if n == 0 and not fb: # A header that is the whole frame: done now, not when more bits come
                        st.mode = Mode.SKIP
                        self._emit(data.meta, st.fields, self._bytes_order(st.body), True if self.crc is not None else None, st.start,
                                   st.held)
                        self._after(data.meta, st, self._bytes_order(st.body), True, pos0 + i, n_out)
                elif st.mode == Mode.PAYLOAD:
                    take = min(st.left, end - i)
                    if self.keep_failed and failed is not None and failed[i:i + take].any():
                        st.bad = True
                    chunk = self._white(x[i:i + take], len(st.body)) # (plain from here on)
                    if not st.fb and self.blocks is None: # (with an FCS or blocks: held until they say the frame is good)
                        part = np.concatenate((st.part, chunk)) if self.payload_lsb else chunk
                        give = len(part)//8*8 if self.payload_lsb and st.left > take else len(part) # whole bytes, then the rest
                        out.append(self._bytes_order(part[:give]))
                        n_out += give
                        st.part = part[give:]
                    st.body = np.concatenate((st.body, chunk))
                    i += take
                    st.left -= take
                    self._used(st, take)
                    if st.left <= 0:
                        st.mode = Mode.SKIP if not st.fb else Mode.FCS
                        st.tail = np.zeros(0, bool)
                        if not st.fb and self.blocks is not None:
                            body, oks = self._unblock(st.body, st.held)
                            good = all(oks) and self.payload_ok(st.fields, body)
                            if good:
                                out.append(body)
                                n_out += len(body)
                            else:
                                est["fcs_failed"] += 1
                            self._emit(data.meta, {**st.fields, "blocks_ok": oks}, body, bool(good), st.start, st.held, wire=st.body)
                            self._after(data.meta, st, body, bool(good), pos0 + i, n_out)
                        elif not st.fb:
                            body = self._bytes_order(st.body)
                            good = self.payload_ok(st.fields, body)
                            bad = self.keep_failed and st.bad
                            if bad:
                                est["fec_failed"] += 1
                            self._emit(data.meta, st.fields, body, False if bad else good if self.crc is not None or self.pvalid is not None else None, st.start, st.held)
                            self._after(data.meta, st, body, good, pos0 + i, n_out)
                elif st.mode == Mode.UNITS: # A payload ended by a unit: one unit at a time
                    u = self.until
                    take = min(u.unit - len(st.part), end - i)
                    st.part = np.concatenate((st.part, x[i:i + take]))
                    i += take
                    self._used(st, take)
                    if len(st.part) < u.unit:
                        break
                    st.body, st.part = np.concatenate((st.body, st.part)), np.zeros(0, bool)
                    unit = self._bytes_order(st.body[-u.unit:])
                    if u.parity and not self._parity_ok(unit):
                        est["parity_failed"] += 1 # (units: the FCS says whether the frame is good)
                    if not self._ends(self._unit_value(unit)) and len(st.body) < u.max*u.unit:
                        continue
                    whole = len(st.held) + len(st.body) + st.fb
                    publish(data.meta, self, {"frame_bits": whole}, at=st.start, out=None, span=whole, group=st.start)
                    st.mode, st.tail = (Mode.FCS if st.fb else Mode.SKIP), np.zeros(0, bool)
                    if not st.fb:
                        body = self._bytes_order(st.body)
                        good = self.payload_ok(st.fields, body)
                        out.append(self._plain(body))
                        n_out += len(body)
                        self._emit(data.meta, st.fields, body, good if self.crc is not None or self.pvalid is not None else None, st.start, st.held)
                        self._after(data.meta, st, body, good, pos0 + i, n_out)
                elif st.mode == Mode.FCS: # The frame check sequence over header and payload
                    take = min(st.fb - len(st.tail), end - i)
                    st.tail = np.concatenate((st.tail, x[i:i + take]))
                    i += take
                    self._used(st, take)
                    if len(st.tail) < st.fb:
                        break
                    covered = np.concatenate((st.held, st.body)) if self.fcs_header else self._covered(st.body)
                    if self.fcs_free is not None: # (the mask is a field: the check says nothing but where `valid` holds)
                        mask = np.asarray(self.fcs.field(covered), bool) ^ st.tail
                        st.fields[self.fcs_free] = int("".join("1" if b else "0" for b in mask), 2)
                        if getattr(st, "said_at", None) is not None:
                            at, n = st.said_at
                            publish(data.meta, self, {self.fcs_free: st.fields[self.fcs_free]}, at=at, out=n_out, span=n, group=st.start)
                        good = self.fcs_valid is None or bool(_config.evaluate(
                            self.fcs_valid, {**self.fcs_with, **{k: v for k, v in st.fields.items() if not isinstance(v, (list, dict))}},
                            f"header {self.name}"))
                    else:
                        good = np.array_equal(self._masked(self.fcs.field(covered)), st.tail)
                    body = self._bytes_order(st.body) # (the FCS is over the bits as sent)
                    good = good and self.payload_ok(st.fields, body)
                    if good:
                        out.append(self._plain(body))
                        n_out += len(body)
                        est["frames"] += 1
                    else:
                        est["fcs_failed"] += 1
                    self._emit(data.meta, st.fields, body, bool(good), st.start, st.held, st.tail)
                    self._after(data.meta, st, body, bool(good), pos0 + i, n_out)
                    st.mode = Mode.SKIP
                elif st.mode == Mode.DROP: # A failed frame's payload: used up, not given out
                    take = min(st.left, end - i)
                    i += take
                    st.left -= take
                    self._used(st, take)
                    if st.left <= 0:
                        st.mode = Mode.SKIP
                else: # Skip to the next frame
                    take = end - i if st.frame_left is None else min(end - i, max(st.frame_left, 0))
                    i += take
                    self._used(st, take)
                    if st.frame_left is None:
                        break
        y = np.concatenate(out) if out else np.zeros(0, bool)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.PACKETS)

    def _restart(self, st, pos):
        st.mode, st.held, st.start, st.left = Mode.HEADER, np.zeros(0, bool), pos, 0
        st.frame_left = self.length if self.framed and self.length else None

    @staticmethod
    def _used(st, n):
        if st.frame_left is not None:
            st.frame_left -= n

    # ---- transmit

    def encode(self, data):
        ctx = dict(data.ctx)
        st = self._state(ctx, True)
        x = data.bits() if hasattr(data, "bits") else np.asarray(data.data)
        x = np.asarray(x).astype(bool).reshape(-1)
        pos = data.meta.pos
        out, n_out = [], 0
        def frame(payload, at):
            nonlocal n_out
            if self.until is not None:
                payload = self._units_tx(payload)
            payload = self._bytes_order(payload) # As sent: the FCS is over these
            v = self._tx_values(len(payload))
            hdr = self.build(v)
            if self.blocks is not None:
                payload = self._block(payload, hdr) # (a tx field counted the data; the wire has the CRCs)
            pad = np.zeros(0, bool)
            if self.framed and self.length:
                if len(payload) > self.length - len(hdr) - self.fcs_bits:
                    raise ValueError(f"header {self.name}: a frame of {self.length} bits has no room for a payload of "
                                     f"{len(payload)} (what a header holds itself is its fields)")
                pad = np.zeros(self.length - len(hdr) - self.fcs_bits - len(payload), bool)
            head = np.concatenate((self.preamble, hdr))
            covered = np.concatenate((hdr, payload)) if self.fcs_header else self._covered(payload)
            tail = np.zeros(0, bool) if not self.frame_fcs(v) else self._masked(self.fcs.field(covered), v)
            anchor(data.meta, self, at, n_out)
            publish(data.meta, self, {**v, "bits": len(payload)}, at=at, out=n_out + len(head), span=len(payload))
            if self.spoil: # (a wrong check: the FCS's last bit, else the header CRC's)
                bad = tail if len(tail) else head if self.crc is not None else None
                if bad is not None:
                    bad[-1] ^= True
            tail = np.concatenate((tail, self.postamble))
            if self.trailer or self.pad_to: # (zeros after the frame: a tail, then to a whole number of units)
                n = len(hdr) + len(payload) + len(tail) + len(pad) + self.trailer
                pad = np.concatenate((pad, np.zeros(self.trailer + (-n % self.pad_to if self.pad_to else 0), bool)))
            whole = len(hdr) + len(payload) + len(tail) + len(pad)
            publish(data.meta, self, {"frame_bits": whole}, at=at, out=n_out + len(self.preamble), span=None, group=at) # (no end: the next frame start ends it)
            out.append(np.concatenate((head, self._white(payload, 0), tail, pad)))
            n_out += len(head) + len(payload) + len(tail) + len(pad)
        # The payload a frame takes: what `payload` says (the rest of the frame padding: spare bits, GPS's parity bits
        # worked out after), else the frame's room
        per = None if not self.framed or not self.length else \
            self.payload_bits(self.values) if self.payload_given else self.length - self._header_size() - self.fcs_bits
        # One frame per call, from a frame start: no frame length, or one that leaves a payload no room
        if per is None or per <= 0:
            if len(x) or (self._start and (self._start is not FIRST or data.flush)): # (an empty block makes a frame of
                self._start = False # fields alone where a control starts one, or the stream ends: at its start, it waits)
                frame(x, pos)
        else:
            if self._start:
                self._start = False
                if len(st.pend): # A frame cut short by the next one: out padded
                    frame(st.pend, st.pend_pos)
                st.pend, st.pend_pos = np.zeros(0, bool), pos
            if st.pend_pos is None:
                st.pend_pos = pos
            st.pend = np.concatenate((st.pend, x))
            while len(st.pend) >= per:
                frame(st.pend[:per], st.pend_pos)
                st.pend, st.pend_pos = st.pend[per:], st.pend_pos + per
            if data.flush and len(st.pend):
                frame(st.pend, st.pend_pos)
                st.pend, st.pend_pos = np.zeros(0, bool), st.pend_pos + len(st.pend)
        y = np.concatenate(out) if out else np.zeros(0, bool)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.DATA)


    @staticmethod
    def load(name, obj):
        if "fields" not in obj:
            raise ConfigError(f"header {name}: needs 'fields'")
        h = Header(name, obj["fields"], obj.get("order", "msb"), obj.get("crc"), obj.get("payload"), obj.get("preamble"),
                   obj.get("framed", False), obj.get("fcs"), obj.get("payload_order", "msb"), obj.get("payload_fields"),
                   obj.get("groups"), obj.get("whiten"), obj.get("blocks"))
        h.valid, h.valid_with = obj.get("valid"), dict(obj.get("with") or {})
        h.pvalid = obj.get("payload_valid")
        h.trailer = int(obj.get("trailer", 0)) # Transmitting: zeros after the frame (a tail)
        if obj.get("failed", "drop") not in ("drop", "keep"):
            raise ConfigError(f"header {name}: failed is \"drop\" or \"keep\", not {obj['failed']!r}")
        h.keep_failed = obj.get("failed") == "keep"
        if h.keep_failed and (h.fcs is not None or h.blocks is not None or h.crc is not None or h.framed or h.payload is None):
            raise ConfigError(f"header {name}: failed \"keep\" is for a payload of a said length with no check of its own")
        if obj.get("postamble"): # Transmitting: known bits after the FCS (ACARS's DEL)
            post = obj["postamble"]
            if set(post) - {"word", "bits"} or not {"word", "bits"} <= set(post):
                raise ConfigError(f"header {name}: postamble is {{\"word\": ..., \"bits\": n}}, not {post}")
            h.postamble = h._value_bits(post["word"], int(post["bits"]))
        if obj.get("length") is not None: # A framed header's frame length until a control says another
            if not h.framed:
                raise ConfigError(f"header {name}: `length` is the frame length of a framed header (\"framed\": true)")
            h.length = int(obj["length"])
        return h

    # ---- blocks of data and CRC

    def _block_size(self, i):
        sizes = self.blocks.sizes
        return sizes[min(i, len(sizes) - 1)]

    def _unblock(self, wire, head):
        """(the data of a payload of blocks, each block's CRC verdict): a last block with no room for its CRC fails"""
        w, crc = self.blocks.crc.width, self.blocks.crc
        wire = np.asarray(wire, bool)
        data, oks, at, i = [], [], 0, 0
        while at < len(wire):
            room = len(wire) - at - w
            if room < 0:
                oks.append(False)
                break
            n = min(self._block_size(i), room)
            block = wire[at:at + n]
            data.append(block)
            oks.append(bool(np.array_equal(crc.field(self._under(block, i, head)), wire[at + n:at + n + w])))
            at, i = at + n + w, i + 1
        return (np.concatenate(data) if data else np.zeros(0, bool)), oks

    def _under(self, block, i, head):
        """What block i's CRC is over: its data, the first block's with the header's bits where `header` says"""
        return np.concatenate((np.asarray(head, bool), block)) if self.blocks.header and not i else block

    def _block(self, data, head):
        """Transmitting: the data as blocks, each with its CRC"""
        data = np.asarray(data, bool)
        out, at, i = [], 0, 0
        while at < len(data):
            n = min(self._block_size(i), len(data) - at)
            out += [data[at:at + n], np.asarray(self.blocks.crc.field(self._under(data[at:at + n], i, head)), bool)]
            at, i = at + n, i + 1
        return np.concatenate(out) if out else np.zeros(0, bool)

def _crc(name, args=None):
    from .serial import load
    return load(f"crc/{name}", **(args or {})).encoder
