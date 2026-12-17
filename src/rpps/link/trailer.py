"""Packets given a trailer, null packets deleted (what a receiver's `trailer` and `insert` of rpps.link.packets
take off and put back)

    {"link": "trailer", "id": "ts_trailer",
     "bits": 1504,                          the packets that come in, bits each
     "fields": [...],                       the header fields read of each (rpps.link.fields), what `delete` is over
     "values": {"npd": 1, "issyi": 1},      numbers the expressions below may use (a profile's params)
     "delete": "pid == 8191",               packets this holds for are deleted (only when `limit` allows), counted in `dropped`
     "limit": 255,                          at most this many in a row: the next one is kept
     "trailer": [{"name": "issy", "bits": 16, "if": "issyi", "tx": "(index*4) % 32768"},
                 {"name": "dnp", "bits": 8, "if": "npd", "tx": "dropped"}]}
                                            fields put after each packet kept: expressions over `index` (the packet's number
                                            among all that came in, deleted ones too), `dropped` (deleted since the last
                                            one kept), the header's fields and `values`

Transmit only: bits in, bits out (`rp.link.Trailer(spec) .encode`, or `data * op`), the packets a receiver's packets step takes
the trailer off and puts the deleted ones back of. It is not a profile step: a frame's data field must hold what is left
once packets are deleted, and the framers count in the units their first step is given. A deleted packet at the stream's end has no packet to carry its count: it is lost. The trailer
is the sender's: what an ISSY field counts (the modulator's clock) is the expression's, a counter here.
"""
import numpy as np

from .. import _config
from ..base import Digital, dtype
from ..base.control import anchor
from ..base.rpps import Pipe
from ..base.types import Category, Rep
from ..errors import ConfigError
from .fields import Schema
from .. import _strings
_s = _strings.of(__name__)

KEYS = {"link", "id", "comment", "bits", "fields", "values", "delete", "limit", "trailer"}

class Trailer(Pipe):
    """Packets of `bits` each given their trailer, those `delete` holds for dropped (see the module)"""
    CATEGORY = Category.LINK

    def __init__(self, spec, name="trailer"):
        bad = set(spec) - KEYS
        if bad:
            raise ConfigError(_s.unknown_keys(where=f"link trailer {name}", bad=sorted(bad), known=sorted(KEYS)))
        self.name = name
        if "bits" not in spec or "trailer" not in spec:
            raise ConfigError(_s.link_trailer_needs_bits_and_trailer(name=name))
        self.bits = int(spec["bits"])
        self.fields = Schema(spec.get("fields", []), "msb", f"trailer {name} fields")
        self.header_bits = self.fields.fixed_bits
        if self.header_bits is None or self.header_bits > self.bits:
            raise ConfigError(_s.link_trailer_the_header_is_fields(name=name, bits=self.bits))
        self.schema = Schema(spec["trailer"], "msb", f"trailer {name} trailer")
        self.values = dict(spec.get("values", {}))
        self.delete, self.limit = spec.get("delete"), int(spec.get("limit", 255))
        self.extra = self.schema.build({}, {**self.values, "index": 0, "dropped": 0, **self._blank()}).size

    def _blank(self):
        return {f["name"]: 0 for f in self.fields.fields if "name" in f}

    def __str__(self):
        return f"Trailer({self.name})"

    def takes(self, encode):
        return {Rep.DATA, Rep.PACKETS}

    def pos_rate(self, decode):
        return None if self.delete is not None else (self.bits + self.extra)/self.bits

    def encode(self, data):
        ctx = dict(data.ctx)
        key = (self, "tx")
        st = dict(ctx.get(key) or {"held": np.zeros(0, bool), "index": 0, "dropped": 0})
        x = np.concatenate((st["held"], np.asarray(data.bits()).astype(bool).reshape(-1)))
        n = len(x)//self.bits
        out, sent, start = [], 0, data.meta.pos - len(st["held"])
        for k in range(n):
            pk = x[k*self.bits:(k + 1)*self.bits]
            fields = self.fields.parse(pk[:self.header_bits])[0] if self.header_bits else {}
            scope = {**self.values, **{a: b for a, b in fields.items() if not isinstance(b, (list, dict))},
                     "index": st["index"], "dropped": st["dropped"]}
            st["index"] += 1
            if self.delete is not None and st["dropped"] < self.limit and _config.evaluate(self.delete, scope, self.name):
                st["dropped"] += 1
                continue
            tail = self.schema.build({}, scope)
            anchor(data.meta, self, start + k*self.bits, sent, 1.0) # (its bits go on as they were; the trailer is new)
            out += [pk, tail]
            sent += len(pk) + len(tail)
            st["dropped"] = 0
        st["held"] = x[n*self.bits:]
        y = np.concatenate(out) if out else np.zeros(0, bool)
        ctx[key] = st
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.DATA)
