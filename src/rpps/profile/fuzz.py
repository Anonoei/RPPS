"""Frames made wrong on purpose, to test a receiver: each header field swept, or changed at random

    enc = rp.profile.Encoder("zwave/r2", rate=40e3)
    for v in rp.profile.fuzz.variants(enc.header(), b"hello", sweeps={"header_type": "all"}, count=100, seed=1):
        enc.single(v.payload, override=v.override, spoil=v.spoil) >> radio      # (rpps tx --sweep, --fuzz)

A variant keeps everything else right: the checks are computed over the frame as it is sent (unless the variant spoils
them), and a length the header works out follows the payload unless the variant sets it. Transmit only to equipment you
own or may test, in a band you may use.

A sweep is one field at a time over: "all" (every value of a narrow field), "edges" (0, 1, the top bit and the two
largest), "lo..hi", "a,b,c" or a list. "payload_bytes" sweeps the payload's length (it is cut, or filled by repeating).
Random variants (`count`, repeatable by `seed`) change up to settings.fuzz.MUTATIONS things: fields, the payload's
length or bytes, the check. Fields inside groups, and text and byte fields, are left as they are.
"""
import numpy as np

from .. import _strings
from ..errors import ConfigError
from . import settings

_s = _strings.of(__name__)

class Variant:
    """One frame to send: label (what is wrong with it), override ({field: value}), payload (bytes), spoil (bad check)"""
    __slots__ = ("index", "label", "override", "payload", "spoil")

    def __init__(self, index, label, override, payload, spoil=False):
        self.index, self.label, self.override, self.payload, self.spoil = index, label, override, payload, spoil

    def to_dict(self):
        """Plain values, for a log of what was sent"""
        return {"index": self.index, "label": self.label, "override": self.override, "payload": self.payload.hex(),
                "spoil": self.spoil}

    def __repr__(self):
        return f"<Variant {self.index}: {self.label}>"

def _numbers(header):
    """{name: field} of the header's whole-number fields"""
    return {f["name"]: f for f in header.fields
            if isinstance(f.get("bits"), int) and f.get("type", "uint") == "uint" and "fields" not in f}

def _value(f, raw):
    """A field's value for these bits"""
    return raw*f["scale"] + f.get("offset", 0) if "scale" in f else raw + f.get("offset", 0)

def _edges(bits):
    top = (1 << bits) - 1
    return sorted({0, min(1, top), 1 << (bits - 1), max(top - 1, 0), top})

def _raw(spec, bits, where):
    """The raw values a sweep's spec names"""
    if not isinstance(spec, str):
        return [int(v) for v in (spec if isinstance(spec, (list, tuple)) else [spec])]
    if spec == "edges":
        return _edges(bits)
    if spec == "all":
        if bits > settings.fuzz.ALL_BITS:
            raise ConfigError(_s.all_of_bits_is_too_many(where=where, bits=bits))
        return list(range(1 << bits))
    try:
        if ".." in spec:
            lo, hi = (int(v, 0) for v in spec.split(".."))
            return list(range(lo, hi + 1))
        return [int(v, 0) for v in spec.split(",")]
    except ValueError:
        raise ConfigError(_s.a_sweep_is_all_edges_lo(where=where, spec=spec)) from None

def _sized(payload, n):
    """The payload cut, or repeated (zeros without one), to n bytes"""
    unit = payload or b"\0"
    return (unit*(n//len(unit) + 1))[:n]

def variants(header, payload=b"", sweeps=None, count=0, seed=0):
    """The `Variant`s of a frame with this header: the sweeps in the order given, then `count` random ones"""
    payload = bytes(payload)
    fields = _numbers(header)
    k = 0
    for name, spec in (sweeps or {}).items():
        where = f"sweep {name} of header {header.name}"
        if name == "payload_bytes":
            for n in _raw(spec, settings.fuzz.PAYLOAD.bit_length(), where):
                yield Variant(k, f"payload of {n} bytes", {}, _sized(payload, n))
                k += 1
            continue
        if name not in fields:
            raise ConfigError(_s.no_whole_number_field(where=where, name=name, sorted_fields=sorted(fields)))
        f = fields[name]
        for raw in _raw(spec, f["bits"], where):
            yield Variant(k, f"{name}={_value(f, raw)}", {name: _value(f, raw)}, payload)
            k += 1
    rng = np.random.default_rng(seed)
    checked = header.fcs is not None or header.crc is not None
    kinds = ["field"]*bool(fields)*3 + ["length", "bytes"] + ["check"]*checked
    for _ in range(count):
        override, body, spoil, said = {}, payload, False, []
        for _ in range(int(rng.integers(1, settings.fuzz.MUTATIONS + 1))):
            kind = kinds[int(rng.integers(len(kinds)))]
            if kind == "field":
                name = list(fields)[int(rng.integers(len(fields)))]
                f = fields[name]
                e = _edges(f["bits"])
                raw = e[int(rng.integers(len(e)))] if rng.random() < 0.5 else int(rng.integers(0, 1 << min(f["bits"], 62)))
                override[name] = _value(f, raw)
                said.append(f"{name}={override[name]}")
            elif kind == "length":
                at = [0, 1, max(len(payload) - 1, 0), len(payload) + 1, 2*len(payload), int(rng.integers(0, settings.fuzz.PAYLOAD + 1))]
                body = _sized(payload, at[int(rng.integers(len(at)))])
                said.append(f"payload of {len(body)} bytes")
            elif kind == "bytes" and body:
                b = bytearray(body)
                i = int(rng.integers(len(b)))
                b[i] ^= int(rng.integers(1, 256))
                body = bytes(b)
                said.append(f"payload byte {i} changed")
            elif kind == "check":
                spoil = True
                said.append("bad check")
        yield Variant(k, ", ".join(said) or "unchanged", override, body, spoil)
        k += 1
