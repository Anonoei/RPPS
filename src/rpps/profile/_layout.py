"""Where a decoded frame's fields are among its bits: rp.profile.layout (rpps.profile)

    for m in messages:
        for f in rp.profile.layout(m)["fields"]:
            print(f["name"], f["ranges"], f["value"])     # mmsi [[8, 30]] 437869339

The frame is read again with the schemas of the step that gave the message, so a field's place is where the receiver
read it from. For a viewer that lights up a field's bits."""
import numpy as np

from .message import Message


def _bits(data, n=None):
    b = np.unpackbits(np.frombuffer(data or b"", np.uint8)).astype(bool)
    return b if n is None else b[:n]

def _step(steps, kind):
    """The object of the step that gives messages of `kind`: a trunk step's, or one in a branch"""
    for s in steps:
        said = (s.spec.get("message") or {}).get("kind") if hasattr(s, "spec") else None
        if kind in (s.id, said) and hasattr(s.obj, "payload_schema"):
            return s.obj
        if isinstance(s.obj, dict):
            for chain in s.obj.values():
                found = _step(chain if isinstance(chain, (list, tuple)) else getattr(chain, "steps", ()), kind)
                if found is not None:
                    return found
    return None

def _ranges(places):
    """Sorted bit positions as [[first, bits], ...]"""
    out: list = []
    for p in sorted(int(p) for p in places):
        if out and out[-1][0] + out[-1][1] == p:
            out[-1][1] += 1
        else:
            out.append([p, 1])
    return out

def _value(values, name):
    """A field's value and its enum's name from parsed values, by its span's name ("group[2].c")"""
    at = values
    parts = name.replace("[", ".").replace("]", "").split(".")
    for p in parts[:-1]:
        at = at[int(p)] if isinstance(at, list) else at.get(p, {})
    return at.get(parts[-1]), at.get(f"{parts[-1]}.name")

def layout(message, **params):
    """A message's frame laid out: {"bits": "0110...", "parts": [{"name", "first", "bits"}], "fields": [{"name", "part",
    "ranges": [[first, bits], ...], "value", "label"}]}. message: a Message or its to_dict. `bits` is the header as sent,
    the payload as decoded (bytes most significant bit first) and the FCS as sent; ranges count from its start. A field
    sent least significant bit first may be in several ranges; `label` is its enum's name, None without one. A message
    whose profile or step is not found here has its parts and no fields. params: the profile's"""
    from .profile import load
    m = message if isinstance(message, Message) else Message.from_dict(message)
    data, n, parts = m.whole()
    raw = _bits(data, n)
    order = sorted(parts.items(), key=lambda kv: kv[1][0])
    pieces, out = [], {"bits": "", "parts": [], "fields": []}
    at = 0
    for name, (first, count) in order:
        piece = _bits(m.payload, m.bits) if name == "payload" and m.payload is not None else raw[first:first + count]
        pieces.append(piece)
        out["parts"].append({"name": name, "first": at, "bits": len(piece)})
        at += len(piece)
    if pieces:
        out["bits"] = "".join("1" if b else "0" for b in np.concatenate(pieces))
    try:
        obj = _step(load(m.profile, **params).steps, m.kind)
    except Exception: # (a chain's, or definitions that are not here: the parts alone)
        obj = None
    if obj is None:
        return out
    where = {p["name"]: (p, b) for p, b in zip(out["parts"], pieces)}
    def read(part, schema, bits, first, place, scope):
        if schema is None or not len(bits):
            return {}
        try:
            values = schema.parse(bits, scope)[0]
        except Exception:
            values = {}
        for name, start, count in schema.spans(bits, scope):
            try:
                value, label = _value(values, name)
            except (IndexError, KeyError, AttributeError, TypeError):
                value = label = None
            if isinstance(value, (bytes, bytearray)):
                value = bytes(value).hex()
            out["fields"].append({"name": name, "part": part, "ranges": _ranges(first + place[start:start + count]),
                                  "value": value, "label": label})
        return values
    head = {}
    if "header" in where and getattr(obj, "schema", None) is not None:
        p, bits = where["header"]
        place = np.arange(len(bits))
        if obj.order == "lsb": # (the header is kept each byte as sent: read it, and place its fields, as received)
            whole = len(bits)//8*8
            place[:whole] = place[:whole].reshape(-1, 8)[:, ::-1].reshape(-1)
        head = read("header", obj.schema, bits[place], p["first"], place, None)
    if "payload" in where and obj.payload_schema is not None:
        p, bits = where["payload"]
        scope = {k: v for k, v in {**m.fields, **head}.items() if not isinstance(v, (list, dict))}
        read("payload", obj.payload_schema, bits, p["first"], np.arange(len(bits)), scope)
    return out
