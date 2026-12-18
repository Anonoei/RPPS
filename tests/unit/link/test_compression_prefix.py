"""Header compression whose full packets carry a prefix, with context ids given by a layer before"""
import struct

import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.errors import ConfigError

DEFN = {
    "base": "compression", "type": "context", "given": {"flow": 0}, "contexts": 256, "codes": {},
    "header": [{"name": "kind", "at": 0, "bits": 8}, {"name": "counter", "at": 8, "bits": 16}, {"name": "port", "at": 24, "bits": 8}],
    "length": 4, "valid": "kind == 9",
    "types": {
        "full": {"if": "first >= 128", "full": {"cid": "flow", "keep": {"n": "seq"},
                 "prefix": [{"name": "mark", "bits": 1, "tx": "1"}, {"name": "_r", "bits": 4}, {"name": "seq", "bits": 3, "tx": "(kept_n + 1) % 8"},
                            {"name": "form", "bits": 8, "tx": "0x21"}]}},
        "delta": {"if": "first < 128", "flags": ["_z", "c", "_a", "_b", "_d"], "cid": {"value": "flow"},
                  "items": [{"var": "n", "bits": 3}, {"field": "counter", "if": "c"}],
                  "require": "n == (kept_n + 1) % 8", "keep": {"n": "n"}},
    },
    "tx": {"flow": ["port"], "cid": "flow", "full": "full", "compressed": "delta",
           "vars": {"n": "(kept_n + 1) % 8"}, "flags": {"c": "d_counter != 0"}},
}


def run(packets, encode, flows):
    op = _config.load_obj("compression", "t", DEFN)
    out, y = [], None
    for p, flow in zip(packets, flows):
        op.control(flow=flow)
        d = rp.Data(np.unpackbits(np.frombuffer(p, np.uint8)).astype(bool),
                    **({} if y is None else {"ctx": y.ctx, "stream": y.stream}))
        y = (d * op) if encode else (d / op)
        out.append(np.packbits(np.asarray(y.data).astype(bool)).tobytes())
    return out


def packet(counter, port, payload=b"data"):
    return struct.pack(">BHB", 9, counter, port) + payload


def test_prefix_and_given_context():
    sent = [packet(5, 1), packet(5, 1), packet(6, 1), packet(40, 2), packet(6, 1)]
    flows = [7, 7, 7, 200, 7]
    wire = run(sent, True, flows)
    assert wire[0] == bytes([0x81, 0x21]) + sent[0] # full: the prefix, then the packet as it is
    assert wire[1] == bytes([0x02]) + b"data"        # nothing changed: the sequence number alone
    assert wire[2] == bytes([0x43, 0, 6]) + b"data"  # the counter changed
    assert wire[3] == bytes([0x81, 0x21]) + sent[3] # another flow: its own context
    assert wire[4] == bytes([0x04]) + b"data"        # the first flow's, still there
    assert run(wire, False, flows) == sent


@pytest.mark.parametrize("change", [
    lambda d: d["types"]["full"]["full"]["prefix"].append({"name": "odd", "bits": 3}),
    lambda d: d["types"]["delta"].update(cid={"value": "flow", "bits": 8}),
    lambda d: d["types"]["full"]["full"].update(prefx=[]),
])
def test_refused(change):
    import copy
    d = copy.deepcopy(DEFN)
    change(d)
    with pytest.raises(ConfigError):
        _config.load_obj("compression", "t", d)
