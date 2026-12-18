"""Header compression whose headers take their shape from the full packet: kept layout, replaced bytes, a header held
past a short full packet, and packets given out without all of the context's header"""
import copy

import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.errors import ConfigError

# [tags: `lead` bytes][opts][short][count][opts option bytes], then the payload
STORED = "kept_lead + 3 + (0 if short else opts)"
DEFN = {
    "base": "compression", "type": "context", "given": {"lead": 0, "kept_last": 0}, "contexts": 1, "codes": {},
    "lost": "keep",
    "header": [{"name": "opts", "at": "8*kept_lead", "bits": 8}, {"name": "short", "at": "8*kept_lead + 8", "bits": 8},
               {"name": "count", "at": "8*kept_lead + 16", "bits": 8}],
    "length": STORED,
    "types": {
        "full": {"if": "first >= 128", "full": {
            "cid": "0", "hold": "short",
            "prefix": [{"name": "mark", "bits": 1, "tx": "1"}, {"name": "tags", "bits": 7, "tx": "lead"}],
            "layout": {"lead": "tags"}, "keep": {"last": "kept_last if short else count"}}},
        "delta": {"if": "first < 128", "cid": {"value": "0"},
                  "items": [{"var": "_z", "bits": 1}, {"var": "c", "bits": 1}, {"var": "o", "bits": 1}, {"var": "s", "bits": 5},
                            {"field": "count", "if": "c"},
                            {"bytes": ["kept_lead + 3", "kept_lead + 3 + opts"], "size": "s", "if": "o"},
                            {"field": "opts", "value": "s", "if": "o"}],
                  "emit": STORED, "keep": {"last": "count"}},
    },
    "update": [{"field": "count", "value": "255", "if": "kept_last == 99"}],
    "tx": {"flow": [], "full": "full", "compressed": "delta",
           "vars": {"_z": "0", "c": "d_count != 0", "o": "d_opts != 0", "s": "opts if d_opts != 0 else 0"}},
}


def run(packets, encode=False, lost=()):
    op = _config.load_obj("compression", "t", DEFN)
    out, y = [], None
    for i, p in enumerate(packets):
        if i in lost:
            op.control(lost=True)
        d = rp.Data(np.unpackbits(np.frombuffer(p, np.uint8)).astype(bool),
                    **({} if y is None else {"ctx": y.ctx, "stream": y.stream}))
        y = (d * op) if encode else (d / op)
        out.append(np.packbits(np.asarray(y.data).astype(bool)).tobytes())
    return out


def test_layout_from_the_prefix():
    full = bytes([0x82]) + b"AB" + bytes([0, 0, 7]) + b"pay"
    assert run([full, bytes([0x40, 8]) + b"x"]) == [full[1:], b"AB" + bytes([0, 0, 8]) + b"x"]


def test_bytes_replaced():
    full = bytes([0x80, 2, 0, 7]) + b"op" + b"pay"
    out = run([full, bytes([0x23]) + b"new" + b"x", bytes([0x00]) + b"y"])
    assert out == [full[1:], bytes([3, 0, 7]) + b"new" + b"x", bytes([3, 0, 7]) + b"new" + b"y"]


def test_bytes_past_the_packet():
    full = bytes([0x80, 2, 0, 7]) + b"op"
    assert run([full, bytes([0x25]) + b"no"])[1] == b""


def test_update_if():
    full = bytes([0x80, 0, 0, 99])
    assert run([full, bytes([0x00]) + b"x"])[1] == bytes([0, 0, 255]) + b"x"


def test_hold_and_emit():
    full = bytes([0x80, 2, 0, 7]) + b"op"
    short = bytes([0x80, 2, 1, 7]) + b"rest" # says it has no option bytes: the context keeps the ones before
    out = run([full, short, bytes([0x00]) + b"x"])
    assert out == [full[1:], short[1:], bytes([2, 1, 7]) + b"x"]


def test_lost_keeps_the_context():
    full = bytes([0x80, 0, 0, 7])
    assert run([full, bytes([0x00]) + b"x"], lost=(1,))[1] == bytes([0, 0, 7]) + b"x"


def test_tx_sends_replaced_bytes():
    a, b = bytes([2, 0, 7]) + b"op" + b"p", bytes([3, 0, 7]) + b"xyz" + b"p"
    wire = run([a, a, b], encode=True)
    assert wire == [bytes([0x80]) + a, bytes([0x00]) + b"p", bytes([0x23]) + b"xyz" + b"p"]
    assert run(wire) == [a, a, b]


@pytest.mark.parametrize("item", [{"bytes": ["0", "1"]}, {"bytes": ["0"], "size": 1}, {"bytes": ["0", "1"], "size": 1, "op": "add"}])
def test_refused(item):
    d = copy.deepcopy(DEFN)
    d["types"]["delta"]["items"].append(item)
    with pytest.raises(ConfigError):
        _config.load_obj("compression", "t", d)

def _renamed(old, new):
    import json
    return json.loads(json.dumps(DEFN).replace(f'"name": "{old}"', f'"name": "{new}"'))


@pytest.mark.parametrize("name,why", [("size", "already have 'size'"), ("first", "already have 'first'"), ("kept_x", "already have"),
                                      ("d_x", "already have"), ("lead", "also a given value"), ("tags", "also a prefix field"),
                                      ("s", "also a variable"), ("opts", "two header fields")])
def test_a_field_an_expression_would_not_see_is_refused(name, why):
    with pytest.raises(ConfigError, match=why):
        _config.load_obj("compression", "t", _renamed("short", name))
