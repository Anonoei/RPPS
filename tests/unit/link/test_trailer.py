"""Packets given a trailer and null packets deleted (rpps.link.trailer) against EN 302 307-1 annex D.2, D.3, written out"""
import numpy as np
import pytest

import rpps as rp
from support.ts import ts_stream

NULL = bytes([0x47, 0x1F, 0xFF, 0x10]) + b"\xff"*184

def spec(npd, issyi, issy_bits=16, step=1):
    return {"bits": 1504, "values": {"npd": npd, "issyi": issyi, "bits": issy_bits, "step": step},
            "fields": [{"name": "sync", "bits": 8}, {"name": "tei", "bits": 1}, {"name": "pusi", "bits": 1},
                       {"name": "priority", "bits": 1}, {"name": "pid", "bits": 13}, {"name": "rest", "bits": 8}],
            "delete": "npd and pid == 8191", "limit": 255,
            "trailer": [{"name": "issy", "bits": issy_bits, "if": "issyi",
                         "tx": "((index*step) % 32768) if bits == 16 else (2**23 + (index*step) % 2**22)"},
                        {"name": "dnp", "bits": 8, "if": "npd", "tx": "dropped"}]}

def run(ts, **kw):
    bits = np.unpackbits(np.frombuffer(b"".join(ts), np.uint8)).astype(bool)
    d = rp.Data(bits, Fs=1.0, sps=1, flush=True) * rp.link.Trailer(spec(**kw))
    return np.packbits(np.asarray(d.bits()).astype(np.uint8)).tobytes()

def reference(ts, npd, issyi, issy_bits=16, step=1):
    """Annex D by the book: ISSY after every packet (nulls too), then the nulls out and the count after the next useful one"""
    out, dnp = b"", 0
    for i, t in enumerate(ts):
        if issyi:
            v = (i*step) % 32768 if issy_bits == 16 else 2**23 + (i*step) % 2**22
            t += v.to_bytes(issy_bits//8, "big")
        if npd and t[1:3] == b"\x1f\xff" and dnp < 255:
            dnp += 1
            continue
        out += t + (bytes([dnp]) if npd else b"")
        dnp = 0
    return out

@pytest.mark.parametrize("npd,issyi,bits", [(0, 0, 16), (1, 0, 16), (0, 1, 16), (1, 1, 16), (1, 1, 24)])
def test_trailer_is_the_annex(npd, issyi, bits):
    rng = np.random.default_rng(4)
    ts = []
    for k in range(40):
        ts += [NULL]*int(rng.integers(0, 4)) + ts_stream(rng, 1, 0x100 + k % 3)
    ts += [NULL]*300 + ts_stream(rng, 2, 0x101) # (a run past the 255 DNP counts: the next null is kept)
    got = run(ts, npd=npd, issyi=issyi, issy_bits=bits)
    want = reference(ts, npd, issyi, bits)
    assert got == want
    assert len(got) % ((188 + issyi*bits//8 + npd)) == 0

def test_cut_anywhere_gives_the_same_stream():
    rng = np.random.default_rng(5)
    ts = []
    for k in range(30):
        ts += [NULL]*int(rng.integers(0, 3)) + ts_stream(rng, 1)
    bits = np.unpackbits(np.frombuffer(b"".join(ts), np.uint8)).astype(bool)
    op = rp.link.Trailer(spec(1, 1))
    st, out, i, ctx = None, [], 0, {}
    for n in (7, 1500, 3000, 1, len(bits) - 4508):
        d = rp.Data(bits[i:i + n], Fs=1.0, sps=1, stream=st)
        d.ctx.update(ctx)
        d.flush = i + n >= len(bits)
        st, i = d.stream, i + n
        r = d * op
        ctx = r.ctx
        out.append(np.asarray(r.bits()))
    got = np.packbits(np.concatenate(out).astype(np.uint8)).tobytes()
    assert got == reference(ts, 1, 1)
