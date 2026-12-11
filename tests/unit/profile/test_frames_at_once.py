"""Frame starts taken in one call (an operator's decode_frames) give what cutting the block at each of them gives"""
import numpy as np
import pytest

import rpps as rp
from rpps.base import Digital, Mod, control, dtype
from rpps.base.types import Category, Rep
from rpps.profile.runner import Runner

OPERATORS = {
    "marker": lambda: rp.code.Marker([1, 0, 1, 1, 0]),
    **{name: lambda name=name: rp.code.Line(name) for name in ("thomas", "manchester", "nrzi", "nrzm", "invert", "biphase_m", "miller")},
}

def _block(x, soft, pos, stream, ctx, flush):
    if soft:
        d = Mod(x, Category.SYMBOL, dtype.LLR, dict(ctx), rep=Rep.CHANNEL)
    else:
        d = Digital(x, Category.SYMBOL, dtype.BITS, dict(ctx), rep=Rep.CHANNEL)
    if stream is not None:
        d.meta.stream = stream
    d.meta.pos = pos
    d.ctx["flush"] = flush
    return d

def _read(op, x, soft, blocks, at_once):
    """(output, failed, anchors as (input position, output item)) of x in `blocks` [(first, end, starts)]"""
    stream, ctx, out, failed, anchors, done = None, {}, [], [], [], 0
    for first, end, starts in blocks:
        pieces = [(first, end, starts)] if at_once else \
                 [(a, b, [0] if a - first in starts else []) for a, b in
                  zip(sorted({first, end, *(first + s for s in starts)}), sorted({first, end, *(first + s for s in starts)})[1:])]
        for a, b, here in pieces:
            d = _block(x[a:b], soft, a, stream, ctx, b == len(x))
            stream = d.stream
            if at_once:
                y = op.decode_frames(d, here)
            else:
                if here:
                    op.control(frame=True)
                y = op.decode(d)
            ctx = y.ctx
            said = control.of(stream).anchors
            anchors += [(at, done + o) for _, at, o, _, _ in said]
            del said[:]
            out.append(np.asarray(y.data))
            f = getattr(y, "failed", None)
            failed.append(np.zeros(len(y), bool) if f is None else f)
            done += len(y)
    return np.concatenate(out), np.concatenate(failed), anchors

@pytest.mark.parametrize("name", OPERATORS)
@pytest.mark.parametrize("soft", [False, True])
def test_an_operator_reads_frames_at_once_as_one_at_a_time(name, soft):
    for seed in range(30):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(1, 400))
        x = rng.standard_normal(n).astype(np.float32) if soft else rng.integers(0, 2, n).astype(bool)
        cuts = sorted({0, n, *rng.integers(0, n, int(rng.integers(0, 6))).tolist()})
        blocks = [(a, b, sorted(set(rng.integers(0, b - a, int(rng.integers(0, 8))).tolist()))) for a, b in zip(cuts[:-1], cuts[1:])]
        want, got = (_read(OPERATORS[name](), x, soft, blocks, at_once) for at_once in (False, True))
        np.testing.assert_array_equal(got[0], want[0], err_msg=f"seed {seed}")
        np.testing.assert_array_equal(got[1], want[1], err_msg=f"seed {seed}")
        assert got[2] == want[2], f"seed {seed}"

def _heard(name, samples, cuts):
    rx = rp.profile.load(name).rx()
    stream, out, messages = None, [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        d = rp.Data(samples[a:b], Fs=8e6, sps=4, flush=b == len(samples), stream=stream)
        stream = d.stream
        out.append(np.asarray(rx(d).data))
        messages += rx.take_messages()
    said = [(m.kind, m.sample, m.crc_ok, repr(m.fields), None if m.payload is None else bytes(m.payload)) for m in messages]
    return np.concatenate(out), said, [(s.map.a, s.map.gaps, s.out_next) for s in rx.slots], list(stream.control.log)

def _mode_s(rng, frames, noise):
    """Mode S frames at 8 MS/s (four samples a chip), their parity right, quiet of any length between"""
    crc = rp.link.load("crc/crc24_mode_s").encoder
    pre = [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0]
    parts = [np.zeros(200)]
    for _ in range(frames):
        body = bytes([0x8D]) + rng.integers(0, 256, 10).astype(np.uint8).tobytes()
        bits = np.unpackbits(np.frombuffer(body + crc.compute(body).to_bytes(3, "big"), np.uint8))
        parts += [np.concatenate((pre, np.stack((bits, 1 - bits), 1).ravel())), np.zeros(int(rng.integers(8, 800)))]
    x = np.repeat(np.concatenate(parts + [np.zeros(2000)]), 4)
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

@pytest.mark.parametrize("seed", range(4))
def test_a_runner_gives_the_same_taking_frame_starts_at_once(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    x = _mode_s(rng, 20, (0.02, 0.1)[seed % 2])
    cuts = sorted({0, len(x), *rng.integers(0, len(x), (0, 3, 8, 20)[seed]).tolist()})
    calls, whole = [], Runner._run_frames
    monkeypatch.setattr(Runner, "_run_frames", lambda self, *a: calls.append(a) or whole(self, *a))
    got = _heard("adsb/mode_s", x, cuts)
    assert calls
    monkeypatch.setattr(Runner, "_starts_only", lambda self, *a: None)
    want = _heard("adsb/mode_s", x, cuts)
    np.testing.assert_array_equal(got[0], want[0])
    assert got[1] == want[1] and len(got[1]) >= 18
    assert got[2:] == want[2:]
