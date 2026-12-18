"""HDLC framing: round trips, a damaged check sequence, and streaming across any block cut"""
import numpy as np
import pytest

import rpps as rp
from support.signals import as_data_bits, hard


@pytest.mark.parametrize("name", ["hdlc", "hdlc_nrzi"])
def test_hdlc_streams_frames_across_any_block_cut(name, rng):
    fr = rp.link.load(f"frame/{name}")
    pk = [bytes(rng.integers(0, 256, n).astype(np.uint8)) for n in (10, 33, 100, 12)]
    bits, ctx = [], None
    for p in pk:
        d = rp.Data(p) if ctx is None else rp.Data(p, ctx=ctx)
        o = d * fr
        ctx = o.ctx
        bits.append(np.asarray(o.data))
    stream = np.concatenate([rng.integers(0, 2, 37).astype(bool)] + bits + [rng.integers(0, 2, 51).astype(bool)])
    ref = np.unpackbits(np.frombuffer(b"".join(pk), np.uint8)).astype(bool)
    for cuts in ([len(stream)], [5]*(len(stream)//5) + [len(stream) % 5], [1000, 3, len(stream) - 1003]):
        outs, ctx, i = [], None, 0
        for k, c in enumerate(cuts):
            seg = stream[i:i + c]
            d = as_data_bits(seg, flush=k == len(cuts) - 1) if ctx is None else as_data_bits(seg, ctx=ctx, flush=k == len(cuts) - 1)
            o = d / fr
            ctx, i = o.ctx, i + c
            outs.append(hard(o))
        assert np.array_equal(np.concatenate(outs), ref), cuts[:3]

HDLC = [n for n in rp.link.ls()["frame"] if type(rp.link.load(f"frame/{n}").encoder) is rp.link.hdlc] # (not byte stuffing, not frames counted in a burst)

@pytest.mark.parametrize("name", HDLC)
def test_hdlc_round_trip(name, rng):
    h = rp.link.load(f"frame/{name}").encoder
    frames = [bytes(rng.integers(0, 256, n).astype(np.uint8)) for n in (max(10, h.min_bytes), 33, 100)] # (AX.25: 17 at least)
    frames.append(b"\xff"*max(12, h.min_bytes)) # Runs of ones need bit stuffing
    got, aborts = h.deframe(h.encode(frames))
    assert aborts == 0
    assert [p for p, ok in got] == frames
    assert all(ok for p, ok in got)

@pytest.mark.parametrize("name", HDLC)
def test_hdlc_bad_fcs_flagged(name, rng):
    h = rp.link.load(f"frame/{name}").encoder
    frames = [bytes(rng.integers(0, 256, 40).astype(np.uint8)) for _ in range(3)]
    bits = h.encode(frames).copy()
    mid = len(bits)//2
    bits[mid] ^= True
    out, status = h.decode(bits, status=True)
    got, aborts = h.deframe(bits)
    assert list(status) == [0 if ok else -1 for _, ok in got]
    assert sum(ok for _, ok in got) < len(frames) and ((status < 0).sum() + aborts) >= 1

@pytest.mark.parametrize("name", ["hdlc_nrzi", "kiss"])
def test_lead_flags_go_before_a_streams_first_frame_only(name, rng):
    """`lead` (a TNC's TXDELAY): that many more flags before the first frame of a stream, none before the next ones"""
    pk = [bytes(rng.integers(0, 256, n).astype(np.uint8)) for n in (20, 33)]
    def sent(lead):
        fr, ctx, bits = rp.link.load(f"frame/{name}"), None, []
        fr.lead = lead
        for p in pk:
            o = (rp.Data(p) if ctx is None else rp.Data(p, ctx=ctx)) * fr
            ctx = o.ctx
            bits.append(np.asarray(o.data))
        return bits
    plain, led = sent(0), sent(30)
    assert len(led[0]) == len(plain[0]) + 30*8 and np.array_equal(led[1], plain[1])
    fr = rp.link.load(f"frame/{name}")
    assert np.array_equal(hard(as_data_bits(np.concatenate(led), flush=True) / fr),
                          np.unpackbits(np.frombuffer(b"".join(pk), np.uint8)).astype(bool))

@pytest.mark.parametrize("name", ["ais", "vdl4"])
def test_a_training_sequence_goes_before_the_one_opening_flag(name):
    """ITU-R M.1371 and ETSI EN 302 842-1: 24 bits 0101..., a flag, the frame, a flag"""
    code = rp.link.load(f"frame/{name}").encoder
    payload = bytes(range(21))
    bits = code.encode([payload]).astype(int)
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    assert bits[:32].tolist() == [0, 1]*12 + flag and bits[-8:].tolist() == flag
    assert len(bits) == 24 + len(code.frame(payload))
    frames, aborts = code.deframe(bits)
    assert [(bytes(p), bool(ok)) for p, ok in frames] == [(payload, True)] and not aborts

def odd_frame(h):
    """A payload whose stuffed frame is not a whole number of bytes of bits (ones need stuffing)"""
    return next(p for n in range(max(20, h.min_bytes), 60) for p in [b"\xfe"*n] if len(h.bare([p])) % 8)

@pytest.mark.parametrize("name", HDLC)
def test_a_continuous_transmitter_sends_flags_bare_frames_and_flags(name, rng):
    """start, frames flag to flag, fill and end are what `encode` sends, cut into the pieces a continuous transmitter sends"""
    h = rp.link.load(f"frame/{name}").encoder
    frames = [bytes(rng.integers(0, 256, 30).astype(np.uint8)), odd_frame(h)] # (ones: bit stuffing)
    whole = h.encode(frames, lead=5)
    made = np.concatenate((h.start(5), h.bare(frames), h.end())).astype(np.uint8)
    if h.nrzi: # (the line coding is the definition's: not in the pieces)
        made = np.cumsum(1 - made) % 2
    assert np.array_equal(made, whole)
    assert len(h.flags(3)) == 24 and np.array_equal(h.flags(2), np.tile(h.flag_bits, 2).astype(bool))
    # a frame's stuffed length is not whole bytes, and the flags after it start on the next bit
    ones = h.bare([odd_frame(h)])
    assert len(ones) % 8 != 0
    pieces = np.concatenate((h.start(1), ones, h.flags(3), h.bare(frames), h.flags(1))).astype(np.uint8)
    got, aborts = h.deframe((np.cumsum(1 - pieces) % 2).astype(bool) if h.nrzi else pieces.astype(bool))
    assert aborts == 0 and [p for p, ok in got] == [odd_frame(h)] + frames and all(ok for _, ok in got)

def test_a_stuffed_frame_is_not_whole_bytes_and_the_next_flag_follows_at_once():
    h = rp.link.load("frame/hdlc").encoder
    body = odd_frame(h)
    n = len(h.bare([body]))
    assert n % 8 != 0 # (the stuffed zeros)
    both = h.bare([body, body])
    assert len(both) == 2*n and np.array_equal(both[n:], h.bare([body]))

def test_nrzi_in_the_definition_goes_on_from_call_to_call(rng):
    """A stream of calls is the line coding of the stream, not of each call restarted from level 0"""
    fr = rp.link.load("frame/hdlc_nrzi")
    pk = [bytes(rng.integers(0, 256, n).astype(np.uint8)) for n in (20, 33, 17)]
    out, ctx = [], None
    for p in pk:
        o = (rp.Data(p) if ctx is None else rp.Data(p, ctx=ctx)) * fr
        ctx = o.ctx
        out.append(np.asarray(o.data).astype(np.uint8))
    h = fr.encoder
    raw = np.concatenate([np.concatenate([h.training, np.tile(h.flag_bits, h.idle + (fr.lead if i == 0 else 0))]
                                         + [h.frame(p)] + [np.tile(h.flag_bits, h.idle)]) for i, p in enumerate(pk)]).astype(np.uint8)
    assert np.array_equal(np.concatenate(out), (np.cumsum(1 - raw) % 2).astype(np.uint8))

def test_byte_stuffing_flags_and_bare_frames(rng):
    h = rp.link.load("frame/kiss").encoder
    frames = [bytes(rng.integers(0, 256, 25).astype(np.uint8)), bytes([h.flag])*3 + b"abc"]
    assert np.array_equal(np.concatenate((h.start(4), h.bare(frames))), h.encode(frames, lead=4))
    assert len(h.flags(3)) == 24 and len(h.end()) == 0
    got, aborts = h.deframe(np.concatenate((h.flags(2), h.bare(frames[:1]), h.flags(5), h.bare(frames[1:]), h.flags(1)))) \
        if hasattr(h, "deframe") else (None, 0)
    if got is not None:
        assert [p for p, ok in got] == frames
