"""FLEX paging at 6400 bit/s (profile/flex/6400) against frames built here: the layout as read off a recording whose pages
multimon-ng decodes"""
import numpy as np
import pytest

import rpps as rp

SPS, RATE = 16, 3200
SYNC2 = ("1000100010001000100010001000100010001000100010001000100010001000111011011000010000100010001000100010001000100010"
         "001000100010001000100010001000100001001001111011")
LEVEL = {(0, 0): 3, (0, 1): 1, (1, 1): -1, (1, 0): -3}

def bch(info):
    """21 information bits -> the codeword: the BCH (31,21) check bits and even parity after them"""
    v = int("".join(map(str, info)), 2) << 10
    r = v
    for i in range(30, 9, -1):
        if r >> i & 1:
            r ^= 0x769 << (i - 10)
    out = [int(c) for c in format(v | r, "031b")]
    return out + [sum(out) & 1]

def info_of(fields):
    v = fields["checksum"] | fields["cycle"] << 4 | fields["frame_number"] << 8 | fields["traffic"] << 17
    return [(v >> i) & 1 for i in range(21)]

def symbols(fields, words):
    """A frame's 6000 levels"""
    outer = lambda bits: [3 if b == 0 else -3 for b in bits for _ in range(2)]
    head = [int(c) for c in format(0xAAAAAAAA215F59395555DEA0A6C6, "0112b")] + bch(info_of(fields))
    out = outer(head)
    out += [LEVEL[int(SYNC2[i]), int(SYNC2[i + 1])] for i in range(0, 160, 2)]
    coded = np.array([bch(list(w)) for w in words.reshape(352, 21)]).reshape(4, 11, 8, 32)
    phases = coded.transpose(0, 1, 3, 2).reshape(4, 2816) # eight codewords a block, bit by bit
    bits = phases.T.reshape(-1) # phases A, B, C, D in turn: two symbols of two bits
    out += [LEVEL[a, b] for a, b in zip(bits[0::2], bits[1::2])]
    assert len(out) == 6000
    return np.array(out, float)

def modulate(levels, seed):
    f = np.repeat(levels*1600.0, SPS)
    f = np.convolve(f, np.ones(5)/5, "same")
    x = np.exp(2j*np.pi*np.cumsum(f)/(RATE*SPS))
    x = np.concatenate((x, np.exp(2j*np.pi*4800*np.arange(2000)/(RATE*SPS))))
    rng = np.random.default_rng(seed)
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, block=1 << 30):
    rx, st, msgs = rp.profile.load("flex/6400").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=RATE*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

def fields(n):
    f = {"checksum": 0, "cycle": 7, "frame_number": n, "roaming": 0, "repeat": 0, "traffic": 14}
    v = f["cycle"] << 4 | n << 8 | 14 << 17
    f["checksum"] = (15 - sum(v >> k & 15 for k in range(0, 21, 4))) & 15
    return f

def words(seed):
    return np.random.default_rng(seed).integers(0, 2, 7392).astype(np.uint8)

@pytest.mark.parametrize("block", [1 << 30, 70001])
def test_two_frames(block):
    sent = [(fields(47), words(1)), (fields(48), words(2))]
    lead = np.tile([3.0, 3.0, -3.0, -3.0], 64)
    msgs = receive(modulate(np.concatenate([lead] + [symbols(f, w) for f, w in sent]), 1), block)
    fiw = [m.fields for m in msgs if m.kind == "fiw"]
    got = [m for m in msgs if m.kind == "words"]
    assert fiw == [f for f, _ in sent]
    assert [bytes(m.payload) for m in got] == [np.packbits(w).tobytes() for _, w in sent]

def test_a_frame_with_a_codeword_past_correcting_still_comes_out():
    f, w = fields(47), words(3)
    lv = symbols(f, w)
    for t in (2, 9, 20): # three errors in phase A's first codeword: detected, not correctable
        at = 224 + 64 + 80 + 2*8*t
        lv[at] = -lv[at]
    got = [m for m in receive(modulate(np.concatenate((np.tile([3.0, 3.0, -3.0, -3.0], 64), lv)), 2)) if m.kind == "words"]
    assert len(got) == 1 and got[0].crc_ok is False
    read = np.unpackbits(np.frombuffer(bytes(got[0].payload), np.uint8))[:7392]
    assert np.array_equal(read[21:], w[21:])

def test_the_transmitter_sends_each_frame():
    sent = [(fields(n), words(n)) for n in (10, 11, 12)]
    tx = rp.profile.load("flex/6400").tx()
    frames = [{"fiw": np.zeros(0, bool), "words": w.astype(bool)} for _, w in sent]
    outs = [tx(frames, fields=[{"fiw": f} for f, _ in sent], rate=RATE), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    hz = np.angle(x[1:]*np.conj(x[:-1]))*RATE*SPS/(2*np.pi)
    want = np.concatenate([symbols(f, w) for f, w in sent])
    best = 0.0
    for k in range(SPS):
        got = np.round((hz[k::SPS]/1600 + 3)/2).clip(0, 3)*2 - 3
        for lag in range(0, 40):
            part = got[lag:lag + len(want)]
            if len(part) == len(want):
                best = max(best, np.mean(part == want))
    assert best == 1.0
