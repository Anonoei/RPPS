"""Frames as messages: types, fields, check"""
import numpy as np
import pytest

from rpps.analysis.framing import messages


def bits(a):
    return np.unpackbits(np.asarray(a, np.uint8)).astype(bool)

def traffic(rng, n=40, ack=True):
    """Data frames (type 0x21: an address, a counter, random bytes) and, every third, an ack (0x7e: the address,
    constants), a sum over each"""
    out, kinds = [], []
    for i in range(n):
        if ack and i % 3 == 2:
            body = [0x7e, 0xc4, 0x91, i & 255, 0x00, 0x00]
        else:
            body = [0x21, 0xc4, 0x91, i & 255, *rng.integers(0, 256, 2)]
        out.append(bits(body + [sum(int(v) for v in body) & 255]))
        kinds.append(body[0])
    return out, np.array(kinds)

def test_types_of_one_length_are_told_apart(rng):
    frames, kinds = traffic(rng)
    m = messages.read(frames)
    assert len(m.types) == 2
    for t in m.types:
        assert len(set(kinds[t.frames])) == 1
    assert m.checksum is not None and m.checksum.algorithm == "sum8" and all(m.checksum.check(f) for f in frames)
    text = str(m)
    assert "2 types" in text and "." in text and "(check fails)" not in text

def test_one_type_stays_one(rng):
    frames, _ = traffic(rng, ack=False)
    assert len(messages.read(frames).types) == 1

@pytest.mark.parametrize("seed", range(5))
def test_random_frames_are_one_type(seed):
    rng = np.random.default_rng(seed)
    m = messages.read([rng.integers(0, 2, 56).astype(bool) for _ in range(40)])
    assert len(m.types) == 1 and m.crc is None and m.checksum is None

def test_lengths_split_and_a_damaged_frame_is_marked(rng):
    frames, _ = traffic(rng, ack=False)
    frames += [bits([1, 2, 3, v, (6 + v) & 255]) for v in range(5)]
    frames[1] = frames[1].copy()
    frames[1][20] ^= True
    m = messages.read(frames)
    assert sorted(t.length for t in m.types) == [40, 56]
    assert "(check fails)" in str(m)

def test_suggest_names_the_fields_and_the_checksum(rng):
    frames, _ = traffic(rng, ack=False)
    fields, check = messages.suggest(frames)
    assert check is not None and "sum8" in check
    assert fields[-1] == {"name": "checksum_48", "start": 48, "bits": 8, "type": "checksum"}
    assert fields[0]["type"] == "constant" and any(f["type"] == "counter" for f in fields)
    assert [f["start"] + f["bits"] for f in fields[:-1]] == [f["start"] for f in fields[1:]] # (no gap, no overlap)
    assert sum(f["bits"] for f in fields) == 56

def test_suggest_takes_the_commonest_length(rng):
    frames, _ = traffic(rng, ack=False)
    fields, _ = messages.suggest([*frames, bits([1, 2, 3])])
    assert sum(f["bits"] for f in fields) == 56

def test_check_at_finds_the_check_where_it_is_picked(rng):
    frames, _ = traffic(rng, ack=False)
    fit = messages.check_at(frames, 48, 8)
    assert fit is not None and fit.algorithm == "sum8" and fit.start == 0
    assert messages.check_at(frames, 40, 8) is None and messages.check_at(frames, 0, 8) is None
