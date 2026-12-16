"""feedthrough "invert" and "adverse", against ITU-T V.35 (10/84) Appendix I read bit by bit"""
import numpy as np
import pytest

import rpps as rp
from rpps.code.scram import serial
from rpps.errors import ConfigError


def _adverse(sent):
    """I.2, literally: whether the adverse state is apparent after the bits `sent`, q counted back over them"""
    q = 0
    while q + 9 <= len(sent) and sent[-1 - q] == sent[-9 - q]:
        q += 1
    return q >= 31 and (q - 31) % 32 == 0


def _by_the_text(data):
    sent = []
    for d in data:
        t3 = sent[-3] if len(sent) >= 3 else 0
        t20 = sent[-20] if len(sent) >= 20 else 0
        sent.append(int(d) ^ t3 ^ t20 ^ 1 ^ _adverse(sent))
    return np.array(sent, bool)


def _v35():
    return serial.init("t", {"base": "scramble", "type": "feedthrough", "register": "galois_left", "poly": [20, 3],
                                    "seed": [0]*20, "invert": True, "adverse": {"lag": 8, "run": 31, "every": 32}})


def _locking(n):
    """Data that holds the scrambler in the adverse state, inversions and all: what scrambles to bits of period 8, with a
    stretch of noise in the middle"""
    rng = np.random.default_rng(3)
    want = np.tile(rng.integers(0, 2, 8), n//8 + 1)[:n].tolist()
    want[n//2:n//2 + 50] = rng.integers(0, 2, 50).tolist()
    data = [want[i] ^ (want[i - 3] if i >= 3 else 0) ^ (want[i - 20] if i >= 20 else 0) ^ 1 ^ _adverse(want[:i]) for i in range(n)]
    return np.array(data, bool)


@pytest.mark.parametrize("data", [_locking(1200), np.random.default_rng(1).integers(0, 2, 700).astype(bool)],
                         ids=["adverse", "random"])
def test_scrambles_as_the_recommendation_says(data):
    np.testing.assert_array_equal(np.asarray(_v35().encode(data)), _by_the_text(data))


def test_the_detector_is_exercised():
    s = _v35()
    data = _locking(1200)
    sent = np.asarray(s.encode(data))
    fire, _ = s._watch(sent, (np.zeros(0, bool), 0))
    assert fire.sum() >= 3


def test_note_2():
    """Note 2: a 1:1 pattern into the descrambler comes out with one inverted bit every 32"""
    sent = np.arange(4096) % 2 == 0
    plain = serial.init("p", {"base": "scramble", "type": "feedthrough", "register": "galois_left", "poly": [20, 3],
                                     "seed": [0]*20, "invert": True})
    wrong = np.flatnonzero(np.asarray(_v35().decode(sent)) != np.asarray(plain.decode(sent)))
    assert set(np.diff(wrong)) == {32}


@pytest.mark.parametrize("size", [1, 7, 33, 500])
def test_any_block_size(size):
    data = _locking(1200)
    s = _v35()
    sent = np.concatenate([np.asarray(s.encode(data[i:i + size])) for i in range(0, len(data), size)])
    np.testing.assert_array_equal(sent, _by_the_text(data))
    back = np.concatenate([np.asarray(s.decode(sent[i:i + size])) for i in range(0, len(sent), size)])
    np.testing.assert_array_equal(back[20:], data[20:])


def test_shipped():
    data = np.random.default_rng(2).integers(0, 2, 5000).astype(bool)
    scr = rp.code.scram.load("feedthrough/v35_itu")
    np.testing.assert_array_equal(np.asarray(scr.decode(scr.encode(data)))[20:], data[20:])


def test_adverse_keys():
    with pytest.raises(ConfigError, match="adverse"):
        serial.init("t", {"base": "scramble", "type": "feedthrough", "register": "galois_left", "poly": [20, 3],
                                 "seed": [0]*20, "adverse": {"lag": 8}})
