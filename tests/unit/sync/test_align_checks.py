"""Align by validity (rpps.sync.checks): offset words, constant weight, repeated and majority-voted copies"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError


def run(stage, x, cuts=None, flush=True):
    """The aligned output and the stream; cuts: seed of random block lengths"""
    sizes = [len(x)]
    if cuts is not None:
        rng, sizes = np.random.default_rng(cuts), []
        while sum(sizes) < len(x):
            sizes.append(min(int(rng.choice([0, 1, 7, 100, 1000])), len(x) - sum(sizes)))
    st, out, i = None, [], 0
    for k, n in enumerate(sizes):
        d = rp.Data(x[i:i + n], Fs=1, sps=1, stream=st, flush=flush and k == len(sizes) - 1)
        st, i = d.stream, i + n
        out.append(np.asarray((d + stage).data))
    return np.concatenate(out), st

def flips(x, ber, seed):
    return x ^ (np.random.default_rng(seed).random(len(x)) < ber)

def rds(n, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 2, 64*n).astype(bool)
    return data, np.asarray((rp.Data(data, Fs=1, sps=1)*rp.code.load("words/rds")).data)

@pytest.mark.parametrize("lead", [0, 5, 26, 51, 103])
def test_offset_words_find_block_and_cycle_phase(lead):
    data, sent = rds(40)
    x = np.concatenate((np.random.default_rng(1).integers(0, 2, lead).astype(bool), sent))
    stage = rp.sync.Align(26, unit=1, check={"code": "rds"}, start="pattern", polarity=False, threshold=0.8)
    y, st = run(stage, x)
    est = st.est["align"]
    assert est["locked"] and len(y) % 26 == 0
    start = (est["boundary"] - lead)
    assert start % 104 == 0 and np.array_equal(y, sent[start:])

@pytest.mark.parametrize("seed", range(10))
def test_offset_words_in_errors_and_blocks(seed):
    """3% bit errors (a block in two hit): locked on a group start, the same however cut"""
    data, sent = rds(60, seed)
    x = flips(np.concatenate((np.random.default_rng(seed).integers(0, 2, 17 + seed).astype(bool), sent)), 0.03, seed)
    stage = rp.sync.Align(26, unit=1, check={"code": "rds"}, start="pattern", polarity=False, threshold=0.5, misses=16)
    y, st = run(stage, x)
    assert (st.est["align"]["boundary"] - 17 - seed) % 104 == 0
    assert len(y) > 50*104 and len(y) % 104 == 0 and st.est["align"]["locks"] == 1
    y2, _ = run(stage, x, cuts=seed)
    assert np.array_equal(y, y2)

def test_lost_lock_gives_whole_cycles_and_finds_the_next():
    data, sent = rds(80)
    gap = np.random.default_rng(3).integers(0, 2, 1000).astype(bool)
    x = np.concatenate((sent[:104*30 + 40], gap, sent[104*40:]))
    stage = rp.sync.Align(26, unit=1, check={"code": "rds"}, start="pattern", polarity=False, threshold=0.7, misses=4)
    for cuts in (None, 5):
        y, st = run(stage, x, cuts=cuts)
        assert st.est["align"]["locks"] == 2 and len(y) % 104 == 0
        groups = y.reshape(-1, 104)
        known = {g.tobytes() for g in sent.reshape(-1, 104)}
        assert sum(g.tobytes() in known for g in groups) >= len(groups) - 1 >= 60

def test_noise_does_not_lock():
    x = np.random.default_rng(4).integers(0, 2, 40000).astype(bool)
    y, st = run(rp.sync.Align(26, unit=1, check={"code": "rds"}, start="pattern", threshold=0.6), x)
    assert not len(y) and st.est["align"]["locks"] == 0

def test_constant_weight_and_polarity():
    words = [w for w in range(128) if bin(w).count("1") == 4]
    rng = np.random.default_rng(5)
    chars = rng.choice(words, 200)
    sent = ((chars[:, None] >> np.arange(6, -1, -1)) & 1).astype(bool).reshape(-1)
    x = np.concatenate((rng.integers(0, 2, 24).astype(bool), sent))
    for inverted in (False, True):
        y, st = run(rp.sync.Align(7, unit=1, check={"weight": 4, "bits": 7}, acquire=16), x ^ inverted)
        assert st.est["align"]["polarity"] == (-1 if inverted else 1)
        assert np.array_equal(y[-7*150:], sent[-7*150:])

def test_majority_of_three_copies():
    """A word of 40 bits and a fixed 8-bit check, sent three times over: the check of the vote aligns it at 4% errors,
    where hardly any single copy passes, and Diversity votes it back"""
    rng = np.random.default_rng(6)
    words = rng.integers(0, 2, (120, 49)).astype(bool)
    words[:, :8] = [1, 0, 1, 1, 0, 0, 1, 0]
    sent = np.repeat(words[:, None], 3, axis=1).reshape(-1)
    x = flips(np.concatenate((rng.integers(0, 2, 31).astype(bool), sent)), 0.04, 7)
    check = {"majority": [0, 49, 98], "check": {"word": "0xB2", "bits": 8}}
    stage = rp.sync.Align(147, unit=1, check=check, threshold=0.7, polarity=False)
    for cuts in (None, 8):
        y, st = run(stage, x, cuts=cuts)
        first = st.est["align"]["boundary"] - 31
        assert first % 147 == 0
        back = rp.Data(y, Fs=1, sps=1, flush=True)/rp.code.Diversity(49, 3, [0, 1, 2])
        got = np.asarray(back.data).reshape(-1, 49)
        want = words[first//147:][:len(got)]
        assert len(got) == len(want) and np.mean(got != want) < 0.008 and back.errors.sum() > 0

def test_marker_or_check_not_both():
    with pytest.raises(ValueError):
        rp.sync.Align(8, markers=(1,), check={"weight": 4, "bits": 7})
    with pytest.raises(ConfigError):
        rp.sync.checks.build({"weight": 4, "bit": 7})
    with pytest.raises(ConfigError):
        rp.sync.checks.build({"parity": 1})
