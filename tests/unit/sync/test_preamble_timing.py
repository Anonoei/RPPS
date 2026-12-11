"""rp.sync.time.PreambleTiming: frames sent whenever there is one, each timed from its preamble"""
import numpy as np
import pytest

import rpps as rp

WORD = [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0]
SPS = 4

def frames(rng, offsets, gap=101):
    """Preamble + 40 pulse position bits per frame, held for SPS samples a symbol, each after `gap` + its offset samples"""
    sent, parts = [], []
    for off in offsets:
        bits = rng.integers(0, 2, 40)
        chips = np.concatenate((WORD, np.stack((bits, 1 - bits), 1).ravel()))
        parts += [np.zeros(gap*SPS + off), np.repeat(chips, SPS)]
        sent.append(chips)
    x = np.concatenate(parts + [np.zeros(gap*SPS)])
    return (x + 0.02*rng.standard_normal(len(x))).astype(np.float32), sent

def run(x, cuts, **kw):
    stage = rp.sync.time.PreambleTiming(WORD, SPS, **kw)
    stream, out = None, []
    for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        d = rp.Data(x[a:b], Fs=8e6, sps=SPS, stream=stream, flush=b == len(x))
        stream = d.stream
        out.append(np.asarray((d + stage).data))
    return np.concatenate(out)

def found(y, sent):
    """The sliced symbols of `sent` are in y, in order"""
    s, at = "".join("1" if v > 0.5 else "0" for v in y), 0
    for chips in sent:
        at = s.find("".join(map(str, chips)), at)
        if at < 0:
            return False
        at += len(chips)
    return True

def test_each_frame_is_timed_on_its_own():
    x, sent = frames(np.random.default_rng(1), [0, 1, 2, 3, 1, 3])
    y = run(x, [0, len(x)])
    assert found(y, sent)

@pytest.mark.parametrize("block", [1, 7, 64, 333])
def test_block_cuts_change_nothing(block):
    x, _ = frames(np.random.default_rng(2), [0, 2, 3], gap=30)
    cuts = sorted(set(range(0, len(x), block)) | {len(x)})
    np.testing.assert_array_equal(run(x, cuts, hold=96), run(x, [0, len(x)], hold=96))

def test_nothing_comes_out_before_the_first_preamble():
    x = np.zeros(4000, np.float32)
    assert len(run(x, [0, len(x)])) == 0

def test_a_word_must_vary():
    with pytest.raises(rp.errors.ConfigError):
        rp.sync.time.PreambleTiming([1, 1, 1])
