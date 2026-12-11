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

def pulse_positions(rng, lengths, gap, late=0):
    """Frames of `lengths` bits `gap` symbols apart (and a random part of one), through a receiver of one sample a symbol
    sampled `late` sixteenths of a symbol late, brought back to SPS samples a symbol; and each frame's bits"""
    U, sent = 16, []
    parts = [np.zeros(60*U)]
    for n in lengths:
        bits = rng.integers(0, 2, n)
        chips = np.concatenate((WORD, np.stack((bits, 1 - bits), 1).ravel()))
        parts += [np.zeros(int(rng.integers(0, U))), np.repeat(chips, U), np.zeros(gap*U)]
        sent.append(bits)
    x = np.concatenate(parts + [np.zeros(60*U)])
    f = np.fft.fftfreq(len(x), 1/U)
    x = np.fft.ifft(np.fft.fft(x)*np.exp(-0.5*(f/0.7)**8))[late::U]
    x = x + 0.015*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    n = len(x)
    X = np.fft.fft(x)
    Y = np.zeros(SPS*n, complex)
    Y[:n//2], Y[-(n - n//2):] = X[:n//2], X[n//2:]
    return np.abs(np.fft.ifft(Y)*SPS).astype(np.float32), sent

def pairs_found(y, sent):
    """How many frames of `sent` are in y: each pair compared, as a Manchester decoder reads them"""
    at = 0
    n = 0
    s = {}
    for first in (0, 1):
        v = y[first:first + (len(y) - first)//2*2]
        s[first] = "".join("1" if v else "0" for v in v[0::2] > v[1::2])
    for bits in sent:
        word = "".join(map(str, bits))
        n += any(word in s[k] for k in (0, 1))
    return n

@pytest.mark.parametrize("late", range(0, 16, 2))
def test_pairs_read_wherever_the_samples_fall(late):
    x, sent = pulse_positions(np.random.default_rng(late), [112]*30, gap=100, late=late)
    assert pairs_found(run(x, [0, len(x)], hold=240, pairs=True), sent) == 30

@pytest.mark.parametrize("gap", [4, 8, 40])
def test_a_shorter_frame_does_not_hold_the_next_one_off(gap):
    rng = np.random.default_rng(gap)
    x, sent = pulse_positions(rng, [56 if rng.random() < 0.6 else 112 for _ in range(60)], gap=gap)
    assert pairs_found(run(x, [0, len(x)], hold=240, pairs=True), sent) == 60

@pytest.mark.parametrize("block", [1, 63, 500, 4096])
def test_pairs_block_cuts_change_nothing(block):
    x, _ = pulse_positions(np.random.default_rng(7), [112, 56, 56, 112], gap=6)
    x = x if block > 1 else x[:2500]
    cuts = sorted(set(range(0, len(x), block)) | {len(x)})
    np.testing.assert_array_equal(run(x, cuts, hold=240, pairs=True), run(x, [0, len(x)], hold=240, pairs=True))

def test_pairs_need_a_frame_to_decide():
    with pytest.raises(rp.errors.ConfigError):
        rp.sync.time.PreambleTiming(WORD, SPS, pairs=True)

def test_frames_end_to_start_in_noise():
    """A transmitter's own frames touch: a find a little early is still the next frame, not part of the one before"""
    rng = np.random.default_rng(5)
    sent, parts = [], [np.zeros(80)]
    for _ in range(60):
        bits = rng.integers(0, 2, 112)
        parts.append(np.repeat(np.concatenate((WORD, np.stack((bits, 1 - bits), 1).ravel())), SPS))
        sent.append(bits)
    x = np.concatenate(parts + [np.zeros(2000)])
    x = np.abs(x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.float32)
    assert pairs_found(run(x, [0, len(x)], hold=240, pairs=True), sent) == 60

@pytest.mark.parametrize("seed", [0, 3, 20])
def test_pairs_of_short_frames_close_together_cut_anywhere(seed):
    rng = np.random.default_rng(seed)
    x, _ = pulse_positions(rng, [int(rng.choice([56, 112])) for _ in range(8)], gap=int(rng.integers(0, 12)))
    cuts = sorted(set(rng.integers(0, len(x), 40).tolist()) | {0, len(x)})
    np.testing.assert_array_equal(run(x, cuts, hold=240, pairs=True), run(x, [0, len(x)], hold=240, pairs=True))

def finds(x, **kw):
    stage = rp.sync.time.PreambleTiming(WORD, SPS, **kw)
    d = rp.Data(x, Fs=8e6, sps=SPS, flush=True)
    y = np.asarray((d + stage).data)
    return d.stream.est["preamble"]["frames"], y

def test_above_the_quiet_level_leaves_noise_alone_and_keeps_the_frames():
    rng = np.random.default_rng(11)
    noise = np.abs(0.03*(rng.standard_normal(200000) + 1j*rng.standard_normal(200000))).astype(np.float32)
    assert finds(noise, above=3.5)[0] < finds(noise)[0]/2
    x, sent = pulse_positions(rng, [112]*30, gap=100, late=5)
    assert pairs_found(finds(x, hold=240, pairs=True, above=3.5)[1], sent) == 30

@pytest.mark.parametrize("block", [1, 63, 777, 4096])
def test_above_block_cuts_change_nothing(block):
    x, _ = pulse_positions(np.random.default_rng(13), [112, 56, 112], gap=300)
    x = x if block > 1 else x[:3000]
    cuts = sorted(set(range(0, len(x), block)) | {len(x)})
    kw = dict(hold=240, pairs=True, above=3.5)
    np.testing.assert_array_equal(run(x, cuts, **kw), run(x, [0, len(x)], **kw))
