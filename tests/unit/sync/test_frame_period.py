"""FrameSync `period`: a grid of frames after each match, and a frame step on a modulated word (`cpm`)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.control import of

P, L = 200, 32

def _stream(rng, places, n):
    word = np.exp(2j*np.pi*rng.integers(0, 4, L)/4)
    x = 0.3*(rng.normal(size=n) + 1j*rng.normal(size=n))/np.sqrt(2)
    for p in places:
        x[p:p + L] = word
    return word, x.astype(np.complex64)

def _run(fs, x, cuts):
    stream, out, at = None, [], 0
    for i, c in enumerate(cuts):
        d = rp.Data(x[at:at + c], stream=stream, flush=(i == len(cuts) - 1), sps=1)
        stream = d.stream
        out.append(np.asarray((d + fs).data))
        at += c
    log = [(at, f["frame"], f["since"]) for op, f, at, *_ in of(stream).published if op is fs]
    return np.concatenate(out), log

@pytest.mark.parametrize("cut", [[10**6], [0, 7]*600, [333]*20, [0, 1]*250 + [10**6]])
def test_grid_frames_follow_a_match_and_realign(rng, cut):
    # Matches 3 periods apart, the next ones a symbol early and two late (a clock off), one missing (the grid goes on)
    places = [57, 57 + 3*P - 1, 57 + 6*P + 1, 57 + 11*P + 1]
    word, x = _stream(rng, places, 57 + 14*P + 30)
    fs = rp.sync.FrameSync(word, threshold=0.8, period=P, slack=4, first=7)
    cuts, left = [], len(x)
    for c in cut:
        cuts.append(min(c, left))
        left -= cuts[-1]
    cuts += [left]
    y, log = _run(fs, x, cuts)
    starts = [a for a, _, _ in log]
    assert starts == [57, 257, 457, 656, 856, 1056, 1258, 1458, 1658, 1858, 2058, 2258, 2458, 2658, 2858]
    assert [f for _, f, _ in log] == list(range(7, 7 + len(log)))
    assert [s for _, _, s in log] == [0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 4, 0, 1, 2, 3]
    assert len(y) == len(x) - 57 # Everything from the first match on

def test_period_takes_no_length():
    with pytest.raises(ValueError, match="period"):
        rp.sync.FrameSync(np.ones(8), period=100, length=50)
    with pytest.raises(ValueError, match="period"):
        rp.sync.FrameSync(np.ones(8), period=100, slack=100)

def test_a_frame_step_modulates_its_word(rng):
    """`cpm`: the template is the word's modulation, `trim` symbols off each end, found among the samples of a longer one"""
    sps, word = 4, rng.integers(0, 2, 40)
    p = rp._config.load_obj("profile", "test/cpm_word", {"base": "profile", "steps": [
        {"sync": "find_word", "id": "fs", "word": int("".join(map(str, word)), 2), "bits": 40, "cpm": "gmsk/gsm", "sps": sps,
         "trim": 2, "period": 400, "threshold": 0.7}]})
    bits = np.concatenate((rng.integers(0, 2, 60), word, rng.integers(0, 2, 200)))
    x = rp.wave.cpm.load("gmsk/gsm").modulate(bits, sps)
    rx = p.rx()
    out = rx(rp.Data(x, sps=sps, flush=True))
    assert abs((len(x) - len(out.data)) - (60 + 2)*sps) <= 1 # The output starts at the template: the word's 2nd symbol on

@pytest.mark.parametrize("cut", [10**6, 1, 97])
def test_best_takes_the_streams_strongest_whole_frame(rng, cut):
    """A weak copy ahead of the burst and a postamble equal to the preamble are passed over"""
    word, x = _stream(rng, [300, 440], 500)
    x[40:40 + L] = 0.01*word # (a pulse's tail: a perfect match of no strength)
    x[20:40] = x[72:90] = 0
    fs = rp.sync.FrameSync(word, threshold=0.7, length=190, best=True)
    cuts = [0] + [cut]*(len(x)//cut) + [len(x) % cut] if cut < len(x) else [0, len(x)]
    y, log = _run_at(fs, x, cuts)
    assert log == [300] and len(y) == 190
    with pytest.raises(ValueError, match="best"):
        rp.sync.FrameSync(word, best=True, count=1)

def _run_at(fs, x, cuts):
    stream, out, at = None, [], 0
    for i, c in enumerate(cuts):
        d = rp.Data(x[at:at + c], stream=stream, flush=(i == len(cuts) - 1), sps=1)
        stream = d.stream
        out.append(np.asarray((d + fs).data))
        at += c
    return np.concatenate(out), [a for op, f, a, *_ in of(stream).published if op is fs]
