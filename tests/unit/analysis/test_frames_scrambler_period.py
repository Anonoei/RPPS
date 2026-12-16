"""A sequence's own period is not a frame with a unique word the length of it"""
import numpy as np

from rpps.analysis.framing import frames


def qpsk(rng, n):
    return np.exp(0.5j*np.pi*(rng.integers(0, 4, n) + 0.5))


def test_a_period_broken_now_and_then_is_no_word():
    rng = np.random.default_rng(3)
    idle = qpsk(rng, 511)
    # Idle data under a 511-symbol scrambler, two blocks in ten something else
    blocks = [idle if k % 10 not in (3, 7) else qpsk(rng, 511) for k in range(120)]
    fr = frames.find(np.concatenate(blocks), "qpsk", max_lag=2000)
    assert fr is None or fr.uw_length <= fr.period//2


def test_a_word_is_still_found():
    rng = np.random.default_rng(4)
    uw = qpsk(rng, 48)
    y = np.concatenate([np.concatenate((uw, qpsk(rng, 463))) for _ in range(120)])
    fr = frames.find(y, "qpsk", max_lag=2000)
    assert fr is not None and fr.period == 511 and abs(fr.uw_length - 48) <= 3
