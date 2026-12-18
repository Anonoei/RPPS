"""FrameSync with alternatives that sit at different places of the frame (`before` a dict)"""
import numpy as np
import pytest

import rpps as rp
from rpps.sync import FrameSync


def test_each_word_starts_its_frame_where_it_sits():
    rng = np.random.default_rng(0)
    qpsk = lambda n: np.exp(1j*(np.pi/4 + np.pi/2*rng.integers(0, 4, n)))
    words = {"early": qpsk(24), "late": qpsk(24)}
    before = {"early": 40, "late": 61}
    frames = []
    for name in ["early", "late", "late", "early", "late"]:
        f = qpsk(160)
        f[before[name]:before[name] + 24] = words[name]
        frames.append(f)
    x = np.concatenate([qpsk(100), *frames, qpsk(100)]).astype(np.complex64)
    op = FrameSync(words, before=before, length=160, threshold=0.85, cfo=False)
    y = np.asarray((rp.Data(x, Fs=1.0, sps=1, flush=True) + op).data)
    assert len(y) == 5*160
    np.testing.assert_allclose(y, np.concatenate(frames), atol=1e-3)

def test_before_names_the_words():
    words = {"a": np.ones(16, complex), "b": np.exp(1j*np.arange(16))}
    with pytest.raises(ValueError, match="names the alternatives"):
        FrameSync(words, before={"a": 3, "c": 4}, length=100)
