"""A block's reliability weights reach a profile's steps on every call, not only the first"""
import numpy as np

import rpps as rp


def test_weights_reach_the_steps_on_every_call():
    p = rp.profile.Profile("weighted", {"steps": [{"code": "take", "every": 2, "count": 1, "unit": 1}]})
    y = np.arange(600).astype(np.complex64)
    w = np.linspace(0.1, 2.0, len(y)).astype(np.float32)
    rx, stream, got, at = p.rx(), None, [], 0
    for n in (100, 0, 250, 250):
        x = rp.Data(y[at:at + n], sps=1, Fs=1e6, stream=stream, flush=at + n >= len(y))
        stream, x.weights = x.stream, w[at:at + n]
        at += n
        out = rx(x)
        assert len(out) == 0 or out.weights is not None
        got += [out.weights] if len(out) else []
    got = np.concatenate(got)
    assert np.array_equal(got, w[::2])
