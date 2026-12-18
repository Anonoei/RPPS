"""LDPC words of many tasks of a batcher with a GPU (rpps._batcher): decoded as one batch there, each task's own back"""
import numpy as np
import pytest

import rpps as rp
from rpps import _accel, _batcher


def _words(c, rng, count, esn0):
    """`count` random codewords and their LLRs at Es/N0 [dB], BPSK"""
    bits = np.stack([c.encode(rng.integers(0, 2, len(c.info)).astype(bool)) for _ in range(count)])
    s = 10**(-esn0/20)
    return bits, (2*((1 - 2.0*bits) + s*rng.standard_normal(bits.shape))/s**2)

def test_tasks_words_decode_as_each_alone():
    gpu = _accel.gpu()
    if gpu is None:
        pytest.skip("no GPU")
    op = next(s.op for s in rp.profile.load("dvbs2/normal").rx().slots if "/ldpc/" in f"/{s.op}")
    c = getattr(op.decoder, "dec", op.decoder)
    rng = np.random.default_rng(0)
    words = [_words(c, rng, n, 3.0) for n in (1, 2, 1, 3)]
    alone = [c.propagate(llr) for _, llr in words]
    batcher = _batcher.Batcher(gpu, patience=0.05)
    got = batcher.map(lambda w: c.propagate(w[1]), words)
    assert batcher.requests == 4 and batcher.batches < 4
    for (bits, _), (cw, done), (want, ok) in zip(words, got, alone):
        assert done.all() and ok.all()
        np.testing.assert_array_equal(cw, bits)
        np.testing.assert_array_equal(cw, want)
