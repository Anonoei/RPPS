"""Viterbi on a GPU: the host's decisions"""
import numpy as np
import pytest

import rpps as rp
from rpps.code.types.viterbi import viterbi
from support.gpu import GPU, needs_gpu

CODES = ((3, [[1, 0, 1], [1, 1, 1]]), (7, [[1, 1, 1, 1, 0, 0, 1], [1, 0, 1, 1, 0, 1, 1]]),
         (9, [[1, 0, 1, 1, 1, 0, 0, 0, 1], [1, 1, 1, 1, 0, 1, 0, 1, 1]]))

@needs_gpu
@pytest.mark.parametrize("K,gen", CODES)
@pytest.mark.parametrize("termination", ("truncated", "zero", "tailbiting"))
def test_the_host_decisions(K, gen, termination):
    code = viterbi(rp.logger.Logger(), 1, 2, K, np.array(gen), None, termination)
    rng = np.random.default_rng(K)
    hard = rng.integers(0, 2, (40, 2*333)).astype(bool) # (random words: every tie and path the host takes)
    np.testing.assert_array_equal(code.decode_batch(hard, gpu=GPU), code.decode_batch(hard))
    soft = (1.0 - 2.0*hard) + rng.standard_normal(hard.shape)
    np.testing.assert_array_equal(code.decode_batch(soft, soft=True, gpu=GPU), code.decode_batch(soft, soft=True))
    assert code.decode_batch(hard[:1, :20], gpu=GPU).shape == code.decode_batch(hard[:1, :20]).shape
