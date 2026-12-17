"""The order 3 search of ordered statistics decoding on a GPU (osd.wgsl): the host's choice, alone and batched"""
import numpy as np
import pytest

from rpps import _accel, _batcher
from rpps.code.types.osd import osd
from rpps.logger import Logger


def _code(rng, n, k):
    return osd(Logger(), np.concatenate((np.eye(k, dtype=np.uint8), rng.integers(0, 2, (k, n - k), dtype=np.uint8)), axis=1),
               order=3)

@pytest.mark.parametrize("n, k", [(48, 24), (101, 40)])
def test_gpu_search_picks_the_hosts_word(n, k, monkeypatch):
    gpu = _accel.gpu()
    if gpu is None:
        pytest.skip("no GPU")
    rng = np.random.default_rng(1)
    code = _code(rng, n, k)
    llr = np.concatenate([rng.standard_normal((4, n)) + mean for mean in (0.0, 1.0, 2.0)])
    seen = {}
    search = code._search
    def spy(*args):
        seen["host"], seen["args"] = search(*args), args
        return seen["host"]
    monkeypatch.setattr(code, "_search", spy)
    code._words(llr)
    np.testing.assert_array_equal(gpu.osd_search(*seen["args"]), seen["host"])
    batcher = _batcher.Batcher(gpu)
    args = seen["args"]
    got = batcher.map(lambda b: code._search_gpu(gpu, batcher, *(a[b:b + 3] for a in args)), range(0, 12, 3))
    assert batcher.batches < batcher.requests == 4
    np.testing.assert_array_equal(np.concatenate(got), seen["host"])
