"""One GPU shared by threads: each gets its own results while the others run, constants dropped under them too"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rpps._gpu import settings
from support.gpu import GPU, needs_gpu


@needs_gpu
def test_threads_get_their_own_results(monkeypatch):
    monkeypatch.setattr(settings.webgpu, "CONSTANTS_KEPT", 3) # (so they are dropped while in use)
    rng = np.random.default_rng(0)
    jobs = []
    for i in range(8):
        y = (rng.normal(size=4096 + 256*i) + 1j*rng.normal(size=4096 + 256*i)).astype(np.complex64)
        taps = rng.normal(size=16 + i).astype(np.complex64)
        jobs.append((y, taps, GPU.preamble_metric(y, taps, 1.0)))

    def run(job):
        y, taps, want = job
        for _ in range(20):
            got = GPU.preamble_metric(y, taps, 1.0)
            assert all(np.array_equal(a, b) for a, b in zip(got, want))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(run, jobs))
