"""narrow(most=): a channel's newest samples alone, the same as the end of the whole cut"""
import numpy as np

from rpps.analysis.monitor.channels import narrow


def test_the_newest_samples_of_a_channel_alone():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(1 << 18) + 1j*rng.standard_normal(1 << 18)).astype(np.complex64)
    picks = {1: (1e6, 500e3), 2: (-2e6, 6e6)}
    blocks = lambda: (x[a:a + 10000] for a in range(0, len(x), 10000))
    whole = narrow(8e6, blocks(), picks)
    for most in (100, 5000, 1 << 20):
        for k, (Fs, y) in narrow(8e6, blocks(), picks, most=most).items():
            assert Fs == whole[k][0] and np.array_equal(y, whole[k][1][-most:])
