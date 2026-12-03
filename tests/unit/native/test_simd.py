"""The hot loops are built twice, plain and with AVX2 (csrc/rpps_native/simd): the CPU's build runs, same results"""
import os
import platform
import subprocess
import sys

import numpy as np
import pytest

from rpps import _accel

SCRIPT = """
import hashlib, sys, numpy as np, rpps as rp
from rpps import _accel
rng = np.random.default_rng(0)
x = (rng.normal(size=20000) + 1j*rng.normal(size=20000)).astype(np.complex64)
pre = np.exp(2j*np.pi*rng.random(26))
words = np.exp(2j*np.pi*rng.random((7, 64))) # (not a multiple of four)
table = np.ascontiguousarray(rng.normal(size=(33, 26))/8, dtype=np.float32) # (taps left over after the sixteens: an eight, then single ones)
out = [(rp.Data(x, Fs=1e6, sps=1, flush=True) + rp.sync.FrameSync(pre, words, threshold=0.4, max_length=500)).data,
       (rp.Data(x, Fs=1e6, sps=1) / rp.symbol.load("psk/8psk")).get_soft(),
       (rp.Data(x[:19999], Fs=1e6, sps=1) / rp.symbol.load("apsk/32apsk")).get_soft(), # (symbols left over after the fours)
       _accel.native.demap_llr(x[:999].astype(np.complex128)[None], pre[:8], (np.arange(8)[:, None] >> np.arange(3) & 1).astype(np.uint8),
                               np.zeros(0), False, 8, 1e-6, 1e-3, weights=rng.random((1, 999, 2))),
       _accel.native.fir_decimate(x, np.hanning(65), 64, 3, 6000),
       *_accel.native.preamble_metric(x, pre, float(np.sum(np.abs(pre)**2))),
       *_accel.native.matrix_mf(x, np.arange(100, 19000, 3.9), 4.0, 0.35, 10)[:1]]
reads = [_accel.native.polyphase_read(x, table, 20.0, 0.61, 30000), _accel.native.polyphase_read(x.real.copy(), table, 20.0, 0.61, 30000)]
np.save(sys.argv[1], np.concatenate(reads))
print(_accel.native.simd(), hashlib.sha256(b"".join(np.asarray(a).tobytes() for a in out)).hexdigest())
"""


def run(path, **env):
    p = subprocess.run([sys.executable, "-c", SCRIPT, str(path)], env={**os.environ, **env}, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return (*p.stdout.split(), np.load(path))


def test_the_plain_and_avx2_builds_give_the_same_results(tmp_path):
    if _accel.native is None:
        pytest.skip("no kernels")
    plain, best = run(tmp_path/"plain.npy", RPPS_SIMD="generic"), run(tmp_path/"best.npy", RPPS_SIMD="")
    # (a compiler whose baseline already has AVX2 builds the plain loops with it, and says so)
    assert plain[0] in ("generic", "avx2") and plain[1] == best[1]
    assert np.allclose(plain[2], best[2], rtol=0, atol=1e-5) # (the resampler's reads: fused multiply-adds)
    if platform.machine().lower() in ("x86_64", "amd64"): # (every x86-64 CPU CI runs on has AVX2)
        assert best[0] in ("avx2", "avx512"), "an x86-64 build without its AVX2 loops"
