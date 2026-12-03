"""The GPU of the tests that need one: `GPU` (a backend or None) and `needs_gpu` (skip without one). RPPS_GPU=wgpu also
takes a software adapter (CI); RPPS_GPU=none leaves the GPU out"""
import pytest

from rpps import _accel

GPU = _accel.gpu()
needs_gpu = pytest.mark.skipif(GPU is None, reason="no GPU (rpps._accel.gpu(): wgpu and an adapter)")
