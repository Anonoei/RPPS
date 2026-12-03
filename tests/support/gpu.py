"""The GPU of the tests that need one: `GPU` (a backend or None) and `needs_gpu` (skip without one). RPPS_DEVICE=wgpu also
takes a software adapter (CI); RPPS_DEVICE=none leaves the GPU out"""
import pytest

from rpps import _accel

GPU = _accel.device()
needs_gpu = pytest.mark.skipif(GPU is None, reason="no GPU (rpps._accel.device(): wgpu and an adapter)")
