"""A region's symbol operations (region.wgsl, permute.wgsl; the callers: rpps.symbol.kernels, rpps.sync.kernels). Rows
come from the host or from the operation before (a DeviceArray) and are left on the device"""
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import settings
from .core import DeviceArray, operation


class Region:
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    def _rows(self, x):
        """`x` as a DeviceArray: itself, or uploaded"""
        if isinstance(x, DeviceArray):
            return x
        x = np.ascontiguousarray(x, np.complex64)
        return DeviceArray(self, self.upload("region_in", x), x.shape, np.complex64, [])

    def _content(self, a):
        a = np.ascontiguousarray(a)
        return self.constant(("region", a.dtype.str, a.tobytes()), lambda: a)

    @property
    def region_min(self):
        return settings.webgpu.REGION_MIN

    def fits(self, items):
        """Whether `items` per-item invocations go in one dispatch (and their complex rows in one binding)"""
        return items <= self.max_groups*256 and 8*items <= self.max_binding

    @operation
    def rotate(self, x, phasors):
        """rows[:, i]*phasors[i]"""
        x = self._rows(x)
        n, L = x.shape
        out = self.buffer("rotate_out", 8*n*L)
        step = self.step("region", "rotate", {0: self.uniform(n, L, 0, 0, 0, 0, 0.0, 0.0), 1: x.buffer,
                                              2: self._content(np.asarray(phasors, np.complex64)), 5: out}, (n*L + 255)//256)
        return DeviceArray(self, out, (n, L), np.complex64, x.steps + [step], x.clear)

    @operation
    def pilot_line(self, x, starts, ref, pos, total, lead, left):
        """The line through the phases of the blocks at `starts` (their conjugated values `ref` [blocks, length]), taken
        off the first `total` of each row. pos: the line's positions (`lead` first when there is one), `left`: cycles a
        symbol (one a row) taken off from it first"""
        x = self._rows(x)
        n, L = x.shape
        blocks, length = ref.shape
        pos = np.asarray(pos, np.float64)
        left = np.ascontiguousarray(np.broadcast_to(np.asarray(left, np.float32), (n,)))
        u = self.uniform(n, L, blocks, length, total, int(lead is not None), int(left.any()), float(lead or 0.0))
        fb = self.upload("line_left", left)
        sb = self._content(np.asarray(starts, np.uint32))
        rb = self._content(np.asarray(ref, np.complex64).reshape(-1))
        pb = self._content(np.stack((pos, pos - pos.mean()), axis=1).astype(np.float32))
        means, line = self.buffer("line_means", 8*n*blocks), self.buffer("line_fit", 8*n)
        out = self.buffer("line_out", 8*n*L)
        steps = [self.step("region", "block_means", {0: u, 1: x.buffer, 2: rb, 3: sb, 6: means, 8: fb}, (n*blocks + 63)//64),
                 self.step("region", "fit", {0: u, 4: pb, 6: means, 7: line}, n),
                 self.step("region", "unturn", {0: u, 1: x.buffer, 5: out, 7: line, 8: fb}, (n*L + 255)//256)]
        return DeviceArray(self, out, (n, L), np.complex64, x.steps + steps, x.clear)
