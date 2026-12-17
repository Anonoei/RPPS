"""Rows mapped item by item, nothing kept from push to push (map.wgsl)"""
from typing import TYPE_CHECKING, Any

import numpy as np

from .core import DeviceArray, operation
from .stage import Rows_


class Map:
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    @operation
    def hard_rows(self, x):
        """Rows_ of LLRs (float32) as their bits (a u32 each, 1 below 0), each row's count as it was. Nothing is
        submitted yet: it goes with what takes the result"""
        data = x.data
        rows, cap = data.shape
        out = self.buffer("hard_rows", 4*rows*cap)
        step = self.step("map", "hard", {0: self.uniform(rows*cap), 1: data.buffer, 2: out}, self.groups(rows*cap),
                         x.binds)
        steps, data.steps = list(data.steps), []
        return Rows_(self, DeviceArray(self, out, (rows, cap), np.uint32, steps + [step], data.clear), x.counts, x.binds)
