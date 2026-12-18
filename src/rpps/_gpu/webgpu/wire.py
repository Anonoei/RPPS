"""Samples sent up in their own bytes and turned into complex floats on the device (wire.wgsl), so the host converts
nothing and a narrow format uploads less"""
from typing import TYPE_CHECKING, Any

import numpy as np

from ... import _strings
from .core import DeviceArray, operation

_s = _strings.of(__name__)

_KINDS = {"u": 0, "i": 1, "f": 2}


class Wire:
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    @operation
    def from_wire(self, raw, rows, n, kind, bits, big=False, full_scale=1.0):
        """(rows, n) complex64, a DeviceArray, from the bytes of `rows` rows of `n` samples one after another. kind: "u"
        unsigned (centered on full_scale), "i" two's complement, "f" float; bits: of I alone (4, 8, 16, 32; floats 16, 32,
        64, those rounded to 32); big: big-endian values; integers are divided by full_scale. As pysdrlib reads and scales
        its complex formats"""
        raw = np.ascontiguousarray(raw).reshape(-1).view(np.uint8)
        total = int(rows)*int(n)
        size = 1 if bits == 4 else bits//4
        if kind not in _KINDS or bits not in ((16, 32, 64) if kind == "f" else (4, 8, 16, 32)):
            raise ValueError(_s.from_wire_no_bit_values_of(bits=bits, kind=kind))
        if len(raw) != total*size:
            raise ValueError(_s.from_wire_rows_of_samples_of(rows=rows, n=n, size=size, total_size=total * size, len_raw=len(raw)))
        if 8*total > self.max_binding or len(raw) > self.max_binding:
            raise ValueError(_s.from_wire_samples_are_more_than(total=total))
        out = self.buffer("wire_out", 8*total)
        if not total:
            return DeviceArray(self, out, (rows, n), np.complex64, [])
        rb = self.upload("wire_raw", raw)
        scale = 1.0 if kind == "f" else float(full_scale)
        u = self.uniform(total, _KINDS[kind], bits, int(bool(big)), scale, scale if kind == "u" else 0.0)
        step = self.step("wire", "convert", {0: u, 1: rb, 2: out}, self.groups(total))
        return DeviceArray(self, out, (rows, n), np.complex64, [step])
