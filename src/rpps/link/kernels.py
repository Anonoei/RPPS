"""Batch kernels of the link operators: `HeaderDecode` of a framed header (rpps.parallel)

Checked row for row against the operator run frame by frame (tests/unit/parallel/test_batch_kernels.py). Host work
only
"""
import numpy as np

from .. import _strings
from ..base.data import Digital
from ..base.kernel import Form, Kernel
from ..base.types import Category, Rep, dtype
from ..errors import StreamError

_s = _strings.of(__name__)

class HeaderDecode(Kernel):
    """A framed header (`rpps.link.header.Header`) of fixed size, one frame a row: its fields and CRC read, and the payload
    they announce given (`payload`, at most the frame's `length` less the header). A row whose header fails its CRC is
    dropped (the operator gives it no payload, and a message with crc_ok False); one shorter than its header gives nothing,
    as the operator does. Rows of one batch give payloads of one length (as `LoopKernel` asks)"""
    def __init__(self, op, length):
        self.op, self.length = op, int(length)
        self.name = f"header:{op.name}"

    def shape(self, n_in):
        return None # (the payload's length is in each header)

    def run(self, b, gpu=None):
        op = self.op
        R, L = b.x.shape
        if L > self.length:
            raise StreamError(_s.a_row_of_bits_holds_more(name=self.name, l=L, length=self.length))
        hb = op.header_bits
        bits = (b.x < 0) if b.form.dt == dtype.LLR else b.x.astype(bool)
        head = bits[:, :hb] if L >= hb else None
        lengths, read = {}, {}
        for i in range(R):
            if b.bad[i]:
                continue
            if head is None: # (shorter than its header, as a frame cut short: no header is read, nothing given)
                lengths[i] = 0
                continue
            fields, ok = op.parse(head[i])
            read[i] = fields
            if not ok:
                b.say(i, self.step, None, fields, ok=False)
                b.fail(i, f"{self.name}: header CRC failed")
                continue
            n = op.payload_bits(fields)
            n = min(n if n is not None else self.length, self.length - hb - op.fcs_bits, L - hb)
            lengths[i] = max(int(n), 0)
        if len(set(lengths.values())) > 1:
            raise StreamError(_s.frames_of_one_batch_gave_different(name=self.name, sorted_set_lengths=sorted(set(lengths.values()))))
        n = next(iter(lengths.values()), 0)
        y = bits[:, hb:hb + n] if head is not None else bits[:, :0]
        for i, fields in read.items(): # (a header that failed said so above)
            if b.bad[i]:
                continue
            if b.code_failed is not None and b.code_failed[i]: # The code under it failed, as the operator says it
                b.say(i, self.step, None, fields, ok=False)
                continue
            ok = True if op.crc is not None else None
            said, frame, parts = op.said(fields, y[i], ok, head[i])
            b.say(i, self.step, None, said, y[i], ok, None if frame is None else (frame, parts))
        b.x = np.ascontiguousarray(y)
        b.form = Form(Digital, Category.LINK, dtype.BITS, Rep.PACKETS, *b.form[4:])
        return b
