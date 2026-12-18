"""sync delimit "stride": a delimiter that is a byte, not the same bits across two bytes"""
import numpy as np
import pytest

import rpps as rp


@pytest.mark.parametrize("cut", [None, 13, 40])
def test_the_word_across_two_bytes_is_not_a_delimiter(cut):
    data = bytes([0, 0, 0x02, 0x41, 0x40, 0x42, 0x43, 0x44]) # 0x40 0x42 hold 00000010 across them
    bits = np.unpackbits(np.frombuffer(data, np.uint8)).astype(bool)
    for stride, frames in ((8, 1), (1, None)):
        op = rp.sync.Delimiter(0x02, 8, stride=stride)
        parts = [bits] if cut is None else np.split(bits, range(cut, len(bits), cut))
        out, ctx, stream = [], None, None
        for i, p in enumerate(parts):
            last = i == len(parts) - 1
            d = rp.Data(p, flush=last) if stream is None else rp.Data(p, ctx=ctx, stream=stream, flush=last)
            y = d + op
            ctx, stream = y.ctx, y.stream
            out.append(np.asarray(y.data).astype(bool))
        found = stream.est["delimiter"]["frames"]
        if frames:
            assert found == 1
            assert np.packbits(np.concatenate(out)).tobytes() == data[3:]
        else:
            assert found > 1
