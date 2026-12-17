"""The "concat" block type: codes side by side"""
import numpy as np

import rpps as rp


def test_concat_encodes_and_decodes_each_part(rng):
    c = rp.code.serial.init("two", {"base": "block", "type": "concat", "parts": [{"code": "block/uep/gsm_sch"}, {"uncoded": 5}],
                                    "pad": 3})
    msg = rng.integers(0, 2, 4*c.encoder.num).astype(bool)
    word = c.encoder.encode(msg)
    assert (c.encoder.num, c.encoder.den) == (40, 86) and len(word) == 4*86
    sch = rp.code.load("block/uep/gsm_sch").encoder
    assert np.array_equal(word[:78], sch.encode(msg[:35])) and np.array_equal(word[78:83], msg[35:40])
    llr = 4.0*(1 - 2.0*word) + rng.normal(size=len(word))
    llr[[3, 20, 100]] *= -1
    assert np.array_equal(c.decoder.decode(llr), msg)
    assert np.array_equal(c.decoder.decode(word), msg)
    assert len(c.decoder.decode(llr[:0])) == 0 and len(c.encoder.encode(msg[:0])) == 0
