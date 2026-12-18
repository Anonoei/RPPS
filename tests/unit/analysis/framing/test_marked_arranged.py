"""The frame search's Reed-Solomon trials take arranged codes (their lengths are bits) too"""
import numpy as np

from rpps.analysis.framing import marked
from rpps.code.coding import Block, cached


def test_an_arranged_reed_solomon_code_is_found():
    plain = cached("block/rs/204_188")
    code = Block.load("t", {"type": "rs", "n": 204, "k": 188, "xor": [1, 0]*816})
    enc = code.encoder
    assert enc.den == 8*204
    assert marked.chance(enc) == marked.chance(plain.encoder)
    rng = np.random.default_rng(0)
    body = np.stack([enc.encode(rng.integers(0, 2, enc.num).astype(bool)) for _ in range(32)]).astype(np.uint8)
    found, trials = marked._codes_in(body, 5.0, [("rs/arranged", enc), ("rs/204_188", plain.encoder)])
    assert found[0] == "rs/arranged" and found[3] == found[4]
