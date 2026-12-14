"""Every code takes words in batches (CodeType.decode_batch, encode_batch) and gives each what it gets alone"""
import numpy as np
import pytest

import rpps as rp
from rpps import _config

CODES = [f"{cat}/{n}" for cat, names in _config.ls("fec").items() for n in names]

@pytest.mark.parametrize("name", CODES)
def test_words_together_are_the_words_alone(name):
    path = name.removeprefix("fec/")
    f = _config.find("fec", path)
    code = rp.code.load(path, **_config.examples(_config.read(f)))
    enc, dec = code.encoder, code.decoder
    k = dec.num*dec.unit
    k *= max(1, 96//k)
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, (3, k)).astype(bool)
    alone = np.array([enc.encode(b) for b in bits])
    together = enc.encode_batch(bits)
    np.testing.assert_array_equal(np.asarray(together), alone)
    words = alone.astype(np.uint8)
    words[:, ::29] ^= 1
    np.testing.assert_array_equal(np.asarray(dec.decode_batch(words)), np.array([dec.decode(w) for w in words]))
