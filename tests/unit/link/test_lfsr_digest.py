"""The LFSR digest checksum"""
import numpy as np
import pytest

import rpps as rp
from rpps.link.checksum import checksum
from rpps.logger import Logger


def reference(data, gen, key):
    """rtl_433's lfsr_digest8"""
    s = 0
    for byte in data:
        for i in range(7, -1, -1):
            if byte >> i & 1:
                s ^= key
            key = (key >> 1) ^ gen if key & 1 else key >> 1
    return s

@pytest.mark.parametrize("gen, key", [(0x98, 0x3e), (0x98, 0xf1), (0x8c, 0x01)])
def test_digest_as_the_reference(gen, key, rng):
    c = checksum(Logger(), "lfsr", width=8, poly=gen, key=key)
    for n in (1, 4, 11):
        data = rng.integers(0, 256, n).astype(np.uint8).tobytes()
        assert c.compute(data) == reference(data, gen, key)

def test_digest_goes_where_a_crc_does(config_layer, tmp_path, rng):
    d = tmp_path/"crc"
    d.mkdir()
    (d/"mine.json").write_text('{"type": "checksum", "algorithm": "lfsr", "width": 8, "poly": "0x98", "key": "0x3e"}')
    config_layer(tmp_path)
    c = rp.link.load("crc/mine").encoder
    bits = rng.integers(0, 2, 36).astype(bool)
    word = c.encode(bits)
    assert len(word) == 44 and c.syndrome(word) == 0
    word[5] ^= True
    assert c.syndrome(word) != 0

def test_poly_and_key_go_with_lfsr_only():
    with pytest.raises(Exception):
        checksum(Logger(), "lfsr", width=8, poly=0x98)
    with pytest.raises(Exception):
        checksum(Logger(), "sum", width=8, poly=0x98, key=1)
