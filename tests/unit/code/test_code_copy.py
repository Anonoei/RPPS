"""A loaded code keeps nothing of a decode, so a copy of an operator shares it"""
import copy

import numpy as np

import rpps as rp


def test_a_copy_of_a_coding_shares_its_loaded_code_and_decodes_alike():
    c = rp.code.load("block/hamming/ext_64_57")
    d = copy.deepcopy(c)
    assert d is not c and d.encoder is c.encoder and d.decoder is c.decoder
    bits = np.random.default_rng(1).integers(0, 2, 57*4).astype(bool)
    assert np.array_equal(np.asarray(d.decoder.decode(c.encoder.encode(bits))).astype(bool), bits)
