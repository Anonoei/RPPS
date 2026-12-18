"""A header's CRC with a definition's "pad": zeros the check covers that are not sent"""
import numpy as np

import rpps as rp


def test_a_headers_crc_with_pad_checks_what_it_builds(rng):
    h = rp.link.load("header/drm_fac_e")
    bits = h.build({"identity": 2, "service_id": 7, "second_service_id": 9})
    fields, ok = h.parse(bits)
    assert ok and fields["second_service_id"] == 9
    assert np.array_equal(bits[-8:], rp.link.load("crc/crc8_drm").encoder.field(np.concatenate((bits[:-8], np.zeros(4, bool)))))
    bits[50] ^= True
    assert not h.parse(bits)[1]
