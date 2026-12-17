"""A header's `payload_valid`: an expression over the header's fields and the payload's, so a frame whose payload says what
the header cannot (a length field the receiver tried) is failed, with no FCS to say so"""
import numpy as np
import pytest

import rpps as rp
from support.radio_tx import lsb


@pytest.mark.parametrize("tried,said,good", [(5, 5, True), (6, 5, False), (4, 5, False), (0, 0, True)])
def test_the_length_the_payload_says_is_the_length_tried(tried, said, good):
    h = rp.link.load("header/bt_br_aux1", bytes=tried, ptype=9)
    fields, ok = h.parse(h.build({"lt_addr": 1, "type": 9, "flow": 0, "arqn": 0, "seqn": 0}))
    assert ok
    payload = lsb(2, 2) + [1] + lsb(said, 5) + [b for byte in range(said) for b in lsb(byte, 8)]
    payload = np.asarray((payload + [0]*(8*(1 + tried)))[:8*(1 + tried)], bool)
    assert h.payload_ok(fields, h._bytes_order(payload)) is good
