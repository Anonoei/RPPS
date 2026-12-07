"""A header's FCS with a "mask": bits XORed onto the check sequence as sent (LTE's PBCH tells its antenna ports by the
mask of the MIB's CRC)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError
from rpps.link.header import Header


def header(mask, **kw):
    fcs = {"crc": "crc16_xmodem", **({"mask": mask} if mask is not None else {}), **kw}
    return Header("t", [], payload="24", fcs=fcs)


def send(h, payload):
    d = rp.Data(np.asarray(payload, bool), flush=True)
    d = d.derive(d.data, d.CAT, d.DT, rep=Rep.DATA)
    return np.asarray((d * h).data).astype(bool)


def receive(h, frame):
    d = rp.Data(np.asarray(frame, bool), flush=True)
    d = d.derive(d.data, d.CAT, d.DT, rep=Rep.DATA)
    out = d / h
    return [m[4] for m in out.meta.stream.control.messages], np.asarray(out.data).astype(bool)


def test_the_mask_is_xored_onto_the_check_sequence_as_sent(rng):
    payload = rng.integers(0, 2, 24).astype(bool)
    plain = send(header(None), payload)
    masked = send(header([1, 0]*8), payload)
    assert np.array_equal(plain[:24], payload) and np.array_equal(masked[:24], payload)
    assert np.array_equal(plain[24:] ^ masked[24:], np.array([1, 0]*8, bool))


def test_only_the_same_mask_checks(rng):
    payload = rng.integers(0, 2, 24).astype(bool)
    frame = send(header([1, 0]*8), payload)
    ok, out = receive(header([1, 0]*8), frame)
    assert ok == [True] and np.array_equal(out, payload)
    for wrong in (None, [0, 1]*8, [1]*16):
        ok, out = receive(header(wrong), frame)
        assert ok == [False] and not len(out)


def test_a_mask_as_a_number_is_the_same_bits(rng):
    payload = rng.integers(0, 2, 24).astype(bool)
    assert np.array_equal(send(header(0xAAAA), payload), send(header([1, 0]*8), payload))


def test_a_mask_is_as_long_as_the_check():
    with pytest.raises(ConfigError, match="mask"):
        header([1, 0, 1])


def test_a_free_mask_is_read_from_the_check_as_a_field_and_valid_says_when_it_counts(rng):
    """An RNTI: the mask is the field the FCS says, and the frame is good where `valid` holds of the fields"""
    payload = rng.integers(0, 2, 24).astype(bool)
    frame = send(header([0, 1]*8), payload)
    h = header(None, free="rnti")
    ok, bits = receive(h, frame)
    assert ok == [True] and np.array_equal(bits, payload)
    msgs = rp.Data(frame, flush=True)
    out = msgs.derive(msgs.data, msgs.CAT, msgs.DT, rep=Rep.DATA) / header(None, free="rnti")
    assert out.meta.stream.control.messages[0][2]["rnti"] == 0x5555
    strict = header(None, free="rnti", valid="rnti < 100")
    assert receive(strict, frame)[0] == [False]
    assert receive(header(None, free="rnti", valid="rnti == limit", **{"with": {"limit": 0x5555}}), frame)[0] == [True]
    with pytest.raises(ConfigError, match="free"):
        header([1]*16, free="rnti")
    with pytest.raises(ConfigError, match="valid"):
        header(None, valid="1")
