"""P25 phase 1 voice (profile/p25/tsdu, LDU1 and LDU2): the link control, the encryption sync and the voice frames of each logical link
data unit, read from the same frames as the control channel's TSBKs. The frames are built here from the same definitions"""
import numpy as np
import pytest

import rpps as rp
from support.lmr import fm4

from support.p25_voice import VOICE, SIDE, ldu, link_control, encryption_sync, signal, receive # noqa: F401

@pytest.mark.parametrize("block", [4096, 1777])
def test_ldu_pair(rng, block):
    """An LDU1 and its LDU2: the link control's talkgroup and source, the encryption sync's algorithm in the clear and its key, and the nine
    voice frames of each as sent"""
    levels, sent = signal(rng, [(5, link_control()), (10, encryption_sync(0, 0x80, 0)), (5, link_control()), (10, encryption_sync(0, 0x80, 0))])
    msgs = receive(fm4(levels, 0.25, rng, 0.02), block)
    assert [m.fields["duid"] for m in msgs if m.kind == "nid"] == [5, 10, 5, 10]
    lc = [m for m in msgs if m.kind == "lc"]
    assert [(m.crc_ok is not False, m.fields["lcf"], bytes(m.fields["args"])[2:4].hex(), bytes(m.fields["args"])[4:].hex()) for m in lc] == \
        [(True, 0, "1234", "abcdef")]*2
    ess = [m for m in msgs if m.kind == "ess"]
    assert [(m.fields["algid"], m.fields["kid"]) for m in ess] == [(0x80, 0)]*2
    voice = [m for m in msgs if m.kind == "voice"]
    assert len(voice) == 4
    for m, frames in zip(voice, sent):
        got = np.unpackbits(np.frombuffer(m.payload, np.uint8))[:1296].astype(bool)
        assert np.count_nonzero(got != np.concatenate(frames)) <= 8 # (the voice bits are not protected here: a channel error may remain)

def test_encrypted_sync_is_read(rng):
    """An encryption sync of another algorithm reads as one, with its key and message indicator"""
    levels, _ = signal(rng, [(5, link_control()), (10, encryption_sync(0x0123456789ABCDEF01, 0x84, 0x0042))])
    ess = [m for m in receive(fm4(levels, 0.25, rng, 0.02)) if m.kind == "ess"]
    assert len(ess) == 1 and ess[0].crc_ok is not False
    assert (ess[0].fields["algid"], ess[0].fields["kid"], bytes(ess[0].fields["mi"]).hex()) == (0x84, 0x42, "0123456789abcdef01")

def test_a_broken_sync_fails_its_check(rng):
    """Bits flipped past what the code corrects: the encryption sync is published failed, so its algorithm is not trusted"""
    side = encryption_sync(0, 0x80, 0)
    side[:120] ^= rng.random(120) < 0.5 # (half the first words' bits)
    levels, _ = signal(rng, [(10, side)])
    ess = [m for m in receive(fm4(levels, 0.25, rng, 0.02)) if m.kind == "ess"]
    assert len(ess) == 1 and ess[0].crc_ok is False

def test_kinds_choose_what_is_read(rng):
    """Only the voice frames asked for: the others' branches are not built"""
    levels, _ = signal(rng, [(5, link_control()), (10, encryption_sync(0, 0x80, 0))])
    msgs = receive(fm4(levels, 0.25, rng, 0.02), kinds={"voice"})
    assert {m.kind for m in msgs} == {"voice"} and len(msgs) == 2
