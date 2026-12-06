"""projects/p25_dmr/p25_calls.py: the calls of p25/tsdu's messages, decided and decoded; encrypted ones never decoded"""
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("pysdrlib")
PROJECTS = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECTS))
sys.path.insert(0, str(PROJECTS.parent/"tests"))
import _paths  # noqa: E402,F401
import p25_calls  # noqa: E402
from support.lmr import fm4  # noqa: E402
from support.p25_voice import encryption_sync, link_control, receive, signal  # noqa: E402

def calls_of(rng, units):
    levels, _ = signal(rng, units)
    c = p25_calls.Calls()
    for m in receive(fm4(levels, 0.25, rng, 0.02)):
        c.feed(m)
    return c.finish()

CLEAR, ENC = encryption_sync(0, 0x80, 0), encryption_sync(0x0123456789ABCDEF01, 0x84, 7)

def test_a_clear_call_is_decoded(rng):
    segs = calls_of(rng, [(5, link_control()), (10, CLEAR), (5, link_control()), (10, CLEAR)])
    assert [(s["clear"], s["tg"], s["src"], len(s["pcm"])) for s in segs] == [(True, 0x1234, 0xABCDEF, 4*1440)]
    assert segs[0]["algid"] == 0x80 and np.abs(segs[0]["pcm"]).max() > 0

def test_an_encrypted_call_is_never_decoded(rng, monkeypatch):
    def refuse(self, bits):
        raise AssertionError("an encrypted call's frame reached the vocoder")
    monkeypatch.setattr(p25_calls.imbe.Decoder, "decode", refuse)
    segs = calls_of(rng, [(5, link_control()), (10, ENC), (5, link_control()), (10, ENC)])
    assert [(s["clear"], s["algid"], s["kid"]) for s in segs] == [(False, 0x84, 7)]
    assert not segs[0]["pcm"].any() and len(segs[0]["pcm"]) == 4*1440

def test_a_call_found_encrypted_stays_so(rng):
    """One encryption sync in the clear in the middle of an encrypted call does not turn it on: another call (its link control) does"""
    segs = calls_of(rng, [(5, link_control()), (10, ENC), (5, link_control()), (10, CLEAR), (5, link_control(src=1)), (10, CLEAR)])
    assert [(s["clear"], s["src"]) for s in segs] == [(False, 0xABCDEF), (True, 1)]

def test_a_failed_sync_decodes_nothing_the_call_did_not_clear(rng):
    bad = encryption_sync(0, 0x80, 0)
    bad[:120] ^= rng.random(120) < 0.5
    segs = calls_of(rng, [(5, link_control()), (10, bad)])
    assert [s["clear"] for s in segs] == [False] and segs[0]["why"] == "unchecked"

def test_wav_and_pcap(rng, tmp_path):
    segs = calls_of(rng, [(5, link_control()), (10, CLEAR)])
    wavs = p25_calls.write_wavs(tmp_path, segs)
    p25_calls.write_pcap(tmp_path/"c.pcap", segs)
    assert len(wavs) == 1 and wavs[0].stat().st_size > 44
    assert (tmp_path/"c.pcap").stat().st_size > 24 + 2*1440//160*60
