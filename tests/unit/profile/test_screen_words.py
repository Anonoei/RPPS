"""What `try`'s screen runs many words at a time says what one at a time does"""
import numpy as np
import pytest

import rpps as rp


def _llr(x):
    return rp.Data(np.asarray(x, np.float32), Fs=1.0).derive(np.asarray(x, np.float32), rp.base.Category.CODE,
                                                             rp.base.dtype.LLR, rp.base.Mod, rep=rp.base.Rep.CHANNEL)

@pytest.mark.parametrize("op", [rp.code.Place(1920, 480), rp.code.Place(500, 0),
                                rp.code.scram.load("additive/lte_pbch", pci=77)], ids=str)
def test_words_as_one_at_a_time(op):
    words = np.random.default_rng(0).standard_normal((3, 480)).astype(np.float32)
    assert op.batch_key(480) is not None
    got = op.decode_words(words)
    for word, y in zip(words, got):
        one = rp.Data(word, Fs=1.0, flush=True)
        one = one.derive(word, rp.base.Category.CODE, rp.base.dtype.LLR, rp.base.Mod, rep=rp.base.Rep.CHANNEL) / op
        np.testing.assert_allclose(y, np.asarray(one.data), rtol=1e-6)

def test_a_header_of_a_payload_and_its_check_screens():
    h = rp.load("header/link/lte_mib", mask=0x5555)
    assert h.screens(40) and not h.screens(39)
    rng = np.random.default_rng(1)
    rows = rng.integers(0, 2, (4, 40)).astype(bool)
    for row in rows[:2]: # (two with the check they ask for)
        row[24:] = np.asarray(h.fcs.field(row[:24]), bool) ^ np.asarray([(0x5555 >> i) & 1 for i in range(15, -1, -1)], bool)
    assert h.passes(rows).tolist() == [True, True, False, False]

def test_a_screen_decides_soft_words_and_takes_a_payload_sent_least_significant_first():
    h = rp.load("header/link/bt_edr_ev", uap=0x47, bytes=3)
    msg = np.random.default_rng(2).integers(0, 2, 24).astype(bool)
    row = np.concatenate((msg, np.asarray(h.fcs.field(msg), bool)))
    soft = (1.0 - 2.0*row).astype(np.float32) # (positive: 0)
    assert h.screens(40) and h.passes(np.stack((row, ~row))).tolist() == [True, False]
    assert h.passes(np.stack((soft, -soft))).tolist() == [True, False]

def test_a_screened_search_reads_what_an_unscreened_one_does(monkeypatch):
    """btbr/edr's eSCO: each of 64 clocks times a range of lengths"""
    from rpps.profile import search
    from support.bluetooth import access_code, edr_burst, edr_ev_payload, header
    x = edr_burst(access_code(0x111111) + header(1, 6, 0, 0, 0, 0x5A, 22), edr_ev_payload(0x5A, 22, bytes(range(20))))

    def read():
        rx = rp.profile.load("btbr/edr", uap=0x5A, packet="ev", limit=24).rx()
        rx(rp.Data(x, Fs=4e6, sps=4, flush=True))
        return [(m.crc_ok, m.payload) for m in rx.take_messages()]

    cls = next(c for c in vars(search).values() if isinstance(c, type) and "_hopeless" in vars(c))
    real, ruled_out = cls._hopeless, []
    def counted(self, *a):
        out = real(self, *a)
        ruled_out.append(sum(map(len, out)))
        return out
    monkeypatch.setattr(cls, "_hopeless", counted)
    screened = read()
    assert sum(ruled_out) > 1000 and (True, bytes(range(20))) in screened
    monkeypatch.setattr(cls, "_hopeless", lambda self, data, frames, lives=None: [set() for _ in frames])
    assert read() == screened
