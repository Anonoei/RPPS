"""802.15.4 through its profile"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.signal import channel as ch
from support.dvbs2 import KNOWN
from support.dvbs2 import seeded_bits as bits
from support.profiles import names
from support.signals import hard


def test_802154_builds_the_documented_pairs():
    p = rp.profile.load("ieee802154/2450", sync=KNOWN)
    assert [f"{s.category}:{s.kind}" for s in p.steps] == ["sync:carrier", "wave:stagger", "wave:shape", "sync:timing", "sync:spread",
                                                       "symbol:keying", "code:interleave"]
    # carrier: method none. Known timing takes the matched filter in (it is evaluated at the instants it samples) ...
    assert names(p.rx()) == ["+Stagger", "+Known", "+SpreadSync", "/Keying", "/block/lsb_first"] # octets least significant bit first
    assert str(p.rx().ops[1][1]) == "Known(matched)"
    # ... unless asked not to
    apart = rp.profile.load("ieee802154/2450", sync={"timing": {"method": "known", "fuse": False}})
    assert names(apart.rx()) == ["+Stagger", "+Matched", "+Known", "+SpreadSync", "/Keying",
                              "/block/lsb_first"]
    assert names(p.tx()) == ["*block/lsb_first", "*Keying", "+Shape", "+Stagger"]
    assert str(p.rx().ops[0][1]) == "Stagger(i)" and str(p.tx().ops[-1][1]) == "Stagger(q)"
    assert [s.takes for s in p.steps] == [Rep.SAMPLES, Rep.SAMPLES, Rep.SAMPLES, Rep.SAMPLES, Rep.SYMBOLS,
                                           Rep.SYMBOLS, Rep.CHANNEL]

@pytest.mark.parametrize("sps", [2, 4, 8])
def test_802154_loopback(sps):
    rng = np.random.default_rng(sps)
    p = rp.profile.load("ieee802154/2450", sync=KNOWN, sps=sps)
    msg = rng.integers(0, 256, 60).astype(np.uint8)
    wave = p.tx()(rp.Data(msg, Fs=250e3, sps=1, flush=True))
    assert wave.REP == Rep.SAMPLES and wave.sps == sps
    out = p.rx()(wave)
    assert out.REP == Rep.DATA
    got, bits = hard(out), np.unpackbits(msg).astype(bool)
    assert len(got) >= len(bits) - 8 and np.array_equal(got, bits[:len(got)])

@pytest.mark.parametrize("lead", [0, 4*5]) # whole chip pairs of nothing first: its own sync finds the symbols
def test_802154_from_raw_samples(lead):
    p = rp.profile.load("ieee802154/2450")
    sent = bits(8*200, 3)
    w = p.tx()(rp.Data(sent, Fs=250e3, sps=1, flush=True))
    x = np.concatenate((np.zeros(lead, np.complex64), w.data, np.zeros(400, np.complex64)))
    y = rp.Data(x, Fs=w.Fs, sps=w.sps, flush=True) + ch.TimingOffset(0.37) + ch.ClockDrift(20) \
        + ch.AWGN(esn0_db=10, power=float(np.mean(np.abs(w.data)**2)), seed=1)
    got = hard(p.rx()(y))
    errors = min(np.mean(got[k:k + 1500] != sent[:1500]) for k in range(0, 24, 4))
    assert errors == 0


@pytest.mark.parametrize("name, lead", [("915", 0), ("868", 0)]) # sixteen-chip symbols: 8 chip pairs
def test_802154_sub_ghz_from_raw_samples(name, lead):
    """The 868 and 915 MHz O-QPSK PHYs (16-chip symbols) find their own symbols: a code of so few offsets gates by its own ratio"""
    p = rp.profile.load(f"ieee802154/oqpsk_{name}")
    sent = bits(8*200, 3)
    w = p.tx()(rp.Data(sent, Fs=250e3, sps=1, flush=True))
    x = np.concatenate((np.zeros(lead, np.complex64), w.data, np.zeros(400, np.complex64)))
    y = rp.Data(x, Fs=w.Fs, sps=w.sps, flush=True) + ch.TimingOffset(0.37) + ch.ClockDrift(20) \
        + ch.AWGN(esn0_db=10, power=float(np.mean(np.abs(w.data)**2)), seed=1)
    got = hard(p.rx()(y))
    assert min(np.mean(got[k:k + 1500] != sent[:1500]) for k in range(0, 24, 4)) == 0

@pytest.mark.parametrize("name", ["915", "868"])
def test_802154_sub_ghz_known_loopback(name):
    p = rp.profile.load(f"ieee802154/oqpsk_{name}", sync=KNOWN)
    msg = np.random.default_rng(5).integers(0, 256, 60).astype(np.uint8)
    out = p.rx()(p.tx()(rp.Data(msg, Fs=250e3, sps=1, flush=True)))
    got, sent = hard(out), np.unpackbits(msg).astype(bool)
    assert len(got) >= len(sent) - 8 and np.array_equal(got, sent[:len(got)])

@pytest.mark.parametrize("name, lead", [("915", 0), ("915", 4*5), ("868", 0), ("868", 4*5)])
def test_802154_sub_ghz_frames_after_nothing(name, lead):
    """Its own sync and the SFD find the frame wherever it starts"""
    p = rp.profile.load(f"ieee802154/frames_oqpsk_{name}")
    msg = np.random.default_rng(7).integers(0, 256, 20).astype(np.uint8)
    w = p.tx()(rp.Data(np.unpackbits(msg).astype(bool), Fs=250e3, sps=1, flush=True))
    x = np.concatenate((np.zeros(lead, np.complex64), w.data, np.zeros(400, np.complex64)))
    y = rp.Data(x, Fs=w.Fs, sps=w.sps, flush=True) + ch.AWGN(esn0_db=12, power=float(np.mean(np.abs(w.data)**2)), seed=1)
    out = p.rx()(y)
    assert out.REP == Rep.PACKETS
    assert np.array_equal(hard(out), np.unpackbits(msg).astype(bool))


@pytest.mark.parametrize("name, lead", [("915", 0), ("915", 4*7), ("868", 0), ("868", 4*7)])
def test_802154_bpsk_frames_after_nothing(name, lead):
    """The 868 and 915 MHz BPSK PHYs (15-chip bits, differential, raised cosine): found by the SHR, wherever the frame starts"""
    p = rp.profile.load(f"ieee802154/frames_bpsk_{name}")
    msg = np.random.default_rng(9).integers(0, 256, 20).astype(np.uint8)
    w = p.tx()(rp.Data(np.unpackbits(msg).astype(bool), Fs=250e3, sps=1, flush=True))
    x = np.concatenate((np.zeros(lead, np.complex64), w.data, np.zeros(400, np.complex64)))
    y = rp.Data(x, Fs=w.Fs, sps=w.sps, flush=True) + ch.TimingOffset(0.37) \
        + ch.AWGN(esn0_db=8, power=float(np.mean(np.abs(w.data)**2)), seed=2)
    out = p.rx()(y)
    assert np.array_equal(hard(out), np.unpackbits(msg).astype(bool))

def test_802154_bpsk_differential_encoding_and_chips():
    """Table 27 and 6.6.2.2: raw bits 0 1 1 0 are encoded 0 1 0 0; encoded 0 sends 111101011001000 (c0 first, a chip 1 a
    positive pulse), encoded 1 its complement"""
    p = rp.profile.load("ieee802154/bpsk_915")
    w = p.tx()(rp.Data(np.array([0, 1, 1, 0, 0, 0, 0, 0], bool), Fs=250e3, sps=1, flush=True))
    base = np.array([1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0])*2 - 1.0
    want = np.concatenate((base, -base, base, base))
    sps = w.sps
    found = [(d, k) for d in range(sps) for k in range(0, 200)
             if (c := np.sign(w.data.real[d::sps][k:k + 60])).size == 60 and np.array_equal(c, want)]
    assert found
