"""802.15.4 through its profile"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.signal import channel as ch
from support.signals import hard
from support.profiles import names
from support.dvbs2 import KNOWN, seeded_bits as bits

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
