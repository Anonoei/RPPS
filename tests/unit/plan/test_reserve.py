"""Plans from the reservations in a self-organising TDMA's own messages: AIS's communication states, VDL Mode 4's periodic
broadcast reservations"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError
from rpps.plan.follow import Follower

FS, SLOT, AT = 48000, 60/2250, 0.00677

class Heard:
    kind, crc_ok = "frame", True
    def __init__(self, slot, **payload):
        self.sample = (slot*SLOT + AT)*FS
        self.fields = {"bytes": 21, "payload": {"mmsi": 244123456, **payload}}

def reserved(*messages):
    """{slot: what reserved it} after the messages"""
    b = rp.plan.builder("ais/sotdma")
    b.feed(Heard(0, type=5), FS) # (slot 0 of the grid; reserves nothing)
    for m in messages:
        b.feed(m, FS)
    out = {}
    for n, rule in (c for t, f in b.seen for c in b._claims(int(round(t/SLOT)), f)):
        out[n] = rule["fields"]["by"]
    return out

def sotdma(timeout, sub):
    return timeout << 14 | sub

def itdma(increment, slots, keep):
    return increment << 4 | slots << 1 | keep

@pytest.mark.parametrize("message,slots", [
    (Heard(10, type=1, radio=sotdma(3, 5)), {2260: "SOTDMA: same slot", 4510: "SOTDMA: same slot", 6760: "SOTDMA: same slot"}),
    (Heard(10, type=2, radio=sotdma(0, 2300)), {2310: "SOTDMA: new slot"}),
    (Heard(10, type=1, radio=sotdma(0, 0)), {}),
    (Heard(10, type=4, base_radio=sotdma(1, 0)), {2260: "SOTDMA: same slot"}),
    (Heard(10, type=3, radio=itdma(75, 2, 0)), {85: "ITDMA: increment", 86: "ITDMA: increment", 87: "ITDMA: increment"}),
    (Heard(10, type=3, radio=itdma(75, 5, 1)), {8277: "ITDMA: increment", 2260: "ITDMA: kept"}),
    (Heard(10, type=18, cs=0, comm_selector=0, b_radio=sotdma(1, 0)), {2260: "SOTDMA: same slot"}),
    (Heard(10, type=18, cs=0, comm_selector=1, b_radio=itdma(30, 0, 0)), {40: "ITDMA: increment"}),
    (Heard(10, type=18, cs=1, comm_selector=1, b_radio=itdma(30, 0, 0)), {}),
], ids=["timeout", "offset", "released", "base", "increment", "far and kept", "class b", "class b itdma", "carrier sense"])
def test_the_slots_a_message_reserves(message, slots):
    assert reserved(message) == slots

def periodic(timeout, offset, rid=1, length=16):
    """{slot: what reserved it} after a VDL Mode 4 burst in slot 10"""
    b = rp.plan.builder("vdl4/periodic")
    fields = {"bytes": length, "source_high": 5, "source_low": 7, "rid": rid,
              "periodic_timeout": timeout, "periodic_offset": offset}
    return {n: rule["fields"]["by"] for n, rule in b._claims(10, fields)}

@pytest.mark.parametrize("given,slots", [
    ((0, 0), {}),
    ((2, 0), {4510: "same slot", 9010: "same slot"}),
    ((2, -10), {4510: "same slot", 9010: "same slot", 13500: "new slot", 18000: "new slot"}),
    ((0, 7), {4517: "new slot", 9017: "new slot", 13517: "new slot", 18017: "new slot"}),
    ((3, 0), {4510: "same slot", 9010: "same slot", 13510: "same slot", 18010: "same slot"}),
    ((1, 0, 0), {}),
    ((1, 0, 1, 30), {4510: "same slot", 4511: "same slot"}),
], ids=["null", "timeout", "timeout then offset", "offset", "timeout 3", "another reservation", "two slots"])
def test_the_slots_a_periodic_broadcast_reserves(given, slots):
    assert periodic(*given) == slots

def test_a_vdl4_burst_says_who_sent_it_and_what_it_reserves():
    enc = rp.profile.Encoder("vdl4/gfsk", rate=19200, sps=5)
    burst = np.asarray(enc.single(bytes([5 << 5 | 2, 0x12, 0x34, 0x56, 0x10, 1, 2, 3, 4, 5, 6, 7, 8, 0x2a, 0x02, 0xf6])))
    slot, Fs = 60/4500, 96000
    x = np.zeros(int(Fs*slot*6), np.complex64)
    i = int(round(2*slot*Fs))
    x[i:i + len(burst)] += burst
    x += (np.random.default_rng(1).standard_normal((len(x), 2)) @ [0.01, 0.01j]).astype(np.complex64)
    m, = rp.profile.Decoder("vdl4/gfsk", Fs=Fs).feed(x, flush=True)
    b = rp.plan.builder("vdl4/periodic")
    b.feed(m, Fs)
    w = b.plan.windows(0, 30000*slot*b.ticks, assigned=True)
    assert {x_.assignment for x_ in w} == {5*16777216 + 0x123456} and len(w) == 4

def test_no_reservation_is_no_plan():
    b = rp.plan.builder("ais/sotdma")
    b.feed(Heard(0, type=5), FS)
    assert b.plan is None

def test_one_of_when_and_reserve():
    spec = {"kind": "frame", "slot": 1.0, "slots": 4, "symbol_rate": 1.0}
    with pytest.raises(ConfigError, match="'when'.*or 'reserve'"):
        Follower("x", {"follow": spec})
    with pytest.raises(ConfigError, match="needs 'after'"):
        Follower("x", {"follow": {**spec, "reserve": [{"owner": "1"}]}})

def test_bursts_sent_later_are_in_the_slots_reserved():
    """Three ships on samples: what they send in the first seconds puts their later bursts in the plan"""
    enc = rp.profile.Encoder("ais/vhf", rate=9600, sps=5)
    def report(mmsi, typ, radio):
        bits = f"{typ:06b}00{mmsi:030b}" + "0"*111 + f"{radio:019b}"
        return enc.single(np.packbits(np.array([int(c) for c in bits], np.uint8)).tobytes())
    first = [(3, 244000001, 3, itdma(40, 0, 0)), (11, 244000002, 3, itdma(61, 0, 0)), (20, 244000003, 3, itdma(33, 0, 0))]
    later = {43: 244000001, 53: 244000003, 72: 244000002}
    x = np.zeros(int(FS*SLOT*30), np.complex64)
    for slot, mmsi, typ, radio in first:
        burst = np.asarray(report(mmsi, typ, radio))
        i = int(round((slot*SLOT + 8/9600)*FS)) # (after the 8 bits of ramp-up)
        x[i:i + len(burst)] += burst
    x += (np.random.default_rng(1).standard_normal((len(x), 2)) @ [0.01, 0.01j]).astype(np.complex64)
    b = rp.plan.builder("ais/sotdma")
    for m in rp.profile.Decoder("ais/vhf", Fs=FS).feed(x, flush=True):
        b.feed(m, FS)
    assert len(b.seen) == 3
    given = b.plan.windows(0, 100*SLOT*b.ticks, assigned=True)
    assert {round(w.start/b.ticks/SLOT): w.assignment for w in given} == later
    assert [w.start/b.ticks for w in given] == pytest.approx([n*SLOT for n in later], abs=1e-3)

def assignment(channel_type, tn, ra=0x5A):
    octets = [0x2d, 0x06, 0x3f, 0x00, channel_type << 3 | tn, 0xa0, 0x2a, ra, 0x12, 0x34, 0x00, 0x00]
    return bytes(octets + [0x2b]*11)

@pytest.mark.parametrize("channel_type,tn,uplink,period,name", [
    (8, 0, range(15, 19), 51, "SDCCH/8"), (15, 2, range(43, 47), 51, "SDCCH/8"), (11, 1, range(27, 31), 51, "SDCCH/8"),
    (8, 0, range(47, 51), 102, "SACCH/C8"), (13, 3, range(0, 4), 102, "SACCH/C8"),
    (4, 0, range(37, 41), 51, "SDCCH/4"), (7, 0, range(0, 4), 51, "SDCCH/4"), (6, 0, range(6, 10), 102, "SACCH/C4"),
], ids=lambda v: None if isinstance(v, (int, range)) else v)
def test_a_gsm_assignment_gives_its_uplink_frames(channel_type, tn, uplink, period, name):
    """An IMMEDIATE ASSIGNMENT off the air: the slots planned are those of 45.002's Table 4, three timeslots late"""
    fn0 = 26*51*3
    y = rp.profile.load("gsm/downlink", fn0=fn0).tx()
    first = y({"ccch": [assignment(channel_type, tn)]}, frames=12, rate=1625e3/6)
    x = np.concatenate((np.asarray(first.data), np.asarray(y(flush=True).data))).astype(np.complex64)
    Fs, slot = 4*1625e3/6, 15/26000
    b = rp.plan.builder("gsm/uplink")
    for m in rp.profile.Decoder("gsm/downlink", Fs=Fs).feed(x, flush=True):
        b.feed(m, Fs)
    told = [f for _, f in b.seen if f.get("message") == 0x3f]
    assert len(told) == 1 and (told[0]["channel_type"], told[0]["tn"], told[0]["ra"]) == (channel_type, tn, 0x5A)
    given = [w for w in b.plan.windows(0, 400*8*slot*b.ticks, assigned=True)
             if b.plan.tx_types[w.tx_type].fields["channel"] == name]
    at = np.array([w.start/b.ticks/slot for w in given]) - 3 - tn
    assert np.abs(at - 8*np.round(at/8)).max() < 0.2 and {w.assignment for w in given} == {0x5A}
    frames = (fn0 + np.round(at/8).astype(int))
    assert set(frames % period) == set(uplink)
