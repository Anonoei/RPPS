"""Plans that follow another link's messages (rpps.plan.follow): TETRA's uplink from its downlink's access assignments,
both written from ETSI EN 300 392-2"""
import numpy as np
import pytest

import rpps as rp
from unit.standards.test_tetra_downlink import CODE, E, aach, burst
from unit.standards.test_tetra_uplink import N1, SPS, block, full_slot, receive, symbols, wave

SLOT, LEAD, FS = 255, 30, 18000.0*SPS # symbols a slot, symbols before the captures' first slot

def access(header, field1, field2):
    bits = lambda v, n: [(v >> (n - 1 - i)) & 1 for i in range(n)]
    return bits(header, 2) + bits(field1, 6) + bits(field2, 6)

def says(n):
    """Downlink slot n's access assignment: slot 1 of every frame is call 9's, slot 3 for assigned access, the rest nobody's"""
    return {1: access(3, 9, 9), 3: access(2, 9, 0)}.get(n % 4, access(3, 0, 0))

def downlink(rng, slots):
    bits = []
    for n in range(slots):
        b = block(list(map(int, rng.integers(0, 2, 268))), E, 432, 103)
        bits += burst(N1, b[:216], aach(says(n), E), b[216:], rng)
    return wave(symbols(bits), rng)

@pytest.fixture(scope="module")
def heard():
    rng = np.random.default_rng(3)
    b = rp.plan.builder("tetra/uplink")
    for m in receive(downlink(rng, 40), "tetra/downlink_f", **CODE):
        b.feed(m, FS)
    return b

def test_the_plan_is_what_the_downlink_granted(heard):
    p = heard.plan
    slot = round(SLOT/18000*27e6)
    ws = p.windows(0, 34*slot, assigned=True)
    assert len(ws) >= 14
    first = LEAD/18000*27e6
    for w in ws:
        n = round((w.start - first)/slot) - 2 # the downlink slot that spoke for it
        assert abs(w.start - first - (n + 2)*slot) < 27e6/18000 # (to a symbol)
        f = w.fields(p)
        assert (f["access"], f["assignment"]) == {1: ("traffic", 9), 3: ("assigned", 0)}[n % 4]

def test_the_granted_bursts_are_cut_and_decode(heard):
    rng = np.random.default_rng(4)
    slots = 24
    x = np.zeros((LEAD + (slots + 3)*SLOT)*SPS, np.complex64)
    sent = {}
    for n in range(4, slots):
        if n % 4 in (1, 3):
            info = list(map(int, rng.integers(0, 2, 268)))
            y = wave(full_slot(info, E), rng, lead=10, noise=0.0)
            at = (LEAD + (n + 2)*SLOT + 7)*SPS
            x[at:at + len(y)] += y[:len(x) - at]
            sent[n] = info
    x += (0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    op = rp.sync.Bursts(plan=heard.plan, origin=0.0, gate="plan", sps=SPS)
    cut = rp.Data(x, Fs=FS, flush=True) + op
    good = 0
    for c in cut:
        msgs = [m for m in receive(np.asarray(c.data), "tetra/uplink_f", **CODE) if m.kind == "mac" and m.crc_ok]
        good += bool(msgs)
    assert good >= 0.9*len(sent)

def test_no_messages_no_plan():
    assert rp.plan.builder("tetra/uplink").plan is None

@pytest.mark.parametrize("frame, owners", [(18, {11}), (17, {5})])
def test_frame_18s_header_is_its_own(frame, owners):
    """Header 3 gives the slot to field 2's usage marker in frames 1 to 17, and to field 1's in frame 18; the frame is the
    synchronization burst's"""
    tx = rp.profile.load("tetra/downlink", **CODE).tx()
    none = np.zeros(0, bool)
    frames, fields = [], []
    for k in range(24):
        if k == 13:
            frames.append({"aach_sync": none, "bsch": none, "sch_hd_sync": np.zeros(124, bool)})
            fields.append({"fs": {"word": "sync"}, "aach_sync": {"header": 3, "field1": 11, "field2": 5},
                           "bsch": {"frame_number": frame, "multiframe": 3, "timeslot": 1}})
        else:
            frames.append({"aach": none, "sch_f": np.zeros(264, bool)})
            fields.append({"fs": {"word": "n1"}, "aach": {"header": 3, "field1": 11, "field2": 5}})
    outs = [tx(frames, fields=fields, rate=18000), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    b = rp.plan.builder("tetra/uplink")
    for m in rp.profile.Decoder("tetra/downlink", Fs=144000, **CODE).feed(x, flush=True):
        b.feed(m, 144000)
    p = b.plan
    slot = round(SLOT/18000*27e6)
    ws = p.windows(0, 30*slot, assigned=True)
    n = {round(w.start/slot) - 2: w.assignment for w in ws} # by the downlink slot that spoke for it
    assert n[13] == min(owners) # (the synchronization burst's own, frame `frame`)
    assert n[9] == 5 # (a frame earlier)
