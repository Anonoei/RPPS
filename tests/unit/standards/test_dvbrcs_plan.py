"""DVB-RCS's burst time plan over the air (EN 301 790): the SCT, FCT, TCT and TBTP sections (header/link/dvbrcs_table)
against bytes written here from the standard's tables, plan/builder/dvbrcs/forward's plan and NCR clock of them, and the
sections through profile/dvbrcs/forward's transport stream. No real network has been decoded"""
import numpy as np
import pytest

import rpps as rp
from rpps.link.fields import Schema

def packed(*fields):
    """(value, bits) pairs, most significant bit first, as bytes"""
    s = "".join(format(v & ((1 << n) - 1), f"0{n}b") for v, n in fields if n)
    assert len(s) % 8 == 0, len(s)
    return int(s, 2).to_bytes(len(s)//8, "big")

START = 12345678*300 + 17
SCT = packed((0, 8), (3, 8), (0, 1), (31, 5), (0, 2), (START//300, 33), (63, 6), (START % 300, 9), (2700000, 32),
             (140000000, 32), (500, 16), (7, 3), (0, 5), (9, 8), (1000, 32), (-20000, 24))
# frame type 9: three traffic slots on -256 kHz, then a CSC slot and two more traffic slots on +256 kHz
FCT = packed((0, 8), (9, 8), (2600000, 32), (31, 5), (6, 11), (31, 5), (0, 11), (2, 8),
             (-2560, 24), (0, 32), (1, 8), (2, 8),
             (2560, 24), (0, 32), (6, 8), (0, 8),
             (2560, 24), (400000, 32), (1, 8), (1, 8))
def timeslot(tid, duration, offset, rate, payload, preamble, symbols):
    return ((tid, 8), (256000, 24), (duration, 24), (offset, 16), (1, 1), (0, 1), (3, 2), (rate, 4), (1, 5), (0, 3),
            (payload, 8), (0, 1), (0, 1), (0, 1), (0, 5), (0, 1), (0, 1), (0, 1), (0, 1), (0, 3), (0, 1),
            (symbols, 8), (preamble, 2*symbols), (0, -2*symbols % 8))
TCT = packed((1, 8), *timeslot(1, 800000, 270, 2, 1, 0x1acffc1d, 16), *timeslot(6, 400000, 540, 0, 6, 0x2b7e1516, 16))
def entry(logon, kind, start, count):
    return ((logon, 16), (0, 1), (kind, 2), (0, 1), (1, 1), (start, 11), (count - 1, 8))
TBTP = packed((0, 8), (501, 16), (7, 3), (0, 5), (7, 3), (0, 5), (31, 5), (3, 11),
              *entry(77, 0, 0, 2), *entry(91, 0, 4, 2), *entry(5, 2, 2, 1), *entry(91, 0, 3, 1))
SECTIONS = {160: SCT, 161: FCT, 162: TCT, 165: TBTP}
HEAD = {"ssi": 1, "table_id_extension": 42, "version_number": 0, "current_next": 1, "section_number": 0, "last_section_number": 0}

def schema(name):
    obj = rp._config.read(rp._config.find("header", name, "link"))
    return Schema(obj["fields"] + obj.get("payload_fields", []), "msb", "test")

def message(table_id, body):
    """A section as the forward profile's header step gives it"""
    head = packed((table_id, 8), (1, 1), (1, 1), (3, 2), (len(body) + 9, 12), (42, 16), (3, 2), (0, 5), (1, 1), (0, 8), (0, 8))
    v, _ = schema("dvbrcs_table").parse(np.unpackbits(np.frombuffer(head + body, np.uint8)).astype(bool))
    payload = {k: v.pop(k) for k in ("sct", "fct", "tct", "tbtp") if k in v}
    return rp.profile.Message("t", "si", {**v, "payload": payload}, body, 8*len(body), True, 0, 0.0, None)

@pytest.fixture
def builder():
    b = rp.plan.builder("dvbrcs/forward", ncr_pid=33)
    for tid, body in SECTIONS.items():
        b.feed(message(tid, body))
    return b

def test_the_tables_place_the_timeslots(builder):
    p = builder.plan
    ws = p.windows(START, START + 2700000)
    f0 = START + 1000
    lo, hi = 14e9 - 2e6 - 256e3, 14e9 - 2e6 + 256e3
    assert [(w.slot, w.freq, w.start - f0, w.length, w.tx_type) for w in sorted(ws, key=lambda w: w.slot)] == [
        (0, lo, 0, 800000, 1), (1, lo, 800000, 800000, 1), (2, lo, 1600000, 800000, 1),
        (3, hi, 0, 400000, 6), (4, hi, 400000, 800000, 1), (5, hi, 1200000, 800000, 1)]
    assert all(w.symbol_rate == 256000 and w.superframe == 500 and w.frame == 0 for w in ws)
    assert {w.slot: w.burst - w.start for w in ws} == {0: 270, 1: 270, 2: 270, 3: 540, 4: 270, 5: 270}

def test_a_tx_type_is_what_the_return_profile_loads_with(builder):
    f = builder.plan.tx_types[1].fields
    assert {k: f[k] for k in ("baud", "rate", "order", "bytes", "preamble", "preamble_bits")} == \
        {"baud": 256000, "rate": "3/4", "order": "natural", "bytes": 53, "preamble": 0x1acffc1d, "preamble_bits": 32}
    assert builder.plan.tx_types[6].fields["bytes"] == 16

def test_a_tbtp_gives_its_superframes_slots_to_logon_ids(builder):
    p = builder.plan
    ws = p.windows(START + 2700000, START + 2*2700000, assigned=True)
    assert sorted((w.superframe, w.slot, w.assignment) for w in ws) == [(501, 0, 77), (501, 1, 77), (501, 3, 91), (501, 4, 91), (501, 5, 91)]
    assert p.windows(START, START + 2700000, assigned=True) == []

def test_the_plan_is_told_back_in_the_same_sections(builder):
    sent = builder.tables(builder.plan, network_id=42, superframes=[(3, 501)])
    b = rp.plan.builder("dvbrcs/forward")
    for tid, (_, body) in zip(SECTIONS, sent):
        b.feed(message(tid, body))
    assert b.plan.windows(START, START + 3*2700000) == builder.plan.windows(START, START + 3*2700000)
    assert [body for _, body in sent][:3] == [SCT, FCT, TCT]

def pcr_message(b, pid, sample, value):
    _, data = b.reference(value)
    return rp.profile.Message("t", "tsh", {"pid": pid, "afc": 2, "af_length": 183, "adaptation": data}, b"", 0, None, sample, 0.0, None)

def test_the_ncr_is_the_pcr_of_its_pid(builder):
    for k in range(5):
        builder.feed(pcr_message(builder, 33, 1000*k, 7e9 + 27*1000*k))
        builder.feed(pcr_message(builder, 34, 1000*k + 500, 123*k)) # (a programme's own clock)
    a, r = builder.fit()
    assert r == pytest.approx(27) and builder.clock(0) == pytest.approx(7e9)

def test_an_adaptation_field_without_a_pcr_is_not_a_reference(builder):
    builder.feed(rp.profile.Message("t", "tsh", {"pid": 33, "afc": 2, "af_length": 7, "adaptation": bytes(7)}, b"", 0, None, 0, 0.0, None))
    assert not builder.packets

def test_sections_come_through_the_forward_links_transport_stream():
    p = rp.profile.load("dvbrcs/forward", pids=[0x123])
    tx = p.tx()
    parts, ids = [], list(SECTIONS)*40
    for n, tid in enumerate(ids):
        o = tx(rp.Data(np.unpackbits(np.frombuffer(SECTIONS[tid], np.uint8)).astype(bool), Fs=1e6, sps=1), fields={"table_id": tid, "table_id_extension": 42, "pid": 0x123}, flush=n == len(ids) - 1)
        parts.append(o)
    x = np.concatenate([np.asarray(o.data) for o in parts])
    msgs = rp.profile.Decoder("dvbrcs/forward", Fs=parts[0].meta.Fs, pids=[0x123]).feed(x, flush=True)
    b = rp.plan.builder("dvbrcs/forward")
    for m in msgs:
        b.feed(m)
    assert set(b.tables_in) == {"sct", "fct", "tct"} and b.assigned
    ws = b.plan.windows(START + 2700000, START + 2*2700000, assigned=True)
    assert sorted({(w.slot, w.assignment) for w in ws}) == [(0, 77), (1, 77), (3, 91), (4, 91), (5, 91)]
