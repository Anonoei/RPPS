"""A frame's parts (rpps.profile.message: Message.frame, parts, check): an HDLC frame's own header stripped by a link
header after it (profile aprs/afsk1200), 802.15.4 frames (ieee802154/frames), whatever the block cut"""
import struct

import numpy as np
import pytest

import rpps as rp


def run(p, x, Fs, sps, delay=0.0, cuts=None):
    rx, st, msgs, i = p.rx(), None, [], 0
    cuts = cuts or [len(x)]
    for k, n in enumerate(cuts):
        d = rp.Data(x[i:i + n], Fs=Fs, sps=sps, delay=delay, stream=st, flush=k == len(cuts) - 1)
        st, i = d.stream, i + n
        rx(d)
        msgs += rx.take_messages()
    return msgs

PAYLOADS = [b"!4903.50N/07201.75W-", b">second frame!", b":third"]

def addresses(ssid):
    return [{"call": "APRS", "ch": 1, "rr": 3, "ssid": 0, "ext": 0}, {"call": "N0CALL", "ch": 0, "rr": 3, "ssid": ssid, "ext": 1}]

def header(ssid):
    """The AX.25 header's bytes, from APRS to N0CALL-ssid"""
    call = lambda c: bytes(ord(x) << 1 for x in c.ljust(6))
    return call("APRS") + bytes([0xE0]) + call("N0CALL") + bytes([0x61 | ssid << 1, 3, 0xF0])

@pytest.fixture(scope="module")
def hdlc_header():
    p = rp.profile.load("aprs/afsk1200", center=0, sps=10)
    tx, s, waves = p.tx(), None, []
    for i, f in enumerate(PAYLOADS):
        d = rp.Data(f, Fs=1200.0, sps=1, stream=s, flush=i == len(PAYLOADS) - 1)
        s = d.stream
        o = tx(d, fields={"addresses": addresses(i + 1)})
        waves.append(o.data)
    x = np.concatenate([np.zeros(400, np.complex64)] + waves + [np.zeros(400, np.complex64)])
    return p, x, o

@pytest.mark.parametrize("cuts", [None, [1000, 1, 2500, 7, 1501]])
def test_a_header_inside_an_hdlc_frame_is_stripped(hdlc_header, cuts):
    p, x, o = hdlc_header
    cuts = cuts if cuts is None else cuts + [len(x) - sum(cuts)]
    msgs = run(p, x, o.Fs, o.sps, o.delay, cuts)
    frames = [m for m in msgs if m.kind == "frame"]
    hdrs = [m for m in msgs if m.kind == "aprs"]
    assert [m.payload for m in hdrs] == PAYLOADS
    assert [(m.fields["addresses"], m.fields["control"], m.fields["pid"]) for m in hdrs] == [(addresses(i + 1), 3, 0xF0) for i in range(3)]
    assert [m.fields["payload"]["type.name"] for m in hdrs] == ["position", "status", "message"]
    assert [m.sample for m in hdrs] == [m.sample for m in frames] # Placed where their frames start
    for f, h in zip(frames, hdrs):
        assert f.check == "crc16_x25" and f.crc_ok and f.payload == h.frame # The frame's payload is the header's frame
        assert f.parts == {"payload": (0, 8*len(f.payload)), "fcs": (8*len(f.payload), 16)}
        assert f.frame[:len(f.payload)] == f.payload and len(f.frame) == len(f.payload) + 2
        assert h.parts == {"header": (0, 128), "payload": (128, 8*len(h.payload))}
        assert h.check is None and h.crc_ok is None # (the header has no check of its own)

def test_the_capture_rule_takes_header_and_payload(hdlc_header):
    p, x, o = hdlc_header
    packets = p.capture.packets(run(p, x, o.Fs, o.sps, o.delay))
    assert [k.kind for k in packets] == ["aprs"]*3 # ("frame": false)
    assert [k.data for k in packets] == [header(i + 1) + f for i, f in enumerate(PAYLOADS)]

def test_80215_4_frames():
    p = rp.profile.load("ieee802154/frames", sync={"timing": {"method": "known"}})
    crc = rp.link.load("crc/crc16_kermit").encoder
    psdus, macs = [], []
    for i in range(3):
        m = bytes.fromhex("41c8") + bytes([i]) + bytes.fromhex("3412ffff0100") + f"frame {i}".encode()
        psdus.append(m)
        macs.append(m + struct.pack("<H", crc.compute(m)))
    tx, s, waves = p.tx(), None, []
    for i, m in enumerate(psdus): # (a call's data is the PSDU without its FCS, which is put in)
        d = rp.Data(m, Fs=250e3, sps=1, stream=s, flush=i == len(macs) - 1)
        s = d.stream
        o = tx(d)
        waves.append(o.data)
    x = np.concatenate([np.zeros(256, np.complex64)] + waves + [np.zeros(256, np.complex64)]) # (on a symbol: see the profile)
    for cuts in (None, [3000, 7, 20000, len(x) - 23007]):
        msgs = run(p, x, o.Fs, o.sps, o.delay, cuts)
        assert [m.payload for m in msgs] == psdus and [m.fields["frame_length"] for m in msgs] == [len(m) for m in macs]
        assert all(m.crc_ok for m in msgs)
    packets = p.capture.packets(msgs)
    assert [k.linktype.name for k in packets] == ["ieee802_15_4"]*3 and [k.data for k in packets] == macs

def test_80215_4_frames_at_any_carrier_phase_and_offset():
    """A staggered signal mixes its rails under a carrier phase: the phase comes off before they are realigned, whichever it
    is, with a frequency offset, and wherever the frames start among the samples"""
    p = rp.profile.load("ieee802154/frames")
    psdus = [bytes([0x41, 0xc8, i]) + bytes(range(i, i + 20)) for i in range(4)]
    tx, s, waves = p.tx(), None, []
    for i, m in enumerate(psdus):
        d = rp.Data(m, Fs=250e3, sps=1, stream=s, flush=i == len(psdus) - 1)
        s = d.stream
        o = tx(d)
        waves.append(np.concatenate([o.data, np.zeros(256, np.complex64)]))
    x = np.concatenate(waves)
    for shift, phase, cfo in ((0, 0.0, 0.0), (1, 1.57, 0.0), (2, 4.7, 400.0), (3, 2.0, -3000.0), (0, 1.3, 8000.0)):
        y = np.concatenate([np.zeros(shift + 256, np.complex64), x])
        y = (y*np.exp(1j*(phase + 2*np.pi*cfo/o.Fs*np.arange(len(y))))).astype(np.complex64)
        msgs = run(p, y, o.Fs, o.sps, o.delay, None)
        assert [m.payload for m in msgs] == psdus and all(m.crc_ok for m in msgs), (shift, phase, cfo)

