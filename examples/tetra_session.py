"""A mobile asks a TETRA base station for a slot, is granted one, and uses it

    python examples/tetra_session.py

Both ends are samples of the air interface (ETSI EN 300 392-2), in memory: nothing is transmitted.

The base station sends its carrier (profile/tetra/downlink): a synchronization burst in frame 18, SYSINFO, and an access
assignment in every slot, slot 1 open for random access. The mobile is a set of reply rules and no code
(rp.profile.Responder). It takes its slot numbering from the synchronization burst, asks for one slot in slot 1's uplink
(MAC-ACCESS in a control burst, profile/tetra/uplink), reads the grant addressed to it (MAC-RESOURCE), and sends its
message in the slot it was given (MAC-DATA in a normal burst, profile/tetra/uplink_f). Each reply says when it belongs:
the uplink's slots start two slots after the downlink's, and a burst 17 symbols into its slot.

The base station reads both uplink bursts off the air, grants the request in its next control slot, and checks that the
data arrived in the slot it granted.
"""
import numpy as np

import rpps as rp

CELL = {"mcc": 234, "mnc": 14, "cc": 9}
BAUD, SPS = 18000, 8
FS = BAUD*SPS
SLOT = 255*SPS                  # samples a slot
FIRST = 14*4                    # the carrier starts at frame 15 of multiframe 1: frame 18 is soon
DL_TX = 101                     # samples from the downlink transmitter's first output to its first symbol
UL_TX = 388                     # and the uplink transmitters'
UL_START = 2*SLOT + 17*SPS      # a burst's first symbol, from the start of the downlink slot that speaks for it
ME, TEXT = 0x2A51C3, b"unit 7 on scene"

def mobile():
    """The mobile's rules. A message's `time` is where it was read: the access assignment 129 symbols into a normal slot
    and 140 into a synchronization slot"""
    normal, sync = 129*SPS/FS, 140*SPS/FS
    slot = SLOT/FS
    at = (UL_START - UL_TX)/FS - normal
    cell = {**CELL}
    first_slot = f"t0 >= 0 and header == 0 and ((time - {normal} - t0)/{slot} + 0.5)//1 % 4 == 0"
    return {"state": {"me": ME, "tn": -1, "t0": -1.0, "asked": 0, "grant": -1}, "rules": [
        {"name": "cell", "kind": "bsch", "set": {"tn": "timeslot"}},
        {"name": "timing", "kind": "aach_sync", "when": "tn >= 0 and t0 < 0", "set": {"t0": f"time - {sync} - tn*{slot}"}},
        {"name": "ask", "kind": "aach", "when": f"asked == 0 and {first_slot}", "set": {"asked": "1"},
         "send": {"profile": "tetra/uplink", "params": cell, "rate": BAUD, "at": str(at), "bits": 56,
                  "fields": {"mac": {"pdu_type": 0, "ssi": "me", "optional": 1, "capacity": 1, "reservation": 1}}}},
        {"name": "granted", "kind": "mac", "when": "pdu_type == 0 and access_ack == 1 and ssi == me and grant_flag == 1",
         "set": {"grant": "grant_delay"}},
        {"name": "use", "kind": "aach", "when": f"grant >= 0 and {first_slot.replace('header == 0', 'header == 1')}",
         "set": {"grant": "-1"},
         "send": {"profile": "tetra/uplink_f", "params": cell, "rate": BAUD, "at": str(at), "bits": 231,
                  "payload": TEXT.hex(), "fields": {"mac": {"pdu_type": 0, "ssi": "me"}}}},
    ]}

def slot_of(k, grant=None):
    """(branches, fields) of the base station's slot k; grant: (slot, the mobile it is for)"""
    none = np.zeros(0, bool)
    n = FIRST + k
    tn, fn, mn = n % 4, n//4 % 18 + 1, n//72 + 1
    access = {"header": 0, "field1": 9, "field2": 9} if tn == 0 else {"header": 3, "field1": 0, "field2": 0}
    sysinfo = {"pdu_type": 2, "main_carrier": 3600, "location_area": 77}
    null = {"pdu_type": 0, "address_type": 0}
    if fn == 18 and tn == 3 - (mn + 1) % 4:
        sync = {"system_code": 1, "colour_code": CELL["cc"], "timeslot": tn, "frame_number": fn, "multiframe": mn}
        return ({"aach_sync": none, "bsch": none, "sch_hd_sync": none},
                {"fs": {"word": "sync"}, "aach_sync": access, "bsch": sync, "mac_sync": sysinfo})
    if grant is not None and grant[0] == k:
        granted = {"pdu_type": 0, "access_ack": 1, "address_type": 1, "ssi": grant[1],
                   "grant_flag": 1, "grant_slots": 1, "grant_delay": 0}
        return ({"aach": none, "sch_f": np.zeros(268 - 51, bool)},
                {"fs": {"word": "n1"}, "aach": {"header": 1, "field1": 3, "field2": 9}, "mac": granted})
    if tn == 0: # the control channel
        return ({"aach": none, "sch_f": np.zeros(252, bool)}, {"fs": {"word": "n1"}, "aach": access, "mac": null})
    return ({"aach": none, "sch_hd1": np.zeros(108, bool), "sch_hd2": none},
            {"fs": {"word": "n2"}, "aach": access, "mac_1": null, "mac_2": sysinfo})

class Air:
    """One carrier: what is sent on it, placed in time, over a little noise"""
    def __init__(self, samples, seed):
        rng = np.random.default_rng(seed)
        self.x = (0.01*(rng.standard_normal(samples) + 1j*rng.standard_normal(samples))).astype(np.complex64)

    def put(self, y, at):
        self.x[at:at + len(y)] += y[:len(self.x) - at]

def session(slots=120, block=SLOT):
    """Run it; (the request the base station read, the data it read, the slot it granted, the mobile's rules that sent)"""
    down, up = Air((slots + 4)*SLOT, 1), Air((slots + 4)*SLOT, 2)
    carrier = rp.profile.load("tetra/downlink", **CELL).tx()
    listen = rp.profile.Decoder("tetra/downlink", Fs=FS, **CELL)
    answer = rp.profile.Responder(None, mobile())
    sent, made, heard = [], 0, 0

    def base_station(upto, grant=None):
        nonlocal made
        frames, fields = zip(*(slot_of(k, grant) for k in range(made // SLOT, upto)))
        out = carrier(list(frames), fields=list(fields), rate=BAUD)
        down.put(np.asarray(out.data), made if made == 0 else made + lag[0])
        lag[0] = lag[0] if made else len(out.data) - upto*SLOT
        made = upto*SLOT

    def the_mobile(upto):
        nonlocal heard
        while heard < upto*SLOT:
            for m in listen.feed(down.x[heard:heard + block]):
                out = answer(m)
                if out is not None:
                    up.put(np.asarray(out.data), round(answer.at*FS))
                    sent.append(answer.last[0])
            heard += block

    lag = [0]
    half = slots//2
    base_station(half)
    the_mobile(half - 2)
    requests = [m for m in rp.profile.Decoder("tetra/uplink", Fs=FS, **CELL).feed(up.x, flush=True) if m.crc_ok]
    assert len(requests) == 1, "the base station read one random access"
    asked = requests[0].fields
    assert asked["ssi"] == ME and asked["reservation"] == 1, "from the mobile, for one slot"

    granted = next(k for k in range(half + 2, slots) if (FIRST + k) % 4 == 0 and (FIRST + k)//4 % 18 != 17)
    base_station(slots, grant=(granted, asked["ssi"]))
    the_mobile(slots)
    data = [m for m in rp.profile.Decoder("tetra/uplink_f", Fs=FS, **CELL).feed(up.x, flush=True) if m.crc_ok]
    assert len(data) == 1, "the base station read one data burst"
    return requests[0], data[0], granted, sent

if __name__ == "__main__":
    request, data, granted, sent = session()
    text = np.unpackbits(np.frombuffer(data.payload, np.uint8))[:len(TEXT)*8]
    assert sent == ["ask", "use"]
    assert np.packbits(text).tobytes() == TEXT
    # where the data burst was, against where the granted uplink slot's burst belongs (a message is read 63 samples early)
    off = data.sample + 63 - (DL_TX + granted*SLOT + UL_START)
    assert abs(off) <= SPS, off
    print(f"asked:   ssi {request.fields['ssi']:06x}, {request.fields['reservation']} slot")
    print(f"granted: uplink slot of downlink slot {granted}")
    print(f"used:    {TEXT.decode()!r}, {abs(off)/FS*1e6:.0f} us from the slot's burst position")
