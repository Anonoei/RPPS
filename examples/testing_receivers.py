"""Testing a receiver: frames made wrong on purpose, and answering what is received

Here the "radio" is a list of samples. With one, send each with `>> rp.source.DeviceSink(...)`, to equipment you own or
may test, in a band you may use.
"""
import numpy as np

import rpps as rp

Fs, quiet = 320e3, np.zeros(4000, np.complex64)
station = rp.profile.Encoder("zwave/r2", rate=40e3)

def receive(samples):
    x = np.concatenate((quiet, np.asarray(samples.data), quiet, quiet))
    return rp.profile.Decoder("zwave/r2", Fs=Fs).feed(x, flush=True)

# Fuzzing: every value of one header field, then frames changed at random (a seed repeats them). Whatever a variant
# doesn't change stays right: the checksum is of the frame as sent
header = station.header()
heard = []
for v in rp.profile.fuzz.variants(header, b"hello", sweeps={"header_type": "all"}, count=20, seed=1):
    try:
        out = station.single(v.payload, override=v.override, spoil=v.spoil)
    except ValueError: # a payload longer than the frame's length field can say
        continue
    heard += [(v, m) for m in receive(out)]
assert [m.fields["header_type"] for v, m in heard[:16]] == list(range(16))
assert any(v.spoil and m.crc_ok is False for v, m in heard)

# A reply loop: rules turn each received message into the frame to send back
rules = {"state": {"count": 0},
         "rules": [{"name": "ack", "when": "header_type == 1 and dst == 5", "set": {"count": "count + 1"},
                    "send": {"fields": {"header_type": 3, "dst": "src", "src": "dst", "seq": "seq"}}}]}
answer = rp.profile.Responder(rp.profile.Encoder("zwave/r2", rate=40e3), rules)
for m in receive(station.single(b"switch on", override={"src": 1, "dst": 5, "seq": 4})):
    if (out := answer(m)) is not None:
        ack, = receive(out)                      # what the first station hears back
assert (ack.fields["header_type"], ack.fields["src"], ack.fields["dst"], ack.fields["seq"]) == (3, 5, 1, 4)
assert answer.state == {"count": 1}
