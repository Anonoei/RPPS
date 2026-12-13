"""Where a layer's items are in the other layers (rpps.analysis.chain.Chain.trace), and messages as packets"""
import io

import numpy as np
import pytest

from rpps.analysis.chain import Chain
from rpps.profile.message import Message
from rpps.source import Pcap, PcapSink

SPS, START = 8, 16000

def qpsk(bursts=((START, 4000),), length=60000, seed=0):
    """QPSK of `SPS` samples a symbol at each (first sample, symbols), in noise"""
    rng = np.random.default_rng(seed)
    x = 0.01*(rng.standard_normal(length) + 1j*rng.standard_normal(length))
    for at, n in bursts:
        s = (rng.choice([-1, 1], n) + 1j*rng.choice([-1, 1], n))/np.sqrt(2)
        x[at:at + n*SPS] += np.repeat(s, SPS)
    return x.astype(np.complex64)

SHAPE, TIMING = {"wave": "shape", "pulse": "rect"}, {"sync": "timing"}
DEMAP = {"symbol": "constellation", "name": "qpsk"}

def near(span, a, b, slack):
    assert abs(span[0] - a) <= slack and abs(span[1] - b) <= slack, (span, (a, b))

def onset(c, layer):
    """The first item of a layer with the signal on"""
    x = np.abs(c.layers[layer]["data"])
    return int(np.argmax(x > 0.5*np.percentile(x, 99)))

def test_bits_symbols_and_samples_are_traced_to_each_other():
    with Chain(qpsk(), "samples", Fs=1e6, sps=SPS) as c:
        c.add({"signal": "lowpass", "cutoff": 200e3, "taps": 101}, SHAPE, TIMING, DEMAP)
        assert [y["rep"] for y in c.layers] == ["samples", "samples", "samples", "symbols", "bits"]
        for layer in (1, 2, 3): # (where the signal starts in a layer is where it starts in the input)
            first = onset(c, layer)
            near(c.trace(layer, first, first + 1)[0], START, START + SPS, 2*SPS)
        symbol = onset(c, 3)
        got = c.trace(3, symbol, symbol + 50)
        assert got[3] == (symbol, symbol + 50) and got[4] == (2*symbol, 2*symbol + 100)
        near(got[0], START, START + 50*SPS, 2*SPS)
        assert c.trace(4, 2*symbol, 2*symbol + 100)[3] == got[3] # (and from the bits back)

def test_a_resample_keeps_the_place():
    with Chain(qpsk(), "samples", Fs=1e6, sps=SPS) as c:
        c.add({"signal": "resample", "up": 1, "down": 2})
        first = onset(c, 1)
        near(c.trace(1, first, first + 500)[0], START, START + 1000, SPS)

def test_bursts_are_traced_by_their_spans():
    bursts = ((10000, 500), (30000, 700))
    with Chain(qpsk(bursts), "samples", Fs=1e6, sps=SPS) as c:
        c.add({"sync": "burst"}, SHAPE, TIMING, DEMAP)
        assert c.layers[-1]["rep"] == "bits"
        second = len(c.layers[-2]["data"])//12*5 # (symbols of the first burst)
        got = c.trace(4, len(c.layers[-1]["data"]) - 100, len(c.layers[-1]["data"]))
        near(got[0], 30000 + 650*SPS, 30000 + 700*SPS, 100*SPS)

def test_a_span_that_ends_with_a_burst_ends_there():
    """The item after a burst's last is the next one's first, far on: not where a span that stops there ends"""
    with Chain(qpsk(((10000, 500), (30000, 700))), "samples", Fs=1e6, sps=SPS) as c:
        c.add({"sync": "burst"}, SHAPE, TIMING, DEMAP)
        first_burst = c.layers[-1]["places"].edges[1]
        got = c.trace(4, int(first_burst) - 100, int(first_burst))
        assert got[0][1] < 10000 + 500*SPS + 100*SPS

def test_nothing_is_traced_of_no_layer_or_no_span():
    with Chain(qpsk(), "samples", Fs=1e6, sps=SPS) as c:
        with pytest.raises(ValueError):
            c.trace(3, 0, 1)
        with pytest.raises(ValueError):
            c.trace(0, 5, 5)

def test_messages_go_to_packets_and_back_from_their_dicts():
    m = Message("zwave/r2", "frame", {"src": 1}, b"\x01\x02\x03", 24, True, 10, 0.5, 868.4e6)
    again = Message.from_dict(m.to_dict())
    assert again.to_dict() == m.to_dict()
    from rpps.profile import packets as packets_of
    packets = packets_of([m.to_dict(), {"profile": "no/such", "kind": "burst", "payload": "aa55", "bits": 16}])
    assert len(packets) == 2 and packets[1].data.endswith(b"\xaa\x55")
    f = io.BytesIO()
    packets >> PcapSink(f)
    assert len(list(Pcap(f.getvalue()))) == 2
