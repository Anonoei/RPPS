"""VHF Digital Link Mode 2 (profile/vdl2/avlc) against a burst received off the air: a ground station's broadcast, its
frame as dumpvdl2 reads it"""
import numpy as np
import pytest

import rpps as rp

# The bits after the unique word as received, scrambled: the header, the frame's bits and six check symbols
BURST = ("1493c61a2832ca807ff9bdb0e177786b622c888fc3d632f0977ae388a30b741cbc3dbffffb4297370ba5e6d389f9c9446d453c1407eacf1672"
         "56840df5044164ff91555d373bd20891d321268ad95b3e6f80")
N = 649
FRAME = bytes.fromhex("f2fefefe94ac4819af828000140109383838353a3139393302020001030320a488f0001f0001560401"
                      "20c1044c535a48c406534954000001c504940000" "00c8031db056")

def bits(data):
    return np.unpackbits(np.frombuffer(data, np.uint8)).astype(bool)

def scrambled(x):
    return np.asarray((rp.Data(x, Fs=1.0, sps=1, flush=True) * rp.code.scram.load("additive/vdl_pn15")).data).astype(bool)

def burst():
    return scrambled(bits(bytes.fromhex(BURST))[:N])

def test_received():
    code = rp.link.load("frame/avlc").encoder
    assert [(p, ok) for p, ok in code.deframe(burst())[0]] == [(FRAME, True)]

def test_the_transmitter_sends_what_was_on_the_air():
    code = rp.link.load("frame/avlc").encoder
    assert np.array_equal(code.encode([FRAME]), burst())

@pytest.mark.parametrize("wrong", [1, 3])
def test_symbol_errors_are_corrected(wrong):
    x = burst()
    for k in range(wrong):
        x[25 + 8*(7 + 19*k):25 + 8*(8 + 19*k)] ^= True
    code = rp.link.load("frame/avlc").encoder
    assert [(p, ok) for p, ok in code.deframe(x)[0]] == [(FRAME, True)]

# The rows of a burst and the check symbols each sends: a short last row keeps fewer
@pytest.mark.parametrize("octets, shape", [(2, [(2, 0)]), (20, [(20, 2)]), (50, [(50, 4)]), (249, [(249, 6)]),
                                           (251, [(249, 6), (2, 0)]), (520, [(249, 6), (249, 6), (22, 2)])])
def test_bursts_of_every_shape(octets, shape):
    code = rp.link.load("frame/avlc").encoder
    x = np.random.default_rng(octets).integers(0, 2, 8*octets - 3).astype(bool)
    assert code._shape(len(x)) == shape
    sent = code.wrap(x)
    assert len(sent) == 25 + 8*sum(d + p for d, p in shape)
    assert np.array_equal(code.unwrap(sent), x)
    assert code.unwrap(sent[:-1]) is None

@pytest.mark.parametrize("block", [1 << 30, 5003])
def test_frames_over_the_air_interface(block):
    rng = np.random.default_rng(2)
    frames = [bytes(rng.integers(0, 256, n, dtype=np.uint8)) for n in (20, 120, 300)]
    gap = np.zeros(8400, np.complex64)
    parts = [gap]
    for f in frames:
        tx = rp.profile.load("vdl2/avlc").tx()
        y = [tx(rp.Data(bits(f), Fs=10500.0, sps=1, flush=True)), tx.flush()]
        parts += [np.asarray(b.data) for b in y if len(b.data)] + [gap]
    x = np.concatenate(parts).astype(np.complex64)
    x += 0.002*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x))).astype(np.complex64)
    rx, st, got = rp.profile.load("vdl2/avlc").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=42000, sps=4, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        got += [bytes(m.payload) for m in rx.take_messages() if m.crc_ok]
    assert got == frames
