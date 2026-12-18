"""CCSDS AOS frames, GOES HRIT / LRIT and Meteor-M LRPT through their profiles"""
import numpy as np
import pytest

import rpps as rp
from support.ccsds import aos_frames, impair, receive, space_packet, transmit_frames


def link(name, frames=12, seed=0, **params):
    """(waveform, frames, packets) of a profile's own frame size"""
    meteor = name.startswith("meteor")
    size = 892 if meteor or name.startswith("goes") else 1115
    sent, packets = aos_frames(np.random.default_rng(seed), frames, size, insert=2 if meteor else 0)
    return transmit_frames(rp.profile.load(name, **params), sent), sent, packets

def check(messages, sent, packets):
    aos = [m for m in messages if m.kind == "aos"]
    assert [m.payload for m in aos] == [f[6:] for f in sent]
    assert [m.fields["vc_count"] for m in aos] == list(range(1000, 1000 + len(sent)))
    assert aos[0].fields["scid"] == 0x5A and aos[0].fields["vcid"] == 5
    assert [m.payload for m in messages if m.kind == "space"] == packets

# Es/N0 at least 1 dB above where every frame of four seeds came through
@pytest.mark.parametrize("name, esn0", [("ccsds/aos_packets", 8.5), ("goes/hrit", 3.0), ("goes/lrit", 3.0),
                                        ("meteor/lrpt", 6.0)])
def test_round_trip(name, esn0):
    for seed in range(4):
        w, sent, packets = link(name, seed=seed)
        x = impair(w.data, w.sps, esn0, cfo=0.001, phase=0.4 + 1.7*seed, tau=0.7*seed, seed=seed)
        check(receive(rp.profile.load(name), x, w.Fs, w.sps), sent, packets)

def send(p, stream, cuts=None, **fields):
    """The bytes of a packet stream through the profile's whole transmit side, in blocks of the `cuts` lengths (bits)"""
    bits = np.unpackbits(np.frombuffer(stream, np.uint8)).astype(bool)
    tx, st, i, ys = p.tx(), None, 0, []
    for n in [*(cuts or ()), len(bits)]:
        n = min(n, len(bits) - i)
        d = rp.Data(bits[i:i + n], Fs=4e6, sps=1, flush=i + n >= len(bits), stream=st)
        st, i = d.stream, i + n
        ys.append(tx(d, fields=fields))
        if i >= len(bits):
            return ys[-1].derive(np.concatenate([y.data for y in ys]), ys[-1].CAT, ys[-1].DT)

@pytest.mark.parametrize("name", ["ccsds/aos_packets", "goes/hrit", "goes/lrit", "meteor/lrpt", "meteor/lrpt_oqpsk"])
def test_the_transmitter_packs_space_packets_as_the_standard_does(name):
    """A stream of space packets transmitted: the AOS frames of CCSDS 732.0-B-4 (the M_PDU's first header pointer, the
    frame count), however the stream is cut"""
    meteor = name.startswith("meteor")
    size, insert = (892 if meteor or name.startswith("goes") else 1115), (2 if meteor else 0)
    frames, _ = aos_frames(np.random.default_rng(7), 5, size, insert=insert, first=0)
    stream = b"".join(f[6 + insert + 2:] for f in frames)
    p = rp.profile.load(name)
    want = transmit_frames(p, frames).data
    for cuts in (None, (5, 3000, 1, 0, 20000)):
        # (to rounding: without the kernels a cut stream's samples differ in the last bits)
        np.testing.assert_allclose(send(p, stream, cuts, vcid=5, scid=0x5A).data, want, rtol=0, atol=1e-6)

def test_the_last_frame_is_filled_with_an_idle_packet():
    rng = np.random.default_rng(8)
    packets = [space_packet(rng, 64, k, int(rng.integers(20, 700))) for k in range(9)]
    p = rp.profile.load("ccsds/aos_packets")
    w = send(p, b"".join(packets), vcid=5, scid=0x5A)
    got = receive(p, impair(w.data, w.sps, phase=1.0), w.Fs, w.sps)
    assert [m.payload for m in got if m.kind == "space"] == packets
    aos = [m for m in got if m.kind == "aos"]
    assert [m.fields["vc_count"] for m in aos] == list(range(len(aos)))
    fill = aos[-1].payload[2 + (sum(map(len, packets)) - (len(aos) - 1)*1107):]
    assert fill[:2] == bytes([0x07, 0xFF]) and fill[4:6] == (len(fill) - 7).to_bytes(2, "big") # apid 2047, its length

@pytest.mark.parametrize("seed", range(4))
def test_meteor_oqpsk_takes_the_carrier_not_the_staggers_line(seed):
    """Offset QPSK's 4th power has a line at half the sample rate too: whatever the data, the carrier is taken"""
    rng = np.random.default_rng(seed)
    w = rp.profile.load("meteor/lrpt_oqpsk").tx()(rp.Data(rng.integers(0, 256, 12000).astype(np.uint8), Fs=72e3, sps=1,
                                                          flush=True))
    got = receive(rp.profile.load("meteor/lrpt_oqpsk"), impair(w.data, w.sps, lead=2048), w.Fs, w.sps)
    assert sum(m.kind == "aos" for m in got) == 14

@pytest.mark.parametrize("phase", [0.0, 0.4, 1.2, 2.0, 2.8, 3.6, 4.4, 5.2])
def test_meteor_oqpsk(phase):
    """The carrier comes off to a quarter turn, which for offset QPSK is also half a symbol of timing: whatever the
    phase and timing, the puncture sync finds the turn and the rail that came out early"""
    seed = int(phase*10)
    w, sent, packets = link("meteor/lrpt_oqpsk", seed=seed)
    x = impair(w.data, w.sps, 7.0, cfo=0.001, phase=phase, tau=0.37*seed % 4, seed=seed)
    check(receive(rp.profile.load("meteor/lrpt_oqpsk"), x, w.Fs, w.sps), sent, packets)

@pytest.mark.parametrize("name", ["goes/hrit", "meteor/lrpt_oqpsk"])
def test_does_not_depend_on_the_blocks(name):
    w, sent, packets = link(name, frames=6)
    x = impair(w.data, w.sps, 8.0, phase=2.0)
    got = [receive(rp.profile.load(name), x, w.Fs, w.sps, cuts=c) for c in (None, (1, 5, 0, 8191, 30000))]
    assert [(m.kind, m.sample, m.payload) for m in got[0]] == [(m.kind, m.sample, m.payload) for m in got[1]]
    check(got[0], sent, packets)

@pytest.mark.parametrize("name, nrzm, word", [
    ("goes/lrit", False, 0x035D49C24FF2686B), # goestools' LRIT sync word
    ("goes/hrit", True, 0x03B10B02F33D2076),  # goestools' HRIT sync word
    ("meteor/lrpt", True, 0xFC4EF4FD0CC2DF89) # SatDump's Meteor sync word with differential coding (the other sense)
])
def test_encoded_marker_matches_the_open_receivers(name, nrzm, word):
    """The attached sync marker through the (differential and) convolutional code, as receivers correlate it: pins G1
    first, G2 not inverted. The first 12 bits depend on the bits before the marker"""
    asm = np.unpackbits(np.frombuffer(bytes.fromhex("1ACFFC1D"), np.uint8)).astype(bool)
    bits = np.concatenate((np.zeros(64, bool), asm))
    if nrzm:
        bits = (np.cumsum(bits) + (name == "meteor/lrpt")) % 2 == 1
    code = [op for how, op in rp.profile.load(name).tx() if "k7_171_133" in str(op)]
    y = (rp.Data(bits, flush=True) * code[0]).bits()[128:192]
    assert int("".join("1" if b else "0" for b in y), 2) == word

@pytest.mark.parametrize("header", ["ccsds_aos_fecf", "ccsds_aos_fhec"])
def test_aos_header_variants(header):
    p = rp.profile.load("ccsds/aos", header=header)
    data = np.random.default_rng(3).integers(0, 256, (6, 1115 - 8)).astype(np.uint8)
    w = p.tx()(rp.Data(data, Fs=4e6, sps=1, flush=True))
    x = impair(w.data, w.sps, 9.0, phase=1.0)
    got = [m for m in receive(p, x, w.Fs, w.sps) if m.kind == "aos"]
    assert [m.payload for m in got] == [d.tobytes() for d in data]
    if header == "ccsds_aos_fecf":
        assert all(m.crc_ok for m in got)

def test_aos_frame_header_error_control_code():
    """fec/block/rs/ccsds_aos_fhec against the standard's generator, x^4 + a^3 x^3 + a x^2 + a^3 x + 1 over GF(16)"""
    exp, x = [], 1
    for _ in range(15):
        exp.append(x)
        x = (x << 1) ^ (0x13 if x & 8 else 0)
    mul = lambda a, b: 0 if not a or not b else exp[(exp.index(a) + exp.index(b)) % 15]
    g = [1, exp[3], exp[1], exp[3], 1]
    code = rp.code.load("block/rs/ccsds_aos_fhec")
    rng = np.random.default_rng(4)
    for _ in range(50):
        info = rng.integers(0, 16, 6)
        rem = [int(v) for v in info] + [0]*4
        for i in range(6):
            lead = rem[i]
            for j, c in enumerate(g):
                rem[i + j] ^= mul(lead, c)
        bits = ((info[:, None] >> np.arange(3, -1, -1)) & 1).astype(bool).ravel()
        word = (rp.Data(bits, flush=True) * code).bits()
        assert [int(v) for v in word.reshape(10, 4) @ (8, 4, 2, 1)] == [*info.tolist(), *rem[6:]]
        word = word.copy()
        word[rng.choice(10, 2, replace=False)*4] ^= True # two symbols in error: corrected
        assert np.array_equal((rp.Data(word, flush=True) / code).bits(), bits)
