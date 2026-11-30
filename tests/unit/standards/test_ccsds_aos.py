"""CCSDS AOS frames, GOES HRIT / LRIT and Meteor-M LRPT through their profiles"""
import numpy as np
import pytest

import rpps as rp
from support.ccsds import impair, receive, aos_frames, transmit_frames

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

@pytest.mark.parametrize("phase", [0.0, 0.4, 1.2, 2.0, 2.8, 3.6, 4.4, 5.2])
def test_meteor_oqpsk(phase):
    """The carrier comes off to a quarter turn: one of the two `quadrature` choices decodes, whatever the phase"""
    seed = int(phase*10)
    w, sent, packets = link("meteor/lrpt_oqpsk", seed=seed)
    x = impair(w.data, w.sps, 7.0, cfo=0.001, phase=phase, tau=0.37*seed % 4, seed=seed)
    got = [receive(rp.profile.load("meteor/lrpt_oqpsk", quadrature=q), x, w.Fs, w.sps) for q in (0, 1)]
    found = [m for m in got if m]
    assert len(found) == 1
    check(found[0], sent, packets)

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
