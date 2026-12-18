"""Frames behind a sync marker (rpps.analysis.framing.marked): the marker's period, the scrambler restarted at each, the
Reed-Solomon code and its interleaving depth inside; and identify naming the CCSDS TM profiles from them"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis import identify
from rpps.analysis.framing import marked as MK


def channel_bits(name, bits, depth):
    """Bits through a profile's code steps: the channel bits its receiver decodes"""
    d = rp.Data(bits, Fs=1e6, sps=1, flush=True)
    for how, op in rp.profile.load(name, depth=depth).tx():
        if how == "*" and op.CATEGORY == rp.Category.CODE:
            d = d*op
    return np.asarray(d.data).astype(np.uint8)

def test_markers_are_the_profiles_own():
    m = MK.markers()
    assert "ccsds_asm" in m and len(m["ccsds_asm"]) == 32 and all(len(b) >= rp.analysis.settings.marked.MIN_MARKER for b in m.values())

def test_chance_of_a_random_word_decoding():
    """RS(255,223) corrects 16: a random word lands within 16 of a codeword about 3e-14 of the time"""
    from rpps.code.coding import cached
    assert 1e-15 < MK.chance(cached("block/rs/ccsds_255_223_dual").encoder) < 1e-13

@pytest.mark.parametrize("depth, ber", [(1, 0.0), (5, 0.0), (5, 5e-3)])
def test_layer_finds_the_frames_scrambler_and_code(depth, ber, rng):
    """CCSDS TM channel bits after a random lead, with bit errors: 5e-3 leaves a few errors a word, which the code
    corrects, so the words still decode (15 or 16 of 16 over seeds)"""
    x = channel_bits("ccsds/tm_rs", rng.integers(0, 2, 8*223*depth*10).astype(bool), depth)
    x = np.concatenate((rng.integers(0, 2, 777).astype(np.uint8), x))
    x ^= (rng.random(len(x)) < ber).astype(np.uint8)
    f = MK.layer(x)
    assert (f.marker, f.period, f.first, f.inverted) == ("ccsds_asm", 32 + 8*255*depth, 777, False)
    assert (f.code, f.interleaver, f.depth) == ("rs/ccsds_255_223_dual", "block/ccsds_rs", depth)
    assert f.ok >= f.words - 2 and f.z > 20
    if depth > 1: # (at depth 1 the randomizer's 255-bit period makes its keystream a codeword: either decodes)
        assert f.scrambler == "additive/ccsds"
    assert MK.layer(x ^ 1).inverted

def test_layer_looks_behind_every_marker_not_only_the_commonest(rng):
    """A short marker repeating more often than the real one (the ADS-B preamble's 16 bits match random bits within 2
    errors about once in 480) with no code behind it doesn't hide the frames of one that has"""
    x = channel_bits("ccsds/tm_rs", rng.integers(0, 2, 8*223*5*5).astype(bool), 5)
    short = MK.markers()["mode_s_preamble"]
    tail = rng.integers(0, 2, 20*600).astype(np.uint8)
    for k in range(20):
        tail[k*600:k*600 + len(short)] = short
    f = MK.layer(np.concatenate((x, tail)))
    assert (f.marker, f.code, f.depth) == ("ccsds_asm", "rs/ccsds_255_223_dual", 5)

def test_layer_with_no_code_behind_any_marker_is_the_commonest(rng):
    short = MK.markers()["mode_s_preamble"]
    x = rng.integers(0, 2, 20*600).astype(np.uint8)
    for k in range(20):
        x[k*600:k*600 + len(short)] = short
    f = MK.layer(x)
    assert (f.marker, f.period, f.code) == ("mode_s_preamble", 600, None)

def test_layer_on_random_bits_is_nothing(rng):
    f = MK.layer(rng.integers(0, 2, 200000).astype(np.uint8))
    assert f is None or f.code is None

@pytest.mark.parametrize("name", ["ccsds/tm_rs", "ccsds/tm_concat"])
@pytest.mark.parametrize("depth", [1, 5])
def test_identify_names_the_ccsds_tm_profiles(name, depth):
    """BPSK at about 9 dB, its phase turned: the marker-framed RS code found on the channel bits (tm_rs) or behind the
    Viterbi (tm_concat), the profile named at the depth found; tm_packets reads the same code steps and extends tm_rs,
    so tm_rs is named (rpps.analysis.identify.capture looks past it at the packets)"""
    rng = np.random.default_rng(depth)
    x = channel_bits(name, rng.integers(0, 2, 8*223*depth*10).astype(bool), depth).astype(bool)
    s = np.asarray((rp.Data(x) * rp.symbol.load("bpsk")).data)
    s = (s*np.exp(0.3j) + 0.25*(rng.normal(size=len(s)) + 1j*rng.normal(size=len(s)))).astype(np.complex64)
    d = identify.symbols(s, "bpsk", blind=False)
    assert d.found and d.profile_name == name
    assert d.profile_params == ({} if depth == 5 else {"depth": depth}) # (a param with no choices, bound from the find)


def test_a_marker_that_repeats_too_few_times_says_more_bits_may_show_frames(rng):
    """Three frames are too few for `layer` (it wants four) but a 32-bit marker three times at one spacing is no chance:
    the bits may be too few. Four frames are found; noise says nothing"""
    asm = np.asarray(MK.markers()["ccsds_asm"], np.uint8)
    def stream(frames, period=2040 + 32):
        x = rng.integers(0, 2, frames*period + 777).astype(np.uint8)
        for k in range(frames):
            x[300 + k*period:300 + k*period + 32] = asm
        return x
    assert MK.short_of_frames(stream(3)) and not MK.short_of_frames(stream(5)) # (five hold the frames: not short)
    assert not MK.short_of_frames(rng.integers(0, 2, 40000).astype(np.uint8))
