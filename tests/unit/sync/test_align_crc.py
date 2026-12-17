"""Blocks found by a CRC in them (a header's check word), looked for on a stride of offsets, the period controlled
(rpps.sync.Align, rpps.sync.checks)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError
from rpps.sync.checks import build


def fire(bytes_):
    """The check word of TS 102 563 5.2, a bit at a time: x^16+x^14+x^13+x^12+x^11+x^5+x^3+x^2+x+1 from zero"""
    reg = 0
    for byte in bytes_:
        for i in range(7, -1, -1):
            feedback = (reg >> 15 ^ byte >> i) & 1
            reg = (reg << 1) & 0xFFFF
            if feedback:
                reg ^= 0x782F
    return reg

def blocks(rng, n, bytes_=24):
    """n blocks of random bytes whose first two are the check word of the nine after them"""
    out = []
    for _ in range(n):
        b = rng.bytes(bytes_)
        out.append(fire(b[2:11]).to_bytes(2, "big") + b[2:])
    return np.unpackbits(np.frombuffer(b"".join(out), np.uint8)).astype(bool)

CHECK = {"crc": "crc16_fire", "over": [16, 88], "field": 0}

@pytest.mark.parametrize("name", ["crc16_fire", "crc16_genibus", "crc16_x25", "crc8_dvbs2", "crc32_ieee", "crc24_ble"])
def test_the_check_is_the_crc_at_every_offset(rng, name):
    crc = rp.link.load(f"crc/{name}").encoder
    bits = rng.integers(0, 2, 400).astype(bool)
    at, n = 37, 61
    bits[at:at + n] = rng.integers(0, 2, n).astype(bool)
    bits[at + n:at + n + crc.width] = crc.field(bits[at:at + n])
    check = build({"crc": name, "over": [0, n]})
    ks = np.arange(len(bits) - check.reach)
    got = check.score(bits, ks)[0]
    want = [float(np.array_equal(crc.field(bits[k:k + n]), bits[k + n:k + n + crc.width])
                  and bits[k:k + n + crc.width].any()) for k in ks]
    assert got[at] == 1 and np.array_equal(got, want)

def test_zeros_never_pass():
    check = build(CHECK)
    assert not check.score(np.zeros(400, bool), np.arange(100)).any()

@pytest.mark.parametrize("bad", [{"crc": "crc16_fire"}, {"crc": "crc16_fire", "over": [8, 8]},
                                 {"crc": "nope", "over": [0, 8]}])
def test_a_wrong_check_is_refused(bad):
    with pytest.raises(ConfigError):
        build(bad)

def run(stage, x, cuts):
    stream, at, out = None, 0, []
    for k, n in enumerate(cuts):
        d = rp.Data(x[at:at + n], flush=k == len(cuts) - 1, stream=stream)
        stream, at = d.stream, at + n
        y = d.derive(x[at - n:at], rp.Category.CODE, rp.dtype.BITS, rep=Rep.DATA) + stage
        out.append(np.asarray(y.data, bool))
    return np.concatenate(out), stream

def cuts_of(n, rng):
    sizes = [0]
    while sum(sizes) < n:
        sizes.append(int(rng.integers(0, 700)))
    return sizes

def test_superframes_on_a_stride_however_cut(rng):
    """Five frames of 192 bits to a superframe, the first block three frames in"""
    sent = blocks(rng, 8, 120)
    lead = rng.integers(0, 2, 3*192).astype(bool)
    x = np.concatenate((lead, sent))
    make = lambda: rp.sync.Align(period=120, stride=192, check=CHECK, acquire=2, threshold=1.0, polarity=False)
    got, stream = run(make(), x, [len(x)])
    assert np.array_equal(got, sent) and stream.est["align"]["boundary"] == len(lead)
    for _ in range(3):
        assert np.array_equal(run(make(), x, cuts_of(len(x), rng))[0], sent)

def test_a_controlled_period_starts_over(rng):
    sent = blocks(rng, 8, 240)
    align = rp.sync.Align(period=120, stride=192, check=CHECK, acquire=2, threshold=1.0, polarity=False)
    align.control(period=240, stride=384)
    assert np.array_equal(run(align, sent, cuts_of(len(sent), rng))[0], sent)
    align.control(period=240, stride=384) # (the same again: nothing)
    with pytest.raises(ValueError, match="stride"):
        align.control(stride=7)
    with pytest.raises(ValueError, match="stride"):
        rp.sync.Align(period=120, stride=7, check=CHECK)

def test_a_marker_on_a_stride(rng):
    x = rng.integers(0, 2, 64*20).astype(bool)
    for k in range(20):
        x[16 + 64*k:24 + 64*k] = np.unpackbits(np.array([0x47], np.uint8)).astype(bool)
    got, stream = run(rp.sync.Align(period=8, stride=16, markers=[0x47], acquire=4, polarity=False), x, [len(x)])
    assert stream.est["align"]["boundary"] == 16 and np.array_equal(got, x[16:16 + len(got)])

# ---- a code word of a block code

def test_block_check_finds_a_word_of_the_code_with_some_symbols_wrong(rng):
    """{"block": ...}: the code's decoder converges on the bits as they are (GPS L1C's frame: TOI, two LDPC subframes)"""
    code = rp.code.load("block/concat/gps_l1c_frame")
    word = code.encoder.encode(rng.integers(0, 2, 883).astype(bool))
    stream = np.concatenate((rng.integers(0, 2, 411).astype(bool), word, rng.integers(0, 2, 300).astype(bool)))
    ks = np.arange(0, len(stream) - 1800)
    check = build({"block": "concat/gps_l1c_frame", "errors": 20})
    assert check.reach == 1800 and np.flatnonzero(check.score(stream, ks)[0] > 0.5).tolist() == [411]
    wrong = stream.copy()
    wrong[411 + rng.choice(1800, 8, replace=False)] ^= True
    assert np.flatnonzero(check.score(wrong, ks)[0] > 0.5).tolist() == [411]
    assert not build({"block": "concat/gps_l1c_frame"}).score(wrong, ks)[0].any() # no errors allowed
    with pytest.raises(ConfigError):
        build({"block": "concat/gps_l1c_frame", "bogus": 1})
