"""GLONASS L1OF (profile/glonass/l1of, glonass/gnav), against strings built here from the ICD's text (edition 5.1, 2008)"""
import numpy as np
import pytest

import rpps as rp

MARK = [int(b) for b in "111110001101110101000010010110"]

def span(a, b):
    return list(range(a, b + 1))

# Table 4.13: the data bits (numbered 9 to 85) in each of the checksums C1 to C7
SUMS = [
    [9, 10, 12, 13, 15, 17, 19, 20, 22, 24, 26, 28, 30, 32, 34, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, 59, 61, 63, 65,
     66, 68, 70, 72, 74, 76, 78, 80, 82, 84],
    [9, 11, 12, 14, 15, 18, 19, 21, 22, 25, 26, 29, 30, 33, 34, 36, 37, 40, 41, 44, 45, 48, 49, 52, 53, 56, 57, 60, 61, 64, 65,
     67, 68, 71, 72, 75, 76, 79, 80, 83, 84],
    span(10, 12) + span(16, 19) + span(23, 26) + span(31, 34) + span(38, 41) + span(46, 49) + span(54, 57) + span(62, 65)
    + span(69, 72) + span(77, 80) + [85],
    span(13, 19) + span(27, 34) + span(42, 49) + span(58, 65) + span(73, 80),
    span(20, 34) + span(50, 65) + span(81, 85),
    span(35, 65),
    span(66, 85),
]

def string(number, data):
    """The 85 bits of a string, bit 85 first: idle, the string number, 72 data bits, the check bits 8 to 1"""
    bits = [0] + [(number >> (3 - i)) & 1 for i in range(4)] + list(data)
    at = {85 - i: b for i, b in enumerate(bits)}
    beta = [sum(at[i] for i in s) % 2 for s in SUMS]
    beta.append((sum(beta) + sum(bits)) % 2)
    return bits + beta[::-1]

def encode_symbols(bits):
    """A string's 200 symbols of 10 ms, its time mark first (the one that ends the string before)"""
    out, c = list(MARK), 0
    for b in bits:
        c ^= b
        out += [c, c ^ 1]
    assert c == 0  # (the overall parity brings the relative code back: the mark's 31st chip is the idle bit's first half)
    return out

def sent(n, seed=1):
    rng = np.random.default_rng(seed)
    return [(k % 15 + 1, [int(b) for b in rng.integers(0, 2, 72)]) for k in range(n)]

def read(messages):
    return [(m.fields["string"], list(np.unpackbits(np.frombuffer(m.payload, np.uint8))[:72])) for m in messages if m.crc_ok is not False]

def prompts(strings, rng, lead=137, invert=False, noise=0.3, flip=()):
    syms = []
    for k, s in enumerate(strings):
        bits = string(*s)
        for i in flip if k == 7 else ():
            bits[i] ^= 1
        out = list(MARK)
        c = 0
        for b in bits:
            c ^= b
            out += [c, c ^ 1]
        syms += out
    syms = np.concatenate((rng.integers(0, 2, lead), syms))
    x = np.repeat(1.0 - 2.0*(syms ^ invert), 10).astype(complex)*np.exp(0.6j)
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x):
    rx = rp.profile.load("glonass/gnav").rx()
    rx(rp.Data(x, Fs=1000.0, sps=10, flush=True))
    return rx.take_messages()

def test_time_mark_is_the_shortened_sequence():
    b = MARK[:5]
    while len(b) < 31:
        b.append(b[-3] ^ b[-5])
    assert b[:30] == MARK and b[30] == 0

def test_strings_built_here_check():
    for number, data in sent(30):
        encode_symbols(string(number, data))

@pytest.mark.kernels
@pytest.mark.parametrize("lead, invert", [(0, False), (137, True), (391, False)])
def test_packets_received(lead, invert):
    strings = sent(40)
    got = read(receive(prompts(strings, np.random.default_rng(lead), lead, invert)))
    assert len(got) >= 30
    assert all(g in strings for g in got)

@pytest.mark.kernels
def test_every_string_is_the_one_sent():
    strings = sent(40, seed=5)
    got = read(receive(prompts(strings, np.random.default_rng(3), noise=0.05)))
    start = strings.index(got[0])
    assert got == strings[start:start + len(got)]

@pytest.mark.kernels
def test_one_wrong_bit_is_corrected_and_two_fail_the_string():
    strings = sent(30, seed=8)
    for flip, ok in (((40,), True), ((40, 61), False)):
        got = receive(prompts(strings, np.random.default_rng(2), lead=0, noise=0.03, flip=flip))
        assert (strings[7] in read(got)) == ok
        assert all(g in strings for g in read(got)) and len(read(got)) >= 20

@pytest.mark.kernels
def test_sent_is_what_the_icd_says():
    """The transmitter's symbols, against the strings built here: check bits, relative code, meander and time mark"""
    strings = sent(12, seed=6)
    tx = rp.profile.load("glonass/gnav").tx()
    out, stream = [], None
    for k, (number, data) in enumerate(strings): # (a string a call, each with its number)
        d = rp.Data(np.array(data, bool), Fs=100.0, sps=1, stream=stream, flush=k == len(strings) - 1)
        stream = d.stream
        out.append(np.asarray(tx(d, fields={"string": number}).data).real)
    got = np.concatenate(out)[5::10][:200*len(strings)] < 0
    want = np.concatenate([encode_symbols(string(*s)) for s in strings]).astype(bool)
    assert np.array_equal(got, want) or np.array_equal(got, ~want)

def ranging_code():
    """ICD 3.3.2.1: a nine-stage register fed back from stages 5 and 9, all ones to start, read at stage 7"""
    reg, out = [1]*9, []
    for _ in range(511):
        out.append(reg[6])
        reg = [reg[4] ^ reg[8]] + reg[:8]
    return np.array(out)

@pytest.mark.kernels
@pytest.mark.slow
def test_packets_received_from_samples():
    """One channel's samples: the strings under the ranging code, a Doppler and noise"""
    strings = sent(6, seed=9)
    syms = np.concatenate([encode_symbols(string(*s)) for s in strings])
    sps = 4
    period = np.repeat(1 - 2*ranging_code(), sps).astype(np.float32)
    x = np.concatenate([np.tile(period*(1 - 2*int(s)), 10) for s in syms]).astype(np.complex64)
    Fs = 511000.0*sps
    rng = np.random.default_rng(4)
    for i in range(0, len(x), len(period)): # (a period at a time: the whole of it in float64 is large)
        t = (i + np.arange(len(period)))/Fs
        n = rng.standard_normal((2, len(period)))
        x[i:i + len(period)] = x[i:i + len(period)]*np.exp(2j*np.pi*1800.0*t) + 0.5*(n[0] + 1j*n[1])
    rx = rp.profile.load("glonass/l1of", sps=sps, acquire=2).rx()
    rx(rp.Data(x, Fs=Fs, sps=sps, flush=True))
    got = read(rx.take_messages())
    assert len(got) >= 3 and all(g in strings for g in got)

# Strings as a satellite sent them (channel +4 of the public NT1065_GLONASS_L1_20160831 recording), bit 85 first: what the
# builder above and the transmitter have to reproduce without sharing this file's reading of Table 4.13
ON_AIR = [
    "0001000011010111000001000010110111001010101011001010101011010100000001100101101101110",  # string 2
    "0001100000000000001101000110110101010100000101001001010111100110101111111111110010101",  # string 3
    "0010000000001110111101000110000000000000000000000000001100000011110011100010100101110",  # string 4
    "0010100011110011100000000000000000000001010001110001101000000000000001111001011111100",  # string 5
    "0011010110101100001010001010011010110101010000001011110011001000000100110010111101111",  # string 6
]

def on_air():
    return [(int(s[1:5], 2), [int(b) for b in s[5:77]]) for s in ON_AIR]

def test_check_bits_are_the_satellites():
    for sent_bits, s in zip(ON_AIR, on_air()):
        assert string(*s) == [int(b) for b in sent_bits]

@pytest.mark.kernels
def test_transmits_what_a_satellite_transmitted():
    tx = rp.profile.load("glonass/gnav").tx()
    out, stream = [], None
    for k, (number, data) in enumerate(on_air()):
        d = rp.Data(np.array(data, bool), Fs=100.0, sps=1, stream=stream, flush=k == len(ON_AIR) - 1)
        stream = d.stream
        out.append(np.asarray(tx(d, fields={"string": number}).data).real)
    got = np.concatenate(out)[5::10][:200*len(ON_AIR)] < 0
    want = []
    for s in ON_AIR: # (the check bits from the satellite, not worked out)
        want += encode_symbols([int(b) for b in s])
    want = np.array(want, bool)
    assert np.array_equal(got, want) or np.array_equal(got, ~want)

@pytest.mark.kernels
def test_a_phase_jump_inside_a_string_is_corrected():
    """Half a cycle lost in the middle of a string turns every symbol after it: in the relative code that is one wrong bit"""
    strings = sent(30, seed=12)
    x = prompts(strings, np.random.default_rng(6), lead=0, noise=0.03)
    x[10*(200*15 + 30 + 2*40):] *= -1
    got = read(receive(x))
    assert strings[15] in got
    assert all(g in strings for g in got)
