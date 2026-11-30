"""Duo-binary circular turbo codes: DVB-RCS (EN 301 790 6.4.4) and DVB-RCS2 (EN 301 545-2 7.3.5.1)"""
import numpy as np
import pytest

import rpps as rp
from support.signals import bits

# The circulation states as the standards tabulate them: row N mod period (1 .. period - 1), column the state the
# encoder ends in from state 0 (EN 301 790 table 10, EN 301 545-2 table 7-13)
RCS = [[0, 6, 4, 2, 7, 1, 3, 5], [0, 3, 7, 4, 5, 6, 2, 1], [0, 5, 3, 6, 2, 7, 1, 4], [0, 4, 1, 5, 6, 2, 7, 3],
       [0, 2, 5, 7, 1, 3, 4, 6], [0, 7, 6, 1, 3, 4, 5, 2]]
RCS2 = [[0, 14, 3, 13, 7, 9, 4, 10, 15, 1, 12, 2, 8, 6, 11, 5], [0, 11, 13, 6, 10, 1, 7, 12, 5, 14, 8, 3, 15, 4, 2, 9],
        [0, 8, 9, 1, 2, 10, 11, 3, 4, 12, 13, 5, 6, 14, 15, 7], [0, 3, 4, 7, 8, 11, 12, 15, 1, 2, 5, 6, 9, 10, 13, 14],
        [0, 12, 5, 9, 11, 7, 14, 2, 6, 10, 3, 15, 13, 1, 8, 4], [0, 4, 12, 8, 9, 13, 5, 1, 2, 6, 14, 10, 11, 15, 7, 3],
        [0, 6, 10, 12, 5, 3, 15, 9, 11, 13, 1, 7, 14, 8, 4, 2], [0, 7, 8, 15, 1, 6, 9, 14, 3, 4, 11, 12, 2, 5, 10, 13],
        [0, 5, 14, 11, 13, 8, 3, 6, 10, 15, 4, 1, 7, 2, 9, 12], [0, 13, 7, 10, 15, 2, 8, 5, 14, 3, 9, 4, 1, 12, 6, 11],
        [0, 2, 6, 4, 12, 14, 10, 8, 9, 11, 15, 13, 5, 7, 3, 1], [0, 9, 11, 2, 6, 15, 13, 4, 12, 5, 7, 14, 10, 3, 1, 8],
        [0, 10, 15, 5, 14, 4, 1, 11, 13, 7, 2, 8, 3, 9, 12, 6], [0, 15, 1, 14, 3, 12, 2, 13, 7, 8, 6, 9, 4, 11, 5, 10]]
# Table A-1 reference waveforms: parameters and QPSK payload symbols
WAVEFORMS = [(dict(couples=152, p=17, q=[9, 5, 14, 1]), 456), (dict(couples=56, p=9, q=[2, 2, 8, 0]), 168),
             (dict(couples=236, p=23, q=[10, 2, 11, 1], w=[0]), 472), (dict(couples=340, p=23, q=[6, 13, 10, 0], y=[1, 0], w=[0]), 510),
             (dict(couples=384, p=25, q=[1, 2, 0, 1], y=[1, 0, 1, 0, 0, 0], w=[0]), 512)]
RCS_SIZES = (48, 64, 212, 220, 228, 424, 432, 440, 752, 848, 856, 864)

def noisy(code, ebn0, W, rng):
    k, n = code.encoder.num, code.encoder.den
    msg = bits(rng, W*k)
    x = code.encoder.encode(msg)
    sigma = np.sqrt(n/k/(2*10**(ebn0/10)))
    return msg, 2*((1 - 2.0*x) + sigma*rng.standard_normal(len(x)))/sigma**2

@pytest.mark.parametrize("name, table", [("dvbrcs", RCS), ("dvbrcs2", RCS2)])
def test_circulation_states_are_the_standards(name, table):
    """The constituent encoder's structure reproduces the standard's table at every N mod its period"""
    enc = rp.code.load(f"block/turbo/{name}").encoder
    S = enc.trellis.S
    for r, row in enumerate(table, 1):
        zeros = np.arange(S)
        for _ in range(r):
            zeros = enc.trellis.next[0, zeros, 0]
        assert np.argsort(np.arange(S) ^ zeros).tolist() == row

def by_the_figure(name, s, a, b):
    """(next state bits, Y, W) of one step, written from the encoder figures: EN 301 790 figure 16, EN 301 545-2 figure 7-11"""
    if name == "dvbrcs": # feedback D + D^3; B into the adders of all three stages
        s1, s2, s3 = s
        d = a ^ b ^ s1 ^ s3
        return (d, s1 ^ b, s2 ^ b), d ^ s2 ^ s3, d ^ s3
    s1, s2, s3, s4 = s # feedback D^3 + D^4; B in front of stages 1, 2 and 4
    d = a ^ b ^ s3 ^ s4
    return (d, s1 ^ b, s2, s3 ^ b), d ^ s1 ^ s2 ^ s4, d ^ s2 ^ s3 ^ s4

@pytest.mark.parametrize("name", ["dvbrcs", "dvbrcs2"])
def test_constituent_is_the_figures(name):
    tr = rp.code.load(f"block/turbo/{name}").encoder.trellis
    m = tr.S.bit_length() - 1
    number = lambda v: int("".join(str(x) for x in v), 2)
    for s in range(tr.S):
        for u in range(4):
            new, y, w = by_the_figure(name, [(s >> (m - 1 - i)) & 1 for i in range(m)], u >> 1, u & 1)
            assert tr.next[0, s, u] == number(new)
            assert tr.words[0, s, u].tolist() == [u >> 1, u & 1, y, w]

def test_dvbrcs2_codeword_by_hand(rng):
    """The default waveform encoded step by step from the clauses: circulation, permutation, swap and order"""
    N, P, Q = 152, 17, [9, 5, 14, 1]
    msg = bits(rng, 2*N).astype(int)
    natural = [(msg[2*i], msg[2*i + 1]) for i in range(N)]
    second = []
    for j in range(N):
        q = [0, 4*Q[1], 4*Q[0]*P + 4*Q[2], 4*Q[0]*P + 4*Q[3]][j % 4]
        a, b = natural[(P*j + q + 3) % N]
        second.append((b, a) if j % 2 == 0 else (a, b))
    def run(couples, s):
        out = []
        for a, b in couples:
            s, y, w = by_the_figure("dvbrcs2", s, a, b)
            out.append((y, w))
        return s, out
    parity = []
    for couples in (natural, second):
        end, _ = run(couples, (0, 0, 0, 0))
        c = RCS2[N % 15 - 1][int("".join(str(x) for x in end), 2)]
        start = tuple((c >> (3 - i)) & 1 for i in range(4))
        end, out = run(couples, start)
        assert end == start
        parity.append(out)
    want = list(msg) + [parity[e][t][i] for i in (0, 1) for t in range(N) for e in (0, 1)]
    assert np.array_equal(rp.code.load("block/turbo/dvbrcs2").encoder.encode(msg), np.array(want, dtype=bool))

@pytest.mark.parametrize("N", RCS_SIZES)
def test_dvbrcs_permutation_and_lengths(N, rng):
    code = rp.code.load("block/turbo/dvbrcs", couples=N)
    enc = code.encoder
    assert (enc.num, enc.den) == (2*N, 6*N)
    assert (enc.perm % 2 != np.arange(N) % 2).all() # the odd/even rule
    couples = rng.integers(0, 4, N)
    start, _ = enc._constituent(couples)
    s = start
    for u in couples:
        s = enc.trellis.next[0, s, u]
    assert s == start # circular

@pytest.mark.parametrize("rate, parity", [("1/3", 424), ("2/5", 318), ("1/2", 212), ("2/3", 106), ("3/4", 71), ("4/5", 53),
                                          ("6/7", 36)])
def test_dvbrcs_rates(rate, parity, rng):
    """Per encoder, EN 301 790 6.4.4.3's M parity couples; every rate decodes at 4.5 dB"""
    code = rp.code.load("block/turbo/dvbrcs", couples=212, rate=rate)
    assert code.encoder.den == 2*(212 + parity)
    msg, llr = noisy(code, 4.5, 8, rng)
    out, errors = code.decoder.decode(llr, status=True)
    assert np.array_equal(out, msg) and (errors >= 0).all()

@pytest.mark.parametrize("params, symbols", WAVEFORMS)
def test_dvbrcs2_waveforms(params, symbols, rng):
    code = rp.code.load("block/turbo/dvbrcs2", **params)
    assert code.encoder.den == 2*symbols
    msg, llr = noisy(code, 4.5, 8, rng)
    assert np.array_equal(code.decoder.decode(llr), msg)

@pytest.mark.parametrize("maxlog", [True, False])
@pytest.mark.parametrize("name, most", [("dvbrcs", 12), ("dvbrcs2", 6)])
def test_duobinary_waterfall(name, most, maxlog):
    """Rate 1/3 at Eb/N0 1.5 dB (raw BER 17%), 100 words of 424 / 304 bits, max-log and (at max effort) log-MAP: over
    25 seeds at most 7 (DVB-RCS) and 2 (RCS2) words were lost"""
    params = {"couples": 212} if name == "dvbrcs" else {}
    dec = rp.code.load(f"block/turbo/{name}", **params).decoder
    msg, llr = noisy(rp.code.load(f"block/turbo/{name}", **params), 1.5, 100, np.random.default_rng(3))
    with rp.effort("balanced" if maxlog else "max"):
        out = dec.decode(llr)
    wrong = (out != msg).reshape(100, -1).any(axis=1)
    assert wrong.sum() <= most

def test_duobinary_order_and_hard_input(rng):
    natural = rp.code.load("block/turbo/dvbrcs", couples=64)
    reverse = rp.code.load("block/turbo/dvbrcs", couples=64, order="reverse")
    msg = bits(rng, 128*3)
    a, b = natural.encoder.encode(msg).reshape(3, -1), reverse.encoder.encode(msg).reshape(3, -1)
    assert np.array_equal(a[:, :128], msg.reshape(3, 128))
    assert np.array_equal(b, np.concatenate((a[:, 128:], a[:, :128]), axis=1))
    bad = b.copy()
    bad[:, ::67] ^= True
    out, errors = reverse.decoder.decode(bad.reshape(-1), status=True)
    assert np.array_equal(out, msg)
    assert errors.tolist() == [2, 2, 2] # the two flipped message bits (sent at 268 and 335 of the 384)

def test_duobinary_refuses_what_has_no_circulation_state():
    with pytest.raises(ValueError, match="circulation"):
        rp.code.load("block/turbo/dvbrcs2", couples=60) # a multiple of 15
    with pytest.raises(ValueError, match="permutation"):
        rp.code.load("block/turbo/dvbrcs2", couples=152, p=19)

def test_duobinary_stream_block_cuts(rng):
    ecc = rp.code.load("block/turbo/dvbrcs", couples=48)
    msg = bits(rng, 96*5)
    whole = (rp.Data(msg.copy(), flush=True) * ecc).data
    ctx, out = {}, []
    llr = 4.0*(1 - 2.0*whole)
    for i in range(0, len(llr), 101):
        got = rp.base.Mod(llr[i:i + 101], rep=rp.Rep.CHANNEL, ctx=ctx) / ecc
        ctx = got.ctx
        out.append(got.data)
    assert np.array_equal(np.concatenate(out), msg)
