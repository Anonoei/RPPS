"""The stack decoder of long constraint length convolutional codes (rpps.code.types.sequential)"""
import numpy as np
import pytest

import rpps as rp


def noisy(rng, tx, rate, ebn0_db):
    """BPSK over white noise at Eb/N0: LLRs"""
    var = 1/(2*rate*10**(ebn0_db/10))
    return 2*(1 - 2.0*tx + np.sqrt(var)*rng.standard_normal(len(tx)))/var

def wspr_frames(rng, W):
    code = rp.code.load("block/sequential/wspr")
    u = rng.integers(0, 2, (W, 50)).astype(bool)
    return code, u, code.encoder.encode(u.reshape(-1))

def test_wspr_definition_matches_its_polynomials(rng):
    """162 bits: the register's newest bit under the least significant bit of wsprd's polynomials, symbols placed by the
    bit-reversed address"""
    code, u, tx = wspr_frames(rng, 3)
    place = [j for j in (int(f"{i:08b}"[::-1], 2) for i in range(256)) if j < 162]
    for m, word in zip(u, tx.reshape(3, 162)):
        reg, out = 0, []
        for b in list(m) + [0]*31:
            reg = ((reg << 1) | int(b)) & 0xFFFFFFFF
            out += [(reg & p).bit_count() & 1 for p in (0xF2D05351, 0xE4613C47)]
        want = np.zeros(162, bool)
        want[place] = out
        assert np.array_equal(word, want)

def test_wspr_decodes(rng):
    code, u, tx = wspr_frames(rng, 40)
    out, errors = code.decoder.decode(noisy(rng, tx, 50/162, 4.0), status=True)
    assert np.mean((out.reshape(40, 50) != u).any(axis=1)) <= 0.05
    good = errors >= 0
    assert good.sum() >= 36 and np.array_equal(out.reshape(40, 50)[good], u[good])
    hard, errors = code.decoder.decode(tx, status=True)
    assert np.array_equal(hard, u.reshape(-1)) and not errors.any()

def test_a_spent_budget_and_the_margin_fail_a_frame(rng):
    code = rp.code.init("t", {"base": "block", "type": "sequential", "constraint": 32, "length": 40, "nodes": 2,
                              "generator": ["0x8a0b4f2f", "0xe23c8727"]})
    L = rng.normal(0, 2, 5*code.decoder.den)
    out, errors = code.decoder.decode(L, status=True)
    assert len(out) == 200 and (errors == -1).all()
    kw = {"base": "block", "type": "sequential", "constraint": 12, "length": 40, "generator": [0o4335, 0o5723], "nodes": 500}
    loose, strict = rp.code.init("a", kw), rp.code.init("b", {**kw, "margin": 5})
    L = rng.normal(0, 2, 40*loose.decoder.den)
    assert (loose.decoder.decode(L, status=True)[1] >= 0).mean() > 0.3 # Noise often reaches the end of a short tree
    assert (strict.decoder.decode(L, status=True)[1] >= 0).mean() <= 0.05
    u = rng.integers(0, 2, 40*60).astype(bool)
    tx = strict.encoder.encode(u)
    out, errors = strict.decoder.decode(noisy(rng, tx, 0.5, 5.0), status=True)
    assert (errors >= 0).mean() > 0.95 and np.mean(out != u) < 0.01

def test_near_viterbi_on_a_short_code(rng):
    """K = 7, where the full trellis can be built: the stack decoder fails few more frames than maximum likelihood"""
    kw = {"base": "block", "type": "sequential", "constraint": 7, "length": 64, "generator": [0o171, 0o133], "nodes": 2000}
    code = rp.code.init("s", kw)
    ml = rp.code.init("v", {"base": "conv", "constraint": 7, "generator": [0o171, 0o133], "termination": "zero"}).decoder
    u = rng.integers(0, 2, (300, 64)).astype(bool)
    tx = code.encoder.encode(u.reshape(-1))
    L = noisy(rng, tx, 64/140, 3.0).reshape(300, -1)
    seq = (code.decoder.decode(L.reshape(-1)).reshape(300, 64) != u).any(axis=1).sum()
    best = (np.array([ml.decode(row) for row in L]) != u).any(axis=1).sum()
    assert seq <= best + 6

@pytest.mark.parametrize("puncture", [None, [[1, 1], [1, 0]]])
def test_convolutional_decoder_takes_soft_frames_and_block_cuts(rng, puncture):
    obj = {"base": "conv", "constraint": 24, "generator": [0o51202161, 0o70436117], "termination": "zero",
           "decoder": "sequential"}
    if puncture:
        obj["puncture"] = puncture
    code = rp.code.init("c", obj)
    u = rng.integers(0, 2, 121).astype(bool) # 121 + 23 zeros: whole puncture periods
    L = noisy(rng, code.encoder.encode(u), 0.5, 7.0)
    assert np.array_equal(code.decoder.decode(L), u)
    # Hard bits in blocks of any size, collected until the flush
    word = code.encoder.encode(u)
    ctx, got, i = None, [], 0
    sizes = (0, 1, 17, 1, 100, len(word) - 119)
    for n, size in enumerate(sizes):
        out = rp.Data(word[i:i + size], ctx=ctx, flush=n == len(sizes) - 1) / code
        ctx, i = out.ctx, i + size
        got.append(out.data)
    assert np.array_equal(np.concatenate(got), u)

def test_invert_and_refusals(rng):
    kw = {"base": "block", "type": "sequential", "constraint": 20, "length": 30, "generator": [0o2000341, 0o2670117],
          "invert": [0, 1]}
    code = rp.code.init("i", kw)
    u = rng.integers(0, 2, 90).astype(bool)
    assert np.array_equal(code.decoder.decode(code.encoder.encode(u)), u)
    for bad in ({"termination": "tailbiting"}, {"constraint": 65}, {"nodes": 0}):
        with pytest.raises(ValueError):
            rp.code.init("b", {**kw, **bad})

@pytest.mark.parametrize("sizes", [(0, 1, 161, 200, 124), (486,)])
def test_block_frames_are_independent_of_block_cuts(rng, sizes):
    code, u, tx = wspr_frames(rng, 3)
    ctx, got, i = None, [], 0
    for n, size in enumerate(sizes):
        out = rp.Data(tx[i:i + size], ctx=ctx, flush=n == len(sizes) - 1) / code
        ctx, i = out.ctx, i + size
        got.append(out.data)
    assert np.array_equal(np.concatenate(got), u.reshape(-1))
