"""Block codes that send part of their codeword ("puncture", "shorten"), against explicit matrices, and the encoder of
large LDPC codes from their sparse checks"""
import sys

import numpy as np
import pytest

import rpps as rp
from rpps.code import serial
from rpps.code.types.ldpc import gallager, ldpc
from rpps.code.types.layout import arranged
from rpps.code.types.sparse import Substitution
from rpps.math.gf2 import rref, systematic, to_checks

H15 = {"base": "block", "type": "linear", "n": 7, "k": 4, "parity": [[0, 1, 3], [0, 2, 3], [1, 2, 3]]}
LDPC = {"base": "block", "type": "ldpc", "gallager": {"n": 96, "wc": 3, "wr": 6, "seed": 2}}

def messages(rng, k, words):
    return rng.integers(0, 2, (words, k)).astype(np.uint8)

def generator(code):
    """The mother code's systematic generator, by encoding its unit messages"""
    k = code.num
    return np.asarray(code.encode(np.eye(k, dtype=bool).reshape(-1))).reshape(k, -1).astype(np.uint8)

# ---- against explicit matrices

@pytest.mark.parametrize("shorten,puncture", [(1, [5]), ([0, 2], [-1]), (None, [4, 6]), (2, None)])
def test_linear_is_the_generator_with_rows_and_columns_removed(rng, shorten, puncture):
    mother = serial.init("m", H15).encoder
    code = serial.init("c", {**H15, "shorten": shorten, "puncture": puncture}).encoder
    drop = list(range(shorten)) if isinstance(shorten, int) else list(shorten or [])
    punct = [p % 7 for p in (puncture or [])]
    rows = [i for i in range(4) if i not in drop]
    cols = [j for j in range(7) if j not in drop and j not in punct] # (systematic: message bit i is codeword bit i)
    G = generator(mother)[np.ix_(rows, cols)]
    assert (code.num, code.den) == (len(rows), len(cols))
    u = messages(rng, code.num, 40)
    assert np.array_equal(code.encode(u.reshape(-1)).reshape(40, -1).astype(int), (u.astype(int) @ G) % 2)
    assert np.array_equal(code.encode_batch(u), code.encode(u.reshape(-1)).reshape(40, -1))

@pytest.mark.parametrize("systematic_pos", ["head", "tail"])
def test_ldpc_is_the_generator_with_rows_and_columns_removed(rng, systematic_pos):
    h = gallager(48, seed=1)
    G, info = systematic(h) # any matrix: re-express it on the positions the definition names
    k = len(info)
    rest = np.setdiff1d(np.arange(48), info)
    H = h[:, np.r_[info, rest] if systematic_pos == "head" else np.r_[rest, info]]
    obj = {"base": "block", "type": "ldpc", "n": 48, "k": k, "systematic": systematic_pos, "checks": to_checks(H)}
    mother = serial.init("m", obj).encoder
    code = serial.init("c", {**obj, "shorten": 3, "puncture": [4, 5, 6, 7]}).encoder
    Gm = generator(mother)
    assert not ((Gm @ H.T.astype(int)) % 2).any()
    cols = [j for j in range(48) if j not in set(mother.info[:3]) | {4, 5, 6, 7}]
    u = messages(rng, k - 3, 20)
    assert np.array_equal(code.encode(u.reshape(-1)).reshape(20, -1).astype(int), (u.astype(int) @ Gm[3:][:, cols]) % 2)

def test_punctured_positions_are_erasures_and_errors_count_sent_bits(rng):
    code = serial.init("c", {**H15, "extend": True, "puncture": [0]})
    u = messages(rng, 4, 30)
    x = np.asarray(code.encoder.encode(u.reshape(-1))).reshape(30, 7)
    for soft in (False, True):
        for flips in (0, 1):
            y = x.copy()
            if flips:
                y[np.arange(30), rng.integers(0, 7, 30)] ^= True
            got, errs = code.decoder.decode(np.where(y, -4.0, 4.0).reshape(-1) if soft else y.reshape(-1), status=True)
            if not flips: # the punctured message bit comes back from the parity; no sent bit differs
                assert np.array_equal(got.reshape(30, 4), u) and (errs == 0).all()
            else: # [8,4,4] with one erasure: one error is still within the distance
                assert np.array_equal(got.reshape(30, 4), u) and (errs == 1).all()

def test_shortened_decodes_with_known_bits(rng):
    code = serial.init("c", {**LDPC, "shorten": list(range(10))})
    k, n = code.encoder.num, code.encoder.den
    assert n == 86 and code.encoder.inner.num == k + 10
    u = messages(rng, k, 100)
    x = code.encoder.encode(u.reshape(-1))
    llr = 2*((1.0 - 2.0*x) + 0.55*rng.standard_normal(len(x)))/0.55**2
    got, errs = code.decoder.decode(llr, status=True)
    ok = errs >= 0
    right = (got.reshape(100, k) == u).all(axis=1) # (a code this small converges on a wrong word now and then)
    assert ok.mean() > 0.9 and right.mean() > 0.9
    # errors count the sent bits that differ from the codeword chosen
    diff = ((llr < 0) != x).reshape(100, n).sum(axis=1)
    assert np.array_equal(errs[ok], diff[ok])
    hard, herr = code.decoder.decode(x, status=True)
    assert np.array_equal(hard.reshape(100, k), u) and (herr == 0).all()

def test_a_known_zero_decoded_one_is_a_failure():
    # Hamming (7,4) shortened by one: a word of the mother code with that bit 1, two errors from a shortened one
    code = serial.init("c", {**H15, "shorten": 1, "decoder": "syndrome", "t": 1})
    mother = serial.init("m", H15).encoder
    c = np.asarray(mother.encode(np.array([1, 0, 0, 0], bool)))
    got, errs = code.decoder.decode(c[1:], status=True)
    assert errs[0] == -1

def test_punctured_ldpc_corrects_noise(rng):
    code = serial.init("c", {"base": "block", "type": "ldpc", "gallager": {"n": 600, "seed": 3}, "puncture": list(range(3, 600, 10))})
    k, n = code.encoder.num, code.encoder.den
    assert n == 540
    u = messages(rng, k, 40)
    x = code.encoder.encode(u.reshape(-1))
    llr = 2*((1.0 - 2.0*x) + 0.5*rng.standard_normal(len(x)))/0.5**2
    got, errs = code.decoder.decode(llr, status=True)
    assert (errs >= 0).mean() > 0.9 and (got.reshape(40, k) == u).all(axis=1).mean() > 0.9
    assert np.array_equal(errs[errs >= 0], ((llr < 0) != x).reshape(40, n).sum(axis=1)[errs >= 0])
    assert np.array_equal(code.decoder.decode_batch(llr.reshape(40, n), soft=True), got.reshape(40, k))
    # hard bits keep the punctured ones erased (a clean word decodes)
    assert np.array_equal(code.decoder.decode(x).reshape(40, k), u)

@pytest.mark.parametrize("name,extra", [("cyclic", {"n": 23, "k": 12, "poly": "0xC75", "puncture": [22]}),
                                        ("bch", {"n": 63, "k": 16, "m": 6, "poly": "0x43", "t": 11, "shorten": 4}),
                                        ("turbo", {"length": 40, "qpp": [3, 10], "shorten": 5, "puncture": [100, 101]}),
                                        ("repeat", {"count": 3, "puncture": [1]})])
def test_any_block_code(rng, name, extra):
    code = serial.init("c", {"base": "block", "type": name, **extra})
    k, n = code.encoder.num, code.encoder.den
    u = messages(rng, k, 3)
    x = np.asarray(code.encoder.encode(u.reshape(-1))).astype(bool)
    assert len(x) == 3*n
    got = code.decoder.decode(x)
    assert np.array_equal(np.asarray(got).astype(bool).reshape(3, k), u)
    llr = np.where(x, -5.0, 5.0)
    got = code.decoder.decode(llr if code.decoder.soft else x)
    assert np.array_equal(np.asarray(got).astype(bool).reshape(3, k), u)

def test_own_keys_stay_the_codes_own():
    rs = rp.code.init("r", {"base": "block", "type": "rs", "n": 20, "k": 12, "puncture": [-1]})
    assert not isinstance(rs.encoder, arranged) and rs.encoder.den == 19 # symbols
    cyc = rp.code.init("c", {"base": "block", "type": "cyclic", "n": 23, "k": 12, "poly": "0xC75", "shorten": 2})
    assert not isinstance(cyc.encoder, arranged) and (cyc.encoder.num, cyc.encoder.den) == (10, 21)

@pytest.mark.parametrize("extra,why", [({"puncture": [7]}, "positions"), ({"puncture": [1, -6]}, "twice"),
                                       ({"shorten": 4}, "message bits"), ({"shorten": [1], "puncture": [1]}, "not sent already"),
                                       ({"puncture": [0, 1, 2, 3, 4, 5, 6]}, "nothing")])
def test_refusals(extra, why):
    with pytest.raises(ValueError, match=why):
        serial.init("c", {**H15, **extra})

def test_shorten_needs_a_systematic_code():
    with pytest.raises(ValueError, match="symbols"):
        serial.init("r", {"base": "block", "type": "rs", "n": 20, "k": 12, "shorten": 2})
    with pytest.raises(ValueError, match="first 8"):
        serial.init("p", {"base": "block", "type": "polar", "n": 16, "k": 8, "order": "pw", "shorten": 1})

def test_layout_places_what_is_left(rng):
    plain = serial.init("a", {**H15, "shorten": 1, "puncture": [6]}).encoder
    placed = serial.init("b", {**H15, "shorten": 1, "puncture": [6], "layout": [4, 3, 2, 1, 0], "xor": "0x11"}).encoder
    u = messages(rng, 3, 8).reshape(-1)
    a = plain.encode(u).reshape(8, 5)
    assert np.array_equal(placed.encode(u).reshape(8, 5), a[:, ::-1] ^ np.array([1, 0, 0, 0, 1], bool))

@pytest.mark.parametrize("keys", [{"puncture": [3, 40, 41]}, {"shorten": 7}, {"shorten": 5, "puncture": [90, -1]}])
def test_operator_any_block_cut(rng, keys):
    code = serial.init("c", {**LDPC, **keys})
    k, n = code.encoder.num, code.encoder.den
    bits = rng.integers(0, 2, 12*k).astype(bool)
    sent = np.asarray((rp.Data(bits) * code).data)
    llr = (3.0*(1.0 - 2.0*sent) + 0.5*rng.standard_normal(len(sent))).astype(np.float32)

    def streamed(x, make, op, cuts):
        ctx, out, i = {}, [], 0
        for b in cuts:
            d = make(x[i:i + b], ctx)
            r = op(d)
            ctx, i = dict(r.ctx), i + b
            out.append(np.asarray(r.data))
        return np.concatenate(out)

    def data(x, ctx):
        d = rp.Data(x.astype(bool))
        return d.derive(x, d.CAT, d.DT, type(d), ctx)
    def soft(x, ctx):
        d = rp.Data(np.zeros(1, bool))
        return d.derive(x, rp.Category.SYMBOL, rp.dtype.LLR, rp.base.Mod, ctx, rep=rp.Rep.CHANNEL)

    for size, x, make, op, ref in ((len(bits), bits, data, lambda d: d*code, sent),
                                   (len(llr), llr, soft, lambda d: d/code, bits)):
        for cuts in ([size], [0, 5, 1, size - 6], [37]*(size//37) + [size % 37]):
            assert np.array_equal(streamed(x, make, op, cuts).astype(bool), ref)

# ---- the sparse systematic encoder

@pytest.mark.parametrize("seed", range(4))
def test_substitution_is_the_dense_encoder(seed):
    rng = np.random.default_rng(seed)
    h = gallager(120, seed=seed) # (has redundant checks: rank below the row count)
    G, info = systematic(h)
    code = Substitution(120, to_checks(h), info)
    u = messages(rng, len(info), 130) # (past one chunk)
    got = code.encode(u)
    assert np.array_equal(got[:, info], u) and np.array_equal(got.astype(int), (u.astype(int) @ G) % 2)

def test_substitution_solves_a_dense_core(rng):
    """Parity bits that only an elimination gives: H = [A | P] with a random invertible P"""
    while True:
        P = rng.integers(0, 2, (90, 90)).astype(np.uint8)
        if len(rref(P)[1]) == 90:
            break
    A = (rng.random((90, 60)) < 0.1).astype(np.uint8)
    H = np.concatenate((A, P), axis=1)
    code = Substitution(150, to_checks(H), np.arange(60))
    assert len(code.guess) > 30
    c = code.encode(messages(rng, 60, 10))
    assert not ((c.astype(int) @ H.T.astype(int)) % 2).any()

def test_substitution_refuses_what_is_no_information_set():
    h = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 1, 1]], bool) # row 3 = rows 1 + 2: rank 2, k = 3
    with pytest.raises(ValueError, match="information set"):
        Substitution(5, to_checks(h), [0, 1, 3]) # bit 3 with bits 0, 1 leaves 2 and 4 only their sum
    with pytest.raises(ValueError, match="information set"):
        Substitution(5, to_checks(h), [0]) # too many parity bits for two independent checks

def test_a_large_code_encodes_without_a_generator(rng, monkeypatch):
    obj = {"base": "block", "type": "ldpc", "gallager": {"n": 96, "seed": 2}}
    dense = serial.init("d", obj).encoder
    u = messages(rng, dense.num, 20).reshape(-1)
    ref = dense.encode(u)
    sparse = ldpc(dense.log, 96, dense.checks, dense.num, dense.info)
    monkeypatch.setattr(sys.modules[ldpc.__module__], "DENSE", 0)
    assert np.array_equal(sparse.encode(u), ref) and sparse._G is None

# ---- padding

@pytest.mark.parametrize("keys", [{"pad": 3}, {"pad": 5, "puncture": [6], "xor": 0x2A}])
def test_pad_is_zeros_after_the_word_and_unread(rng, keys):
    code = serial.init("c", {**H15, **keys})
    plain = serial.init("p", {**H15, **{k: v for k, v in keys.items() if k != "pad"}})
    n, pad = plain.encoder.den, keys["pad"]
    assert (code.encoder.num, code.encoder.den) == (4, n + pad)
    u = messages(rng, 4, 20)
    sent = np.asarray(code.encoder.encode(u.reshape(-1))).reshape(20, n + pad)
    assert np.array_equal(sent[:, :n], np.asarray(plain.encoder.encode(u.reshape(-1))).reshape(20, n))
    assert not sent[:, n:].any()
    sent[:, n:] = rng.integers(0, 2, (20, pad)).astype(bool) # whatever arrives there is not read
    got, errs = code.decoder.decode(sent.reshape(-1), status=True)
    assert np.array_equal(np.asarray(got).reshape(20, 4), u.astype(bool)) and not np.any(errs)

def test_pad_must_be_a_count():
    with pytest.raises(Exception, match="pad"):
        serial.init("c", {**H15, "pad": -1})
