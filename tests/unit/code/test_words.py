"""Check words (rpps.code.Words) and copies sent apart (rpps.code.Diversity)"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError


def blocks(op, x, how, cuts):
    rng = np.random.default_rng(cuts)
    ctx, out, errors, i = None, [], [], 0
    while True:
        n = min(int(rng.choice([0, 1, 11, 100, 700])), len(x) - i)
        d = rp.Data(x[i:i + n], Fs=1, sps=1)
        if ctx is not None:
            d.ctx.update(ctx)
        d.flush = i + n == len(x)
        y = d*op if how == "*" else d/op
        ctx, i = y.ctx, i + n
        out.append(np.asarray(y.data))
        if y.errors is not None:
            errors.append(y.errors)
        if d.flush:
            return np.concatenate(out), np.concatenate(errors) if errors else None

@pytest.mark.parametrize("name,k", [("rds", 16), ("gps_lnav", 24)])
def test_round_trip_and_blocks(name, k):
    code = rp.code.load(f"words/{name}")
    x = np.random.default_rng(1).integers(0, 2, k*80).astype(bool)
    sent = np.asarray((rp.Data(x, Fs=1, sps=1)*code).data)
    back = rp.Data(sent, Fs=1, sps=1)/code
    if name == "gps_lnav": # (words 2 and 10 of every ten end in the bits the encoder solves for: not the data's)
        mine = np.zeros((80, k), bool)
        mine[1::10, 22:] = mine[9::10, 22:] = True
        x = np.where(mine.reshape(-1), back.data, x)
        assert not np.asarray(sent).reshape(80, 30)[1::10, 28:].any() and not np.asarray(sent).reshape(80, 30)[9::10, 28:].any()
    assert np.array_equal(back.data, x) and not back.errors.any() and back.failed is None
    assert np.array_equal(blocks(code, x, "*", 2)[0], sent)
    got, errors = blocks(code, sent, "/", 3)
    assert np.array_equal(got, x) and not errors.any()

def test_offset_burst_correction_and_failures():
    """Every single burst of up to 5 bits corrected (RDS's shortened cyclic code); two apart are failed, mostly"""
    code = rp.code.load("words/rds")
    x = np.random.default_rng(4).integers(0, 2, 64*30).astype(bool)
    sent = np.asarray((rp.Data(x, Fs=1, sps=1)*code).data)
    rng = np.random.default_rng(5)
    bad = sent.copy()
    sizes = []
    for i in range(len(sent)//26):
        length = int(rng.integers(1, 6))
        pat = np.concatenate(([1], rng.integers(0, 2, length - 2), [1])) if length > 1 else np.ones(1)
        at = i*26 + int(rng.integers(0, 26 - length + 1))
        bad[at:at + length] ^= pat.astype(bool)
        sizes.append(int(pat.sum()))
    back = rp.Data(bad, Fs=1, sps=1)/code
    assert np.array_equal(back.data, x) and back.errors.tolist() == sizes
    bad = sent.copy()
    bad[[3, 20]] ^= True
    back = rp.Data(bad, Fs=1, sps=1)/code
    assert back.errors[0] == -1 and back.failed[:16].all() and not back.failed[16:].any()

def test_chained_parity_definition(tmp_path, config_layer):
    """A definition of one's own: parity over the word and the bit before; the data sent as they are"""
    d = tmp_path / "fec" / "words"
    d.mkdir(parents=True)
    (d / "demo_chain.json").write_text(json.dumps({"type": "words", "tags": ["example"], "k": 4,
        "parity": [["p6", "d1", "d2"], ["p5", "d3", "d4"]]}))
    config_layer(tmp_path)
    code = rp.code.load("words/demo_chain")
    assert code.encoder.history == 2
    x = np.array([1, 0, 0, 0, 0, 0, 1, 0], bool)
    sent = np.asarray((rp.Data(x, Fs=1, sps=1)*code).data).astype(int).tolist()
    assert sent == [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0] # second word: p6 = 0 and d3 = 1; p5 = 1
    bad = np.array(sent, bool)
    bad[5] ^= True # the first word's last parity bit: it fails, and so does the word that follows it
    assert (rp.Data(bad, Fs=1, sps=1)/code).errors.tolist() == [-1, -1]

def test_definition_errors(tmp_path):
    from rpps.code.words import wordcode
    from rpps.logger import Logger
    for bad in ({"k": 4}, {"k": 4, "parity": [["x1"]]}, {"k": 4, "parity": [["d5"]]}, {"k": 4, "poly": "0x7", "offsets": [9]},
                {"k": 4, "poly": "0x7", "invert": "d1"}):
        with pytest.raises(ConfigError):
            wordcode.from_config(Logger(), bad)

# ---- diversity

def test_diversity_layout_and_blocks():
    code = rp.code.Diversity(3, 2, [0, 5], fill={"0": "001", "1": "110"}, lead=1)
    x = np.array([[1, 1, 1], [0, 0, 0], [1, 0, 1]], bool).reshape(-1)
    sent = np.asarray((rp.Data(x, Fs=1, sps=1, flush=True)*code).data).reshape(-1, 3)
    names = ["".join(str(int(b)) for b in u) for u in sent]
    assert names == ["001", "110", "111", "110", "000", "110", "101", "111", "001", "000", "001", "101"]
    back = rp.Data(sent.reshape(-1)[6:], Fs=1, sps=1, flush=True)/code
    assert np.array_equal(np.asarray(back.data)[:9], x)
    y = np.random.default_rng(1).integers(0, 2, 3*200).astype(bool)
    assert np.array_equal(blocks(code, y, "*", 2)[0], np.asarray((rp.Data(y, Fs=1, sps=1, flush=True)*code).data))
    a, e = blocks(code, sent.reshape(-1), "/", 3)
    whole = rp.Data(sent.reshape(-1), Fs=1, sps=1, flush=True)/code
    assert np.array_equal(a, whole.data) and np.array_equal(e, whole.errors)

def test_diversity_weight_and_soft():
    word = lambda s: np.array([c == "1" for c in s])
    good, other = word("1110001"), word("0100111")
    code = rp.code.Diversity(7, 2, [0, 1], weight=4)
    def decode(a, b, soft=False):
        u = np.concatenate((a, b))
        d = rp.Data(np.zeros(14, bool), Fs=1, sps=1, flush=True)
        if soft:
            d = d.derive(u.astype(np.float32), d.CAT, rp.dtype.LLR, rp.base.Mod, rep=d.REP)
        else:
            d = rp.Data(u.astype(bool), Fs=1, sps=1, flush=True)
        y = d/code
        return np.asarray(y.data).astype(bool), int(y.errors[0])
    hit = good.copy()
    hit[0] ^= True
    assert np.array_equal(decode(hit, good)[0], good) and decode(hit, good)[1] == 1
    assert np.array_equal(decode(good, hit)[0], good)
    both = good.copy()
    both[4] ^= True
    assert decode(hit, both)[1] == -1 # neither copy a word, nor their sum
    # soft: each copy wrong in a weak bit, the sum right
    a, b = 4.0*(1.0 - 2.0*good), 4.0*(1.0 - 2.0*good)
    a[0], b[4] = -a[0]/8, -b[4]/8
    y, e = decode(a, b, soft=True)
    assert np.array_equal(y, good) and e == 2
    with pytest.raises(ConfigError):
        rp.code.Diversity(7, 2, [0, 4])
