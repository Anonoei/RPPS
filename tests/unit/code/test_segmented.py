"""Segmented rate matching (rpps.code.types.segmented): one payload over several shortened, punctured and repeated
codewords"""
import numpy as np
import pytest

import rpps as rp
from rpps.base import Mod
from rpps.code import serial

LDPC = {"base": "block", "type": "ldpc", "gallager": {"n": 96, "wc": 3, "wr": 6, "seed": 2}}

@pytest.fixture
def mother(tmp_path, config_layer):
    f = tmp_path / "fec/block/test_seg/mother.json"
    f.parent.mkdir(parents=True)
    f.write_text(rp._config.format_json({k: v for k, v in LDPC.items() if k != "base"}))
    config_layer(tmp_path)
    return rp.code.load("block/test_seg/mother").encoder

def make(**kw):
    return serial.init("s", {"base": "block", "type": "segmented", "code": "block/test_seg/mother", **kw})

@pytest.mark.parametrize("coded", [190, 245, 330])
def test_each_amount_is_spread_the_first_words_taking_the_rest(mother, rng, coded):
    k, n = mother.num, mother.den
    words, length = 3, 3*k - 22 # shortened: 8, 7, 7 bits
    short = list(range(k - 1, -1, -1))
    punct = list(range(n - 1, -1, -1))
    again = list(range(n))
    code = make(words=words, length=length, coded=coded, shorten=short, puncture=punct, repeat=again)
    assert (code.encoder.num, code.encoder.den) == (length, coded)
    u = rng.integers(0, 2, 2*length).astype(bool)
    sent = np.asarray(code.encoder.encode(u))
    left = 3*n - 22
    extra = [abs(coded - left)//3 + (i < abs(coded - left) % 3) for i in range(3)]
    want, i = [], 0
    for f in range(2):
        for w, (s, e) in enumerate(zip((8, 7, 7), extra)):
            msg = np.zeros(k, bool)
            gone = set(short[:s])
            pos = [j for j in range(k) if j not in gone]
            msg[pos] = u[i:i + len(pos)]
            i += len(pos)
            c = np.asarray(mother.encode(msg))
            at = {int(mother.info[j]) for j in gone}
            kept = [j for j in range(n) if j not in at]
            if coded < left:
                out = set([j for j in punct if j not in at][:e])
                kept = [j for j in kept if j not in out]
            else:
                usable = [j for j in again if j not in at]
                kept += (usable*(e//len(usable) + 1))[:e]
            want.append(c[kept])
    np.testing.assert_array_equal(sent, np.concatenate(want))
    llr = 4.0*(1 - 2.0*sent) + rng.normal(size=len(sent))
    got, errors = code.decoder.decode(llr, status=True)
    assert len(errors) == 2
    if coded >= 245:
        assert np.array_equal(got, u) and (errors >= 0).all()
    assert len(code.decoder.decode(llr[:0])) == 0

def test_blocks_cut_anywhere(mother, rng):
    code = make(words=2, length=2*mother.num - 5, coded=170, shorten=list(range(mother.num)),
                puncture=list(range(95, -1, -1)))
    u = rng.integers(0, 2, 4*code.encoder.num).astype(bool)
    tx = (rp.Data(u, flush=True) * code).data
    llr = (8.0*(1 - 2.0*tx)).astype(np.float32)
    def rx(sizes):
        ctx, out, at = {}, [], 0
        for k, n in enumerate(sizes):
            d = Mod(llr[at:at + n], dt=rp.dtype.LLR, ctx=dict(ctx, flush=k == len(sizes) - 1), rep=rp.Rep.CHANNEL) / code
            ctx, at = d.ctx, at + n
            out.append(np.asarray(d.data))
        return np.concatenate(out)
    whole = rx([len(llr)])
    assert np.array_equal(whole, u)
    assert np.array_equal(rx([0, 1, 168, 0, 171, len(llr) - 340]), whole)

@pytest.mark.parametrize("bad,match", [
    (dict(words=2, length=200), "payload"), (dict(words=2, length=90), "shorten"),
    (dict(words=1, length="k", coded=90), "puncture"), (dict(words=1, length="k", coded=100), "repeat"),
    (dict(words=2, length=96, coded=90, puncture=[1, 1], shorten=list(range(48))), "distinct")])
def test_what_the_orders_cannot_do_is_refused(mother, bad, match):
    bad = {k: mother.num if v == "k" else v for k, v in bad.items()}
    with pytest.raises(ValueError, match=match):
        make(**bad)
