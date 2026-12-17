"""A product code found in a signal's frames, saved as a profile that decodes it"""
import json
from types import SimpleNamespace as S

import numpy as np
import pytest

from rpps import code
from rpps.analysis.identify._save import save_product


def ham():
    return {"type": "cyclic", "n": 15, "k": 11, "poly": "0x13", "extend": True, "shorten": 0, "t": 1}


DEFINITION = {"base": "block", "type": "product", "axes": [ham(), ham()]}
WORD = [[0.7071, 0.7071]]*16
POINTS = [[0.7071, 0.7071], [-0.7071, 0.7071], [-0.7071, -0.7071], [0.7071, -0.7071]]


def steps(first, offset, period):
    receive = {"period": period, "first": first, "word": WORD, "points": POINTS, "map": [0, 1, 3, 2], "bits": 2}
    detail = {"definition": DEFINITION, "receive": receive, "n": 256, "blocks": 1, "offset": offset}
    return [S(kind="fec", what="product (16,11) x (16,11)", detail=detail)]


# The word is 16 symbols, the code 256 bits: it starts where the word ends, a bit into the next symbol (and so ends a
# bit into the next word), and a bit before the word's end
@pytest.mark.parametrize("offset", [0, 1, -1])
def test_the_bits_it_takes(tmp_path, offset):
    period = 16 + 128
    files = save_product(steps(16, offset, period), "t", tmp_path, S(beta=0.35))
    obj = json.loads(files[-1].read_text())
    assert files[-1] == tmp_path/"profile/guess/t.json"
    after = obj["steps"][[s.get("symbol") for s in obj["steps"]].index("constellation") + 1:]
    skip = next((s["first"] for s in after if s.get("code") == "take" and "every" not in s), 0)
    take = next(s for s in after if s.get("code") == "take" and "every" in s)
    frames = 6
    rng = np.random.default_rng(7)
    sent = rng.integers(0, 2, (frames, 256)).astype(bool)
    stream = rng.integers(0, 2, frames*2*period + 8).astype(bool)
    for k in range(frames):
        at = k*2*period + 32 + offset
        stream[at:at + 256] = sent[k]
    cut = stream[skip:]
    got = [cut[k*take["every"] + take["first"]:][:take["count"]] for k in range(frames - 1)]
    assert all(np.array_equal(g, w) for g, w in zip(got, sent))


def test_the_code_is_saved(tmp_path):
    files = save_product(steps(16, 0, 144), "t", tmp_path, S(beta=0.35))
    saved = json.loads(files[0].read_text())
    assert saved["axes"] == DEFINITION["axes"] and files[0].parent == tmp_path/"fec/block/product/guess"


def test_nothing_to_save(tmp_path):
    assert save_product([S(kind="fec", what="conv", detail={"z": 3})], "t", tmp_path) == []
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["v35", "g3ruh"])
def test_a_scrambler_under_the_code_is_found_on_idle_data(name):
    from rpps import Data, _config
    from rpps.analysis.identify.capture._frames import descrambler_under
    op = _config.load_obj("fec", "block", dict(DEFINITION))
    sent = np.asarray((Data(np.ones(121*32, bool), flush=True) * code.scram.load(f"feedthrough/{name}") * op).data)
    got = descrambler_under(DEFINITION, sent.astype(bool), 32, {"n": 256, "blocks": 1, "offset": 0})
    assert got is not None and got[2] > 0.995


def test_no_scrambler_is_claimed_over_random_data(rng):
    from rpps import Data, _config
    from rpps.analysis.identify.capture._frames import descrambler_under
    op = _config.load_obj("fec", "block", dict(DEFINITION))
    sent = np.asarray((Data(rng.integers(0, 2, 121*32).astype(bool), flush=True) * op).data)
    assert descrambler_under(DEFINITION, sent.astype(bool), 32, {"n": 256, "blocks": 1, "offset": 0}) is None
