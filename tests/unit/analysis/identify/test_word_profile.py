"""A profile that syncs on a unique word is tried where the frames found are as long as its own, and named when its checks pass"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import rpps as rp
from rpps.analysis.identify.capture._framed import worded

WORD = "1110010100100111101000011011000100110101"


def _profile(length):
    return {"tags": [], "params": {"sps": {"default": 4}}, "requires": {"baud": None, "Fs": "baud*sps"},
            "steps": [{"wave": "shape", "pulse": "rrc/0p35"}, {"sync": "timing"},
                      {"sync": "find_word", "id": "uw", "length": length, "threshold": 0.6, "word": int(WORD, 2), "bits": len(WORD)},
                      {"symbol": "constellation", "name": "psk/qpsk"},
                      {"sync": "find_word", "keep": True, "errors": 4, "length": 2*length - len(WORD), "word": int(WORD, 2), "bits": len(WORD)},
                      {"code": "insert", "length": 2*length - len(WORD), "word": int(WORD, 2), "bits": len(WORD)},
                      {"link": "framing", "id": "hdlc", "name": "hdlc"}]}


@pytest.fixture
def symbols(tmp_path, config_layer):
    from rpps.base import Data
    d = tmp_path/"profile"/"mine"
    d.mkdir(parents=True)
    (d/"worded.json").write_text(json.dumps(_profile(532)))
    rng = np.random.default_rng(4)
    hdlc = rp.link.load("frame/hdlc").encoder
    frames = [bytes(rng.integers(0, 256, 60).astype(np.uint8)) for _ in range(120)]
    bits = np.asarray(hdlc.encode(frames), np.uint8)
    per = 2*532 - len(WORD)
    n = len(bits)//per
    word = np.array([int(c) for c in WORD], np.uint8)
    stream = np.concatenate([np.concatenate((word, row)) for row in bits[:n*per].reshape(n, per)])
    z = np.asarray((Data(stream.astype(bool), flush=True) * rp.symbol.load("psk/qpsk")).data, np.complex64)
    z = z + 0.05*(rng.standard_normal(len(z)) + 1j*rng.standard_normal(len(z)))
    config_layer(tmp_path)
    return z.astype(np.complex64)


DET = SimpleNamespace(mod="qpsk", baud=1e6, beta=0.35, rolloff=None)
SHORT = "0001101111100010"


def test_named_at_its_period(symbols):
    got = worded(symbols, DET, 532)
    assert got is not None and got[0] == "mine/worded" and not got[2]
    assert got[3]["verified"] == ["hdlc"]


def test_a_multiple_of_its_period(symbols):
    assert worded(symbols, DET, 3*532)[0] == "mine/worded"


def test_not_tried_at_another(symbols):
    assert worded(symbols, DET, 533) is None


def test_inverted(symbols):
    got = worded(np.conj(symbols), DET, 532)
    assert got is not None and got[2]


def test_a_long_word_without_a_period(tmp_path, config_layer):
    """No period and no check to pass: a profile whose long word is there again and again is the answer, a short word never"""
    from rpps.base import Data
    rng = np.random.default_rng(8)
    for name, word in (("long", WORD), ("short", SHORT)):
        o = _profile(532)
        for st in o["steps"]:
            if "word" in st:
                st["word"], st["bits"] = int(word, 2), len(word)
            if st.get("sync") == "find_word" or st.get("code") == "insert":
                st["length"] = 2*532 - len(word)
        o["steps"] = [st for st in o["steps"] if "link" not in st]
        d = tmp_path/name/"profile"/"mine"
        d.mkdir(parents=True)
        (d/f"{name}.json").write_text(json.dumps(o))
        config_layer(tmp_path/name)
    def stream(word):
        w = np.array([int(c) for c in word], np.uint8)
        b = np.concatenate([np.concatenate((w, rng.integers(0, 2, 2*532 - len(word)).astype(np.uint8))) for _ in range(40)])
        return np.asarray((Data(b.astype(bool), flush=True) * rp.symbol.load("psk/qpsk")).data, np.complex64)
    got = worded(stream(WORD), DET, None)
    assert got is not None and got[0] == "mine/long" and not got[3]["verified"] and got[3]["syncs"] >= 4
    assert worded(stream(SHORT), DET, None) is None
