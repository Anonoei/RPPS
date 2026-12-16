"""A unique word that starts part way into a symbol"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError
from rpps.profile.steps._sync import frame_words

WORD = 0xF8DD4258


def test_alternatives():
    out = frame_words({"word": WORD, "bits": 32, "unaligned": 2})
    bits = np.array([int(c) for c in f"{WORD:032b}"], bool)
    assert [n for n, *_ in out] == ["word+0", "word+1"]
    assert np.array_equal(out[0][2], bits[:30]) and np.array_equal(out[1][2], bits[1:31])


def test_three_bits_a_symbol():
    out = frame_words({"word": WORD, "bits": 32, "unaligned": 3})
    assert [len(w) for *_, w, _ in out] == [30, 30, 30]


@pytest.mark.parametrize("spec", [{"word": WORD, "bits": 32, "unaligned": 1}, {"word": 3, "bits": 2, "unaligned": 2}])
def test_refused(spec):
    with pytest.raises(ConfigError, match="unaligned"):
        frame_words(spec)


@pytest.mark.parametrize("lead", [0, 1])
def test_receives_wherever_it_starts(lead, tmp_path):
    body = 510
    (tmp_path/"profile/t").mkdir(parents=True)
    import json
    (tmp_path/"profile/t/uw.json").write_text(json.dumps({"requires": {"baud": None, "Fs": "baud"}, "steps": [
        {"sync": "find_word", "unaligned": 2, "word": WORD, "bits": 32, "threshold": 0.95, "before": 1, "length": (body + 32)//2},
        {"symbol": "constellation", "shape": "QPSK"},
        {"sync": "find_word", "word": WORD, "bits": 32, "length": body, "insert": False}]}))
    rng = np.random.default_rng(5)
    word = np.array([int(c) for c in f"{WORD:032b}"], bool)
    data = rng.integers(0, 2, (12, body)).astype(bool)
    bits = np.concatenate([np.zeros(400 + lead, bool)] + [np.concatenate((word, d)) for d in data] + [np.zeros(400 - lead, bool)])
    bits[:400 + lead] = rng.integers(0, 2, 400 + lead)
    bits[len(bits) - 400 + lead:] = rng.integers(0, 2, 400 - lead)
    rp.add_config_path(tmp_path)
    try:
        sym = rp.Data(bits, Fs=1.0, flush=True) * rp.symbol.load("QPSK")
        out = rp.profile.load("t/uw").rx()(rp.Data(np.asarray(sym.data, np.complex64), Fs=1.0, sps=1, flush=True))
    finally:
        rp._config.remove_config_path(tmp_path)
    got = np.asarray(out.data) < 0 # (LLRs)
    n = len(got)//body
    assert n >= 10
    found = got[:n*body].reshape(n, body)
    assert sum(any(np.array_equal(f, d) for d in data) for f in found) >= 10
