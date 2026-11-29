"""Character codes (rpps.link.Text, config/alphabet) and sums over character values"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError

TEXTS = {"ita2": "THE QUICK BROWN FOX 0123456789\r\n(A+B)/C = ?\r\n",
         "ccir476": "ZCZC GA07 STORM, 45'N 7.5 W: GALE\r\nNNNN\n",
         "varicode": "".join(map(chr, range(128))) + "\nhello, world\n",
         "morse": "CQ CQ DE N0CALL = 599 ? (OK) @\n"}

def bits_of(op, text):
    return np.asarray((rp.Data(text.encode(), Fs=1, sps=1, flush=True)*op).data)

def read(op, bits, cuts=None):
    sizes = [len(bits)]
    if cuts is not None:
        rng, sizes = np.random.default_rng(cuts), []
        while sum(sizes) < len(bits):
            sizes.append(min(int(rng.choice([0, 1, 4, 17, 200])), len(bits) - sum(sizes)))
    ctx, st, out, i = None, None, b"", 0
    messages = []
    for k, n in enumerate(sizes):
        d = rp.Data(bits[i:i + n], Fs=1, sps=1, stream=st)
        if ctx is not None:
            d.ctx.update(ctx)
        d.flush = k == len(sizes) - 1
        y = d/op
        st, ctx, i = d.stream, y.ctx, i + n
        out += np.packbits(np.asarray(y.data, np.uint8)).tobytes()
        if st.control is not None:
            messages += [(m[5], m[2]) for m in st.control.messages]
            st.control.messages = []
    return out.decode(), messages

@pytest.mark.parametrize("name", sorted(TEXTS))
def test_round_trip_and_blocks(name):
    text = TEXTS[name]
    if name == "morse":
        text = text.rstrip("\n")
    op = rp.link.Text(name, end="\n" if name != "morse" else "= ")
    bits = bits_of(op, text)
    whole, messages = read(op, bits)
    assert whole == text
    assert "".join(m["text"] for _, m in messages) == text and all(m["errors"] == 0 for _, m in messages)
    assert len(messages) >= 2
    for seed in range(4):
        assert read(op, bits, seed) == (whole, messages)

def test_shifts_and_unshift_on_space():
    op = rp.link.Text("ita2", unshift=" ")
    bits = bits_of(op, "12 34")
    codes = ["".join(str(int(b)) for b in bits[i:i + 5]) for i in range(0, len(bits), 5)]
    assert codes.count("11011") == 2 and read(op, bits)[0] == "12 34"
    plain = rp.link.Text("ita2")
    assert read(plain, bits_of(plain, "12 34"))[0] == "12 34" and len(bits_of(plain, "12 34")) == 5*6

def test_errors_and_flush():
    op = rp.link.Text("ccir476", error="*")
    bits = bits_of(op, "ABC")
    bits[7*2] ^= True # the second letter after the shift: no longer 4 of 7
    got, messages = read(op, bits)
    assert got == "A*C" and messages == [(0 + 7, {"text": "A*C", "errors": 1})]
    long = np.concatenate((np.ones(400, bool), np.zeros(3, bool), bits_of(rp.link.Text("varicode"), "ok")))
    varicode = rp.link.Text("varicode", error="*")
    for seed in (None, 1, 2, 3):
        assert read(varicode, long, seed)[0] == "*ok"

def test_prefix_without_separator(tmp_path, config_layer):
    d = tmp_path / "alphabet"
    d.mkdir()
    (d / "demo_huffman.json").write_text(json.dumps({"type": "prefix", "tags": ["example"],
                                                     "codes": {"0": "a", "10": "b", "110": "c", "111": "<end>"}}))
    config_layer(tmp_path)
    op = rp.link.Text("demo_huffman")
    bits = bits_of(op, "abcabba")
    assert len(bits) == 12 and read(op, bits)[0] == "abcabba" and read(op, bits, 5)[0] == "abcabba"
    assert read(op, np.array([1, 1, 1, 0], bool))[0] == "<end>a"
    with pytest.raises(ValueError):
        bits_of(op, "d")

def test_definition_errors():
    for bad in ({"type": "fixed", "bits": 5, "codes": {"1": "a"}}, {"type": "prefix", "separator": 2, "codes": {"1001": "a"}},
                {"type": "prefix", "codes": {"1": "a", "10": "b"}}, {"type": "tree", "codes": {"1": "a"}},
                {"type": "prefix", "codes": {"12": "a"}}):
        with pytest.raises(ConfigError):
            rp.link.Alphabet("bad", bad)

def test_alphabets_as_documented():
    """Constant-ratio seven of ITU-R M.476: every code 4 of 7; ITA2: all 32"""
    ccir = rp.link.alphabet("ccir476")
    assert len(ccir.codes) + len(ccir.shift_codes) == 35 and all(c.count("1") == 4 for c in [*ccir.codes, *ccir.shift_codes])
    ita = rp.link.alphabet("ita2")
    assert len(ita.codes) + len(ita.shift_codes) == 32

def test_mod_n_checksum_over_character_values():
    """A sum of character values mod N (here 95) is the checksum definition's `modulus`"""
    from rpps.link.checksum import checksum
    from rpps.logger import Logger
    c = checksum(Logger(), "sum", 8, 8, modulus=95)
    values = bytes([90, 80, 70, 3])
    assert c.compute(values) == sum(values) % 95
    n = checksum(Logger(), "sum", 8, 8, negate=True, modulus=95)
    assert (sum(values) + n.compute(values)) % 95 == 0
