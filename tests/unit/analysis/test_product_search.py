"""Product codes found blind in framed bits (rpps.analysis.code.block.product), and a unique word found by repetition"""
import numpy as np
import pytest

from rpps.analysis.code.block.linear import solve_block
from rpps.analysis.code.block.product import find_product
from rpps.analysis.framing.frames import find_repeated
from rpps.code import serial


def ham(n, k, poly, shorten=0):
    return {"type": "cyclic", "n": n, "k": k, "poly": poly, "extend": True, "shorten": shorten, "t": 1}

PARITY = {"type": "linear", "n": 4, "k": 3, "p": [[1], [1], [1]], "t": 0}
CODES = {
    "square": ([ham(31, 26, "0x25"), ham(31, 26, "0x25")], 0, 1),
    "two polynomials": ([ham(31, 26, "0x29"), ham(15, 11, "0x19")], 0, 1),
    "shortened axis": ([ham(63, 57, "0x61"), ham(31, 26, "0x25", 5)], 0, 1),
    "shortened array": ([ham(31, 26, "0x25"), ham(31, 26, "0x25")], 11, 1),
    "three axes, two blocks": ([ham(15, 11, "0x13", 2), ham(15, 11, "0x13"), PARITY], 0, 2),
}

def payloads(axes, shorten, blocks, frames=12):
    c = serial.init("t", {"base": "block", "type": "product", "axes": axes, **({"shorten": shorten} if shorten else {})}, None)
    m = np.random.default_rng(5).integers(0, 2, frames*blocks*c.encoder.num).astype(bool)
    return c.encoder.encode(m).astype(np.uint8).reshape(frames, -1)

@pytest.mark.parametrize("name", CODES)
def test_finds_the_code(name):
    axes, shorten, blocks = CODES[name]
    found = find_product(payloads(axes, shorten, blocks))
    assert found is not None
    h, g = found
    assert g.definition["axes"] == [{"t": 1, **a} if a["type"] == "cyclic" else a for a in axes]
    assert g.definition.get("shorten", 0) == shorten and h.params["blocks"] == blocks

def test_payloads_cut_two_bits_short():
    axes, _, _ = CODES["square"]
    found = find_product(payloads(axes, 0, 1)[:, 2:])
    assert found is not None and [a["poly"] for a in found[1].definition["axes"]] == ["0x25", "0x25"]

@pytest.mark.parametrize("fill", ["random", "zeros", "parity rows"])
def test_no_code_in(fill):
    rng = np.random.default_rng(6)
    p = rng.integers(0, 2, (12, 1024)).astype(np.uint8)
    if fill == "zeros":
        p[:] = 0
    elif fill == "parity rows":
        rows = p.reshape(-1, 32)
        rows[:, -1] = rows[:, :-1].sum(axis=1) % 2
    assert find_product(p) is None

def test_a_short_word_in_a_long_frame():
    rng = np.random.default_rng(7)
    q = rng.integers(0, 4, (10, 4000))
    q[:, :16] = rng.integers(0, 4, 16)
    y = np.exp(1j*(np.pi/2*q.reshape(-1) + np.pi/4))[1234:]
    fr = find_repeated(y)
    assert fr.period == 4000 and abs(fr.uw_start - (4000 - 1234) % 4000) <= 1 and 14 <= fr.uw_length <= 18

def test_no_word_in_random_symbols():
    rng = np.random.default_rng(8)
    assert find_repeated(np.exp(1j*(np.pi/2*rng.integers(0, 4, 60000) + np.pi/4))) is None

def test_checks_that_hold_on_a_stretch_only_are_no_code():
    """Words of a code for a short stretch, random after: the checks solved there must not name a code"""
    rng = np.random.default_rng(9)
    n = 64
    bits = rng.integers(0, 2, (3000, n)).astype(np.uint8)
    bits[:90] = bits[:1]
    assert not [g for _, g in solve_block(bits.reshape(-1), n=n, offset=0) if g is not None]


@pytest.mark.parametrize("start", [0, 37, 4000])
def test_one_frame_sent_again_and_again_holds_its_code(start):
    """Idle frames: every one the same codeword, cut from anywhere, the unique word somewhere in the period"""
    from rpps import Data, _config
    from rpps.analysis.code.block.product import find_repeated_product
    ham = {"type": "cyclic", "n": 63, "k": 57, "poly": "0x43", "extend": True, "shorten": 0, "t": 1}
    d = {"base": "block", "type": "product", "axes": [ham, {**ham, "shorten": 11}]}
    rng = np.random.default_rng(11)
    sent = np.asarray((Data(rng.integers(0, 2, 57*46).astype(bool), flush=True) * _config.load_obj("fec", "block", dict(d))).data)
    frame = np.concatenate((rng.integers(0, 2, 20), sent)).astype(np.uint8)
    found = find_repeated_product(np.roll(frame, start))
    assert found is not None
    h, g, at = found
    assert g.definition["axes"] == d["axes"] and at == (20 + start) % len(frame)


def test_a_random_frame_holds_none():
    from rpps.analysis.code.block.product import find_repeated_product
    assert find_repeated_product(np.random.default_rng(3).integers(0, 2, 3000)) is None


def test_a_repeated_frame_with_the_start_of_its_code_not_sent():
    from rpps import Data, _config
    from rpps.analysis.code.block.product import find_repeated_product
    ham = {"type": "cyclic", "n": 63, "k": 57, "poly": "0x43", "extend": True, "shorten": 0, "t": 1}
    d = {"base": "block", "type": "product", "axes": [ham, dict(ham)], "shorten": 40}
    rng = np.random.default_rng(5)
    sent = np.asarray((Data(rng.integers(0, 2, 57*57 - 40).astype(bool), flush=True) * _config.load_obj("fec", "block", dict(d))).data)
    frame = np.concatenate((rng.integers(0, 2, 32), sent)).astype(np.uint8)
    found = find_repeated_product(np.roll(frame, 999))
    assert found is not None
    h, g, at = found
    assert g.definition["axes"] == d["axes"] and g.definition["shorten"] == 40 and at == 32 + 999


@pytest.mark.parametrize("rows", [("0x769", 21, 2), ("0x25", 26, 1)])
def test_bch_axes_are_told_from_the_hamming_code_that_holds_them(rows):
    """A double-error BCH code's words are words of a Hamming code too"""
    from rpps import Data, _config
    from rpps.analysis.code.block.product import find_product
    poly, k, t = rows
    row = {"type": "cyclic", "n": 31, "k": k, "poly": poly, "extend": True, "shorten": 0, "t": t}
    col = {"type": "cyclic", "n": 31, "k": 26, "poly": "0x25", "extend": True, "shorten": 0, "t": 1}
    op = _config.load_obj("fec", "block", {"base": "block", "type": "product", "axes": [row, col]})
    rng = np.random.default_rng(9)
    words = np.asarray((Data(rng.integers(0, 2, 24*26*k).astype(bool), flush=True) * op).data).reshape(24, -1)
    found = find_product(words.astype(np.uint8))
    assert found is not None
    assert found[1].definition["axes"] == [row, col]


def test_frames_with_bit_errors_hold_their_code_at_the_noisy_share():
    """A bit in 250 wrong spoils a fifth of 64-bit rows"""
    from rpps import Data, _config
    from rpps.analysis import settings
    from rpps.analysis.code.block.product import find_product
    ham = {"type": "cyclic", "n": 63, "k": 57, "poly": "0x43", "extend": True, "shorten": 0, "t": 1}
    d = {"base": "block", "type": "product", "axes": [ham, dict(ham)]}
    rng = np.random.default_rng(12)
    words = np.asarray((Data(rng.integers(0, 2, 16*57*57).astype(bool), flush=True) * _config.load_obj("fec", "block", dict(d))).data).reshape(16, -1)
    noisy = (words ^ (rng.random(words.shape) < 0.004)).astype(np.uint8)
    assert find_product(noisy) is None
    found = find_product(noisy, hold=settings.product.NOISY)
    assert found is not None and found[1].definition["axes"] == d["axes"]
    assert find_product(rng.integers(0, 2, words.shape).astype(np.uint8), hold=settings.product.NOISY) is None


@pytest.mark.parametrize("blocks,bits,hold", [(3, 700, 0.5), (1, 4096, 0.48), (9, 331, 0.52), (64, 2948, 0.5)])
def test_row_lengths_prescreened_together_are_those_tried_one_by_one(blocks, bits, hold):
    from rpps.analysis.code.block.product import _row_lengths
    words = np.random.default_rng(bits).integers(0, 2, (blocks, bits)).astype(np.uint8)
    one_by_one = []
    for n1 in range(8, min(256, bits//3) + 1):
        rows = np.concatenate((np.zeros((blocks, -bits % n1), np.uint8), words), axis=1).reshape(-1, n1)
        if np.mean(rows[:512].sum(axis=1) % 2 == 0) >= hold:
            one_by_one.append(n1)
    assert list(_row_lengths(words, hold)) == one_by_one


@pytest.mark.parametrize("L,step,least", [(600, 16, 20), (997, 64, 9), (4096, 33, 100)])
def test_runs_of_even_rows_are_those_a_table_of_them_gives(L, step, least):
    from rpps.analysis.code.block.product import _runs_from
    even = np.random.default_rng(L).random(2*L - step + 1) < 0.97
    table = even[np.arange(L)[:, None] + step*np.arange(least)]
    assert _runs_from(even, L, step, least).tolist() == np.nonzero(table.all(axis=1))[0].tolist()


def test_prescreening_row_lengths_holds_no_memory():
    import tracemalloc

    from rpps.analysis.code.block.product import _row_lengths
    words = np.random.default_rng(3).integers(0, 2, (64, 3000)).astype(np.uint8)
    _row_lengths(words, 0.9)
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for _ in range(50):
            _row_lengths(words, 0.9)
        assert tracemalloc.get_traced_memory()[0] - before < 2e6 # (the leak was 190 kB a call)
    finally:
        tracemalloc.stop()
