"""Puncture sync over rows on a GPU: rpps.sync.Puncture's choice and output, however the stream is cut"""
import numpy as np
import pytest

import rpps as rp
from rpps.symbol.mapping import bit_rotations
from support.gpu import GPU, needs_gpu


def _rotations():
    c = rp.symbol.load("psk/qpsk")
    return bit_rotations(c.points, c.mapping.arr, c.bits_per_symbol)

def _host(code, soft, rotations):
    stage = rp.sync.Puncture(code, 4000, rotations=rotations)
    meta = rp.Data(soft, flush=True).meta
    meta.flush = True
    out = stage.step(soft, stage.new_state(meta), meta) # (the stage's own loop: soft channel values as they are)
    return np.asarray(out, np.float32), meta.stream.est.get("puncture")

def _device(code, rows, rotations, cuts, outcap=None):
    dec = code.decoder
    masks = (dec.patterns.astype(np.int64) @ (1 << np.arange(dec.den)))[dec._pat]
    puncture = np.ones((dec.den, 1), bool) if dec.puncture is None else dec.puncture
    p = GPU.puncture_rows(len(rows), dec.prev, masks, dec.prev_in, puncture,
                          None if dec.invert is None else np.asarray(dec.invert), rotations,
                          period=rp.code.coding.puncture_period(code), window=4000, incap=max(cuts), outcap=outcap)
    at, got, i = 0, [[] for _ in rows], 0
    most = max(len(r) for r in rows)
    while True:
        size = cuts[i % len(cuts)]
        piece = np.zeros((len(rows), size), np.float32)
        counts = []
        for r, row in enumerate(rows):
            take = row[at:at + size]
            piece[r, :len(take)] = take
            counts.append(len(take))
        at, i = at + size, i + 1
        for r, y in enumerate(p.push(GPU.rows_of(piece, counts), flush=at >= most).numpy()):
            got[r].append(y.copy())
        if at >= most:
            while p.backlog():
                for r, y in enumerate(p.push(None, True).numpy()):
                    got[r].append(y.copy())
            return [np.concatenate(g) for g in got], p.decided()

def _stream(rng, code, n, noise, offset, turn):
    """Coded bits as soft values, the first `offset` lost, the symbols turned"""
    sent = np.asarray(rp.Data(rng.integers(0, 2, n).astype(bool), flush=True) * code)
    soft = (1.0 - 2.0*sent + noise*rng.standard_normal(len(sent))).astype(np.float32)
    if turn is not None: # as received: turned so that `turn` puts it right (the QPSK turns undo one another)
        perm, flip = turn
        pairs = soft[:len(soft)//2*2].reshape(-1, 2)
        out = np.empty_like(pairs)
        out[:, list(perm)] = pairs*np.where(flip, -1.0, 1.0)
        soft = out.reshape(-1)
    return soft[offset:]

CODES = ("conv/k7_171_133/1_2", "conv/k7_171_133/3_4", "conv/k7_171_133/ccsds_1_2")

@needs_gpu
@pytest.mark.parametrize("name", CODES)
@pytest.mark.parametrize("turned", (False, True))
@pytest.mark.parametrize("cuts", ((100_000,), (1500,), (1, 8000, 333)))
def test_as_the_host(name, turned, cuts):
    rng, code = np.random.default_rng(len(name) + turned), rp.code.load(name)
    rotations = _rotations() if turned else None
    turn = (lambda i: rotations[i % len(rotations)]) if turned else (lambda i: None)
    # clean at two offsets, noisy, hopeless (decided after max_windows), too short for a window
    rows = [_stream(rng, code, 30_000, 0.2, 0, turn(0)), _stream(rng, code, 30_000, 0.5, 3, turn(1)),
            _stream(rng, code, 30_000, 0.9, 1, turn(2)), _stream(rng, code, 30_000, 6.0, 0, turn(3)),
            _stream(rng, code, 1000, 0.2, 1, turn(1))]
    got, decided = _device(code, rows, rotations, cuts)
    for r, row in enumerate(rows):
        want, est = _host(code, row, rotations)
        if est is not None:
            assert decided[r][0] == est["offset"], r
        assert len(got[r]) == len(want), r
        np.testing.assert_array_equal(got[r], want, err_msg=str(r))

@needs_gpu
def test_a_bounded_output():
    """What does not fit a push waits, and comes out all the same"""
    rng, code = np.random.default_rng(11), rp.code.load("conv/k7_171_133/3_4")
    rows = [_stream(rng, code, 30_000, 0.3, o, None) for o in (0, 3)]
    got, _ = _device(code, rows, None, (1500,), outcap=1600)
    for r, row in enumerate(rows):
        np.testing.assert_array_equal(got[r], _host(code, row, None)[0])

@needs_gpu
@pytest.mark.parametrize("cuts", ((100_000,), (16_000,), (1, 8000, 333)))
def test_lost_and_found_again_as_the_host(cuts):
    """A stream whose offset changes part way (a slip), and one that starts with noise: searched anew, erasures to the
    end of the decoder's period, as the host does"""
    rng, code = np.random.default_rng(9), rp.code.load("conv/k7_171_133/3_4")
    rotations = _rotations()
    noise = rng.standard_normal(60_000).astype(np.float32)
    rows = [np.concatenate((_stream(rng, code, 150_000, 0.3, 0, rotations[0]), _stream(rng, code, 150_000, 0.3, 2, rotations[0]))),
            np.concatenate((noise, _stream(rng, code, 300_000, 0.3, 1, rotations[1]))),
            _stream(rng, code, 300_000, 0.3, 3, rotations[2])]
    got, _ = _device(code, rows, rotations, cuts)
    for r, row in enumerate(rows):
        want, _ = _host(code, row, rotations)
        assert len(got[r]) == len(want), r
        np.testing.assert_array_equal(got[r], want, err_msg=str(r))
