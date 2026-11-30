"""OFDM frames found by words sent differentially in time on some carriers (rpps.sync.OFDMWordSync)"""
import numpy as np
import pytest

import rpps as rp

N, F, WORD = 64, 24, "0011010111"
MAP = {"n_fft": N, "cp": 8, "carriers": {"from": -20, "to": 20},
       "cells": [{"role": "reserved"}, {"role": "data", "carriers": [-17, -5, 3, 11, 19]}]}

def grid(frames, lead, snr=15.0, seed=0):
    """Random QPSK, and on the marked carriers the words (alternating inverted) as turns of 180 degrees from a symbol
    before, `lead` symbols of the end of a frame first; each carrier its own phase"""
    rng = np.random.default_rng(seed)
    inverted = "".join("10"[int(c)] for c in WORD)
    bits = np.concatenate([[0] + [int(c) for c in (WORD, inverted)[f % 2]] + list(rng.integers(0, 2, F - 1 - len(WORD)))
                           for f in range(frames)])
    bits = np.concatenate((rng.integers(0, 2, lead), bits))
    x = np.exp(1j*np.pi/2*rng.integers(0, 4, (len(bits), N)))
    at = np.array([-17, -5, 3, 11, 19]) % N
    x[:, at] = np.cumprod(1 - 2.0*bits)[:, None]*np.exp(1j*rng.uniform(0, 6.28, len(at)))
    sd = 10**(-snr/20)/np.sqrt(2)
    return (x + sd*(rng.standard_normal(x.shape) + 1j*rng.standard_normal(x.shape))).astype(np.complex64)

def run(x, sizes, **kw):
    stage, stream, out, at = rp.sync.OFDMWordSync(MAP, [WORD, "".join("10"[int(c)] for c in WORD)], frame=F, **kw), None, [], 0
    for k, n in enumerate(sizes):
        d = rp.Data(x[at:at + n], stream=stream, flush=k == len(sizes) - 1)
        stream, at = d.stream, at + n
        out.append((d + stage).data)
    return np.concatenate(out), stream.est["ofdm_word"]

@pytest.mark.parametrize("lead", [0, 5, 23, F + 7])
def test_output_starts_on_a_frame_however_cut(lead):
    x = grid(9, lead)
    flat = x.reshape(-1)
    got, est = run(flat, [len(flat)])
    first = lead # (what is before it holds no word)
    assert est["found"] and est["start"] == first
    assert np.array_equal(got, flat[first*N:])
    for sizes in ([0, 1, 63, 0, 1000] + [777]*20, [N*F]*20):
        cut, total = [], 0
        for s in sizes:
            cut.append(min(s, len(flat) - total))
            total += cut[-1]
        assert total == len(flat)
        again, _ = run(flat, cut)
        assert np.array_equal(again, got)

def test_a_superframe_starts_on_its_first_word():
    """From inside a first-word frame: any frame boundary, or the next frame of the first word"""
    shifted = grid(9, 0)[F - 4:].reshape(-1)
    _, any_ = run(shifted, [len(shifted)])
    _, first = run(shifted, [len(shifted)], start="first")
    assert any_["start"] == 4 and first["start"] == 4 + F

def test_nothing_without_the_words():
    rng = np.random.default_rng(3)
    x = np.exp(2j*np.pi*rng.random(N*F*6)).astype(np.complex64)
    got, est = run(x, [len(x)])
    assert not len(got) and not est["found"]

def test_parameters_are_checked():
    for words, kw in (([], {}), (["01", "0"], {}), (["01"], {"at": 0}), (["0"*30], {}), ([WORD], {"start": "second"})):
        with pytest.raises(ValueError):
            rp.sync.OFDMWordSync(MAP, words, frame=F, **kw)
