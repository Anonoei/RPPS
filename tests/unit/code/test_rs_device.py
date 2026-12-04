"""Reed-Solomon on a GPU: the host decoder's words and error counts, whatever comes in"""
import numpy as np
import pytest

import rpps as rp
from rpps.code.types.rs import rs
from support.gpu import GPU, needs_gpu

# (k, n, fcr, prim): DVB's shortened code, CCSDS's (its field apart), short ones with other roots, odd parity
CODES = ((188, 204, 0, 1), (223, 255, 112, 11), (9, 15, 1, 1), (40, 51, 5, 7), (239, 255, 0, 1))

def _code(k, n, fcr, prim):
    return rs(rp.logger.Logger(), k, n, 8, 0x187 if fcr == 112 else 0x11D, fcr, prim)

@needs_gpu
@pytest.mark.parametrize("k,n,fcr,prim", CODES)
def test_the_host_decoder(k, n, fcr, prim):
    code, rng = _code(k, n, fcr, prim), np.random.default_rng(n)
    t = (n - k)//2
    words = code.encode(rng.integers(0, 256, 120*k), symbols=True).reshape(120, n)
    words = np.asarray(code.to_symbols(words) if words.dtype == bool else words, np.int64)
    for w in range(100): # none to more errors than can be corrected
        at = rng.choice(n, min(n, w % (t + 4)), replace=False)
        words[w, at] ^= rng.integers(1, 256, len(at))
    words[100:] = rng.integers(0, 256, (20, n)) # noise
    msg, want = code.decode(words.reshape(-1), symbols=True, status=True)
    got, errors = GPU.rs_decode(words, code.gf.exp, code.gf.log, code.nroots, fcr, prim)
    np.testing.assert_array_equal(errors, want)
    np.testing.assert_array_equal(got[:, :k], np.asarray(msg).reshape(120, k))

@needs_gpu
def test_no_words():
    code = _code(188, 204, 0, 1)
    got, errors = GPU.rs_decode(np.zeros((0, 204)), code.gf.exp, code.gf.log, code.nroots, 0, 1)
    assert got.shape == (0, 204) and errors.shape == (0,)
