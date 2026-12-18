"""Fixtures the identify.capture tests share"""
import numpy as np
import pytest

import rpps as rp
from support.captures import capture


@pytest.fixture(scope="session")
def dvbs_capture(tmp_path_factory):
    """A DVB-S signal (the dvbs/qpsk_3_4 transmit side at 8 samples a symbol) off the center of an 8 MS/s capture"""
    rng = np.random.default_rng(0)
    ts = np.zeros((900, 188), np.uint8)
    ts[:, 0] = 0x47
    ts[:, 1:] = rng.integers(0, 256, (900, 187))
    w = rp.profile.load("dvbs/qpsk_3_4", sps=8).tx()(rp.Data(np.unpackbits(ts.reshape(-1)).astype(bool), Fs=1e6, sps=1, flush=True))
    return capture(tmp_path_factory.mktemp("cap")/"dvbs.cs16", np.asarray(w.data), 8e6, 1.7e6, rng)
