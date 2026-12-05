"""profile(jobs=n, gpu=True): the capture goes through one bank here, each worker is given its signals' channel samples, and
the profiles are the serial ones (the host does the bank where there is no GPU: the same samples)"""
import numpy as np
import pytest

import rpps as rp


def capture():
    """Two DVB-S carriers at other offsets of one capture, in noise"""
    rng = np.random.default_rng(3)
    parts = []
    for seed, f in ((1, -0.28), (2, 0.28)):
        r = np.random.default_rng(seed)
        ts = np.zeros((90, 188), np.uint8)
        ts[:, 0] = 0x47
        ts[:, 1:] = r.integers(0, 256, (90, 187))
        d = rp.Data(np.unpackbits(ts.reshape(-1)).astype(bool), Fs=1e6, sps=1, flush=True)
        x = np.asarray(rp.profile.load("dvbs/qpsk").tx()(d).data)
        x = rp.signal.sample.resample_poly(x, 4, 1).astype(np.complex64)   # (sps 16: room for two carriers)
        parts.append((x*np.exp(2j*np.pi*f*np.arange(len(x)))).astype(np.complex64))
    N = max(len(p) for p in parts)
    cap = (rng.standard_normal(N) + 1j*rng.standard_normal(N)).astype(np.complex64)*0.05
    for p in parts:
        cap[:len(p)] += p
    return cap


@pytest.mark.slow
def test_the_workers_given_their_channels_profile_as_a_serial_run_does():
    cap = capture()
    src = rp.source.Memory(cap, Fs=4e6)
    sv = list(rp.analysis.survey(src))
    assert len(sv) >= 2
    two = [0, len(sv) - 1] # (a carrier each side)
    serial = rp.analysis.identify.signals(src, survey=sv, signals=two, blind=False)
    shared = rp.analysis.identify.signals(rp.source.Memory(cap, Fs=4e6), survey=sv, signals=two, blind=False, jobs=2, gpu=True)
    assert len(serial) == len(shared) == 2
    for a, b in zip(serial, shared):
        assert (a.profile_name, a.solved) == (b.profile_name, b.solved)
        assert [st.kind for st in a.steps] == [st.kind for st in b.steps]
