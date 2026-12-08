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
def test_processes_profile_as_a_serial_run_does():
    cap = capture()
    src = rp.source.Memory(cap, Fs=4e6)
    sv = list(rp.analysis.survey(src))
    assert len(sv) >= 2
    two = [0, len(sv) - 1] # (a carrier each side)
    serial = rp.analysis.identify.signals(src, survey=sv, signals=two, blind=False)
    shared = rp.analysis.identify.signals(rp.source.Memory(cap, Fs=4e6), survey=sv, signals=two, blind=False, jobs=2)
    assert len(serial) == len(shared) == 2
    for a, b in zip(serial, shared):
        assert (a.profile_name, a.solved) == (b.profile_name, b.solved)
        assert [st.kind for st in a.steps] == [st.kind for st in b.steps]


def test_a_batch_reads_through_a_bank_as_long_as_all_the_signals_take():
    """A process given some of the signals cuts their channels as a run of all of them does: the bank's length is all
    of theirs (bank_length), not its batch's, so a signal's reading doesn't depend on `jobs`"""
    from rpps.analysis.identify.capture._reading import _Reading, bank_length
    from rpps.analysis.spectrum.boxes import Signal
    Fs = 8e6
    wide, narrow = Signal(1e6, 200e3, 0.0, 10.0, 10.0), Signal(-2e6, 10e3, 0.0, 10.0, 10.0)
    src = rp.source.Memory(np.zeros(2**16, np.complex64), Fs=Fs)
    n = bank_length(Fs, [wide, narrow])
    r = _Reading(src, [wide], {}, 16384, 4, 4, blind=False, symbols=0, hint=None, budget=None, bank_n=n)
    _, bank, _ = r.chains_for([wide], [None])
    assert bank.n == n > rp.signal.FFTBank(Fs, [(wide.mid, wide.width)]).n
