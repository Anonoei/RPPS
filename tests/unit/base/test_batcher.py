"""rpps._batcher: tasks' requests of one kind run together, and each task gets its own result"""
import threading

import numpy as np
import pytest

from rpps._batcher import Batcher, current


def _doubled(seen):
    def run(rows):
        seen.append(len(rows))
        return [2*r for r in rows]
    return run

def test_the_same_request_of_every_task_runs_as_one_batch():
    b, seen = Batcher(patience=5.0), []
    def task(k):
        a = current().call("double", _doubled(seen), k)
        return current().call("double", _doubled(seen), a)
    assert b.map(task, range(8)) == [4*k for k in range(8)]
    assert seen == [8, 8] and b.requests == 16 and b.batches == 2 and current() is None

def test_kinds_run_apart_and_a_task_that_ends_early_holds_none_up():
    b, seen = Batcher(patience=5.0), []
    def task(k):
        for _ in range(k % 3):
            k = current().call(("double", k % 2), _doubled(seen), k)
        return k
    assert b.map(task, range(9)) == [k*2**(k % 3) for k in range(9)]

def test_a_task_maps_tasks_of_its_own_into_the_same_batches():
    b, seen = Batcher(patience=5.0), []
    out = b.map(lambda s: current().map(lambda g: current().call("double", _doubled(seen), 10*s + g), range(3)), range(4))
    assert out == [[2*(10*s + g) for g in range(3)] for s in range(4)] and sum(seen) == 12

def test_a_task_busy_elsewhere_is_not_waited_for_for_ever():
    b, seen, go = Batcher(patience=0.01), [], threading.Event()
    def task(k):
        if k == 0:
            go.wait(5.0) # (something the batcher doesn't know of)
            return 0
        got = current().call("double", _doubled(seen), k)
        go.set()
        return got
    assert b.map(task, range(3)) == [0, 2, 4]

def test_a_batch_that_fails_fails_each_caller_and_map_raises():
    def bad(rows):
        raise ValueError("no")
    def task(k):
        with pytest.raises(ValueError):
            current().call("bad", bad, k)
        return k
    assert Batcher().map(task, range(3)) == [0, 1, 2]
    with pytest.raises(ZeroDivisionError):
        Batcher().map(lambda k: 1/k, [1, 0])

def test_ffts_of_tasks_run_as_rows_and_give_what_each_gives_alone():
    from rpps.math.fft import fft, ifft, rfft
    rng = np.random.default_rng(0)
    signals = [(rng.standard_normal(n) + 1j*rng.standard_normal(n)).astype(t) for n in (256, 1000) for t in (np.complex64, np.complex128) for _ in range(3)]
    def work(x):
        blocks = x[:len(x)//64*64].reshape(-1, 64)
        return fft(x), ifft(fft(x, 4096))[:len(x)], rfft(x.real), fft(blocks, 128), ifft(blocks, axis=1)
    alone = [work(x) for x in signals]
    b = Batcher(patience=5.0)
    for got, want in zip(b.map(work, signals), alone):
        for g, w in zip(got, want):
            assert g.dtype == w.dtype
            # (to rounding: on arm64 a row of a batch differs from the same transform alone in the last bits)
            np.testing.assert_allclose(g, w, rtol=0, atol=16*np.finfo(g.dtype).eps*np.abs(w).max())
    from rpps import _accel
    if _accel.native is not None:
        assert b.requests > b.batches # (batched at all: how many to a batch is a matter of the threads' timing)

class _Device:
    """A backend's fft_rows, by numpy: what is asked of it, and that the answers come through"""
    def __init__(self):
        self.asked = []

    def fft_rows(self, x, inverse=False):
        self.asked.append(x.shape)
        return (np.fft.ifft if inverse else np.fft.fft)(x, axis=-1).astype(np.complex64)

def test_large_batches_of_single_precision_go_to_the_device(monkeypatch):
    from rpps import _accel
    from rpps.math import settings
    from rpps.math.fft import fft
    if _accel.native is None:
        pytest.skip("the references are numpy alone")
    monkeypatch.setattr(settings.fft, "GPU_MIN", 3000)
    monkeypatch.setattr(settings.fft, "GPU_MIN_N", 1024)
    rng = np.random.default_rng(0)
    signals = [(rng.standard_normal(1000) + 1j*rng.standard_normal(1000)).astype(np.complex64) for _ in range(4)]
    device = _Device()
    got = Batcher(device, patience=5.0).map(lambda x: (fft(x, 1024), fft(x[:64]), fft(x.astype(np.complex128), 1024)), signals)
    assert device.asked == [(4, 1024)] # (the others: too few, or double precision)
    for x, (a, _, _) in zip(signals, got):
        np.testing.assert_allclose(a, np.fft.fft(x, 1024), rtol=1e-5, atol=1e-3)
