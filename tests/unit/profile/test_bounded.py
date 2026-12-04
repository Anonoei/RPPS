"""What a long stream keeps stops growing (rpps.profile.settings.runner, rpps.base.settings.control)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base import control

KEEP = 8

@pytest.fixture
def small(monkeypatch):
    for name in ("KEYS", "LOG", "ANCHORS", "FRAMES", "MESSAGES"):
        monkeypatch.setattr(rp.profile.settings.runner, name, KEEP)

def stream(frames, rng):
    """A DVB-S2 stream: a header every frame, which drives the steps before it (so the runner re-runs and checkpoints)"""
    p = rp.profile.load("dvbs2/normal", sync={"timing": {"method": "known"}, "carrier": {"method": "mpower"}})
    t = rp.profile.table("dvbs2/modcod")
    fields = [{"modcod": (4, 12)[i//2 % 2], "pilots": 1} for i in range(frames)]
    data = rng.integers(0, 2, sum(t.row({**f, "short": 0})["kbch"] - 80 for f in fields)).astype(bool)
    o = p.tx()(rp.Data(data, Fs=1e6, sps=1, flush=True), fields=fields)
    x = np.concatenate((o.data, np.zeros(200, np.complex64))).astype(np.complex64)
    return p, o, x, data

def receive(p, o, x, block):
    rx, st, outs, sizes = p.rx(), None, [], []
    for a in range(0, len(x), block):
        d = rp.Data(x[a:a + block], Fs=o.Fs, sps=4, delay=o.delay, stream=st, flush=a + block >= len(x))
        st = d.stream
        outs.append(np.asarray(rx(d).data).astype(bool))
        c = st.control
        sizes.append((len(rx._keys), len(rx._logent), len(c.log), len(c.reports), len(c.published), len(c.anchors),
                      len(c.messages), len(rx.messages), max(len(s.map.a) for s in rx.slots)))
    return np.concatenate(outs), np.array(sizes), st.control

def test_a_receiver_keeps_a_bounded_history(small, rng):
    """With limits far below what the stream publishes, the output is the same and nothing passes twice its limit"""
    p, o, x, data = stream(48, rng)
    out, sizes, ctl = receive(p, o, x, 40000)
    assert np.array_equal(out, data)
    assert ctl.log.dropped > 0 and ctl.fields() # (it did forget, and kept the newest)
    assert sizes[:, :2].max() <= KEEP
    # (within a block everything is kept: up to twice the limit, and what one block adds)
    assert sizes.max() <= 4*KEEP, sizes.max(axis=0)
    assert ctl.log.dropped > 4*KEEP # (unbounded, it would be far past that)

def test_queues_without_a_runner(monkeypatch):
    monkeypatch.setattr(rp.base.settings.control, "QUEUE", KEEP)
    meta = rp.Data(np.zeros(1, np.complex64)).meta
    for k in range(10*KEEP):
        control.publish(meta, None, {"k": k}, k)
        control.anchor(meta, None, k, k)
        control.emit(meta, None, "x", {}, at=k)
    c = meta.stream.control
    for queue in (c.published, c.anchors, c.messages):
        assert KEEP <= len(queue) <= 2*KEEP
    assert c.published[-1][2] == 10*KEEP - 1

def test_log_counts_what_it_forgot():
    log = control.Log(range(20))
    log.trim(30)
    assert len(log) == 20 and log.dropped == 0
    log.trim(5)
    assert list(log) == list(range(15, 20)) and log.dropped == 15

def test_the_overlapped_path_forgets_too(monkeypatch):
    """A parallel runner whose front is on threads of its own does not go through `Runner._call`"""
    from rpps.parallel.runner import ParallelRunner
    seen = []
    monkeypatch.setattr(ParallelRunner, "_forget", lambda self: seen.append(self._stream))
    p = rp.profile.load("dvbs2/normal", sync={"timing": {"method": "known"}, "carrier": {"method": "mpower"}})
    rx = p.rx(parallel=rp.parallel.Parallel("thread", workers=2))
    piece = rp.Data(np.zeros(0, np.complex64), Fs=1e6, sps=4)
    rx.ahead = 1
    monkeypatch.setattr(rx, "_stage", lambda i, x: x)
    monkeypatch.setattr(rx, "_rest", lambda piece, x: x)
    rx._overlapped([piece])
    rx.close()
    assert seen == [piece.meta.stream]
