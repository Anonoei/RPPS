"""What the data path says as it works (rpps.events.StreamEvent)"""
import numpy as np
import pytest

import rpps as rp
from rpps import cli, events
from support.signals import shaped


@pytest.fixture(scope="module")
def ble(tmp_path_factory):
    """Three BLE advertising packets"""
    d = tmp_path_factory.mktemp("ble")
    (d/"in.bin").write_bytes(bytes(range(60)))
    assert cli.main(["tx", "ble/adv", str(d/"x.cf32"), "--rate", "1e6", "--in", str(d/"in.bin"), "--packet", "20",
                     "--field", "type=2"]) == 0
    x = np.fromfile(d/"x.cf32", np.complex64)
    # (a floor of noise: without it the burst cutter's is the filter's rounding residue, which moves with the cut)
    rng = np.random.default_rng(0)
    x += (1e-3*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    return rp.profile.load("ble/adv"), x

def receive(p, x, size):
    seen = []
    rx = p.rx(progress=seen.append)
    for block in rp.source.Memory(x, Fs=4e6, sps=4)(size, progress=seen.append):
        rx(block)
    return rx.take_messages(), seen

def test_a_receiver_and_its_source_say_the_same_however_the_stream_is_cut(ble):
    p, x = ble
    said = lambda seen: sorted((e.kind, e.sample) for e in seen if e.kind != "read")
    messages, seen = receive(p, x, 1000)
    again, other = receive(p, x, len(x))
    assert len(messages) == len(again) == 3 # (said and still handed out, once)
    assert said(seen) == said(other) and [k for k, _ in said(seen)].count("found") == 3
    assert {e.message.sample for e in seen if e.kind == "found"} == {m.sample for m in messages}
    reads = [e for e in seen if e.kind == "read"]
    assert reads[-1].done == reads[-1].total == len(x)
    assert all(len(line) < 80 for e in seen for line in str(e).split("\n"))

def test_without_progress_nothing_is_taken_from_take_messages(ble):
    p, x = ble
    rx = p.rx()
    rx(rp.Data(x, Fs=4e6, sps=4, flush=True))
    assert len(rx.take_messages()) == 3 and not rx.take_messages()

def test_what_a_progress_raises_comes_out_of_the_receiver(ble):
    p, x = ble
    def stop(ev):
        raise KeyError("stop")
    with pytest.raises(KeyError, match="stop"):
        p.rx(progress=stop)(rp.Data(x, Fs=4e6, sps=4, flush=True))

def test_only_a_stream_watcher_hears_the_data_path():
    heard, stream = [], []
    with events.watching(heard.append): # (profile's listener is of another class)
        events.report("locked", "x")
    with events.watching(stream.append, events.StreamEvent):
        events.report("locked", "x", step="s", sample=3)
    assert not heard and stream[0].sample == 3

def test_a_threaded_source_reports_to_whoever_watches():
    seen = []
    with events.watching(seen.append, events.StreamEvent):
        for _ in rp.source.Memory(np.zeros(4096, np.complex64), Fs=1e6)(1024).threaded():
            pass
    assert seen[-1].kind == "read" and seen[-1].done == 4096

def test_a_sink_and_a_capture_say_how_much(tmp_path):
    seen = []
    with events.watching(seen.append, events.StreamEvent):
        sink = rp.source.Sink("cf32", tmp_path/"x.cf32")
        sink.write(np.zeros(100, np.complex64))
        sink.close()
        rp.source.Memory.capture(rp.source.Memory(np.zeros(4096, np.complex64), Fs=1e6), 3000, block=1024)
    assert ("sent", 100) in [(e.kind, e.done) for e in seen]
    assert [(e.done, e.total) for e in seen if e.step == "capture"][-1] == (3000, 3000)

def test_sync_says_when_it_locks():
    x, _ = shaped(np.random.default_rng(0), [1, 1j, -1, -1j], 2**13, 4, snr_db=20.0)
    seen = []
    with events.watching(seen.append, events.StreamEvent):
        rp.Data(x, Fs=1e6, flush=True) + rp.sync.Acquire()
    assert [(e.kind, e.step) for e in seen if e.kind == "locked"] == [("locked", "Acquire")]
    assert "qpsk" in next(e for e in seen if e.kind == "locked").what
