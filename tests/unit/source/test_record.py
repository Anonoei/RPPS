"""Device.record and stopping: a stretch of a radio into a SigMF recording, and a silent stream let go"""
import socket
import time

import pytest

import rpps as rp
from rpps import events

def test_a_stretch_of_a_radio(tmp_path):
    src = rp.source.Device("sim", cf=100e6, Fs=1e6)
    seen = []
    with events.watching(seen.append):
        got = src.record(tmp_path/"cap.sigmf", seconds=0.1)
    src.close()
    back = rp.source.SigMF(str(tmp_path/"cap.sigmf"))
    assert got == back.max_samp == 100_000 and back.Fs == 1e6 and back.cf == 100e6
    assert seen[-1].done == seen[-1].total == 100_000

def test_a_stop_leaves_what_there_was(tmp_path):
    class Stop(BaseException):
        pass
    calls = []
    def stop():
        calls.append(1)
        if len(calls) > 3:
            raise Stop
    src = rp.source.Device("sim", cf=100e6, Fs=1e6)
    with pytest.raises(Stop), events.stopping(stop):
        src.record(tmp_path/"cap.sigmf", seconds=100, block=4096)
    assert 0 < rp.source.SigMF(str(tmp_path/"cap.sigmf")).max_samp < 1_000_000
    src.close()

def test_no_time_is_refused(tmp_path):
    with pytest.raises(ValueError):
        rp.source.Device("sim", cf=100e6, Fs=1e6).record(tmp_path/"cap.sigmf", seconds=0)
    assert not list(tmp_path.iterdir())

def test_the_newest_samples_of_a_source(rng):
    x = (rng.standard_normal(100_000) + 1j*rng.standard_normal(100_000)).astype("complex64")
    with rp.source.Latest(rp.source.Memory(x, Fs=1e6), count=10_000, block=4096) as live:
        got = None
        while (more := live.read(timeout=5)) is not None:
            got = more
        assert live.ended and live.error is None
    y, position = got
    assert position == len(x) and (y == x[-10_000:]).all()

def test_a_radio_is_read_until_closed():
    src = rp.source.Device("sim", cf=100e6, Fs=1e6)
    with rp.source.Latest(src, count=20_000) as live:
        first, a = live.read(timeout=5)
        second, b = live.read(timeout=5)
        assert len(first) == len(second) == 20_000 and b > a
    assert live.ended and live.error is None
    src.close()

def silent():
    """A TCP I/Q source listened for, that nobody sends to"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return rp.source.Device(f"tcpiq://:{port}", Fs=1e6)

def test_a_silent_stream_is_let_go(tmp_path):
    src = silent()
    latest = rp.source.Latest(src, 1000)
    assert latest.read(0.5) is None
    t = time.perf_counter()
    latest.close()
    src.close()
    assert time.perf_counter() - t < 5

def test_recording_a_silent_stream_gives_up_or_stops(tmp_path):
    src = silent()
    assert src.record(tmp_path/"a.sigmf", seconds=1, silence=0.5) == 0
    assert not list(tmp_path.iterdir())
    class Stop(BaseException):
        pass
    def stop():
        raise Stop
    t = time.perf_counter()
    with rp.events.stopping(stop), pytest.raises(Stop):
        src.record(tmp_path/"b.sigmf", seconds=1)
    src.close()
    assert time.perf_counter() - t < 5

def test_a_gain_kept_adjusting_is_a_mode_of_the_radios():
    from rpps.source.source import parse_gain
    assert [parse_gain(g) for g in ("track", "track-clip", "agc", "auto-clip", "0.5")] == ["track", "track-clip", "agc", "auto-clip", 0.5]
    with pytest.raises(ValueError, match="track-clip"):
        parse_gain("loud")
    src = rp.source.Device("sim", cf=100e6, Fs=1e6, rx_gain="track-clip")
    try:
        assert len(src.peek(1000)) == 1000
        assert src.sdr.get_rx_gain_mode() == "track-clip"
    finally:
        src.close()
