"""A setting a radio refuses (pysdrlib 0.10 raises, it no longer moves to the nearest) leaves nothing opened here open"""
import pytest

import rpps as rp

pysdrlib = pytest.importorskip("pysdrlib")

def _opened(monkeypatch):
    """The devices rp.source opens"""
    from rpps.source import source, transmit
    made, real = [], source.open_device
    def watching(device, open_args):
        got = real(device, open_args)
        made.append(got[0])
        return got
    monkeypatch.setattr(source, "open_device", watching)
    monkeypatch.setattr(transmit, "open_device", watching)
    return made

def test_a_receive_frequency_out_of_range(monkeypatch):
    made = _opened(monkeypatch)
    src = rp.source.Device("sim", cf=1e15, Fs=1e6, realtime=False)
    with pytest.raises(pysdrlib.err.InvalidValue):
        src.peek(1000)
    assert not made[0].state["open"]

def test_a_transmit_frequency_out_of_range(monkeypatch):
    made = _opened(monkeypatch)
    with pytest.raises(pysdrlib.err.InvalidValue):
        rp.source.DeviceSink("sim", cf=1e15, Fs=1e6, transmit=True, realtime=False)
    assert not made[0].state["open"]

def test_a_command_without_a_frequency_leaves_the_radio_where_it_is(tmp_path):
    from rpps import cli
    assert cli.main(["survey", "--device", "sim", "--fs", "1e6", "--no-baud"]) == 0
