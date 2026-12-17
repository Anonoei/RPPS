"""Transmitting packets (rpps.profile.Encoder): a capture rule undone, the frame sent, received and captured again to the
same bytes; and out of a radio (rpps.source.DeviceSink), here a stand-in for a pysdrlib device"""
import types

import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError
from rpps.link.capture import exported_pdu, unexported_pdu

def received(p, x, Fs, sps):
    rx = p.rx()
    rx(rp.Data(x, Fs=Fs, sps=sps, flush=True))
    return rx.take_messages()

def test_ble_packets_round_trip():
    """A packet as the capture gives it (pseudo-header, access address, PDU, CRC) in, the same packet out"""
    p = rp.profile.load("ble/adv")
    adv = [bytes.fromhex("112233445566") + bytes([2, 1, 6, 5, 9]) + name for name in (b"RPPS", b"AXES")]
    enc = rp.profile.Encoder(p, rate=1e6)
    # The packets a receiver captured: from the profile's own transmitter first
    first = received(p, np.concatenate([np.asarray(enc.bits(a, fields={"type": 2, "txadd": 1}).data) for a in adv]
                                       + [np.asarray(enc.flush().data)]), enc.Fs, 4)
    pk = [p.capture.packet(m).data for m in first]
    assert len(pk) == 2
    enc = rp.profile.Encoder(p, rate=1e6)
    y = np.concatenate([np.asarray(enc.packet(k).data) for k in pk] + [np.asarray(enc.flush().data)])
    again = received(p, y, enc.Fs, 4)
    assert [p.capture.packet(m).data for m in again] == pk and enc.count == 2 and enc.kind == "pdu"
    assert [m.fields["type.name"] for m in again] == ["ADV_NONCONN_IND"]*2 and [m.payload for m in again] == adv

def test_a_packets_header_gives_the_frames_fields():
    p = rp.profile.load("aprs/afsk1200", center=0, sps=10)
    enc = rp.profile.Encoder(p, rate=1200.0, gap=0.02)
    assert enc.kind is None and enc.rule()[0].include == ["header", "payload"] and enc.kind == "aprs"
    call = lambda c: bytes(ord(x) << 1 for x in c.ljust(6))
    pkts = [call("APRS") + bytes([0xE0]) + call("N0CALL") + bytes([0x61 | i << 1, 3, 0xF0]) + f">packet {i}".encode() for i in range(3)]
    x = np.concatenate([np.zeros(400, np.complex64)] + [np.asarray(enc.packet(k).data) for k in pkts])
    msgs = [m for m in received(p, x, enc.Fs, 10) if m.kind == "aprs"]
    assert [m.fields["addresses"][1]["ssid"] for m in msgs] == [0, 1, 2]
    assert [p.capture.packet(m).data for m in msgs] == pkts

def test_which_kind():
    with pytest.raises(ConfigError, match="no message kind"):
        rp.profile.Encoder("ax25/afsk1200", rate=1200.0, kind="nope").rule()
    with pytest.raises(ConfigError, match="not captured"):
        rp.profile.Encoder("aprs/afsk1200", rate=1200.0, kind="frame").rule()
    with pytest.raises(ConfigError, match="no burst step"):
        rp.profile.Encoder("ax25/afsk1200", rate=1200.0, hop=[1e3])

class FakeRadio:
    """What DeviceSink uses of a pysdrlib device"""
    NAME, TX = "fake", 1
    def __init__(self):
        self.caps = types.SimpleNamespace(channels={"rx": 1, "tx": self.TX})
        self.state, self.written, self.calls = {"open": False}, [], []
        self.freq, self.rate = 0.0, 1e6
    def open(self, **kw):
        self.state["open"] = True
    def on_event(self, callback, kinds=None):
        self.listeners = [*getattr(self, "listeners", []), callback]
    def off_event(self, callback):
        self.listeners.remove(callback)
    def close(self):
        self.state["open"] = False
        self.calls.append("close")
    def set_tx_freq(self, f, channel=0):
        self.freq = f
    def set_tx_sample_rate(self, Fs, channel=0):
        self.rate = Fs
    def set_tx_gain(self, g, channel=0):
        self.calls.append(("gain", g))
    def get_tx_freq(self, channel=0):
        return self.freq
    def get_tx_sample_rate(self, channel=0):
        return self.rate
    def start_tx(self, channels=None, at=None):
        self.state["tx"] = True
        self.calls.append(("start", channels) if at is None else ("start", channels, at))
    def stop_tx(self, drain=False):
        self.state["tx"] = False
        self.calls.append(("stop", drain))
    def write(self, x, timeout=None, channel=None):
        self.written.append(np.array(x))
        return len(x)
    def write_burst(self, x, at=None, channel=None):
        self.start_tx([channel], at=at)
        n = self.write(x, channel=channel)
        self.stop_tx(drain=True)
        return n

def test_device_sink():
    radio = FakeRadio()
    with rp.source.DeviceSink(radio, cf=433.92e6, Fs=12e3, tx_gain=0.2, scale=0.5) as sink:
        assert (sink.cf, sink.Fs) == (433.92e6, 12e3)
        rp.Data(np.ones(100, np.complex64), Fs=12e3) >> sink
        [rp.Data(np.ones(10, np.complex64), Fs=12e3)]*2 >> sink
        with pytest.raises(ValueError, match="resample"):
            sink.write(rp.Data(np.ones(10, np.complex64), Fs=48e3))
    assert sink.count == 120 and np.allclose(np.concatenate(radio.written), 0.5)
    assert radio.calls == [("gain", 0.2), ("start", [0]), ("stop", True), "close"] # Opened here, so closed here

def test_a_receiver_cannot_be_a_sink():
    class Receiver(FakeRadio):
        TX = 0
    with pytest.raises(ValueError, match="can't transmit"):
        rp.source.DeviceSink(Receiver())

def test_80215_4_frames_without_their_fcs():
    """Frames off a Linux 802.15.4 interface have no FCS: the Encoder makes it (config/linktype "from")"""
    import struct
    p = rp.profile.load("ieee802154/frames", sync={"timing": {"method": "known"}})
    mac = bytes.fromhex("41c8013412ffff0100") + b"no fcs here"
    enc = rp.profile.Encoder(p, rate=250e3, linktype="ieee802_15_4_nofcs")
    y = np.concatenate((np.zeros(256, np.complex64), enc.packet(mac).data, np.zeros(256, np.complex64)))
    (m,) = received(p, y, enc.Fs, 4)
    fcs = struct.pack("<H", rp.link.load("crc/crc16_kermit").encoder.compute(mac))
    assert m.payload == mac and m.crc_ok and p.capture.packet(m).data == mac + fcs # (the FCS is checked, and handed on with the frame)

def test_device_sink_with_pysdrlib_sim():
    """pysdrlib's simulated device, made to transmit, keeps what it was given"""
    pysdrlib = pytest.importorskip("pysdrlib")
    sdr = pysdrlib.device("sim", transmit=True, realtime=False)
    enc = rp.profile.Encoder("ax25/afsk1200", rate=1200.0, center=0, sps=10)
    o = enc.packet(b"\x82\xa0\xa4\xa6@@`\x9c`\x86\x82\x98\x98a\x03\xf0hi")
    with rp.source.DeviceSink(sdr, cf=144.39e6, Fs=o.meta.Fs) as sink:
        o >> sink
    assert np.allclose(np.concatenate(sdr.transmitted[0]), o.data) and sink.count == len(o)
    with pytest.raises(ValueError, match="can't transmit"):
        rp.source.DeviceSink(pysdrlib.device("sim", realtime=False))

def test_over_the_air_of_pysdrlib_sims(tmp_path):
    """Packets out of one simulated radio and into another (pysdrlib.air), both in real time as radios run:
    transmitted from a thread while the receiver streams, received and captured again to the same bytes"""
    pytest.importorskip("pysdrlib.air")
    import threading
    from pysdrlib.sim import Sim
    from pysdrlib.air import Air
    p = rp.profile.load("ax25/afsk1200", center=0, sps=10)
    call = lambda c, ssid, last: bytes(ord(ch) << 1 for ch in c.ljust(6)) + bytes([0x60 | ssid << 1 | last])
    frames = [call("APRS", 0, 0) + call("N0CALL", 7, 1) + b"\x03\xf0" + t for t in (b">over the air", b">and again")]
    air = Air("rpps", directory=str(tmp_path))
    enc = rp.profile.Encoder(p, rate=1200.0, gap=0.05)
    waves = [enc.packet(f) for f in frames]
    def transmit():
        with rp.source.DeviceSink(Sim(transmit=True, air=air), cf=144.39e6, Fs=12e3) as radio:
            for w in waves:
                w >> radio
    rx, src = p.rx(), rp.source.Device(Sim(air=air, block_samples=1200), cf=144.39e6 + 1e3, Fs=24e3, sps=20)
    p = rp.profile.load("ax25/afsk1200", center=-1e3, sps=20) # (tuned 1 kHz above, at twice the rate: the tones 1 kHz down)
    rx = p.rx()
    sender, got = threading.Thread(target=transmit), 0
    for block in src(2400):
        if not sender.is_alive() and got == 0:
            sender.start()
        rx(block)
        got += len(block)
        if got > 24e3*(0.5 + sum(len(w) for w in waves)/12e3): # (the air is heard 0.1 s late)
            break
    sender.join()
    assert [k.data for k in p.capture.packets(rx.take_messages())] == frames


def test_a_burst_leaves_at_the_time_it_is_given(tmp_path):
    """DeviceSink(bursts=True).write(x, at=T) between two simulated radios in an air: pysdrlib's timed transmit puts the
    burst's first sample at T (plus the air's own delay) of the receiver's clock, whatever block the receiver reads"""
    pytest.importorskip("pysdrlib.air")
    import threading, time
    from pysdrlib.sim import Sim
    from pysdrlib.air import Air
    Fs, lag = 100e3, 0.1
    air = Air("timed", directory=str(tmp_path), latency=lag)
    burst = np.full(2000, 0.5, np.complex64)
    start = time.time() + 0.6
    tx = rp.source.DeviceSink(Sim(transmit=True, air=air), cf=433e6, Fs=Fs, bursts=True)
    sender = threading.Thread(target=lambda: tx.write(burst, at=start))
    src = rp.source.Device(Sim(air=air, block_samples=1000), cf=433e6, Fs=Fs)
    seen = None
    for block in src(1000):
        if block.meta.pos == 0:
            sender.start()
        power = np.abs(block.data)**2
        if seen is None and power.max() > 0.1:
            k = int(np.argmax(power > 0.1))
            seen = block.meta.time_of(k)
        if block.meta.pos > 1.5*Fs:
            break
    sender.join()
    tx.close()
    # (a simulated radio does not stamp its samples: the receiver's time is when a block was read: a block (10 ms) late, more on a busy machine)
    assert seen is not None and -5e-3 < seen - (start + lag) < 0.1, (seen, start + lag)


def test_device_sink_bursts_start_and_stop_each_write():
    radio = FakeRadio()
    sink = rp.source.DeviceSink(radio, cf=433.92e6, Fs=12e3, bursts=True)
    assert not radio.calls or all(c[0] != "start" for c in radio.calls if isinstance(c, tuple))
    sink.write(np.ones(10, np.complex64), at=123.5)
    sink.write(np.ones(5, np.complex64))
    starts = [c for c in radio.calls if isinstance(c, tuple) and c[0] == "start"]
    assert starts == [("start", [0], 123.5), ("start", [0])]
    assert [c for c in radio.calls if isinstance(c, tuple) and c[0] == "stop"] == [("stop", True)]*2
    assert [len(w) for w in radio.written] == [10, 5]
    sink.close()
    with rp.source.DeviceSink(FakeRadio(), cf=1e6, Fs=12e3) as plain:
        with pytest.raises(ValueError, match="bursts"):
            plain.write(np.ones(3, np.complex64), at=1.0)

def test_a_profile_param_called_rate():
    enc = rp.profile.Encoder("dvbt/native", 1e6, continuous=True, rate="2/3")
    assert enc.rate == 1e6 and len(enc.fill(units=400))
    with pytest.raises(TypeError, match="data rate"):
        rp.profile.Encoder("ax25/afsk1200")

@pytest.mark.parametrize("continuous", [False, True])
def test_audio_profile_is_sent_over_fm(continuous):
    """A profile that takes an FM channel's audio transmits that channel: the Decoder reads it, 2.5 kHz off"""
    call = lambda c, ssid, last: bytes(ord(ch) << 1 for ch in c.ljust(6)) + bytes([0x60 | ssid << 1 | last])
    frames = [call("APRS", 0, 0) + call("N0CALL", 7, 1) + b"\x03\xf0" + f">over fm {i}".encode() for i in range(3)]
    enc = rp.profile.Encoder("ax25/afsk1200", rate=1200.0, kind="frame", continuous=continuous, **({} if continuous else {"gap": 0.05}))
    parts = [enc.fill(units=10)] if continuous else []
    for f in frames:
        parts += [enc.packet(f), enc.fill(units=5)] if continuous else [enc.packet(f)]
    parts.append(enc.flush())
    x = np.concatenate([np.asarray(o.data) for o in parts])
    on = np.abs(x) > 0
    assert np.allclose(np.abs(x[on]), 1, atol=1e-5) # (constant envelope: FM; the gaps silent)
    x = x*np.exp(2j*np.pi*2500/48e3*np.arange(len(x)))
    dec = rp.profile.Decoder("ax25/afsk1200", Fs=48000.0)
    got = [m.payload for m in dec.feed(x.astype(np.complex64), flush=True) if m.crc_ok]
    assert got == frames

def test_audio_profile_over_fm_needs_the_rate_for_it():
    enc = rp.profile.Encoder("ax25/afsk1200", rate=1200.0, sps=5)
    with pytest.raises(ConfigError, match="raise its sps"):
        enc.bits(b"0123456789abcdef", last=True)
