"""A transmitter that never stops: the flags of a framing between its frames (rpps.profile.idle, FlagTxRunner), the Encoder that
sends them (continuous=True) and the pump that runs them against a radio (rpps.profile.ContinuousTx). The bar: what the
receiver reads of it is exactly the frames, and the bits are exactly what the framing's own definition sends"""
import threading
import time
import types

import numpy as np
import pytest

import rpps as rp
from rpps._config import format_json
from rpps.errors import ConfigError

QPSK = [{"wave": "shape", "pulse": "rrc/0p35", "sps": 4}, {"sync": "timing"},
        {"symbol": "constellation", "name": "psk/qpsk"}, {"code": "line", "name": "nrzi"}]
FRAME = {"link": "framing", "id": "frame", "name": "hdlc", "lead": 3}
FLAGS = {"fill": "flag", "at": "frame"}

def ax25_frame(i, n=8):
    """A UI frame as AX.25 sends it: addresses, control, PID, the information"""
    call = lambda c, last: bytes(ord(ch) << 1 for ch in c.ljust(6)) + bytes([0x60 | last])
    return call("APRS", 0) + call("N0CALL", 1) + b"\x03\xf0" + (f"packet {i} ".encode() + b"\xfe"*n)

@pytest.fixture
def profiles(tmp_path, config_layer):
    d = tmp_path / "profile" / "test"
    d.mkdir(parents=True)
    def put(name, steps, idle=None, comment="x"):
        (d / f"{name}.json").write_text(format_json({"comment": comment, **({"idle": idle} if idle else {}), "steps": steps}))
    put("bits", QPSK)                                  # the chain after the frame step, from bits
    put("framed", QPSK + [FRAME])                      # a frame a call (what a profile without idle sends)
    put("flags", QPSK + [FRAME], FLAGS)                # ... with the flags as its idle
    put("units", QPSK[:3] + [{"code": "uncoded"}], {"unit": {"bits": 16, "head": "0x47", "fill": 255}, "warm": 3, "tail": 2, "frame": 5})
    put("stuffed_nrzi", QPSK[:3] + [{"code": "uncoded"}, {"link": "framing", "id": "frame", "name": "hdlc_nrzi"}], FLAGS)
    put("wrong_at", QPSK + [FRAME], {"fill": "flag", "at": "nowhere"})
    put("no_frame", QPSK + [{"link": "header", "id": "u", "name": "test_unit"}], {"fill": "flag", "at": "u"})
    put("bad_key", QPSK + [FRAME], {"fill": "flag", "at": "frame", "warm": 4})
    h = tmp_path / "header" / "link"
    h.mkdir(parents=True)
    (h / "test_unit.json").write_text(format_json({"type": "link", "comment": "a unit", "fields": [{"name": "sync", "bits": 8,
        "default": 0x47}], "framed": True, "length": 16, "payload": "length - 8"}))
    config_layer(tmp_path)

def y(out):
    return np.zeros(0, np.complex64) if out is None else np.asarray(out.data)

def hdlc():
    return rp.link.load("frame/hdlc").encoder

def bytes_data(b, flush=False):
    return rp.Data(b, Fs=1e3, sps=1, flush=flush)

def plain(bits):
    return y(rp.profile.load("test/bits").tx()(rp.Data(np.asarray(bits, bool), Fs=1e3, sps=1, flush=True)))

def odd(h=None):
    h = h or hdlc()
    return next(p for n in range(20, 60) for p in [bytes([0xFE])*n] if len(h.bare([p])) % 8)

def parity(p, n=20):
    """A payload whose stuffed frame has an odd (1) or even (0) number of bits"""
    h = hdlc()
    return next(f for k in range(n, 80) for f in [bytes([0xFE])*k + bytes([k])] if len(h.bare([f])) % 2 == p)

def test_a_one_shot_is_what_the_framing_sends(profiles):
    """start (training, flags, lead), the frame, the end flags: sample for sample what a frame a call sends"""
    frame = bytes(range(30))
    a = y(rp.profile.load("test/framed").tx()(bytes_data(frame, True)))
    b = y(rp.profile.load("test/flags").tx(continuous=True)(bytes_data(frame, True)))
    assert len(a) > 0 and np.array_equal(a, b)

def test_flags_go_in_at_whatever_bit_a_frame_ends(profiles):
    """Fill after a stuffed frame (not whole bytes) starts at the next bit; the bits are the definition's, then the chain's"""
    h, f1, f2 = hdlc(), odd(), bytes(range(40, 70))
    tx = rp.profile.load("test/flags").tx(continuous=True)
    assert len(h.bare([f1])) % 8
    out = [y(tx.fill(2, rate=1e3)), y(tx(bytes_data(f1))), y(tx.fill(3)), y(tx(bytes_data(f2))), y(tx.fill(1)), y(tx.flush())]
    want = plain(np.concatenate((h.start(3), h.flags(2), h.bare([f1]), h.flags(3), h.bare([f2]), h.flags(1), h.end())))
    got = np.concatenate(out)
    assert len(got) > 0 and np.array_equal(got, want[len(want) - len(got):]) and len(want) - len(got) < 16*4 # (the filter's delay)

@pytest.mark.parametrize("pieces", [[1, 1, 1, 1, 1, 1], [2, 4], [3, 3], [6]])
def test_any_cut_of_the_fill(profiles, pieces):
    """The fill between frames in pieces of any number of flags: the same stream (a call's data is a frame, so frames are
    not cut)"""
    f1, f2 = bytes(range(30)), odd()
    def run(cut):
        tx = rp.profile.load("test/flags").tx(continuous=True)
        out = [y(tx.fill(1, rate=1e3))]
        for f in (f1, f2):
            out.append(y(tx(bytes_data(f))))
            out += [y(tx.fill(n)) for n in cut]
        out.append(y(tx.flush()))
        return np.concatenate(out)
    assert np.array_equal(run(pieces), run([6]))

def test_a_multi_bit_symbol_holds_its_leftover_bits_across_the_fill(profiles):
    """QPSK takes 2 bits a symbol: frames and flags of any length make the same signal as the bits sent at once"""
    h = hdlc()
    f1, f2, f3 = parity(1), parity(0), parity(1, 31)
    assert [len(h.bare([f])) % 2 for f in (f1, f2, f3)] == [1, 0, 1]
    tx = rp.profile.load("test/flags").tx(continuous=True)
    out = [y(tx.fill(1, rate=1e3))] + [y(o) for f in (f1, f2, f3) for o in (tx(bytes_data(f)), tx.fill(1))] + [y(tx.flush())]
    want = plain(np.concatenate((h.start(3), h.flags(1)) + sum(((h.bare([f]), h.flags(1)) for f in (f1, f2, f3)), ()) + (h.end(),)))
    got = np.concatenate(out)
    assert np.array_equal(got, want[len(want) - len(got):])

def test_without_continuous_a_call_is_a_frame_with_its_own_flags(profiles):
    """The profile's flag fill is for a transmitter that never stops: `tx()` is what it was (a frame a call, the framing's flags
    around it, TXDELAY ahead of the first)"""
    assert type(rp.profile.load("test/flags").tx()).__name__ == "Runner"
    assert type(rp.profile.load("test/flags").tx(continuous=True)).__name__ == "FlagTxRunner"
    frame = bytes(range(30))
    assert np.array_equal(y(rp.profile.load("test/flags").tx()(bytes_data(frame, True))),
                          y(rp.profile.load("test/framed").tx()(bytes_data(frame, True))))

def test_the_profile_says_what_it_cannot_do(profiles):
    with pytest.raises(ConfigError, match="does its own NRZI"):
        rp.profile.load("test/stuffed_nrzi").tx(continuous=True)
    with pytest.raises(ConfigError, match="is no step"):
        rp.profile.load("test/wrong_at").tx(continuous=True)
    with pytest.raises(ConfigError, match="frame step"):
        rp.profile.load("test/no_frame").tx(continuous=True)
    with pytest.raises(ConfigError, match="fill"):
        rp.profile.load("test/bad_key").tx(continuous=True)
    tx = rp.profile.load("test/flags").tx(continuous=True)
    with pytest.raises(ValueError, match="need `rate`"):
        tx.fill(1)

# ---- what a receiver reads of it

def received(p, x, Fs, sps):
    rx = p.rx()
    rx(rp.Data(x, Fs=Fs, sps=sps, flush=True))
    return rx.take_messages()

def test_the_receiver_reads_exactly_the_frames_between_the_fill():
    """The shipped profile, its receiver at its own settings: the frames, in order, with a good FCS, nothing else; idle alone
    is nothing"""
    p = rp.profile.load("ax25/afsk1200", center=0, sps=40)
    enc = rp.profile.Encoder(p, rate=1200.0, continuous=True, kind="frame")
    frames = [ax25_frame(i, 5*i) for i in range(5)]
    parts = [enc.fill(units=25)]
    for i, f in enumerate(frames):
        parts += [enc.bits(f), enc.fill(units=1 + 3*i)]
    parts.append(enc.flush())
    x = np.concatenate([np.asarray(o.data) for o in parts])
    got = received(p, x, enc.Fs, 40)
    assert [bytes(m.payload) for m in got if m.kind == "frame"] == frames and all(m.crc_ok for m in got) and len(got) == len(frames)
    idle = rp.profile.Encoder(p, rate=1200.0, continuous=True, kind="frame")
    quiet = np.concatenate([np.asarray(idle.fill(units=30).data), np.asarray(idle.flush().data)])
    assert received(p, quiet, idle.Fs, 40) == []

def test_a_capture_is_re_encoded_bit_for_bit():
    """Decode a stream with the receiver's framing, send its frames with the flag counts it had between them: the same bits"""
    h = rp.link.load("frame/ax25").encoder
    frames, gaps = [ax25_frame(i, 3*i) for i in range(4)], [2, 5, 1, 9]
    captured = np.concatenate([h.start(0)] + [np.concatenate((h.bare([f]), h.flags(g))) for f, g in zip(frames, gaps)]).astype(bool)
    heard, aborts = h.frames_at(captured)
    assert aborts == 0 and [p for _, p, ok, _ in heard if ok] == frames
    opens = [s for s, *_ in heard] + [len(captured)]
    sent = [np.asarray(h.start(0))]
    for (s, payload, ok, _), nxt in zip(heard, opens[1:]):
        sent.append(h.bare([payload]))
        flags = (nxt - (s + len(h.bare([payload])))) // 8 # the flags the capture had before the next frame
        sent.append(h.flags(flags))
    assert np.array_equal(np.concatenate(sent).astype(bool), captured)

# ---- the Encoder

def test_the_encoder_refuses_what_it_cannot_send_continuously(profiles):
    with pytest.raises(ConfigError, match="idle"):
        rp.profile.Encoder("test/framed", rate=1e3, continuous=True)
    with pytest.raises(ConfigError, match="no gap"):
        rp.profile.Encoder("test/flags", rate=1e3, continuous=True, gap=0.1)
    enc = rp.profile.Encoder("test/flags", rate=1e3, continuous=True)
    with pytest.raises(ConfigError, match="no single frames"):
        enc.single(b"x"*20)
    with pytest.raises(ConfigError, match="continuous=True"):
        rp.profile.Encoder("test/framed", rate=1e3).fill(units=1)

def test_units_of_one_size_send_continuously_too(profiles):
    """A transmitter of fixed units (MPEG null packets): fill from the first sample, whole units of data in it"""
    enc = rp.profile.Encoder("test/units", rate=1e3, continuous=True)
    assert enc.units(0.1) >= 1
    out = [enc.fill(units=2), enc.bits(np.unpackbits(np.arange(1, 5, dtype=np.uint8)).astype(bool)), enc.fill(units=1), enc.flush()]
    assert all(len(o) > 0 for o in out)
    with pytest.raises(ValueError, match="part way through a unit"):
        rp.profile.Encoder("test/units", rate=1e3, continuous=True).bits(np.zeros(5, bool), last=True)

# ---- the pump

class Sink:
    """A radio's queue as a clock: it empties at the sample rate (pending), keeps what it was given"""
    def __init__(self, Fs):
        self.Fs, self.t0, self.written, self.underruns, self.log = Fs, time.monotonic(), [], 0, []
    def pending(self):
        sent = (time.monotonic() - self.t0)*self.Fs
        return max(0, int(sum(len(w) for w in self.written) - sent))
    def write(self, out):
        self.log.append(self.pending())
        self.written.append(np.asarray(out.data))
    def close(self):
        pass

def run_pump(p, items, duration=None, lossless=True, paced=True, **kw):
    enc = rp.profile.Encoder(p, rate=1200.0, continuous=True, kind="frame")
    sink = {}
    def open_sink(Fs):
        sink["s"] = Sink(Fs) if paced else types.SimpleNamespace(write=lambda o: sink["w"].append(np.asarray(o.data)), close=lambda: None)
        sink["w"] = [] if not paced else None
        return sink["s"]
    pump = rp.profile.ContinuousTx(enc, open_sink, items, lossless=lossless, convert=lambda pkt, lt: (pkt, None), **kw)
    stats = pump.run(duration)
    return pump, stats, sink

def test_the_pump_puts_packets_into_the_idle_and_the_receiver_reads_them():
    p = rp.profile.load("ax25/afsk1200", center=0, sps=5)
    frames = [ax25_frame(i, 2*i) for i in range(6)]
    pump, stats, sink = run_pump(p, iter([(f, None) for f in frames]), paced=False)
    x = np.concatenate(sink["w"])
    got = received(p, x, 6000.0, 5)
    assert [bytes(m.payload) for m in got] == frames and all(m.crc_ok for m in got)
    assert stats["packets"] == 6 and stats["left"] == 0 and stats["bytes"] == sum(map(len, frames))

def test_a_packet_its_framing_cannot_take_is_left_out_and_counted():
    p = rp.profile.load("ax25/afsk1200", center=0, sps=5)
    good = ax25_frame(0)
    pump, stats, sink = run_pump(p, iter([(b"\0"*3, None), (good, None)]), paced=False)
    got = received(p, np.concatenate(sink["w"]), 6000.0, 5)
    assert stats["left"] == 1 and stats["packets"] == 1 # (shorter than the framing's min_bytes: a receiver would not read it)
    assert [bytes(m.payload) for m in got] == [good]

def test_idle_alone_runs_for_its_duration_and_the_radio_is_never_left_empty():
    p = rp.profile.load("ax25/afsk1200", center=0, sps=5)
    pump, stats, sink = run_pump(p, None, duration=0.4)
    assert 0.4*6000 <= stats["samples"] <= 0.4*6000 + 6000*0.1 and stats["packets"] == 0
    s = sink["s"]
    # paced: the radio always holds something (it never runs dry) and never more than the target and a chunk
    # (a busy machine may starve the pump's thread once: a radio that is empty at a twentieth of the looks is a pump that does not keep up)
    assert sum(v == 0 for v in s.log[1:]) <= max(1, len(s.log)//20) and max(s.log) <= (rp.profile.settings.continuous.AHEAD_S + 0.05)*6000 + 1500

def test_a_live_packet_waits_for_what_the_radio_holds_and_no_more():
    p = rp.profile.load("ax25/afsk1200", center=0, sps=5)
    feed, stop = [], threading.Event()
    def live():
        time.sleep(0.6) # (after the key-up: the first idle is TXDELAY flags, which a packet waits for)
        yield (ax25_frame(1, 0), None)
        time.sleep(0.35) # (the first frame is 0.2 s on the air: a packet behind it waits for the channel, not the radio's queue)
        yield (ax25_frame(2, 0), None)
        stop.set()
    pump, stats, sink = run_pump(p, live(), duration=1.2, lossless=False)
    assert stats["packets"] == 2 and stats["latency_s"] is not None
    # the target (30 ms) plus a chunk (a flag: 6.7 ms at 1200 baud) plus the time to make it
    assert stats["latency_max_s"] < rp.profile.settings.continuous.AHEAD_S + 0.1
    got = received(p, np.concatenate(sink["s"].written), 6000.0, 5)
    assert [bytes(m.payload) for m in got] == [ax25_frame(1, 0), ax25_frame(2, 0)]


# ---- rpps tx --continuous

def test_tx_continuous_idle_for_a_duration_and_data_into_the_idle(tmp_path, capsys):
    from rpps import cli
    quiet = tmp_path/"idle.cf32"
    assert cli.main(["tx", "ax25/afsk1200", str(quiet), "--rate", "1200", "--continuous", "--idle", "--duration", "0.5",
                     "--param", "center=0", "--param", "sps=5"]) == 0
    assert "idle" in capsys.readouterr().out
    n = quiet.stat().st_size//8
    assert 0.5*6000 <= n <= 0.5*6000 + 1000
    frames = tmp_path/"frames.bin"
    frames.write_bytes(b"".join(ax25_frame(i, 0) for i in range(4)))
    out = tmp_path/"data.cf32"
    size = len(ax25_frame(0, 0))
    assert cli.main(["tx", "ax25/afsk1200", str(out), "--rate", "1200", "--continuous", "--in", str(frames), "--packet", str(size),
                     "--param", "center=0", "--param", "sps=5"]) == 0
    assert "4 packets" in capsys.readouterr().out
    x = np.fromfile(out, np.complex64)
    p = rp.profile.load("ax25/afsk1200", center=0, sps=5)
    assert [bytes(m.payload) for m in received(p, x, 6000.0, 5)] == [ax25_frame(i, 0) for i in range(4)]

def test_tx_continuous_from_an_interface_needs_a_radio(tmp_path, capsys):
    from rpps import cli
    with pytest.raises(SystemExit, match="needs a radio"):
        cli.main(["tx", "ax25/afsk1200", str(tmp_path/"x.cf32"), "--rate", "1200", "--continuous", "--from-tap", "rpps0"])

def test_tx_continuous_needs_a_profile_with_idle(tmp_path, capsys):
    from rpps import cli
    with pytest.raises(ConfigError, match="burst"): # (its signal is bursts: it has no idle to send)
        cli.main(["tx", "zwave/r2", str(tmp_path/"x.cf32"), "--rate", "40k", "--continuous", "--random", "10"])
    with pytest.raises(ConfigError, match="fact is missing"): # (a stream whose definition does not say what it sends with no data)
        cli.main(["tx", "ccsds/tm_packets", str(tmp_path/"x.cf32"), "--rate", "1k", "--continuous", "--random", "10"])

def test_continuous_over_the_air_of_pysdrlib_sims(tmp_path):
    """The pump out of one simulated radio (a stream that never stops) into another through an air, both in real time: the
    receiver reads exactly the frames, and the radio never ran dry"""
    pytest.importorskip("pysdrlib.air")
    from pysdrlib.air import Air
    from pysdrlib.sim import Sim
    air = Air("rpps", directory=str(tmp_path))
    p = rp.profile.load("ax25/afsk1200", center=0, sps=10)
    frames = [ax25_frame(i, 0) for i in range(3)]
    def live():
        time.sleep(0.6)
        for f in frames:
            yield (f, None)
            time.sleep(0.4)
    enc = rp.profile.Encoder(p, rate=1200.0, continuous=True, kind="frame")
    sinks = {}
    def open_sink(Fs):
        sinks["s"] = rp.source.DeviceSink(Sim(transmit=True, air=air), cf=144.39e6, Fs=Fs)
        return sinks["s"]
    pump = rp.profile.ContinuousTx(enc, open_sink, live(), convert=lambda pkt, lt: (pkt, None))
    done = {}
    def go():
        done["stats"] = pump.run(2.0)
        sinks["s"].close()
    sender = threading.Thread(target=go)
    src = rp.source.Device(Sim(air=air, block_samples=1200), cf=144.39e6 + 1e3, Fs=24e3, sps=20)
    rx, got = rp.profile.load("ax25/afsk1200", center=-1e3, sps=20).rx(), 0
    sender.start()
    for block in src(2400):
        rx(block)
        got += len(block)
        if got > 24e3*2.6:
            break
    sender.join()
    stats = done["stats"]
    assert [bytes(m.payload) for m in rx.take_messages()] == frames
    assert stats["packets"] == 3 and stats["underruns"] == 0 and stats["idle"] > 0.7*stats["samples"]

def test_a_radio_that_cannot_count_what_it_holds_is_judged_by_the_clock():
    """pending() None: the pump still keeps only the target ahead, from the samples written against the time"""
    p = rp.profile.load("ax25/afsk1200", center=0, sps=5)
    enc = rp.profile.Encoder(p, rate=1200.0, continuous=True, kind="frame")
    log, t0 = [], {}
    class Blind:
        pending = staticmethod(lambda: None)
        def write(self, out):
            t0.setdefault("t", time.monotonic())
            log.append(sum(len(o) for o in log_w) + len(out) - (time.monotonic() - t0["t"])*6000.0)
            log_w.append(np.asarray(out.data))
        def close(self):
            pass
    log_w = []
    pump = rp.profile.ContinuousTx(enc, lambda Fs: Blind(), None)
    pump.run(0.5)
    # after the key-up (TXDELAY flags first) the queue stays near the target: not filled to a quarter second
    assert max(log[3:]) < (rp.profile.settings.continuous.AHEAD_S + 0.05)*6000 + 2300

def test_tx_continuous_from_an_interface_out_of_a_radio(monkeypatch, capsys):
    """rpps tx --from-tap with a profile that has an idle: no flag asked for, the radio opens once, the packets go into one
    stream, --report says how it goes"""
    import json

    from rpps import cli
    from rpps.cli import streams
    frames = [ax25_frame(i, 0) for i in range(3)]
    class Tap:
        def __init__(self, name, mode="tun", linktype=None):
            pass
        def packets(self, timeout=None):
            time.sleep(0.5)
            for f in frames + [b"\0"*3]:
                yield f
                time.sleep(0.3)
    opened, written = [], []
    class Radio(Sink):
        def __init__(self, device, cf=None, Fs=None, tx_gain=None, bursts=False, **kw):
            super().__init__(Fs)
            opened.append((device, cf, Fs, tx_gain, bursts))
        def write(self, out):
            super().write(out)
            written.append(np.asarray(out.data))
    monkeypatch.setattr(rp.source, "Tun", Tap)
    monkeypatch.setattr(rp.source, "DeviceSink", Radio)
    monkeypatch.setattr(streams, "_radio", lambda args: "fake")
    assert cli.main(["tx", "ax25/afsk1200", "--device", "sim", "--cf", "144.39M", "--gain", "0.1", "--rate", "1200",
                     "--param", "center=0", "--param", "sps=5", "--from-tap", "rpps0", "--raw-packets",
                     "--report", "--timeout", "0.5"]) == 0
    out = capsys.readouterr()
    said = [json.loads(line) for line in out.out.splitlines() if line.startswith("{")]
    assert said[0] == {"ready": True} and len(opened) == 1 and opened[0][4] is False # (a stream, not a burst a packet)
    assert (said[-1]["packets"], said[-1]["left"]) == (3, 1) and said[-1]["idle"] > said[-1]["samples"]/2
    assert "transmitting continuously" in out.err
    got = received(rp.profile.load("ax25/afsk1200", center=0, sps=5), np.concatenate(written), 6000.0, 5)
    assert [bytes(m.payload) for m in got] == frames


def test_tx_picks_burst_or_continuous_from_the_profile(monkeypatch, capsys):
    """An idle block in the profile: a stream that never stops; none (or --no-continuous): a burst a packet"""
    from rpps import cli
    from rpps.cli import streams
    class Tap:
        def __init__(self, name, mode="tun", linktype=None):
            pass
        def packets(self, timeout=None):
            yield ax25_frame(0, 0)
    opened = []
    class Radio:
        underruns = 0
        def __init__(self, device, cf=None, Fs=None, tx_gain=None, bursts=False, **kw):
            opened.append(bursts)
        def write(self, out):
            pass
        def close(self):
            pass
    monkeypatch.setattr(rp.source, "Tun", Tap)
    monkeypatch.setattr(rp.source, "DeviceSink", Radio)
    monkeypatch.setattr(streams, "_radio", lambda args: "fake")
    base = ["--device", "sim", "--cf", "144.39M", "--gain", "0.1", "--from-tap", "rpps0", "--raw-packets", "--timeout", "0.2"]
    ax = ["tx", "ax25/afsk1200", "--rate", "1200", "--param", "center=0", "--param", "sps=5", *base]
    assert cli.main(ax) == 0 and opened == [False]                       # (idle: one stream)
    assert cli.main([*ax, "--no-continuous"]) == 0 and opened == [False, True]   # (asked to key up for each)
    assert cli.main(["tx", "zwave/r2", "--rate", "40k", *base]) == 0 and opened[-1] is True   # (no idle: a burst a packet)
    assert rp.profile.load("ax25/afsk1200").continuous() and not rp.profile.load("zwave/r2").continuous()
    assert not rp.profile.load("ble/adv").continuous() # (it places bursts)

# ---- a branch transmitter that never stops: frames of a plan, its idle the filler between packets

def _frames(x):
    """The bytes of an uncoded branch's stream, a frame (a byte) each"""
    return np.packbits((np.asarray(x).real > 0.5).astype(np.uint8)).tolist()

def branch_profile(idle=True, plan=True):
    step = {"branch": "b", "frame": 8, "branches": {"a": [{"code": "uncoded", "id": "ua"}]}}
    if plan:
        step["tx"] = {"plan": {"rules": [{"branch": "a"}]}}
    return rp.profile.Profile("t", {"steps": [step], **({"idle": {"branches": {"a": {"unit": {"bits": 8, "head": "0xaa"}}}}}
                                                         if idle else {})})

def test_a_branch_profile_that_says_so_sends_idle_frames_and_packets_in_the_next_frame():
    enc = rp.profile.Encoder(branch_profile(), rate=1.0, continuous=True)
    out = [enc.fill(units=1) for _ in range(2)]
    for b in (0x12, 0x34): # (two packets: each takes the next frame that has room, not waiting for more)
        assert len(enc.bits(bytes([b]))) == 0
        out.append(enc.fill(units=1))
    out += [enc.fill(units=1), enc.flush()]
    assert _frames(np.concatenate([np.asarray(o.data) for o in out])) == [0xaa, 0xaa, 0x12, 0x34, 0xaa]

def test_the_mode_follows_the_structure_and_a_stream_needs_its_idle():
    assert branch_profile().stream() and branch_profile().continuous()
    assert branch_profile(idle=False).stream() and not branch_profile(idle=False).continuous()
    with pytest.raises(ConfigError, match="does not say what it sends with no data"):
        rp.profile.Encoder(branch_profile(idle=False), rate=1.0, continuous=True)
    assert not rp.profile.load("dvbsh/tdm").stream() # (its frames are given)
    assert rp.profile.load("gsm/tch_fs", slots="integer").stream()    # (counters), but its idle has no filler for the CCCH: see below

def test_a_branch_whose_frames_are_given_cannot_be_a_continuous_stream():
    assert not branch_profile(plan=False).stream()
    with pytest.raises(ConfigError, match="not those of a plan or counters"):
        rp.profile.Encoder(branch_profile(plan=False), rate=1.0, continuous=True)

def test_a_branch_the_idle_does_not_fill_is_said():
    """A branch that wants items and has no feed is named: gsm/tch_fs without its SACCH's"""
    p = rp.profile.load("gsm/tch_fs", timeslot=2, slots="integer")
    p.obj["idle"] = {"branches": {k: v for k, v in p.obj["idle"]["branches"].items() if k != "sacch"}}
    enc = rp.profile.Encoder(p, rate=1625e3/6, continuous=True)
    with pytest.raises(ConfigError, match="sacch.*no filler"): # (frames 0 to 11 come out; frame 12's SACCH has none)
        for _ in range(40):
            enc.fill(units=1)

def test_the_pump_sends_packets_into_a_branch_profile_s_frames():
    enc = rp.profile.Encoder(branch_profile(), rate=1.0, continuous=True)
    out = []
    pump = rp.profile.ContinuousTx(enc, lambda Fs: types.SimpleNamespace(write=lambda o: out.append(np.asarray(o.data)),
                                                                           close=lambda: None),
                                   iter([(bytes([v]), None) for v in (1, 2, 3)]), lossless=True,
                                   convert=lambda pkt, lt: (pkt, None))
    stats = pump.run()
    got = _frames(np.concatenate(out))
    assert [v for v in got if v != 0xaa] == [1, 2, 3] and stats["packets"] == 3 and stats["left"] == 0

# ---- a carrier for idle

def carrier_profile():
    p = rp.profile.load("ax25/afsk1200", center=0, sps=40)
    p.obj["idle"] = {"carrier": True}
    return p

def test_a_carrier_idle_is_the_bare_carrier_between_transmissions_the_receiver_reads():
    p = carrier_profile()
    assert p.continuous() and p.stream()
    enc = rp.profile.Encoder(p, rate=1200.0, continuous=True, kind="frame")
    frames = [ax25_frame(i, 3*i) for i in range(3)]
    out, marks = [enc.fill(seconds=0.05)], []
    for f in frames:
        marks.append(sum(len(o) for o in out))
        out += [enc.bits(f), enc.fill(seconds=0.05)]
    out.append(enc.flush())
    x = np.concatenate([np.asarray(o.data) for o in out]).astype(np.complex64)
    first = np.asarray(out[0].data)
    assert np.allclose(np.abs(first), np.abs(first[0])) and abs(first[0]) > 0.1 # (nothing modulates it)
    gap = np.asarray(out[2].data) # (between the first and second frames: the phase it ended on, the level it was found at)
    assert np.allclose(np.abs(gap), np.abs(first[0]), rtol=0.05) and np.allclose(gap, gap[0])
    assert np.isclose(abs(gap[0]), abs(first[0]), rtol=0.05)
    got = received(p, x, 48000.0, 40)
    assert [bytes(m.payload) for m in got] == frames and all(m.crc_ok for m in got)
    assert len(out[0]) == int(round(enc.units(0.05)*rp.profile.settings.continuous.CHUNK_S*48000))

def test_a_carrier_idle_takes_nothing_else():
    p = rp.profile.load("ax25/afsk1200", center=0, sps=40)
    p.obj["idle"] = {"carrier": True, "unit": {"bits": 8}}
    with pytest.raises(ConfigError, match="carrier"):
        p.tx(continuous=True)

def test_tx_refuses_a_stream_packet_source_whose_idle_is_missing(tmp_path):
    from rpps import cli
    pcap = tmp_path/"a.pcap"
    pcap.write_bytes(b"")
    with pytest.raises(SystemExit, match="fact is missing"):
        cli.main(["tx", "ccsds/tm_packets", str(tmp_path/"x.cf32"), "--rate", "1k", "--from-pcap", str(pcap)])
    try: # (--no-continuous is the explicit choice: past the refusal, whatever an empty capture then gives)
        cli.main(["tx", "ccsds/tm_packets", str(tmp_path/"x.cf32"), "--rate", "1k", "--from-pcap", str(pcap), "--no-continuous"])
    except Exception as e:
        assert "fact is missing" not in str(e)

def test_check_loopback_sends_the_frames_as_one_stream_that_never_stops():
    for name in ("ax25/afsk1200", "ax25/g3ruh9600"):
        r = rp.profile.check(name, loopback=True)
        assert not r.errors, r.errors

def test_gsm_traffic_channel_stream_is_read_whole_with_its_fillers():
    """gsm/tch_fs sends speech frames into a stream whose idle gives every branch a filler (speech zeros, the CCCH fill frame of TS
    44.006 8.4.2.3, the SACCH's L1 header and fill frame): the receiver reads the speech frames sent, in order, and the
    SACCH filler as the fill frame"""
    p = rp.profile.load("gsm/tch_fs", timeslot=2, slots="integer")
    rate = 1625e3/6
    enc = rp.profile.Encoder(p, rate=rate, continuous=True, kind="speech")
    rng = np.random.default_rng(1)
    sent = [rng.integers(0, 2, 260).astype(bool) for _ in range(6)]
    out = [enc.fill(units=1) for _ in range(60)]
    for d in sent:
        enc.bits(d[50:], {"class1a": int("".join(map(str, d[:50].astype(int))), 2)})
        out += [enc.fill(units=1) for _ in range(30)]
    out.append(enc.flush())
    x = np.concatenate([np.asarray(o.data) for o in out]).astype(np.complex64)
    rx = p.rx()
    rx(rp.Data(x, Fs=enc.Fs, sps=int(round(enc.Fs/rate)), flush=True))
    msgs = rx.take_messages()
    got = [(m.fields["class1a"], np.unpackbits(np.frombuffer(bytes(m.payload), np.uint8))[:210].astype(bool))
           for m in msgs if m.kind == "speech" and m.crc_ok]
    want = [(int("".join(map(str, d[:50].astype(int))), 2), d[50:]) for d in sent]
    real = [g for g in got if g[0] or g[1].any()] # (the rest is the filler's zeros, class1a 0)
    assert len(real) == 6 and all(a[0] == b[0] and np.array_equal(a[1], b[1]) for a, b in zip(real, want))
    fill = bytes([0x00, 0x7F, 0x03, 0x03, 0x01]) + b"\x2b"*18
    assert [bytes(m.payload) for m in msgs if m.kind == "sacch" and m.crc_ok] == [fill]*2
