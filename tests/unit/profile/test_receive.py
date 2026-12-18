"""Many signals of one stream, each a process of its own (rp.profile.Receiver), and `rpps rx signals.json`"""
import itertools
import json
import os
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import rpps as rp
from rpps.cli import main
from rpps.profile import settings, shared

Fs, OFFSETS, BLOCK = 8e6, (-2e6, 2e6), 65536

@pytest.fixture(scope="module")
def two():
    """Two CCSDS signals of different data side by side: (samples, their data bits)"""
    p = rp.profile.load("ccsds/tm_rs", depth=2, sps=8) # 1 MBd at 8 MS/s
    sent, x = [], 0
    for k, f in enumerate(OFFSETS):
        bits = np.random.default_rng(k).integers(0, 2, 8*223*2*12).astype(bool)
        w = p.tx()(rp.Data(bits, Fs=1e6, sps=1, flush=True))
        sent.append(bits)
        x = x + np.asarray(w.data, np.complex64)*np.exp(2j*np.pi*f/Fs*np.arange(len(w))).astype(np.complex64)
    r = np.random.default_rng(9)
    x = x + 0.02*(r.standard_normal(len(x)) + 1j*r.standard_normal(len(x)))
    return x.astype(np.complex64), sent

def demod(offset):
    return {"profile": "ccsds/tm_rs", "params": {"depth": 2}, "offset": offset, "baud": 1e6}

def messages(folder):
    return [json.loads(line) for line in (folder/"messages.jsonl").read_text().splitlines()]

def alone(x, offset):
    """What one Decoder makes of them"""
    d = rp.profile.Decoder.from_demod(demod(offset), Fs)
    out = []
    for i in range(0, len(x), BLOCK):
        out += d.feed(x[i:i + BLOCK])
    return [m.payload.hex() for m in out + d.close()]

def test_no_more_processes_than_memory_holds(monkeypatch):
    each = rp.profile.settings.receive.PROCESS_BYTES
    monkeypatch.setenv("RPPS_MAX_MEMORY", str(2*each))
    with rp.profile.Receiver(Fs) as rx:
        rx.add(1, demod(OFFSETS[0]))
        assert rx.holds(demod(OFFSETS[1]))
        rx.add(2, demod(OFFSETS[1]))
        assert not rx.holds(demod(0.0))
        with pytest.raises(rp.errors.OutOfMemory, match="no more than the 2"):
            rx.add(3, demod(0.0))
        assert 3 not in rx and 3 not in rx.status
        rx.remove(1)
        rx.add(3, demod(0.0))
    monkeypatch.setenv("RPPS_MAX_MEMORY", "1")
    with rp.profile.Receiver(Fs) as rx:
        rx.add(1, demod(OFFSETS[0])) # (one always is)
        assert not rx.holds(demod(OFFSETS[1]))

def test_each_signal_as_its_own_decoder_gives(two, tmp_path):
    x, sent = two
    with rp.profile.Receiver(Fs, cf=1e9, out=tmp_path, packets=True) as rx:
        for key, f in enumerate(OFFSETS, 1):
            rx.add(key, demod(f))
        packets = []
        for i in range(0, len(x), BLOCK):
            packets += rx.feed(x[i:i + BLOCK])
        packets += rx.close()
    for key, f in enumerate(OFFSETS, 1):
        st = rx.status[key]
        assert st["state"] == "done" and st["messages"] >= 10 and st["failed"] == 0 and st["dropped"] == 0
        folder = tmp_path/f"{key}_{(1e9 + f)/1e6:+.4f}MHz_ccsds-tm_rs"
        assert str(folder) == st["folder"]
        assert [m["payload"] for m in messages(folder)] == alone(x, f)
        got = np.unpackbits(np.fromfile(folder/"bits.bin", np.uint8)).astype(bool)
        n = min(len(got), 20000)
        assert len(got) >= st["bits"] and np.packbits(got[:n]).tobytes() in np.packbits(sent[key - 1]).tobytes()
        assert sum(len(some) for k, some in packets if k == key) == st["messages"]

def test_signals_come_and_go_and_one_that_fails_is_alone(two, tmp_path):
    x, _ = two
    blocks = [x[i:i + BLOCK] for i in range(0, len(x), BLOCK)]
    with rp.profile.Receiver(Fs, out=tmp_path) as rx:
        rx.add(1, demod(OFFSETS[0]))
        rx.add(3, {"profile": "dvbs/qpsk", "offset": 0.0, "baud": 20e6}) # more than the samples hold
        for i, block in enumerate(blocks):
            if i == 3:
                rx.add(2, demod(OFFSETS[1]))
            if i == len(blocks) - 3:
                rx.remove(1)
                assert 1 not in rx and rx.status[1]["state"] == "done"
            rx.feed(block)
    assert rx.status[3]["state"] == "failed" and "MHz" in rx.status[3]["why"] and 3 not in rx
    assert rx.status[2]["from"] == 3*BLOCK and rx.status[2]["messages"] > 0
    assert rx.status[1]["messages"] > 0
    first = messages(next(tmp_path.glob("2_*")))
    assert min(m["sample"] for m in first) >= 3*BLOCK # (placed in the stream fed)

@pytest.mark.skipif(os.name == "nt", reason="SIGINT to one process")
def test_ctrl_c_is_the_parents(two, tmp_path):
    x, _ = two
    with rp.profile.Receiver(Fs, out=tmp_path) as rx:
        rx.add(1, demod(OFFSETS[0]))
        for i in range(0, len(x), BLOCK):
            rx.feed(x[i:i + BLOCK])
        log = Path(rx.status[1]["folder"])/"messages.jsonl"
        while not (log.exists() and log.stat().st_size): # (running: it has written)
            assert rx._signals[1][0].is_alive()
            rx.poll()
            time.sleep(0.05)
        os.kill(rx._signals[1][0].pid, signal.SIGINT)
        time.sleep(0.2)
    assert rx.status[1]["state"] == "done" and rx.status[1]["messages"] > 0

def test_rx_of_a_signals_file(two, tmp_path, capsys):
    x, _ = two
    x.tofile(tmp_path/"cap.cf32")
    rp.analysis.SignalFile({"file": "cap.cf32", "Fs": Fs, "cf": 1e9}, [
        {"id": 1, "offset": OFFSETS[0], "width": 1.3e6, "demod": demod(OFFSETS[0])},
        {"id": 2, "offset": OFFSETS[1], "width": 1.3e6, "demod": demod(OFFSETS[1]), "skip": True},
        {"id": 3, "offset": 0.0, "width": 1e4, "demod": {"profile": None, "solved": False}}]).save(tmp_path/"s.json")
    out = tmp_path/"out"
    assert main(["rx", str(tmp_path/"s.json"), "--out", str(out), "--pcap", str(tmp_path/"a.pcapng")]) == 0
    said = capsys.readouterr().err
    assert "3: no profile" in said and "real time" in said
    assert [p.name for p in out.iterdir() if p.is_dir()] == ["1_+998.0000MHz_ccsds-tm_rs"]
    events = [json.loads(line) for line in (out/"status.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events if e["event"] != "status"] == ["added", "no profile", "end"]
    assert b"1 998.0000 MHz ccsds/tm_rs" in (tmp_path/"a.pcapng").read_bytes()
    assert main(["rx", str(tmp_path/"s.json")]) == 1 # (nothing to write)

def test_rx_says_what_waits_for_memory(two, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("RPPS_MAX_MEMORY", "1")
    x, _ = two
    x.tofile(tmp_path/"cap.cf32")
    rp.analysis.SignalFile({"file": "cap.cf32", "Fs": Fs}, [
        {"id": k, "offset": f, "width": 1.3e6, "demod": demod(f)} for k, f in enumerate(OFFSETS, 1)]).save(tmp_path/"s.json")
    assert main(["rx", str(tmp_path/"s.json"), "--out", str(tmp_path/"out")]) == 0
    said = capsys.readouterr().err
    assert "2: waiting, the memory free holds no more" in said and "reading the capture again" in said
    assert said.index("+ 1 ") < said.index("reading") < said.index("+ 2 ")
    for folder in (tmp_path/"out").glob("?_*"): # (each from the capture's start)
        assert min(m["sample"] for m in messages(folder)) < 0.2*len(x) and (folder/"bits.bin").stat().st_size

def test_rx_stops_the_least_when_memory_is_nearly_gone(two, tmp_path, capsys, monkeypatch):
    x, _ = two
    x.tofile(tmp_path/"cap.cf32")
    rp.analysis.SignalFile({"file": "cap.cf32", "Fs": Fs}, [
        {"id": k, "offset": f, "width": 1.3e6, "demod": demod(f), "priority": k} for k, f in enumerate(OFFSETS, 1)]
    ).save(tmp_path/"s.json")
    told = iter([True]) # (once)
    monkeypatch.setattr(rp.profile.Receiver, "short", lambda self: len(self) > 1 and next(told, False))
    clock = itertools.count(0, 2) # (a second and more between any two looks; never runs out, however often a slow machine's threads look)
    monkeypatch.setattr(rp.cli.streams, "time", SimpleNamespace( # (rx's clock only: every wait reads time.monotonic)
        monotonic=lambda: float(next(clock)), perf_counter=time.perf_counter))
    assert main(["rx", str(tmp_path/"s.json"), "--out", str(tmp_path/"out")]) == 0
    said = capsys.readouterr().err
    assert "- 1 " in said and "1: waiting" in said

def test_rx_follows_the_file_as_it_changes(two, tmp_path, monkeypatch):
    x, _ = two
    x.tofile(tmp_path/"cap.cf32")
    f = rp.analysis.SignalFile({"file": "cap.cf32", "Fs": Fs}, [
        {"id": k, "offset": o, "width": 1.3e6, "demod": demod(o)} for k, o in enumerate(OFFSETS, 1)])
    f.signals[1]["skip"] = True
    f.save(tmp_path/"s.json")
    feed, n = rp.profile.Receiver.feed, [0]
    def edit(self, samples, start=None): # after 3 blocks the second signal is wanted, after 6 the first is not
        n[0] += 1
        if n[0] in (3, 6):
            f.signals[1].pop("skip", None)
            f.signals[0]["skip"] = n[0] == 6
            f.save()
        return feed(self, samples, start)
    monkeypatch.setattr(rp.profile.Receiver, "feed", edit)
    assert main(["rx", str(tmp_path/"s.json"), "--out", str(tmp_path/"out"), "--block", str(BLOCK)]) == 0
    events = [json.loads(line) for line in (tmp_path/"out"/"status.jsonl").read_text().splitlines()]
    assert [(e["event"], e["id"]) for e in events if e["event"] != "status"] == \
        [("added", 1), ("added", 2), ("removed", 1), ("end", 2)]
    assert events[1]["from"] == 3*BLOCK

def test_blocks_are_placed_where_the_caller_says(two, tmp_path):
    """`feed(start=)`, as a source's `meta.pos` gives it: samples a radio lost are a gap, not a splice"""
    x, _ = two
    far = 10**8
    with rp.profile.Receiver(Fs, out=tmp_path) as rx:
        rx.add(1, demod(OFFSETS[0]))
        for i in range(0, len(x), BLOCK):
            rx.feed(x[i:i + BLOCK], start=far + i)
        assert rx.position == far + len(x)
    assert min(m["sample"] for m in messages(next(tmp_path.glob("1_*")))) >= far

@pytest.mark.parametrize("n", [0, 1, 5, 1 << 17, (3 << 17) + 7])
def test_an_array_sent_in_pieces_arrives_as_the_array(n):
    import pickle

    from rpps.profile.ring import InPieces
    x = np.arange(n, dtype=np.complex64)
    y = pickle.loads(pickle.dumps(InPieces(x)))
    assert y.dtype == x.dtype and np.array_equal(x, y)

# ---- a wideband stream's channels cut out once (rpps.profile.shared)

@pytest.fixture
def low(monkeypatch):
    """The bank for the tests' 8 MS/s: short blocks"""
    monkeypatch.setattr(settings.receive, "BLOCK", 0.002)

def tones(n):
    return np.exp(2j*np.pi*(1.01e6/Fs)*np.arange(n)).astype(np.complex64)

def cut_at(offset, width=200e3):
    b = shared.bank(Fs)
    return shared.Cut(offset, width, b.M, b.span(offset, width))

def joined(parts):
    """[(index, samples)] -> (first index, samples), each following the last"""
    at, out = parts[0][0], []
    for i, y in parts:
        assert i == at + sum(len(a) for a in out)
        out.append(y)
    return at, np.concatenate(out)

def test_a_channel_added_late_continues_from_its_backlog(low):
    x = tones(200_000)
    c = cut_at(1e6)
    whole, own = shared.Shared(Fs), shared.Receiving(Fs, c)
    whole.add(1, c)
    parts = [whole.feed(x[i:i + 7000], i) for i in range(0, len(x), 7000)] + [whole.flush()]
    first, want = joined([y for p in parts if 1 in p for y in [own(*p[1])] if len(y[1])])
    assert first == 0 and len(want) >= -(-len(x)//c.D)

    late, own, join = shared.Shared(Fs), shared.Receiving(Fs, c), 15*7000
    late.add(0, cut_at(-1e6))
    for i in range(0, join, 7000):
        late.feed(x[i:i + 7000], i)
    start = 33_333
    parts = [own(*late.add(1, c, x[start:join], start)[1])]
    parts += [own(*p[1]) for i in range(join, len(x), 7000) if 1 in (p := late.feed(x[i:i + 7000], i))]
    parts.append(own(*late.remove(1)))
    first, got = joined([p for p in parts if len(p[1])])
    assert start//c.D - 100 <= first <= start//c.D
    skip = 2000 # (the filter's start)
    last = len(x)//c.D - 100 # (and its end)
    np.testing.assert_allclose(got[skip:last - first], want[first + skip:last], atol=2e-3)

def test_a_bank_started_late_is_made_of_the_samples_before_it(low):
    """A first signal added into a running stream: its backlog and the bank's frames join with nothing missing"""
    x = tones(120_000)
    c, join, start = cut_at(1e6), 70_003, 20_001
    b, own = shared.Shared(Fs), shared.Receiving(Fs, c)
    b._start(join, x[:join])
    parts = [own(*b.add(1, c, x[start:join], start)[1])]
    parts += [own(*p[1]) for i in range(join, len(x), 7000) if 1 in (p := b.feed(x[i:i + 7000], i))]
    parts.append(own(*b.remove(1)))
    first, got = joined([p for p in parts if len(p[1])])
    own = shared.Receiving(Fs, c)
    whole = shared.Shared(Fs)
    whole.add(1, c)
    _, want = joined([p for p in (own(*whole.feed(x, 0)[1]), own(*whole.remove(1))) if len(p[1])])
    keep = slice(2000, len(x)//c.D - first - 100) # (the filter's start and end)
    np.testing.assert_allclose(got[keep], want[first:][keep], atol=2e-3)

def test_the_bank_in_its_thread_gives_what_the_bank_gives_a_gap_and_a_removal_included(low):
    x = tones(200_000)
    cs = {1: cut_at(1e6), 2: cut_at(-1e6)}
    plain, threaded = shared.Shared(Fs), shared.Banked(Fs)
    for b in (plain, threaded):
        for k, c in cs.items():
            b.add(k, c)
    got = {id(b): {1: [], 2: []} for b in (plain, threaded)}

    def take(b, items):
        for key, (at, y) in items:
            got[id(b)][key].append((at, y))
    for i in range(0, 100_000, 7000):
        take(plain, plain.feed(x[i:i + 7000], i).items())
        take(threaded, threaded.feed(x[i:i + 7000], i)[0])
    tail = [(1, plain.remove(1))], [(1, item) for item in threaded.remove(1)]
    take(plain, tail[0])
    take(threaded, tail[1])
    for i in range(100_000, 200_000, 7000): # (a gap before the first: the bank starts over)
        take(plain, plain.feed(x[i:i + 7000], i + 70_000).items())
        take(threaded, threaded.feed(x[i:i + 7000], i + 70_000)[0])
    take(plain, plain.flush().items())
    take(threaded, threaded.flush())
    threaded.close()
    for key in (1, 2):
        want, have = got[id(plain)][key], got[id(threaded)][key]
        assert [a for a, _ in joined_runs(want)] == [a for a, _ in joined_runs(have)]
        for (_, w), (_, h) in zip(joined_runs(want), joined_runs(have)):
            np.testing.assert_array_equal(w, h)

def joined_runs(parts):
    """[(frame, Y)] with the runs that follow each other joined"""
    out = []
    for at, y in parts:
        if len(y):
            if out and out[-1][0] + len(out[-1][1]) == at:
                out[-1] = (out[-1][0], np.concatenate((out[-1][1], y)))
            else:
                out.append((at, y))
    return out

def test_signals_through_the_bank_as_their_own_decoders_give(two, low, tmp_path): 
    x, _ = two
    with rp.profile.Receiver(Fs, out=tmp_path) as rx:
        for key, f in enumerate(OFFSETS, 1):
            rx.add(key, demod(f))
            assert rx.status[key]["decimated"] >= 1
        for i in range(0, len(x), BLOCK):
            rx.feed(x[i:i + BLOCK])
        rx.close()
    for key, f in enumerate(OFFSETS, 1):
        st = rx.status[key]
        assert st["state"] == "done" and st["failed"] == 0 and st["dropped"] == 0
        got = messages(tmp_path/f"{key}_{f/1e6:+.4f}MHz_ccsds-tm_rs")
        assert [m["payload"] for m in got] == alone(x, f)

def test_what_the_bank_serves():
    assert shared.cut(demod(0.0) | {"baud": 4e6}, 8e6) is None      # too wide for the stream
    assert shared.cut({"profile": "ccsds/tm_rs"}, 100e6) is None    # no rate
    assert shared.cut(demod(0.0), 100e6).D >= 8
    narrow = shared.cut(demod(980e3) | {"baud": 1e3}, 100e6)         # (a channel of the bank, however narrow)
    assert narrow.span.count == 1 and narrow.M == 2048

def test_a_gap_starts_the_bank_over_and_a_removed_signal_leaves_the_others(two, low, tmp_path): 
    x, _ = two
    with rp.profile.Receiver(Fs, out=tmp_path) as rx:
        for key, f in enumerate(OFFSETS, 1):
            rx.add(key, demod(f))
        half = len(x)//2//BLOCK*BLOCK
        for i in range(0, half, BLOCK):
            rx.feed(x[i:i + BLOCK])
        rx.remove(2)
        for i in range(half, len(x), BLOCK): # (a gap of a second of stream)
            rx.feed(x[i:i + BLOCK], start=i + int(Fs))
        rx.close()
    one = messages(tmp_path/f"1_{OFFSETS[0]/1e6:+.4f}MHz_ccsds-tm_rs")
    two_ = messages(tmp_path/f"2_{OFFSETS[1]/1e6:+.4f}MHz_ccsds-tm_rs")
    assert rx.status[1]["state"] == rx.status[2]["state"] == "done"
    assert two_ and max(m["sample"] for m in two_) < half
    assert any(m["sample"] > int(Fs) + half and m["crc_ok"] is not False for m in one)

def test_nothing_is_kept_of_a_process_that_has_ended():
    before = set(threading.enumerate())
    with rp.profile.Receiver(Fs) as rx:
        for key in range(3):
            rx.add(key, demod(0.0))
            rx.feed(np.zeros(BLOCK, np.complex64))
            rx.remove(key)
        assert not rx._read_by and rx.status[2]["state"] == "done"
        assert sum(t.name == "rpps-bank" for t in set(threading.enumerate()) - before) == 1 # (not one a signal)

def test_how_far_behind_a_process_may_be_is_a_length_of_stream_not_a_count_of_blocks():
    rx, s = rp.profile.Receiver(32e6, drop=True), settings.receive
    for size in (s.SLOT, 638976, 1 << 22):
        n = rx._blocks(size)
        assert n*size <= max(s.LIVE_SECONDS*32e6, s.QUEUE*size) and 8*n*size <= max(s.RING_BYTES, 8*s.QUEUE*size)
    assert rp.profile.Receiver(32e6)._blocks(638976) == s.QUEUE
    rx.close()

def test_a_search_leaves_out_a_profile_whose_band_the_carrier_is_outside(monkeypatch):
    assert rp.profile.fits("dme/pair", cf=1000e6) is None and rp.profile.fits("dme/pair") is None
    assert "960-1215 MHz" in rp.profile.fits("dme/pair", cf=2418e6)
    names = lambda cf: {n for n, _ in rp.profile.candidates(["dme/pair", "ble/adv"], measured={"cf": cf})}
    assert names(2402e6) == {"ble/adv"} and names(1000e6) == {"dme/pair"} and names(0.0) == {"dme/pair", "ble/adv"}
    monkeypatch.setattr(settings.catalogue, "BANDS", False)
    assert names(2402e6) == {"dme/pair", "ble/adv"}

def test_the_fixed_channels_a_capture_holds():
    got = rp.profile.channels(2414e6, 32e6, ["ble/adv", "adsb/mode_s", "dme/pair"])
    assert got == [("ble/adv", -12e6, 2e6), ("ble/adv", 12e6, 2e6)]
    assert rp.profile.channels(0.0, 32e6) == [] and rp.profile.channels(2402e6, 1e6, ["ble/adv"]) == []
