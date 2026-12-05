"""Many signals of one stream, each a process of its own (rp.profile.Receiver), and `rpps rx signals.json`"""
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest

import rpps as rp
from rpps.cli import main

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
    clock = iter(range(0, 10**6, 2)) # (a second and more between any two looks)
    monkeypatch.setattr(time, "monotonic", lambda: float(next(clock)))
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
