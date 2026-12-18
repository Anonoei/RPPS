"""A stream followed: signals that come, change and go (rp.analysis.Monitor, `rpps monitor`)"""
import json
import time
from concurrent.futures import Future

import numpy as np
import pytest

import rpps as rp
from rpps.analysis.monitor.channels import narrow
from rpps.analysis.monitor.monitor import _skirt
from rpps.analysis.monitor.pace import Pace
from rpps.cli import main

Fs, A, B = 8e6, -2e6, 2e6

@pytest.fixture(autouse=True)
def room(monkeypatch):
    """A receiver waits where the machine's free memory holds no more: these tests are not of that (those that are set a limit)"""
    monkeypatch.setenv("RPPS_MAX_MEMORY", "0")

def burst(name, seconds, seed):
    """`seconds` of a 1 MBd signal at unit power, 8 samples a symbol"""
    r = np.random.default_rng(seed)
    p = rp.profile.load(name, sps=8, **({"depth": 2} if name == "ccsds/tm_rs" else {}))
    if name == "ccsds/tm_rs":
        bits = r.integers(0, 2, 8*223*2*(int(seconds*1e6/4080) + 3)).astype(bool)
    else:
        pk = r.integers(0, 256, (int(seconds*1e6*2/1632) + 2, 188)).astype(np.uint8)
        pk[:, 0] = 0x47
        bits = np.unpackbits(pk.ravel()).astype(bool)
    x = np.asarray(p.tx()(rp.Data(bits, Fs=1e6, sps=1, flush=True)).data, np.complex64)[:int(seconds*Fs)]
    assert len(x) == int(seconds*Fs)
    return x/np.sqrt(np.mean(np.abs(x)**2))

def capture(seconds, parts):
    """Noise with the (signal, offset, start [s]) parts on it"""
    r = np.random.default_rng(2)
    n = int(seconds*Fs)
    y = (0.05*(r.standard_normal(n) + 1j*r.standard_normal(n))).astype(np.complex64)
    for x, f, t0 in parts:
        a = int(t0*Fs)
        y[a:a + len(x)] += x*np.exp(2j*np.pi*f/Fs*np.arange(a, a + len(x))).astype(np.complex64)
    return y

def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def follow(y, out, answers=None, **kw):
    """The monitor over y; `answers`: the demod every identify call is answered with (no process pool: for a test of
    what is not identification, which costs the most of a run)"""
    events = []
    mon = rp.analysis.Monitor(Fs, out, capture=0.3, jobs=1, report=lambda e, k, i: events.append((e, k, i)), **kw)
    if answers is not None:
        mon.identifier.pool.shutdown()
        mon.identifier.pool = _Answers(answers)
    for i in range(0, len(y), 65536):
        mon.feed(y[i:i + 65536])
    mon.close()
    return mon, events

def received(mon, events, offset, times=None):
    """(id, profile) of each time a receiver started on a signal at `offset`, in order (times: how many, or it says what
    the monitor reported)"""
    near = lambda k: abs(float(mon.names[k].split()[1])*1e6 - offset) < 5e4
    got = [(k, i["profile"]) for e, k, i in events if e == "receiving" and near(k)]
    if times is not None:
        said = [(e, k, i.get("profile"), i.get("known"), i.get("why")) for e, k, i in events]
        seen = [(x["id"], round(x["offset"]), x.get("demod") and x["demod"].get("profile")) for x in mon.file.signals]
        assert len(got) == times, f"{len(got)} receivers started, not {times}; signals {seen}; reported {said}; status {mon.status}"
    return got

def test_signals_that_come_go_and_return(tmp_path):
    a = burst("ccsds/tm_rs", 0.8, 0)
    y = capture(3.0, [(a, A, 0.0), (a, A, 2.2), (burst("ccsds/tm_rs", 2.0, 1), B, 1.0)])
    mon, events = follow(y, tmp_path, hold=0.5)
    (first, name), (again, _) = received(mon, events, A, times=2)
    assert name == "ccsds/tm_rs" and again == first
    assert [k for e, k, _ in events if e == "identified" and k == first] == [first] # (not identified a second time)
    assert ("gone", first) in [(e, k) for e, k, _ in events]
    (second, _), = received(mon, events, B, times=1)
    folder = next(tmp_path.glob(f"{second}_*"))
    got = lines(folder/"messages.jsonl")
    assert len(got) > 300 and all(m["crc_ok"] is not False for m in got) # (243 a second)
    assert min(m["sample"] for m in got) < 1.1*Fs # (from where it appeared, not from when it was identified)
    t = np.array([m["sample"] for m in lines(next(tmp_path.glob(f"{first}_*"))/"messages.jsonl")])/Fs
    assert (t < 0.8).sum() > 100 and (t > 2.2).sum() > 100 # both times, in one file
    f = rp.analysis.SignalFile.load(tmp_path/"signals.json")
    assert f.demod(next(s for s in f.signals if s["id"] == second))["profile"] == "ccsds/tm_rs"
    counted = {s["id"]: s["received"]["messages"] for s in f.signals if "received" in s}
    assert counted[second] == len(got) and counted[first] == len(t) # (both of the first's receivers)

def test_a_band_keeps_the_signals_centred_in_it(tmp_path):
    y = capture(2.0, [(burst("ccsds/tm_rs", 2.0, 0), A, 0.0), (burst("ccsds/tm_rs", 2.0, 1), B, 0.0)])
    both, _ = follow(y, tmp_path/"both", answers=NOT_FOUND)
    only, events = follow(y, tmp_path/"only", answers=NOT_FOUND, band=(0.0, 3e6)) # (from the center: B's, not A's)
    assert {round(s["offset"], -5) for s in both.file.signals} >= {A, B}
    assert [round(s["offset"], -5) for s in only.file.signals] == [B] and {k for e, k, _ in events if e == "appeared"} == {only.file.signals[0]["id"]}
    with pytest.raises(ValueError):
        rp.analysis.Monitor(Fs, tmp_path/"x", band=(3e6, 0.0))

def test_a_profile_received_is_tried_on_a_new_signal(tmp_path):
    a = burst("ccsds/tm_rs", 2.5, 0)
    y = capture(2.5, [(a, A, 0.0), (burst("ccsds/tm_rs", 1.5, 1), B, 1.0)])
    mon, events = follow(y, tmp_path, identify={"blind": False})
    (second, name), = received(mon, events, B, times=1)
    assert name == "ccsds/tm_rs"
    assert [i.get("known") for e, k, i in events if e == "identified" and k == second] == [True]

@pytest.mark.kernels
def test_the_higher_priority_is_the_one_received(tmp_path):
    a = burst("ccsds/tm_rs", 2.0, 0)
    y = capture(2.0, [(a, A, 0.0), (burst("ccsds/tm_rs", 2.0, 1), B, 0.0)])
    for first, offset in ((A, A), (B, B)):
        out = tmp_path/str(int(first))
        out.mkdir()
        rp.analysis.SignalFile({"file": "stream", "Fs": Fs}, [
            {"id": k + 1, "offset": f, "width": 1.35e6, "priority": int(f == first)} for k, f in enumerate((A, B))]
        ).save(out/"signals.json")
        mon, events = follow(y, out, max_signals=1)
        assert received(mon, events, offset)
        assert {i.get("why") for e, _, i in events if e in ("waiting", "pruned")} == {"1 received already"}
        assert [k for e, k, _ in events if e == "receiving"][-1] == (1 if first == A else 2)

def test_memory_nearly_gone_prunes_at_once():
    from rpps.analysis.monitor.pace import Pace
    pace, s = Pace(), rp.analysis.settings.monitor
    three = {1: 0, 2: 0, 3: 0}
    pace.check(0.0, three, short=lambda: True) # (the first look: only a mark)
    pace.check(s.PACE, three, short=lambda: True)
    assert pace.cap == 2 and pace.memory
    pace.check(2*s.PACE, {1: 0}, short=lambda: True)
    assert pace.cap == 2 # (the last one stays)
    assert pace.check(2*s.PACE + s.RESUME, {1: 0, 2: 0}, short=lambda: False) and pace.cap == 3

def test_the_backlog_of_a_stream_with_gaps():
    """Positions are the stream's: a short gap is zeros, a long one (or a step back) drops what was held"""
    from rpps.analysis.monitor.backlog import Backlog
    b, one = Backlog(100, fill=5), np.ones(10, np.complex64)
    b.add(one)
    b.add(one, 13)
    assert np.array_equal(b.since(0), np.r_[one, np.zeros(3), one])
    assert len(b.since(13)) == 10
    b.add(one, 100)
    assert len(b.since(0)) == 10 and len(b.since(105)) == 5
    b.add(one, 40)
    assert len(b.since(0)) == 10 and len(b.since(45)) == 5

def test_a_host_that_falls_behind_receives_fewer():
    s, now, pace = rp.analysis.settings.monitor, [0.0], Pace()
    dropped = {1: 0, 2: 0, 3: 0}

    def check(more=0.0):
        now[0] += s.PACE
        dropped[1] += more # [s of the stream]
        pace.check(now[0], dict(dropped))
        return pace.cap

    lots, little = 0.5*s.PACE, 0.5*s.LOSS*s.PACE
    def behind(times):
        return [check(lots) for _ in range(times)][-1]

    assert check() is None and check() is None
    assert behind(s.BEHIND - 1) is None and check() is None            # (a stall is not falling behind)
    assert [check(little) for _ in range(4*s.BEHIND)][-1] is None      # (nor is losing a little all along)
    assert behind(s.BEHIND) == 2                                       # losing much of it, check after check
    del dropped[3]
    assert behind(s.BEHIND - 1) == 2
    assert check(lots) == 1 and pace.losing == 1                       # (the one that goes)
    del dropped[2]
    assert behind(2*s.BEHIND) == 1                                     # (the last one stays)
    for _ in range(int(s.RESUME/s.PACE)):
        check()
    assert pace.cap == 2 and pace.losing is None                       # let back
    dropped[2] = 0
    assert behind(s.BEHIND) == 1 and pace._resume == 2*s.RESUME        # too soon: longer next time

def test_a_skirt_is_not_a_signal_of_its_own():
    from types import SimpleNamespace as Box
    carrier = Box(mid=1e5, width=10e3)
    assert _skirt(Box(mid=1e5 + 600, width=25e3), carrier)
    assert not _skirt(Box(mid=1e5 + 5e3, width=25e3), carrier) # (off its center)
    assert not _skirt(Box(mid=1e5, width=60e3), carrier)       # (much wider: a signal under it)
    assert not _skirt(carrier, carrier)

@pytest.mark.kernels
def test_a_signal_that_changes_is_identified_again(tmp_path):
    y = capture(3.0, [(burst("ccsds/tm_rs", 1.2, 0), A, 0.0), (burst("dvbs/qpsk", 1.8, 1), A, 1.2)])
    mon, events = follow(y, tmp_path, stale=0.4)
    assert [p for _, p in received(mon, events, A)] == ["ccsds/tm_rs", "dvbs/qpsk"]
    assert "stalled" in [e for e, _, _ in events]

def test_a_momentary_box_is_not_identified(tmp_path):
    r = np.random.default_rng(3)
    blip = (r.standard_normal(int(0.02*Fs)) + 1j*r.standard_normal(int(0.02*Fs))).astype(np.complex64)
    blip = np.convolve(blip, np.ones(80)/80, "same").astype(np.complex64)*20 # (~100 kHz of noise, 20 ms)
    mon, events = follow(capture(2.0, [(blip, A, 0.5)]), tmp_path, hold=1.0) # held 1 s: past `capture`
    said = [e for e, _, _ in events]
    assert "appeared" in said and "identified" not in said

NOT_FOUND = {"profile": None, "solved": False, "unsolved": "not found in the samples taken"}

class _Answers:
    """An identify pool that gives these demods, one a call"""
    def __init__(self, *demods):
        self.demods, self.asked = list(demods), 0

    def submit(self, fn, entry, samples, rate, cf, kw, shift):
        from rpps.analysis.monitor.ask import _shifted
        job = Future()
        job.set_result([_shifted({**entry, "demod": self.demods[min(self.asked, len(self.demods) - 1)]}, shift)]) # (as `_identify` answers)
        self.asked += 1
        return job

    def shutdown(self, **kw):
        pass

def test_one_not_boxed_stays_while_its_band_is_up(tmp_path, monkeypatch):
    from rpps.analysis.survey import Finder
    step, done = Finder.step, [0]

    def lost(self, x): # (after half a second the survey no longer boxes anything)
        sv = step(self, x)
        done[0] += len(x)
        if sv is not None and done[0] > 0.5*Fs:
            sv[:] = []
        return sv

    monkeypatch.setattr(Finder, "step", lost)
    mon, events = follow(capture(2.0, [(burst("ccsds/tm_rs", 1.4, 0), A, 0.0)]), tmp_path, hold=0.2)
    gone = [i["time"] for e, k, i in events if e == "gone" and k == received(mon, events, A)[0][0]]
    assert len(gone) == 1 and 1.4 < gone[0] < 2.0 # (when it ends, not when the boxes did)

def test_one_that_returns_unanswered_keeps_its_id(tmp_path):
    r = np.random.default_rng(3)
    blip = (r.standard_normal(int(0.02*Fs)) + 1j*r.standard_normal(int(0.02*Fs))).astype(np.complex64)
    blip = np.convolve(blip, np.ones(80)/80, "same").astype(np.complex64)*20
    mon, events = follow(capture(3.0, [(blip, A, 0.3), (blip, A, 2.0)]), tmp_path, hold=0.5)
    ids = [k for e, k, i in events if e == "appeared" and abs(i["offset"] - A) < 1e5]
    assert len(ids) == 2 and ids[0] == ids[1]

def test_a_bursty_ones_samples_are_kept_though_it_is_not_identified(tmp_path):
    r = np.random.default_rng(3)
    blip = (r.standard_normal(int(0.02*Fs)) + 1j*r.standard_normal(int(0.02*Fs))).astype(np.complex64)
    blip = np.convolve(blip, np.ones(80)/80, "same").astype(np.complex64)*20
    mon, events = follow(capture(3.0, [(blip, A, t) for t in (0.3, 1.0, 1.7, 2.4)]), tmp_path, keep=True,
                         answers=NOT_FOUND) # (identifying a blip is not what is tested)
    entry = next(s for s in rp.analysis.SignalFile.load(tmp_path/"signals.json").signals if abs(s["offset"] - A) < 1e5)
    assert entry["capture"]["file"] == f"captures/{entry['id']}.sigmf"
    assert rp.source.SigMF(str(tmp_path/entry["capture"]["file"])).max_samp > 0

def test_blind_only_when_asked_for(tmp_path):
    for given, want in ((None, False), ({"blind": True}, True)):
        with rp.analysis.Monitor(Fs, tmp_path, identify=given) as mon:
            assert mon.identifier.kw["blind"] is want

def test_no_profile_is_tried_again(tmp_path, monkeypatch):
    monkeypatch.setattr(rp.analysis.settings.monitor, "RETRY", 0.4)
    mon = rp.analysis.Monitor(Fs, tmp_path, capture=0.3)
    mon.identifier.pool.shutdown()
    mon.identifier.pool = pool = _Answers({"profile": None, "solved": False, "unsolved": "not found in the samples taken"},
                                {"profile": "ccsds/tm_rs", "params": {"depth": 2}, "offset": A, "baud": 1e6})
    y = capture(1.6, [(burst("ccsds/tm_rs", 1.6, 0), A, 0.0)])
    for i in range(0, len(y), 65536):
        mon.feed(y[i:i + 65536])
    mon.close()
    assert pool.asked == 2 and [s["state"] for s in mon.status.values()] == ["done"]

def test_one_read_and_left_unnamed_is_not_asked_again(tmp_path, monkeypatch):
    monkeypatch.setattr(rp.analysis.settings.monitor, "RETRY", 0.3)
    mon = rp.analysis.Monitor(Fs, tmp_path, capture=0.3)
    mon.identifier.pool.shutdown()
    mon.identifier.pool = pool = _Answers({"profile": None, "solved": False, "unsolved": "fec: no definition fits"})
    y = capture(1.6, [(burst("ccsds/tm_rs", 1.6, 0), A, 0.0)])
    for i in range(0, len(y), 65536):
        mon.feed(y[i:i + 65536])
    mon.close()
    assert pool.asked == 1

def test_what_overlaps_one_left_unnamed_waits_for_what_is_new(tmp_path):
    with rp.analysis.Monitor(8e6, tmp_path, live=True, jobs=1) as mon:
        ids, asked = mon.identifier, []
        ids._send = lambda items, *_: asked.extend(k for k, *_ in items)
        mon.file.add(0.0, 1e6, demod={"profile": None, "solved": False, "unsolved": "fec: no definition fits"})
        mon.file.add(0.1e6, 0.5e6, snr=30.0) # (a piece of it, the strongest)
        mon.file.add(2e6, 0.5e6, snr=10.0)
        for k in (2, 3):
            mon.tracks[k].since = 0
        mon.backlog.add(np.zeros(1 << 16, np.complex64), 0)
        entries = {e["id"]: e for e in mon.file.signals}
        ids.ask(1 << 16, mon.backlog, entries.get, settled=False)
        ids.cutter.shutdown(wait=True)
        assert asked == [3]

def test_a_radios_monitor_stops_at_once_whatever_is_under_way(tmp_path):
    mon = rp.analysis.Monitor(8e6, tmp_path, live=True)
    mon.identifier.pool.submit(time.sleep, 60)
    mon.identifier.tries.submit(time.sleep, 60)
    mon.receiver.add(1, {"profile": "ble/adv", "offset": 0.0})
    r = np.random.default_rng(0)
    x = (r.standard_normal(1 << 20) + 1j*r.standard_normal(1 << 20)).astype(np.complex64)
    for _ in range(20): # (more than the receiver has read by now)
        mon.receiver.feed(x)
    time.sleep(2.0)
    t = time.monotonic()
    mon.close()
    assert time.monotonic() - t < 1.0 and mon.status[1]["state"] == "done"

def test_a_failed_trial_is_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(rp.analysis.settings.monitor, "RETRY", 0.3)
    mon = rp.analysis.Monitor(Fs, tmp_path, capture=0.3)
    ids = mon.identifier
    for pool in (ids.pool, ids.tries):
        pool.shutdown()
    ids.pool = _Answers({"profile": None, "solved": True})
    asked = []

    class Tries(_Answers):
        def submit(self, fn, offset, samples, rate, cf, known, shift):
            asked.append(mon.position/Fs)
            job = Future()
            job.set_result(None)
            return job

    ids.tries = Tries()
    ids.known = [{"profile": "ccsds/tm_rs"}]
    y = capture(2.0, [(burst("ccsds/tm_rs", 2.0, 0), A, 0.0)])
    for i in range(0, len(y), 65536):
        mon.feed(y[i:i + 65536])
    mon.close()
    assert len(asked) == rp.analysis.settings.monitor.TRIES and min(np.diff(asked)) >= 0.3

def test_monitor_command_and_the_file_as_edited(tmp_path, capsys):
    y = capture(1.2, [(burst("ccsds/tm_rs", 1.2, 0), A, 0.0)])
    y.tofile(tmp_path/"cap.cf32")
    out = tmp_path/"out"
    run = ["monitor", str(tmp_path/"cap.cf32"), "--fs", str(Fs), "--cf", "1e9", "--out", str(out), "--capture", "0.3"]
    assert main([*run, "--pcap", str(tmp_path/"a.pcapng")]) == 0
    assert lines(out/"status.jsonl")[-1]["event"] == "end" # (a folder's follower knows the run is over)
    said = capsys.readouterr().err
    assert "real time" in said and "998.0" in said and "MHz ccsds/tm_rs: " in said
    assert b"ccsds/tm_rs" in (tmp_path/"a.pcapng").read_bytes() and list(out.glob("*ccsds-tm_rs"))
    f = rp.analysis.SignalFile.load(out/"signals.json")
    for s in f.signals:
        s["skip"] = True
    f.save()
    assert main(run) == 0 # what an earlier run knows, and what was skipped, hold
    assert not [e for e in lines(out/"status.jsonl") if e["event"] in ("identified", "receiving")]

def test_the_survey_has_bins_no_wider_than_2_khz_up_to_32768_points(tmp_path):
    # (a 9 kHz signal at 16 MS/s is two 3.9 kHz bins of a 4096-point FFT: its box came out 20 kHz wide and identification failed on it)
    from rpps.analysis.monitor.monitor import survey_nfft
    nfft = lambda Fs: rp.analysis.Monitor(Fs, tmp_path/str(int(Fs))).finder.nfft
    assert [nfft(Fs) for Fs in (1e6, 4e6, 8e6, 16e6, 32e6, 100e6)] == [survey_nfft(Fs) for Fs in (1e6, 4e6, 8e6, 16e6, 32e6, 100e6)] == [4096, 4096, 4096, 8192, 16384, 32768]

# ---- each signal cut out of the stream, the survey reads the newest frames only

def test_a_wide_stream_gives_identify_each_signals_own_channel_and_the_answer_is_the_streams(tmp_path):
    a = burst("ccsds/tm_rs", 1.5, 0)
    y = capture(3.0, [(a, A, 0.0), (burst("ccsds/tm_rs", 2.0, 1), B, 0.5)])
    sent = []
    from rpps.analysis.monitor import ask
    real = ask.Identifier.ask
    def spy(self, position, backlog, entry, **kw):
        n = len(sent)
        real(self, position, backlog, entry, **kw)
        sent.extend((k, t.job) for k, t in self.tracks.items() if t.job is not None and (k, t.job) not in sent)
        return None
    ask.Identifier.ask = spy
    try:
        mon, events = follow(y, tmp_path)
    finally:
        ask.Identifier.ask = real
    for offset in (A, B):
        got = received(mon, events, offset)
        assert got and got[0][1] == "ccsds/tm_rs", got
    assert {round(e["demod"]["offset"]/1e5) for e in mon.file.signals if e.get("demod", {}).get("profile")} == {round(A/1e5), round(B/1e5)}

def test_the_survey_reads_the_newest_frames_of_a_look_only(tmp_path):
    mon = rp.analysis.Monitor(Fs, tmp_path)
    assert mon._need == mon.finder.need() # (8 MS/s: a look is under the budget, all of it is read)
    seen = []
    real = mon.finder.step
    mon.finder.step = lambda x: (seen.append(len(x)), real(x))[1]
    y = capture(1.0, [(burst("ccsds/tm_rs", 0.8, 0), A, 0.0)])
    for i in range(0, len(y), 65536):
        mon.feed(y[i:i + 65536])
    mon.close()
    assert seen and max(seen) <= mon._need

def test_a_backlog_gives_its_blocks_cut_at_a_position_and_how_many_it_holds():
    from rpps.analysis.monitor.backlog import Backlog
    b = Backlog(100)
    for i in range(4):
        b.add(np.arange(i*30, i*30 + 30).astype(np.complex64))
    assert (b.count(0), b.count(10), b.count(90), b.count(500)) == (120, 110, 30, 0) # (whole blocks held: the first has gone)
    got = np.concatenate(b.pieces(70))
    assert got.real.astype(int).tolist() == list(range(70, 120)) and np.array_equal(got, b.since(70))

def test_channels_cut_a_tone_to_baseband_at_a_lower_rate():
    from rpps.analysis.monitor.backlog import Backlog
    from rpps.analysis.monitor.channels import narrow
    fs, f = 40e6, 7.3e6
    t = np.arange(int(0.1*fs))
    x = (np.exp(2j*np.pi*(f + 3e3)/fs*t) + 0.3*np.exp(2j*np.pi*-9e6/fs*t)).astype(np.complex64)
    b = Backlog(len(x))
    for i in range(0, len(x), 1 << 20):
        b.add(x[i:i + (1 << 20)])
    got = narrow(fs, b.pieces(0), {1: (f, 40e3), 2: (-9e6, 40e3), 3: (0.0, fs/4)}) # (the third is a quarter of the stream wide)
    assert set(got) == {1, 2, 3}
    rate, y = got[1]
    assert rate <= fs/32 and len(y) >= int(0.1*rate) - 8
    spec = np.abs(np.fft.fft(y[len(y)//4:-len(y)//4]))
    peak = np.fft.fftfreq(len(spec), 1/rate)[np.argmax(spec)]
    assert abs(peak - 3e3) < 2*rate/len(spec) + 50

@pytest.mark.parametrize("rate", [16e6, 32e6, 100e6])
def test_a_narrow_signals_box_stays_near_its_width_at_every_rate(rate):
    # (a 30 kHz signal read 60 kHz wide at 16 MS/s once; under 8 bins is a line, so it is wider than that at every rate, and was not identified: the box width is what the survey gives identify)
    from rpps.analysis.monitor.monitor import survey_nfft
    from rpps.analysis.survey import Finder
    n = 1 << 22
    r = np.random.default_rng(0)
    w = r.standard_normal(n) + 1j*r.standard_normal(n)
    f = np.fft.fftfreq(n, 1/rate)
    sig = np.fft.ifft(np.fft.fft(w)*(np.abs(f - 1.3e6) < 15e3))
    x = (0.15*w + 8*sig*0.5*3/np.sqrt(np.mean(np.abs(sig)**2))).astype(np.complex64)
    finder = Finder(rate, nfft=survey_nfft(rate), frames=64, hold=0.0)
    sv = None
    for i in range(4):
        finder.gap()
        sv = finder.step(x[i*400_000:i*400_000 + finder.need()]) or sv
    assert len(sv) == 1 and abs(sv[0].mid - 1.3e6) < 15e3 and 15e3 <= sv[0].width <= 60e3, [(b.mid, b.width) for b in sv]

def test_a_radio_identifies_a_second_signal_only_where_memory_holds_it(monkeypatch, tmp_path):
    size = rp.analysis.settings.monitor.IDENTIFY_BYTES
    with rp.analysis.Monitor(1e6, tmp_path, live=True, jobs=2) as mon:
        ids = mon.identifier
        ids.jobs = 2 # (whatever the machine holds)
        monkeypatch.setenv("RPPS_MAX_MEMORY", str(size)) # (room for the one that always runs)
        assert ids._room(0) and not ids._room(1)
        monkeypatch.setenv("RPPS_MAX_MEMORY", str(3*size))
        assert ids._room(1) and not ids._room(2)

def test_a_fragment_in_a_receivers_channel_is_that_signal(tmp_path):
    with rp.analysis.Monitor(8e6, tmp_path, cf=2402e6, live=True) as mon:
        track = mon.tracks[1]
        track.demod = {"profile": "ble/adv", "offset": 0.0}
        fragment = {"offset": 0.3e6, "width": 20e3}
        entries = {1: {"offset": 0.0, "width": 30e3}, 2: fragment}
        covered = mon.receivers.covering()
        assert covered(fragment)
        assert mon.receivers._received(2, {"profile": "ble/adv", "offset": 0.3e6}, entries.get) == 1
        assert not covered({"offset": 1.5e6, "width": 20e3}) # (outside its 2 MHz)
        assert not covered({"offset": 0.0, "width": 5e6})    # (wider: something else)
        assert covered(fragment, "ble/adv") and not covered(fragment, "ais/vhf") # (not what receives there)
        track.demod = None

def test_a_box_named_for_the_signal_beside_it_is_not_that_signal(tmp_path):
    said = []
    with rp.analysis.Monitor(8e6, tmp_path, cf=2402e6, live=True, report=lambda e, k, i: said.append((e, k))) as mon:
        demod = {"profile": "ble/adv", "offset": 0.0, "solved": True}
        mon.file.add(0.0, 2e6, demod=dict(demod))
        mon.file.add(-1.7e6, 3.2e6, demod=dict(demod)) # (identify read its neighbor in the cut)
        entries = {e["id"]: e for e in mon.file.signals}
        for k in (1, 2):
            mon.tracks[k].since, mon.tracks[k].made = 0, True
        mon.tracks[1].demod = mon.file.demod(entries[1])
        mon.receiver.status[1] = {"state": "locked"}
        mon.receivers.follow(0, mon.backlog, entries.get)
        assert entries[2]["demod"]["profile"] is None and "signal 1" in entries[2]["demod"]["unsolved"]
        assert said == [("identified", 2)] and mon.tracks[2].demod is None
        mon.tracks[1].demod = None
        del mon.receiver.status[1]

def test_memory_taken_since_it_was_asked_leaves_a_signal_waiting(tmp_path, monkeypatch):
    def full(*a, **k):
        raise rp.errors.OutOfMemory("none left")
    said = []
    with rp.analysis.Monitor(8e6, tmp_path, live=True, report=lambda e, k, i: said.append((e, k))) as mon:
        monkeypatch.setattr(mon.receiver, "add", full)
        mon.tracks[1].since = 0
        entry = {"offset": 0.0, "width": 1e6}
        mon.receivers._start(1, mon.tracks[1], {"profile": "ble/adv", "offset": 0.0}, 0, mon.backlog, lambda k: entry)
        assert mon.tracks[1].demod is None and said == [("waiting", 1)]

def test_each_signals_samples_are_kept_when_asked(tmp_path):
    y = capture(1.2, [(burst("ccsds/tm_rs", 1.0, 0), A, 0.0)])
    mon, events = follow(y, tmp_path/"kept", keep=True)
    key, name = received(mon, events, A)[0]
    entry = next(s for s in rp.analysis.SignalFile.load(tmp_path/"kept"/"signals.json").signals if s["id"] == key)
    assert entry["capture"]["file"] == f"captures/{key}.sigmf" and abs(entry["capture"]["offset"] - A) < 5e4
    src = rp.source.SigMF(str(tmp_path/"kept"/entry["capture"]["file"]))
    assert abs(src.cf - A) < 5e4 and 1e6 < src.Fs <= Fs and src.max_samp > 0.2*src.Fs
    got = rp.analysis.identify.signals(src, seconds=0.2, blind=False)
    assert name in [g.profile_name for g in got]
    follow(y, tmp_path/"not", answers=NOT_FOUND)
    assert not (tmp_path/"not"/"captures").exists()

def test_a_monitor_stopped_before_it_reads_says_so(monkeypatch, capsys):
    from rpps.cli import streams
    def stopped(args):
        raise KeyboardInterrupt
    monkeypatch.setattr(streams, "_monitor", stopped)
    assert streams.cmd_monitor(None) == 130 and "stopped" in capsys.readouterr().err

def test_a_fixed_channel_is_tried_without_a_box_and_is_one_signal(tmp_path):
    from rpps.analysis.monitor import monitor
    Fs_, cf = 8e6, 2402e6
    from rpps.signal.sample import resample_poly
    p = rp.profile.load("ble/adv")
    r = np.random.default_rng(1)
    o = p.tx()([rp.Data(r.integers(0, 2, 8*20).astype(bool), Fs=1e6, sps=1) for _ in range(4)],
               fields={"type": 2, "txadd": 1}, flush=True)
    one = resample_poly(np.asarray(o.data, np.complex64), int(Fs_//o.Fs), 1).astype(np.complex64)
    x = 0.01*(r.standard_normal(int(1.5*Fs_)) + 1j*r.standard_normal(int(1.5*Fs_))).astype(np.complex64)
    for at in range(int(0.02*Fs_), len(x) - len(one), max(int(0.04*Fs_), len(one))):
        x[at:at + len(one)] += one
    events = []
    mon = monitor.Monitor(Fs_, tmp_path, cf=cf, identify={"tags": ["ble"]}, keep=True,
                          report=lambda e, k, i: events.append((e, k, i)))
    assert [c[0] for c in mon.identifier.channels] == ["ble/adv"]
    mon.identifier.ask = lambda *a, **kw: None # (no identify of the boxes: the channel's own trial is what is tested)
    for i in range(0, len(x), 65536):
        mon.feed(x[i:i + 65536])
    mon.close()
    found = [(k, i) for e, k, i in events if e == "identified" and i["profile"] == "ble/adv"]
    assert len(found) == 1 and found[0][1]["time"] < 1.0
    assert [e["id"] for e in mon.file.signals if abs(e["offset"]) < 1e6] == [found[0][0]]
    assert mon.status[found[0][0]]["good"] >= 3
    entry = next(e for e in mon.file.signals if e["id"] == found[0][0]) # (and its samples are kept as any signal's)
    assert entry["capture"]["file"] == f"captures/{entry['id']}.sigmf"
    assert [p.name for p in (tmp_path/"captures").glob("*.sigmf-meta")] == [f"{entry['id']}.sigmf-meta"]

def test_the_spectrum_of_the_stream_is_written_when_asked(tmp_path):
    from rpps.analysis.monitor.spectrum import powers
    y = capture(1.2, [(burst("ccsds/tm_rs", 1.0, 0), A, 0.0)])
    follow(y, tmp_path/"s", spectrum=True)
    rows = [json.loads(line) for line in (tmp_path/"s"/"spectrum.jsonl").read_text().splitlines()]
    assert len(rows) >= 6 and all(0.05 < b["time"] - a["time"] < 0.5 for a, b in zip(rows, rows[1:]))
    both = [powers(r) for r in rows]
    at = int((A/Fs + 0.5)*1024)   # (a row's bins are from -Fs/2 up)
    mean, peak = max(both, key=lambda b: b[1][at])
    assert len(mean) == 1024 and np.all(peak >= mean - 1) and peak[at] > np.median(peak) + 10
    follow(y, tmp_path/"not")
    assert not (tmp_path/"not"/"spectrum.jsonl").exists()

def test_the_spectrum_file_stays_small(tmp_path, monkeypatch):
    from rpps.analysis import settings
    from rpps.analysis.monitor.spectrum import SpectrumLog
    monkeypatch.setattr(settings.monitor, "SPECTRUM_ROWS", 5)
    log = SpectrumLog(tmp_path/"spectrum.jsonl")
    v = np.linspace(-90.0, -20.0, 64)
    for k in range(40):
        log.add(float(k), v, v + 1)
        times = [json.loads(line)["time"] for line in log.path.read_text().splitlines()]
        assert min(k + 1, 5) <= len(times) < 10 and times[-1] == k and times == sorted(times)

def test_channels_cut_ahead_are_those_cut_when_asked(tmp_path):
    r = np.random.default_rng(0)
    blocks = [(r.standard_normal(1 << 17) + 1j*r.standard_normal(1 << 17)).astype(np.complex64) for _ in range(3)]
    picks = {1: (A, 2e5), 2: (B, 2e5)}
    item = lambda k: (k, None, {"offset": picks[k][0], "width": picks[k][1]}, None)
    with rp.analysis.Monitor(Fs, tmp_path, jobs=1) as mon:
        ids = mon.identifier
        first = ids._cut([item(1)], blocks, {2: picks[2]}, (0, 1))
        assert list(first) == [1] and list(ids._ahead) == [2]
        second = ids._cut([item(2)], blocks, {}, (0, 1))
        assert not ids._ahead
        for k, (rate, y) in {**first, **second}.items():
            alone = narrow(Fs, blocks, {k: picks[k]})[k]
            assert rate == alone[0]
            np.testing.assert_array_equal(y, alone[1])
        ids._cut([item(1)], blocks, {2: picks[2]}, (0, 1))
        ids._cut([item(1)], blocks, {}, (0, 2)) # (other samples: what was held goes)
        assert not ids._ahead

def test_each_burst_is_told_with_when_it_was_on(tmp_path):
    """"burst": the stretches themselves, where "appeared" and "gone" are when they were noticed and given up. One longer
    than the finder's window (0.13 s here) is one burst still"""
    rng = np.random.default_rng(0)
    on = [(0.4, 0.46), (0.9, 1.2), (1.6, 1.62)]
    y = (0.005*(rng.standard_normal((int(2.2*Fs), 2)) @ [1, 1j])).astype(np.complex64)
    for t0, t1 in on:
        a, n = int(t0*Fs), int((t1 - t0)*Fs)
        noise = np.fft.fft(rng.standard_normal((n, 2)) @ [1, 1j])
        noise[np.abs(np.fft.fftfreq(n, 1/Fs)) > 1e5] = 0
        x = np.fft.ifft(noise)
        y[a:a + n] += (0.2*x/np.std(x)*np.exp(2j*np.pi*A/Fs*np.arange(n))).astype(np.complex64)
    mon, events = follow(y, tmp_path, answers={"profile": None})
    told = {}
    for e, k, i in events:
        if e == "burst":
            told[k, i["from"]] = i
    got = sorted((i["from"], i["to"], i["offset"], i["width"]) for i in told.values())
    assert len(got) == len(on), got
    for (t0, t1), (start, end, offset, width) in zip(on, got):
        assert abs(start - t0) < 0.05 and abs(end - t1) < 0.05, got # (a look reads 65 ms of each 106 here)
        assert abs(offset - A) < 1e4 and 1.8e5 < width < 2.3e5, got

def test_a_steady_signal_is_told_of_no_bursts(tmp_path):
    mon, events = follow(capture(1.0, [(burst("ccsds/tm_rs", 1.0, 0), A, 0.0)]), tmp_path, answers={"profile": None})
    assert any(e == "appeared" for e, _, _ in events) and not any(e == "burst" for e, _, _ in events)

def test_one_that_comes_and_goes_is_identified_from_a_burst(tmp_path):
    """A burst of 20 ms every 0.4 s is in too few looks to count as there"""
    rng = np.random.default_rng(0)
    y = (0.005*(rng.standard_normal((int(3.0*Fs), 2)) @ [1, 1j])).astype(np.complex64)
    n = int(0.02*Fs)
    for t0 in np.arange(0.3, 2.9, 0.4):
        noise = np.fft.fft(rng.standard_normal((n, 2)) @ [1, 1j])
        noise[np.abs(np.fft.fftfreq(n, 1/Fs)) > 1e5] = 0
        x = np.fft.ifft(noise)
        a = int(t0*Fs)
        y[a:a + n] += (0.2*x/np.std(x)*np.exp(2j*np.pi*A/Fs*np.arange(n))).astype(np.complex64)
    mon, events = follow(y, tmp_path, answers={"profile": None, "unsolved": "at fec"})
    assert [i["unsolved"] for e, _, i in events if e == "identified"] == ["at fec"]

def test_a_signal_that_keeps_coming_back_is_held_longer(tmp_path):
    from rpps.analysis.monitor.tracks import Track
    s = rp.analysis.settings.monitor
    mon = rp.analysis.Monitor(1e6, out=tmp_path, live=False)
    try:
        e, track = {"id": 1}, Track()
        assert mon._holds(e, track) == s.HOLD
        track.flaps = 2
        assert mon._holds(e, track) == 4*s.HOLD
        track.flaps = 16
        assert mon._holds(e, track) == s.FLAP_HOLD
        mon._hold_given = True
        assert mon._holds(e, track) == mon.hold
    finally:
        mon.close()
