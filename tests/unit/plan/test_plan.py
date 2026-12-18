"""Burst time plans (rpps.plan), bursts on many carriers placed in them (rp.sync.Bursts, PlanTx), and the demo MF-TDMA
profile (profile/demo/mftdma) sent and received by itself"""
from pathlib import Path

import numpy as np
import pytest

import rpps as rp


@pytest.fixture(autouse=True)
def _mftdma(config_layer):
    """A small synthetic MF-TDMA network (profile and plan demo/mftdma), for the tests only"""
    config_layer(str(Path(__file__).resolve().parents[2]/"support"/"config"))

NCR = 27e6
BTU = 16200

def _plan(**over):
    obj = {"base": "plan", "clock": NCR,
           "tx_types": {"1": {"btus": 1, "offset": 270}, "2": {"btus": 2, "offset": 270}, "3": {"btus": 3, "offset": 270}},
           "frame_types": {"1": {"duration": 25*BTU, "btu": {"duration": BTU, "bw": 600e3, "symbol_rate": 500e3},
                                 "time_units": 25, "grid": [1e6, -1e6, 0], "sections": [[1, 4], [2, 4], [3, 3], [0, 20]]}},
           "sequences": {"0": {"start": 1000, "duration": 25*BTU, "center": 14e9, "count": 65534,
                               "frames": [{"type": 1, "start": 0, "offset": 0}]}}}
    obj.update(over)
    return rp.plan.init("test", obj)

def test_slots_fill_each_carrier_in_time_then_the_next():
    """EN 301 545-2 7.5.1.4: numbered by ascending carrier, then time; a slot is its tx type's BTUs"""
    p = _plan()
    slots = p.frame_types[1].slots(p.tx_types)
    assert [(s.carrier, s.start, s.btus) for s in slots[:12]] == [
        (0, 0, 1), (0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1), (0, 5, 2), (0, 7, 2), (0, 9, 2), (0, 11, 2), (0, 13, 2),
        (0, 15, 3), (0, 18, 3)]
    assert slots[13].carrier == 1 and slots[13].start == 0 # (a 3-BTU slot at 24 would pass the 25th BTU)
    assert sorted({s.freq for s in slots}) == [-1e6, 0.0] and slots[0].freq == -1e6 # (the grid, lowest first; 1 MHz unused)

def test_windows_count_wraps_and_assignments_merge_single_btus():
    p = _plan()
    w = p.windows(0, 2*25*BTU)
    assert len(w) == 2*len(p.frame_types[1].slots(p.tx_types))
    assert {x.superframe for x in w} == {65534, 65535} and w[0].start == 1000 and w[0].burst == 1270
    assert w[0].freq == 14e9 - 1e6
    slots = p.frame_types[1].slots(p.tx_types)
    g = next(s.number for s in slots if s.tx_type == 0)
    p.assign(0, 65534, 0, [(7, 0), (8, 2), (9, 3)], offset=g)
    got = [(x.slot - g, x.length//BTU, x.tx_type, x.assignment) for x in p.windows(0, 25*BTU, assigned=True)]
    assert got == [(0, 1, 0, 7), (1, 2, 2, 8), (3, 3, 3, 9)] # (a type on a single-BTU slot takes its BTUs; the next starts after)

def test_a_definition_round_trips():
    p = _plan()
    q = rp.plan.init("again", p.definition())
    assert [(w.slot, w.start, w.freq) for w in q.windows(0, 25*BTU)] == [(w.slot, w.start, w.freq) for w in p.windows(0, 25*BTU)]

def test_sections_that_do_not_fit_are_refused():
    with pytest.raises(rp.errors.ConfigError, match="carriers"):
        _plan(frame_types={"1": {"duration": 25*BTU, "btu": {"duration": BTU, "symbol_rate": 500e3}, "time_units": 25,
                                 "grid": [0], "sections": [[3, 9]]}})

# ---- the demo network: its own transmitter, a channel, its receiver

def _send(rng, superframes=3, per=5):
    p, plan = rp.profile.load("demo/mftdma"), rp.plan.load("demo/mftdma")
    tx, dur = p.tx(), plan.sequences[0].duration
    items = []
    for sf in range(superframes):
        for w in rng.choice(plan.windows(sf*dur, (sf + 1)*dur), per, replace=False):
            bits = plan.tx_types[w.tx_type].fields["bits"]
            items.append((w, {"superframe": w.superframe, "frame": w.frame, "slot": w.slot, "terminal": int(rng.integers(256)),
                              "seq": len(items)}, rng.integers(0, 2, bits - 32).astype(bool)))
    items.sort(key=lambda t: t[0].burst)
    x = np.concatenate([np.asarray(tx(rp.Data(pay, sps=1), fields=f).data) for _, f, pay in items] + [np.asarray(tx.flush().data)])
    return x, items

@pytest.fixture(params=["each", "bank"])
def carriers_read(request, monkeypatch):
    """A test run twice: every carrier channelized on its own, and all read from one filter bank (as many carriers are)"""
    monkeypatch.setattr(rp.sync.settings.plan, "BANK", 1 if request.param == "bank" else 10**9)
    return request.param

LEAD = 7777 # samples before the plan's first tick: the true origin is -LEAD/8e6*NCR ticks

def _channel(x, rng, cfo=1500.0, ppm=20.0, snr_db=15.0):
    x = np.concatenate((np.zeros(LEAD), x, np.zeros(4000)))
    n = np.arange(len(x))
    t = n*(1 + ppm*1e-6)
    x = (np.interp(t, n, x.real) + 1j*np.interp(t, n, x.imag))*np.exp(2j*np.pi*cfo*n/8e6)
    p = np.mean(np.abs(x[np.abs(x) > 0])**2)
    return (x + (rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))*np.sqrt(p*10**(-snr_db/10)/2)).astype(np.complex64)

def _receive(y, block=1 << 15, **params):
    rx, msgs, est = rp.profile.load("demo/mftdma", **params).rx(), [], None
    for blk in rp.source.Memory(y, Fs=8e6)(block):
        blk + rx
        msgs += rx.take_messages()
        est = blk.meta.stream.est.get("bursts", est)
    return {(m.fields["terminal"], m.fields["seq"]): m.fields.get("burst", {}) for m in msgs if m.kind == "hdr" and m.crc_ok}, est

def test_plan_tx_puts_each_burst_on_its_slot(rng):
    x, items = _send(rng, 1, 4)
    p = rp.profile.load("demo/mftdma")
    tx = p.tx()
    for w, f, pay in items:
        tx(rp.Data(pay, sps=1), fields=f)
    tx.flush()
    for (w, _, _), (start, n, freq) in zip(items, tx.sent):
        assert freq == pytest.approx(w.freq) # (the plan's center is the output's)
        first = w.burst/NCR*8e6 # Its first symbol on the slot's burst start; the pulse's first half (12.5 symbols) before it
        assert first - start == pytest.approx(12.5*8e6/w.symbol_rate, abs=1)

@pytest.mark.parametrize("block", [1 << 15, 12345])
def test_demo_round_trip_with_the_plan(rng, block, carriers_read):
    """Sent by the profile, a 20 ppm clock, a 1.5 kHz offset, noise: every burst decoded and placed; the origin acquired
    from the bursts and followed from their preambles"""
    x, items = _send(rng)
    got, est = _receive(_channel(x, rng), block)
    assert set(got) == {(f["terminal"], f["seq"]) for _, f, _ in items}
    assert all((got[(f["terminal"], f["seq"])].get("superframe"), got[(f["terminal"], f["seq"])].get("slot"),
                got[(f["terminal"], f["seq"])].get("tx_type")) == (w.superframe, w.slot, w.tx_type) for w, f, _ in items)
    assert est["locked"] and abs(est["origin"] + LEAD/8e6*NCR) < 2.5*NCR/250e3 # (measured: within 180 ticks, 1.7 symbols)

def test_demo_detection_only(rng, carriers_read):
    """No plan: the carriers given, each burst's type from its unique word"""
    x, items = _send(rng)
    C = [{"freq": -2e6, "width": 337.5e3, "rate": 250e3}, {"freq": -1.5e6, "width": 337.5e3, "rate": 250e3},
         {"freq": 1.5e6, "width": 675e3, "rate": 500e3}]
    got, _ = _receive(_channel(x, rng), plan="", carriers=C)
    assert set(got) == {(f["terminal"], f["seq"]) for _, f, _ in items}
    assert all("superframe" not in b for b in got.values())

def test_bursts_any_cut(rng, carriers_read):
    x, _ = _send(rng, 2, 4)
    y = _channel(x, rng)
    def cut(block, **kw):
        b, out = rp.sync.Bursts(sps=4, factor=4, win=16, min_s=0.5e-3, **kw), []
        for blk in rp.source.Memory(y, Fs=8e6)(block):
            out += blk + b
        return {(z.ctx["burst"]["freq"], z.meta.pos, len(z), z.ctx["burst"].get("slot")): np.asarray(z.data) for z in out}
    for kw in ({"plan": rp.plan.load("demo/mftdma"), "lock": 4},
               {"carriers": [{"freq": -2e6, "width": 337.5e3, "rate": 250e3}, {"freq": 1.5e6, "width": 675e3, "rate": 500e3}]}):
        a, b = cut(len(y) + 1, **kw), cut(4321, **kw)
        assert a.keys() == b.keys() and len(a) >= 2
        assert all(np.allclose(a[k], b[k], atol=1e-6) for k in a)

def test_plan_gate_cuts_what_energy_misses(rng, carriers_read):
    """The origin given (as a forward link's clock gives it): at -6 dB over the capture the energy gate loses bursts that
    the plan's windows still cut and decode (measured over 10 seeds: energy 0-2 of 15, plan 9-14, at least 7 more)"""
    import json
    x, items = _send(rng)
    y = _channel(x, rng, cfo=500.0, ppm=0.0, snr_db=-6.0)
    obj = json.loads(json.dumps(rp.profile.load("demo/mftdma").obj))
    res = {}
    for gate in ("energy", "plan"):
        for st in obj["steps"]:
            if st.get("sync") == "burst":
                st["by"], st["origin"] = gate, -LEAD/8e6*NCR
        rx, n = rp._config.load_obj("profile", "test/gate", obj).rx(), 0
        for blk in rp.source.Memory(y, Fs=8e6)(1 << 15):
            blk + rx
            n += sum(1 for m in rx.take_messages() if m.kind == "hdr" and m.crc_ok)
        res[gate] = n
    assert res["plan"] >= 9 and res["plan"] - res["energy"] >= 5

# ---- hopping and trains

def _hopping_plan():
    """The demo's 500 kBd frame on one carrier that hops over four channels, superframe by superframe"""
    d = rp.plan.load("demo/mftdma").definition()
    d["frame_types"] = {"2": d["frame_types"]["2"]}
    d["tx_types"] = {"130": d["tx_types"]["130"]}
    s = d["sequences"]["0"]
    s["frames"] = [{"type": 2, "start": 0, "offset": 0.0}]
    s["hop"] = {"channels": [-3e6, -1e6, 1e6, 3e6], "carrier": "(k*step + f) % 4", "params": {"step": 3}}
    return rp.plan.init("hop", d)

def test_hop_moves_each_superframe():
    p = _hopping_plan()
    dur = p.sequences[0].duration
    freqs = [p.windows(k*dur, (k + 1)*dur)[0].freq for k in range(6)]
    assert freqs == [-3e6, 3e6, 1e6, -1e6, -3e6, 3e6] # (3k mod 4)
    assert sorted(p.carriers()) == [-3e6, -1e6, 1e6, 3e6]

def test_a_hopping_carrier_round_trip(rng, carriers_read):
    plan = _hopping_plan()
    dur, items = plan.sequences[0].duration, []
    tx = rp.profile.load("demo/mftdma").tx()
    tx.burst_tx.plan = plan
    for k in range(6):
        for w in rng.choice(plan.windows(k*dur, (k + 1)*dur), 2, replace=False):
            items.append((w, {"superframe": w.superframe, "frame": w.frame, "slot": w.slot, "terminal": int(rng.integers(256)),
                              "seq": len(items)}, rng.integers(0, 2, 972 - 32).astype(bool)))
    items.sort(key=lambda t: t[0].burst)
    x = np.concatenate([np.asarray(tx(rp.Data(pay, sps=1), fields=f).data) for _, f, pay in items] + [np.asarray(tx.flush().data)])
    y = _channel(x, rng, ppm=0.0)
    rx = rp.profile.load("demo/mftdma").rx()
    rx.burst.control(plan=plan)
    msgs = []
    for blk in rp.source.Memory(y, Fs=8e6)(1 << 15):
        blk + rx
        msgs += rx.take_messages()
    got = {(m.fields["terminal"], m.fields["seq"]): m.fields["burst"] for m in msgs if m.kind == "hdr" and m.crc_ok}
    assert {(f["terminal"], f["seq"]) for _, f, _ in items} == set(got)
    assert all(got[(f["terminal"], f["seq"])].get("superframe") == w.superframe and got[(f["terminal"], f["seq"])]["freq"] == w.freq
               for w, f, _ in items)

def test_a_train_is_a_superframe_of_its_bursts():
    """A burst every 100 ms for a second, every minute (a beacon train): ten frames in a 60 s superframe"""
    p = rp.plan.init("train", {"base": "plan", "clock": 1000.0,
                               "tx_types": {"1": {"btus": 1}},
                               "frame_types": {"1": {"duration": 10, "btu": {"duration": 7, "symbol_rate": 40e3}, "time_units": 1,
                                                     "sections": [[1, 0]]}},
                               "sequences": {"0": {"start": 0, "duration": 60000, "frames": [{"type": 1, "start": 0, "repeat": 10, "every": 100}]}}})
    starts = [w.start for w in p.windows(0, 2*60000)]
    assert starts == [100*i for i in range(10)] + [60000 + 100*i for i in range(10)]

def test_carriers_are_cut_whatever_samples_a_symbol_the_file_is_given(rng):
    """A file's samples a symbol is a guess (the workbench assumes four): each carrier's own rate sets how many a symbol its
    channel has, not that guess scaled by the decimation (0.8 here, taken for symbols)"""
    x = (rng.standard_normal(1 << 18) + 1j*rng.standard_normal(1 << 18)).astype(np.complex64)*0.01
    x[100000:108000] += 0.3*np.exp(2j*np.pi*0.1*np.arange(8000))
    C = [{"freq": 0.4e6, "width": 170e3, "rate": 100009.359}] # (no whole factor to 8 samples a symbol: a resampler too)
    got = rp.Data(x, Fs=4e6, sps=4, flush=True) + rp.sync.Bursts(carriers=C, sps=8, factor=6, win=8)
    assert len(got) >= 1 and all(b.REP == rp.Rep.SAMPLES for b in got)

def test_a_plan_learned_from_detected_bursts(rng, tmp_path, config_layer):
    """No forward link: the plan learned from the bursts detection finds (its BTU, frame, slots), saved and loaded as a
    definition, then used to place them: the same slot of every frame gets the same name"""
    x, items = _send(rng, superframes=8, per=6)
    y = _channel(x, rng)
    C = [{"freq": -2e6, "width": 337.5e3, "rate": 250e3}, {"freq": -1.5e6, "width": 337.5e3, "rate": 250e3},
         {"freq": 1.5e6, "width": 675e3, "rate": 500e3}]
    bursts = rp.Data(y, Fs=8e6, flush=True) + rp.sync.Bursts(carriers=C, sps=4, factor=4, win=16, min_s=0.5e-3)
    g = rp.analysis.burst.learn_plan(bursts, carriers=C)
    assert g.evidence["btu"] == pytest.approx(BTU/NCR, rel=1e-3) and g.evidence["frame"] == pytest.approx(25*BTU/NCR, rel=1e-3)
    g.save("learned_test", tmp_path)
    config_layer(tmp_path)
    plan = rp.plan.load("guess/learned_test")
    rx = rp.profile.load("demo/mftdma").rx()
    rx.burst.control(plan=plan)
    msgs = []
    for blk in rp.source.Memory(y, Fs=8e6)(1 << 15):
        blk + rx
        msgs += rx.take_messages()
    got = {(m.fields["terminal"], m.fields["seq"]): m.fields["burst"] for m in msgs if m.kind == "hdr" and m.crc_ok}
    assert len(got) == len(items)
    names = {}
    for w, f, _ in items:
        b = got[(f["terminal"], f["seq"])]
        names.setdefault((w.frame, w.slot), set()).add((b["frame"], b["slot"]))
    assert all(len(v) == 1 for v in names.values()) and len(set().union(*names.values())) == len(names)

def test_a_capture_at_any_rate(rng, carriers_read):
    """7.8125 MS/s (100 MS/s / 12.8) is no whole multiple of 4 x 250 kBd: each carrier is decimated, then resampled"""
    from rpps.signal.sample.fractional import FractionalPolyphase
    x, items = _send(rng)
    y = np.asarray((rp.Data(_channel(x, rng), Fs=8e6, flush=True) + FractionalPolyphase(7.8125/8)).data)
    rx, got = rp.profile.load("demo/mftdma").rx(), set()
    for blk in rp.source.Memory(y, Fs=7.8125e6)(1 << 15):
        blk + rx
        got |= {(m.fields["terminal"], m.fields["seq"]) for m in rx.take_messages() if m.kind == "hdr" and m.crc_ok}
    assert got == {(f["terminal"], f["seq"]) for _, f, _ in items}

# ---- checking a plan against the bursts detected

C3 = [{"freq": -2e6, "width": 337.5e3, "rate": 250e3}, {"freq": -1.5e6, "width": 337.5e3, "rate": 250e3},
      {"freq": 1.5e6, "width": 675e3, "rate": 500e3}]

def _detected(rng):
    x, items = _send(rng, superframes=6, per=6)
    y = _channel(x, rng)
    return rp.Data(y, Fs=8e6, flush=True) + rp.sync.Bursts(carriers=C3, sps=4, factor=4, win=16, min_s=0.5e-3), items

def _demo(edit=None):
    d = rp.plan.load("demo/mftdma").definition()
    if edit:
        edit(d)
    return rp.plan.init("edited", d)

def test_the_right_plan_explains_every_burst_and_finds_its_origin(rng):
    bursts, items = _detected(rng)
    check = rp.analysis.burst.check_plan(rp.plan.load("demo/mftdma"), bursts)
    assert len(bursts) == len(items) and check.explained == 1.0 and check.rms < 20e-6
    assert abs(check.origin - (-LEAD/8e6*NCR)) < check.tol*NCR # (where the plan's tick 0 is in the capture: its first superframe)
    assert int(np.sum(check.filled)) == len(items) and np.all(check.filled <= 1)
    learned = rp.analysis.burst.learn_plan(bursts, carriers=C3)
    assert rp.analysis.burst.check_plan(learned.plan, bursts).explained == 1.0

def test_a_wrong_btu_or_slot_layout_leaves_bursts_in_no_slot(rng):
    bursts, _ = _detected(rng)
    def btu(d):
        for ft in d["frame_types"].values():
            ft["btu"]["duration"], ft["duration"] = int(ft["btu"]["duration"]*1.03), int(ft["duration"]*1.03)
        d["sequences"]["0"]["duration"] = int(d["sequences"]["0"]["duration"]*1.03)
    def layout(d):
        d["frame_types"]["1"]["sections"] = [[129, 2], [128, 2], [128, 1], [129, 2], [128, 0]]
    check = rp.analysis.burst.check_plan
    assert check(_demo(btu), bursts).explained < 0.6
    c = check(_demo(layout), bursts)
    assert c.counts["none"] >= 3 and c.explained < 0.95

def _ideal(plan, origin, rate, seconds, every=7):
    """A burst every `every`th window over `seconds` of capture, its kind its tx type's word, at exact starts"""
    ws = plan.windows(origin, origin + seconds*plan.clock*(1 + rate))[::every]
    return [{"freq": w.freq, "start": (w.burst - origin)/(plan.clock*(1 + rate)), "length": 0.8*w.length/plan.clock,
             "kind": plan.tx_types[w.tx_type].fields["word"]} for w in ws]

def test_another_kinds_slot_and_the_clock_offset():
    plan = rp.plan.load("demo/mftdma")
    recs = _ideal(plan, 123456.0, 150e-6, 4.0) # (600 us over the capture: twice the tolerance)
    c = rp.analysis.burst.check_plan(plan, recs)
    assert c.explained == 1.0 and c.rate == pytest.approx(150e-6, abs=1e-6) and abs(rp.sync.track.wrap(c.origin - 123456.0, plan.sequences[0].duration)) < 50
    stale = rp.analysis.burst.check_plan(plan, recs, fit=False, origin=123456.0) # (the clock not followed)
    assert stale.counts["none"] > 0
    def swap(d):
        a, b = d["tx_types"]["128"]["fields"], d["tx_types"]["129"]["fields"]
        a["word"], b["word"] = b["word"], a["word"]
    c = rp.analysis.burst.check_plan(_demo(swap), recs, origin=123456.0, rate=150e-6, fit=False)
    assert c.counts["kind"] > 0 and c.counts["kind"] + c.counts["slot"] == len(recs)

def test_the_btu_is_made_exact_over_the_whole_capture():
    """learn_plan's coarse BTU is right to 1e-4 of itself: over 16000 BTUs that is more than half of one, so each
    start's count of BTUs would slip; the starts' line makes it exact"""
    rng = np.random.default_rng(1)
    q = 0.6e-3
    k = np.sort(rng.choice(16000, 500, replace=False))
    starts = 0.01 + k*q + rng.normal(0, 16e-6, len(k))
    got = rp.analysis.burst.plan._stretch(starts, q*(1 + 1e-4), 0.1)
    assert abs(got/q - 1) < 1e-6

def _sparse(seed, rate=30e-6, sec=30.0, use=0.02, origin=5e5):
    """Bursts in `use` of the demo plan's windows, at exact starts plus 5 us of jitter, their kinds known"""
    plan, rng = rp.plan.load("demo/mftdma"), np.random.default_rng(seed)
    ws = [w for w in plan.windows(origin, origin + sec*plan.clock*(1 + rate)) if rng.random() < use]
    return [{"freq": w.freq, "start": (w.burst - origin)/(plan.clock*(1 + rate)) + rng.normal(0, 5e-6),
             "length": 0.8*w.length/plan.clock, "kind": plan.tx_types[w.tx_type].fields["word"]} for w in ws]

def test_a_burst_of_a_known_kind_is_placed_in_its_kinds_slot_not_the_filler_beside_it():
    """A learned plan fills the BTUs no burst used with untyped single-BTU slots: a burst of a known kind is placed in its
    own kind's slot, not one BTU over in the filler (where it would overrun)"""
    B = rp.analysis.burst
    recs = _sparse(0)
    g = B.learn_plan(recs)
    assert B.check_plan(g.plan, recs).explained == 1.0

def test_sparse_bursts_still_give_the_btu():
    """Bursts in 4% of the slots, 16 us of jitter, 10 s: nearby starts sit hundreds of BTUs apart, their score's peaks
    narrower than a fixed grid of q steps over (3 of 8 seeds found the BTU on one); stepping evenly in 1/q finds it
    (8 of 8)"""
    B = rp.analysis.burst
    recs, rng = _sparse(0, sec=10.0, use=0.04), np.random.default_rng(2)
    for r in recs:
        r["start"] += rng.normal(0, 15e-6) # (16 us with _sparse's 5)
    g = B.learn_plan(recs)
    assert g.evidence["frame"] == pytest.approx(15e-3/(1 + 30e-6), rel=1e-5)
    assert B.check_plan(g.plan, recs).explained == 1.0

def test_a_carrier_of_one_kind_gives_its_frame():
    """The demo's 500 kBd carrier: six slots of one tx type, 2.4 ms each, in a 15 ms frame. A mean over the starts'
    nearby differences passes at 2.5 ms (2.4 and 4.8 within tol of 1 and 2 of it), whose grid the starts leave: the
    BTU is taken only where they sit on it, and the frame comes from it"""
    B = rp.analysis.burst
    recs = [r for r in _sparse(4, sec=2.0, use=0.5) if r["freq"] == 1.5e6]
    for r in recs:
        r["kind"] = None # (as demodulate gives them: one kind, by length)
    g = B.learn_plan(recs)
    assert g.evidence["frame"] == pytest.approx(15e-3/(1 + 30e-6), rel=1e-5)

def test_a_channel_maps_remapping_is_an_expression():
    """Bluetooth LE channel selection #1 (Core Vol 6 Part B 4.5.8.2) as a hop's carrier"""
    used = [0, 5, 9, 20, 36]
    u = "((k + 1)*hop) % 37"
    h = rp.plan.Hop(range(37), f"{u} if {u} in used else used[({u}) % len(used)]", {"hop": 7, "used": used})
    for k in range(80):
        w = (k + 1)*7 % 37
        assert h.index(k, 0) == (w if w in used else used[w % len(used)])

def test_the_second_channel_selection_is_an_expression_of_prn16():
    """Bluetooth LE channel selection #2 (Core Vol 6 Part B 4.5.8.3) as a hop's carrier, against Part C section 3's sample data:
    access address 0x8E89BED6 (the identifier is its two halves XORed: 0x305F), prn_e three rounds from the counter XOR the
    identifier, XOR the identifier again"""
    ident = (0x8E89BED6 >> 16 ^ 0x8E89BED6) & 0xFFFF
    assert ident == 0x305F
    e = "(prn16(k ^ ident, ident, 3) ^ ident)"
    carrier = f"{e} % 37 if {e} % 37 in used else used[(len(used)*{e}) >> 16]"
    all37 = list(range(37))
    h = rp.plan.Hop(range(37), carrier, {"ident": ident, "used": all37})
    assert [(h.index(k, 0)) for k in range(4)] == [25, 20, 6, 21] # table 3.1, the unmapped channels (all used)
    nine = [9, 10, 21, 22, 23, 33, 34, 35, 36]
    h = rp.plan.Hop(range(37), carrier, {"ident": ident, "used": nine})
    assert [h.index(k, 0) for k in (6, 7, 8)] == [23, 9, 34] # table 3.2: 23 is used; 14 and 17 are not, and remap to 9 and 34

@pytest.mark.parametrize("channel,bits", [(0, "00000010 01001101 00111101 11000011 11111000 11101100 01010010 11111010"),
                                          (2, "01001011 11101010 10000101 10111100 11100101 01100110 00001101 10101110"),
                                          (13, "10100111 10111000 01111111 00011101 10001010 01011111 01010100 00101101")])
def test_ble_whitening_matches_core_part_c(channel, bits):
    """Core Part C 4.1: the first 64 bits of the whitening sequence of a channel"""
    got = rp.sequence.load("ble_whiten", channel=channel).bits(64)
    assert "".join(str(int(b)) for b in got) == bits.replace(" ", "")


@pytest.mark.parametrize("block", [1 << 12, 1 << 30])
def test_by_plan_gives_the_schedule_and_nothing_else(block):
    """A burst in a slot nobody was assigned is found by its energy, and not by the plan"""
    Fs, btu = 1e6, int(10e-3*27e6)
    plan = rp._config.load_obj("plan", "test/schedule", {"base": "plan", "clock": 27e6, "tx_types": {"1": {}},
        "frame_types": {"1": {"duration": 4*btu, "btu": {"duration": btu, "bw": 100e3, "symbol_rate": 80e3},
                              "time_units": 4, "grid": [0], "sections": [[1, 3]]}},
        "sequences": {"0": {"start": 0, "duration": 4*btu, "center": 0, "count": 0,
                            "frames": [{"type": 1, "start": 0, "offset": 0}]}}})
    plan.assign(0, 0, 0, [(7, 1)], offset=1)
    rng = np.random.default_rng(2)
    x = 0.02*(rng.standard_normal(40000) + 1j*rng.standard_normal(40000)).astype(np.complex64)
    for at in (11000, 31000): # slot 1, assigned, and slot 3, not
        x[at:at + 6000] += np.exp(0.5j*np.pi*rng.integers(0, 4, 500)).repeat(12).astype(np.complex64)
    def run(gate):
        op = rp.sync.Bursts(plan=plan, origin=0.0, gate=gate, factor=6, win=64)
        out = []
        for blk in rp.source.Memory(x, Fs=Fs)(block):
            out += [b.ctx["burst"] for b in blk + op]
        return out
    assert [b.get("assignment") for b in run("plan")] == [7]
    if block > len(x):
        assert len(run("energy")) == 2


def test_a_plan_by_its_axes_is_the_controllers():
    short = rp._config.load_obj("plan", "test/axes", {"base": "plan", "period": 0.01, "slot": 0.001,
        "types": {"data": {"slots": 3, "offset": 1e-4, "fields": {"word": "a"}}},
        "grids": [{"f": [-100e3, 100e3], "symbol_rate": 80e3, "bw": 100e3, "layout": ["data*3", "free", "data*2"]}]})
    long = rp._config.load_obj("plan", "test/model", {"base": "plan", "clock": 27e6,
        "tx_types": {"1": {"btus": 3, "offset": 2700, "fields": {"word": "a"}}},
        "frame_types": {"1": {"duration": 270000, "btu": {"duration": 27000, "bw": 100e3, "symbol_rate": 80e3}, "time_units": 10,
                              "grid": [-100e3, 100e3], "sections": [[1, 2], [0, 0], [1, 1]]}},
        "sequences": {"0": {"start": 0, "duration": 270000, "center": 0, "count": 0, "frames": [{"type": 1}]}}})
    assert short.windows(0, 3*270000) == long.windows(0, 3*270000)
    assert short.carriers() == long.carriers()

def test_a_plan_in_time_alone_names_no_carrier():
    p = rp._config.load_obj("plan", "test/tdma", {"base": "plan", "period": 0.004, "slot": 0.001,
        "types": {"b": {}}, "grids": [{"symbol_rate": 18e3, "layout": ["b*4"]}]})
    assert [(w.freq, w.start) for w in p.windows(0, 108000)] == [(0.0, 27000*k) for k in range(4)]

@pytest.mark.parametrize("change, says", [({"grids": [{"symbol_rate": 1e3, "layout": ["nope"]}]}, "not one of"),
                                          ({"grids": [{"layout": ["b"]}]}, "needs a symbol_rate"),
                                          ({"frame_types": {}}, "not both")])
def test_a_plan_by_its_axes_says_what_is_wrong(change, says):
    obj = {"base": "plan", "period": 0.004, "slot": 0.001, "types": {"b": {}}, "grids": [{"symbol_rate": 1e3}], **change}
    with pytest.raises(Exception, match=says):
        rp._config.load_obj("plan", "test/bad", obj)
