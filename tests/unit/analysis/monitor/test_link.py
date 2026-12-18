"""What a monitor and a signals file do with a profile's link (rp.links): the other direction of a signal, hopping,
how long a signal is held, what is one network"""
from types import SimpleNamespace

import numpy as np
import pytest

import rpps as rp
from rpps.analysis.monitor import ask, links
from rpps.analysis.monitor.monitor import Monitor
from rpps.analysis.monitor.tracks import Track
from rpps.profile._check import send


def both_directions(seconds, Fs=4.608e6):
    """A DECT channel: the base station's burst in the first half of each 10 ms frame, a handset's in the second"""
    r = np.random.default_rng(5)
    n = int(seconds*Fs)
    y = (0.02*(r.standard_normal(n) + 1j*r.standard_normal(n))).astype(np.complex64)
    for k, name in enumerate(("dect/rfp", "dect/pp")):
        x = np.concatenate([np.asarray(p.data).reshape(-1) for p in send(name, {}, {"bytes": 5, "frames": 1}, 1.152e6, [])])
        x = (x/np.abs(x).max()).astype(np.complex64)
        step = int(0.010*Fs)
        for a in range(2000 + k*step//2, n - len(x), step):
            y[a:a + len(x)] += x
    return y, Fs

def test_the_other_direction_on_a_signals_channel_is_received_too(tmp_path):
    y, Fs = both_directions(2.5)
    rp.analysis.SignalFile({"file": "stream", "Fs": Fs}, [
        {"id": 1, "offset": 0.0, "width": 1.3e6, "demod": {"profile": "dect/rfp"}}]).save(tmp_path/"signals.json")
    events = []
    mon = Monitor(Fs, tmp_path, capture=0.3, jobs=1, report=lambda e, k, i: events.append((e, k, i)))
    for i in range(0, len(y), 65536):
        mon.feed(y[i:i + 65536])
    mon.close()
    f = rp.analysis.SignalFile.load(tmp_path/"signals.json")
    other, = [s for s in f.signals if "pair" in s]
    assert other["demod"]["profile"] == "dect/pp" and other["pair"] == 1
    base = next(s for s in f.signals if s["id"] == 1)
    assert base["received"]["good"] > 100 and other["received"]["good"] > 100

def test_what_a_link_says():
    assert links.of("dect/rfp")["pairs"] == ("dect/pp",) and links.of("dect/rfp")["same"]
    assert not links.of("tetra/uplink")["same"] # (fdd)
    assert links.following("ble/adv") and not links.following("dvbs2/normal")
    assert links.of("dvbrcs2/return")["plan"] == "builder/dvbrcs2/forward"
    assert links.of("dvbs2/normal")["plan"] is None
    assert links.of("no/such")["pairs"] == ()

def test_a_profile_learned_brings_its_other_direction():
    ids = SimpleNamespace(known=[])
    ask.Identifier.learn(ids, {"profile": "tetra/uplink", "offset": 12e3})
    assert [d["profile"] for d in ids.known] == ["tetra/uplink", "tetra/downlink", "tetra/downlink_f", "tetra/downlink_hd", "tetra/downlink_sync"]
    ask.Identifier.learn(ids, {"profile": "tetra/uplink", "offset": 37e3})
    assert len(ids.known) == 5

def test_a_hopping_profile_is_learned_without_its_channel():
    ids = SimpleNamespace(known=[])
    ask.Identifier.learn(ids, {"profile": "ble/adv", "offset": 0.0, "params": {"channel": 37, "sps": 4}})
    assert ids.known == [{"profile": "ble/adv", "params": {"sps": 4}}]
    assert links.anywhere({"profile": "dvbs2/normal", "params": {"sps": 4}}) == {"profile": "dvbs2/normal", "params": {"sps": 4}}

@pytest.mark.parametrize("checks,held,hops", [
    ([True], False, True), ([True, True], False, True), ([True, True, True], True, True),
    ([], False, False), ([None], False, False), ([True, False], False, False), ([True, True, True, False], True, True),
])
def test_what_a_trial_has_to_read(checks, held, hops):
    msgs = [SimpleNamespace(crc_ok=c) for c in checks]
    assert ask._reads(msgs, False) is held and ask._reads(msgs, True) is hops

def test_how_long_a_signal_is_held(tmp_path):
    mon = SimpleNamespace(hold=2.0, _hold_given=False)
    of = lambda profile: Monitor._holds(mon, {"demod": {"profile": profile}}, Track())
    s = rp.analysis.settings.monitor.HOLD_BY
    assert of(None) == Monitor._holds(mon, {}, Track()) == 2.0
    assert of("dvbs2/normal") == s["continuous"] and of("dect/rfp") == s["burst"]
    mon._hold_given = True
    assert of("dect/rfp") == 2.0

def test_an_identified_return_link_says_where_its_time_plan_is():
    events = []
    mon = SimpleNamespace(report=lambda e, k, i: events.append(i), position=0, Fs=1.0)
    Monitor._tell(mon, "identified", 1, profile="dvbrcs2/return", unsolved=None)
    Monitor._tell(mon, "identified", 2, profile="dvbs2/normal", unsolved=None)
    assert events[0]["plan"] == "builder/dvbrcs2/forward" and "plan" not in events[1]

def signals(*of):
    return rp.analysis.SignalFile({"file": "stream", "Fs": 20e6}, [
        {"id": n + 1, "offset": f, "width": 1e6, "demod": {"profile": p}} for n, (p, f) in enumerate(of)])

def test_a_hopping_profile_on_several_channels_is_one_signal():
    f = signals(("ble/adv", -5e6), ("ble/adv", 0.0), ("ble/adv", 0.1e6), ("ble/adv", 6e6))
    assert f.groups() == [{"kind": "hopping", "profile": "ble/adv", "ids": [1, 2, 3, 4], "offsets": [-5e6, 0.0, 6e6]}]

def test_mf_tdma_carriers_are_one_network():
    f = signals(("dvbrcs2/return", -2e6), ("dvbrcs2/return", 2e6), ("dvbs2/normal", 6e6))
    assert [(g["kind"], g["profile"], g["ids"]) for g in f.groups()] == [("network", "dvbrcs2/return", [1, 2])]

def test_signals_that_are_no_group():
    assert signals(("dvbs2/normal", -5e6), ("dvbs2/normal", 5e6)).groups() == [] # (two carriers, each on its own)
    assert signals(("ble/adv", 0.0), ("ble/adv", 0.1e6)).groups() == []          # (one channel)
    assert signals(("no/such", -5e6), ("no/such", 5e6)).groups() == []

def test_a_box_is_not_the_other_directions():
    f = signals(("dect/rfp", 0.0))
    f.add(0.0, 1e6, demod={"profile": "dect/pp"}, pair=1)
    box = SimpleNamespace(mid=0.0, width=1e6, snr=20.0, baud_est=None, duty=0.4)
    for near in (True, False):
        f.update([box], near=near)
        assert f.found == {1} and [(s["id"], s.get("pair")) for s in f.signals] == [(1, None), (2, 1)]

def test_a_hopping_profile_is_received_on_its_next_channel(tmp_path):
    """Short packets far apart on a second channel: too little to identify from, taken by the profile received on the first"""
    Fs, sps, seconds = 8e6, 8, 4.0
    r = np.random.default_rng(5)
    n = int(seconds*Fs)
    y = (0.02*(r.standard_normal(n) + 1j*r.standard_normal(n))).astype(np.complex64)
    x = np.concatenate([np.asarray(p.data).reshape(-1) for p in send("ble/adv", {"sps": sps}, {"bytes": 20, "frames": 1}, 1e6, [])])
    x = (x/np.abs(x).max()).astype(np.complex64)
    for offset, first, every in ((-2e6, 0.05, 0.01), (2e6, 1.5, 0.23)):
        for t in np.arange(first, seconds - 0.1, every):
            a = int(t*Fs)
            y[a:a + len(x)] += x*np.exp(2j*np.pi*offset/Fs*np.arange(a, a + len(x))).astype(np.complex64)
    rp.analysis.SignalFile({"file": "stream", "Fs": Fs}, [
        {"id": 1, "offset": -2e6, "width": 1.2e6, "demod": {"profile": "ble/adv"}}]).save(tmp_path/"signals.json")
    events = []
    mon = Monitor(Fs, tmp_path, capture=1.0, jobs=1, report=lambda e, k, i: events.append((e, k, i)))
    for i in range(0, len(y), 65536):
        mon.feed(y[i:i + 65536])
    mon.close()
    found, = [(k, i) for e, k, i in events if e == "identified"]
    assert found[1]["profile"] == "ble/adv" and found[1]["known"]
    assert found[1]["time"] < seconds - 0.5 # (as it came, not from what was held at the end)
    assert [(g["kind"], len(g["offsets"])) for g in mon.file.groups()] == [("hopping", 2)]
