"""The signals file: its form, what a new survey keeps, and identify's results put into it"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import rpps as rp
from rpps.cli import main
from rpps.signal import channel as ch

SOURCE = {"file": "cap.cf32", "Fs": 8e6, "cf": 1e9}

def box(mid, width=1e6, snr=20.0):
    return SimpleNamespace(mid=mid, width=width, snr=snr, baud_est=None, duty=1.0)

def result(name, mid, width=1e6, profile="dvbs/qpsk", merged=None):
    """What `_take` reads of a SignalID"""
    demod = None if profile is None else {"profile": profile, "params": {}, "offset": mid, "inverted_spectrum": False}
    unsolved = None if profile else SimpleNamespace(kind="fec", what="no code found")
    return SimpleNamespace(name=name, demod=demod, solved=profile is not None, unsolved=unsolved, summary=None, analog=None,
                           signal=SimpleNamespace(mid=mid, width=width, merged=merged))

def test_save_and_load(tmp_path):
    f = rp.analysis.SignalFile(SOURCE, [{"id": 1, "offset": 1e6, "width": 1e5}])
    f.save(tmp_path/"s.json")
    g = rp.analysis.SignalFile.load(tmp_path/"s.json")
    assert g.to_dict() == f.to_dict() and g.file == tmp_path/"cap.cf32" # (relative to the file)
    assert sum(line.startswith('    {"id"') for line in g.text().splitlines()) == 1 # (a signal a line)

@pytest.mark.parametrize("change, said", [
    (lambda o: o.update(rpps_signals=2), "rpps_signals"),
    (lambda o: o["source"].update(device="hackrf"), "one of them"),
    (lambda o: o["signals"].append(dict(o["signals"][0])), "id"),
    (lambda o: o["signals"][0].update(demod={}), "profile"),
])
def test_mistakes_are_said(tmp_path, change, said):
    obj = rp.analysis.SignalFile(SOURCE, [{"id": 1, "offset": 1e6, "width": 1e5}]).to_dict()
    obj = json.loads(json.dumps(obj))
    change(obj)
    (tmp_path/"s.json").write_text(json.dumps(obj))
    with pytest.raises(ValueError, match=said):
        rp.analysis.SignalFile.load(tmp_path/"s.json")

@pytest.mark.parametrize("change, said", [
    (lambda o: o.update(extra=1), "'extra'"),
    (lambda o: o["source"].update(colour="red"), "'colour'"),
    (lambda o: o["signals"][0].update(wdith=1), "'wdith'; did you mean 'width'"),
    (lambda o: o["signals"][0].update(received={"mesages": 1}), "'mesages'"),
    (lambda o: o["signals"][0].update(demod={"profile": "dvbs/qpsk", "from_later": 1}), "'from_later'"),
])
def test_unknown_keys_are_warned_about_and_dropped(tmp_path, change, said):
    obj = json.loads(json.dumps(rp.analysis.SignalFile(SOURCE, [{"id": 1, "offset": 1e6, "width": 1e5}]).to_dict()))
    change(obj)
    (tmp_path/"s.json").write_text(json.dumps(obj))
    with pytest.warns(rp.errors.ConfigWarning, match=said):
        f = rp.analysis.SignalFile.load(tmp_path/"s.json")
    text = f.text()
    assert not any(k in text for k in ("extra", "colour", "wdith", "mesages", "from_later"))

def test_a_new_survey_keeps_ids_and_what_was_filled_in():
    f = rp.analysis.SignalFile(SOURCE).update([box(-2e6), box(2e6)])
    assert [s["id"] for s in f.signals] == [1, 2]
    f.signals[0]["demod"] = {"profile": "dvbs/qpsk"}
    f.signals[1]["skip"] = True
    f.update([box(3.5e6), box(-2.01e6, snr=11.0)]) # one moved a little, one gone, one new
    assert [(s["id"], s["offset"]) for s in f.signals] == [(1, -2.01e6), (2, 2e6), (3, 3.5e6)]
    assert f.signals[0]["demod"] and f.signals[0]["snr"] == 11.0 and f.signals[1]["skip"]
    f.update([box(-2e6)]) # (the new one had nothing to keep)
    assert [s["id"] for s in f.signals] == [1, 2]

def test_a_box_whose_width_fluttered_keeps_its_id_when_asked_to():
    f = rp.analysis.SignalFile(SOURCE).update([box(1e6, 1e4)])
    assert [s["id"] for s in f.update([box(1.001e6, 3e4)]).signals] == [2]
    f = rp.analysis.SignalFile(SOURCE).update([box(1e6, 1e4)])
    f.update([box(1.001e6, 3e4)], near=True)
    assert f.found == {1} and [s["id"] for s in f.signals] == [1] and 1e4 < f.signals[0]["width"] < 1.2e4 # (follows slowly)
    f.update([], keep={1})
    assert f.found == set() and [s["id"] for s in f.signals] == [1]
    assert f.update([]).signals == []

@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_a_floor_and_the_signal_on_it(order):
    f = rp.analysis.SignalFile(SOURCE).update([box(1e6, 1e4)])
    both = [result("signal 1: floor", 1e6, 1e4, None), result("signal 4: on it", 1.001e6, 8e3)]
    taken = set()
    for k in order:
        assert f._take(1, both[k], taken) == 1
    assert [(s["id"], s["demod"]["profile"]) for s in f.signals] == [(1, "dvbs/qpsk")]

def test_what_receives_a_signal():
    f = rp.analysis.SignalFile(SOURCE, [
        {"id": 1, "offset": 1e6, "width": 1e5, "demod": {"profile": "dvbs/qpsk", "solved": True}},
        {"id": 2, "offset": 2e6, "width": 1e5, "demod": {"profile": None, "solved": False}},
        {"id": 3, "offset": 3e6, "width": 1e5, "demod": {"profile": "dvbs/qpsk"}, "skip": True}])
    assert [f.demod(s) for s in f.signals] == [{"profile": "dvbs/qpsk", "offset": 1e6}, None, None]

def test_results_of_split_and_joined_boxes():
    f = rp.analysis.SignalFile(SOURCE).update([box(-1e6), box(0.1e6, 2e5), box(0.35e6, 2e5), box(2e6)])
    taken = set()
    assert f._take(1, result("signal 0.1: x", -1.2e6, 4e5), taken) == 1 # two carriers in one box
    assert f._take(1, result("signal 0.2: x", -0.8e6, 4e5, None), taken) == 5
    assert f._take(2, result("signal 1: x", 0.22e6, 4.5e5, merged=([(0.1e6, 2e5), (0.35e6, 2e5)], None)), taken) == 2
    assert [(s["id"], s["offset"]) for s in f.signals] == [(1, -1.2e6), (2, 0.22e6), (4, 2e6), (5, -0.8e6)]
    assert f.signals[3]["demod"] == {"profile": None, "solved": False, "unsolved": "fec: no code found"}
    # the survey that follows sees the one box again: what identify made of it stays, and no box is put over it
    f.update([box(-1e6), box(2e6)])
    assert [s["id"] for s in f.signals] == [1, 2, 4, 5]

def test_survey_identify_and_receive(tmp_path, capsys):
    p = rp.profile.load("ccsds/tm_rs", depth=2)
    bits = np.random.default_rng(0).integers(0, 2, 8*223*2*12).astype(bool)
    w = p.tx()(rp.Data(bits, Fs=1e6, sps=1, flush=True))
    x = np.asarray(w.data, np.complex64)
    x = x*np.exp(2j*np.pi*0.125*np.arange(len(x))).astype(np.complex64) # up an eighth of the sample rate
    x = rp.Data(x, Fs=w.Fs, flush=True) + ch.AWGN(esn0_db=20, power=float(np.mean(np.abs(x)**2)), seed=1)
    np.asarray(x.data, np.complex64).tofile(tmp_path/"cap.cf32")
    out = str(tmp_path/"s.json")
    survey = ["survey", str(tmp_path/"cap.cf32"), "--fs", str(w.Fs), "-o", out]
    assert main(survey) == 0
    assert main(["identify", out, "--quiet", "--jobs", "1"]) == 0
    f = rp.analysis.SignalFile.load(out)
    assert f.source["file"] == "cap.cf32"
    (d,) = [f.demod(s) for s in f.signals if f.demod(s)]
    assert d["profile"] == "ccsds/tm_rs"
    dec = rp.profile.Decoder.from_demod(d, f.source["Fs"])
    got = dec.feed(np.fromfile(f.file, np.complex64)) + dec.close()
    assert got and all(m.crc_ok is not False for m in got)
    capsys.readouterr()
    assert main(["identify", out, "--quiet"]) == 0 and "0 identified" in capsys.readouterr().out
    assert main(survey) == 0 and rp.analysis.SignalFile.load(out).to_dict() == f.to_dict()
    assert main(["survey", str(tmp_path/"cap.cf32"), "--fs", "1e6", "-o", out]) == 1 # another source: not overwritten
    assert main(["identify", out, "--fs", "1e6"]) == 1

def test_counts_a_channel():
    got = {"messages": 5, "good": 4, "failed": 1, "bits": 80, "dropped": 0}
    f = rp.analysis.SignalFile(SOURCE, [
        {"id": 1, "offset": 1e6, "width": 1e4, "demod": {"profile": "p25/tsdu"}, "received": got},
        {"id": 2, "offset": 1.001e6, "width": 3e4, "demod": {"profile": None, "solved": False}},
        {"id": 3, "offset": 1.0005e6, "width": 1e4, "demod": {"profile": "p25/tsdu"}, "received": got},
        {"id": 4, "offset": 2e6, "width": 1e4, "demod": {"profile": None, "solved": False}},
        {"id": 5, "offset": 3e6, "width": 1e4}])
    a, b = f.summary()
    assert (a["profile"], a["ids"], a["received"]["messages"]) == ("p25/tsdu", [1, 2, 3], 10)
    assert (b["profile"], b["ids"], b["received"]) == (None, [4], {})
    f.update([]) # (what was received stays with it)
    assert [s["id"] for s in f.signals] == [1, 2, 3, 4]
    with pytest.warns(rp.errors.ConfigWarning, match="mesages"):
        rp.analysis.SignalFile(SOURCE, [{"id": 1, "offset": 0.0, "width": 1.0, "received": {"mesages": 1}}])

def test_a_stream_followed_gives_a_bursting_carrier_one_id():
    f = rp.analysis.SignalFile(SOURCE).update([box(1e6, 1e6)], near=True)
    for pieces in ([box(0.7e6, 5e4)], [box(1.3e6, 2e5), box(0.9e6, 4e4)], [], [box(1.05e6, 8e5)]):
        f.update(pieces, near=True, keep={1})
        assert [s["id"] for s in f.signals] == [1] and (not pieces or f.found == {1})

def test_a_stream_followed_gives_a_steady_carrier_inside_another_its_own_id():
    f = rp.analysis.SignalFile(SOURCE).update([box(1e6, 1e6)], near=True)
    n = rp.analysis.settings.signalfile.LOOKS
    for k in range(n):
        f.update([box(1e6, 1e6), box(1.2e6, 3e4)], near=True, keep={1})
    assert [s["id"] for s in f.signals] == [1, 2] and f.found == {1, 2}

def test_a_stream_followed_keeps_one_id_for_a_signal_that_is_sometimes_narrow():
    """An FM station is its carrier alone while its audio is quiet: steady, inside its band, and never there with it"""
    s = rp.analysis.settings.signalfile
    f = rp.analysis.SignalFile(SOURCE).update([box(1e6, 2e5)], near=True)
    for _ in range(3):
        for _ in range(s.LOOKS + 10):
            f.update([box(1.01e6, 1e4)], near=True, keep={1})
            assert [e["id"] for e in f.signals] == [1] and f.found == {1}
        for _ in range(10):
            f.update([box(1e6, 2e5)], near=True, keep={1})
            assert [e["id"] for e in f.signals] == [1]

def test_a_stream_followed_gives_a_carrier_left_behind_by_a_wider_signal_its_own_id():
    s = rp.analysis.settings.signalfile
    f = rp.analysis.SignalFile(SOURCE).update([box(1e6, 2e5)], near=True)
    for _ in range(s.ALONE + s.LOOKS):
        f.update([box(1.01e6, 1e4)], near=True, keep={1})
    assert [e["id"] for e in f.signals] == [1, 2]
