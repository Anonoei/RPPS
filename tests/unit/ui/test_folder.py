"""A monitor's folder followed (rpps.ui.folder), and nothing of rpps built on rpps.ui"""
import json
from pathlib import Path

import pytest

import rpps as rp
from rpps.ui import settings
from rpps.ui.folder import Folder, Lines


def write(path, *objs, mode="a"):
    with open(path, mode) as f:
        for o in objs:
            f.write(json.dumps(o) + "\n")

def signals(path, *entries):
    (path/"signals.json").write_text(json.dumps({"rpps_signals": 1, "source": {"Fs": 2e6, "cf": 1e8}, "signals": list(entries)}))

APPEARED = {"event": "appeared", "id": 1, "time": 0.5, "offset": 1e5, "width": 2e4, "snr": 12.0}

def test_a_folder_is_followed_as_it_grows(tmp_path):
    signals(tmp_path, {"id": 1, "offset": 1e5, "width": 2e4})
    write(tmp_path/"status.jsonl", APPEARED)
    f = Folder(tmp_path)
    first = f.poll()
    assert first["monitor"]["cf"] == 1e8 and first["monitor"]["time"] == 0.5
    assert first["signals"][0]["present"] and first["spans"][0]["to"] is None
    assert f.poll() is None # nothing written since
    write(tmp_path/"status.jsonl", {"event": "identified", "id": 1, "time": 1.0, "profile": "ble/adv", "unsolved": None},
          {"event": "receiving", "id": 1, "time": 1.0, "state": "starting", "profile": "ble/adv", "folder": "/elsewhere/run/1_a"},
          {"event": "status", "id": 1, "time": 2.0, "state": "locked", "messages": 3, "good": 2, "failed": 1, "bits": 24},
          {"event": "gone", "id": 1, "time": 3.0})
    update = f.poll()
    s = update["signals"][0]
    assert (s["profile"], s["state"], s["good"], s["failed"], s["present"]) == ("ble/adv", "locked", 2, 1, False)
    assert s["folder"] == "1_a" # by name: the folder may have been copied here
    assert update["spans"] == [{"n": 1, "id": 1, "from": 0.5, "to": 3.0, "offset": 1e5, "width": 2e4}]
    assert not f.state()["monitor"]["ended"]
    write(tmp_path/"status.jsonl", {"event": "end", "id": 1, "time": 4.0, "state": "locked"})
    assert f.poll()["monitor"]["ended"] and f.signals[1]["state"] == "stopped"

def test_an_analog_station_is_named(tmp_path):
    write(tmp_path/"status.jsonl", APPEARED,
          {"event": "identified", "id": 1, "time": 1.0, "profile": None, "unsolved": None, "analog": "FM broadcast"})
    f = Folder(tmp_path)
    f.poll()
    assert f.signals[1]["analog"] == "FM broadcast" and f.signals[1]["profile"] is None

def test_a_signal_a_station_took_in_is_marked(tmp_path):
    write(tmp_path/"status.jsonl", APPEARED, {**APPEARED, "id": 2}, {"event": "gone", "id": 2, "time": 2.0, "folded": True})
    f = Folder(tmp_path)
    f.poll()
    assert (f.signals[1]["folded"], f.signals[2]["folded"]) == (False, True)

def test_the_spectrums_rows_are_followed_through_a_rewrite(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.folder, "ROWS", 4)
    row = lambda t: {"time": t, "lo": -90.0, "hi": -20.0, "mean": "AAA=", "peak": "//8="}
    write(tmp_path/"status.jsonl", APPEARED)
    write(tmp_path/"spectrum.jsonl", *map(row, range(6)), {"time": 7, "lo": "x"})
    f = Folder(tmp_path)
    assert [r["time"] for r in f.poll()["spectrum"]] == [2, 3, 4, 5]
    assert f.poll() is None
    write(tmp_path/"spectrum.jsonl", *map(row, range(4, 8)), mode="w") # written again, without the oldest
    assert [r["time"] for r in f.poll()["spectrum"]] == [6, 7]
    assert [r["time"] for r in f.state()["spectrum"]] == [4, 5, 6, 7]

def test_a_run_begun_again_starts_over(tmp_path):
    write(tmp_path/"status.jsonl", APPEARED, {**APPEARED, "id": 2})
    f = Folder(tmp_path)
    f.poll()
    write(tmp_path/"status.jsonl", {**APPEARED, "id": 7}, mode="w")
    update = f.poll()
    assert update["reset"] and [s["id"] for s in update["signals"]] == [7]

def test_a_line_half_written_waits_and_a_bad_one_is_passed_over(tmp_path):
    path = tmp_path/"m.jsonl"
    path.write_text('{"a": NaN}\nnot json\n{"b": ')
    lines = Lines(path)
    assert lines.read() == [{"a": None}] # (a browser reads no NaN)
    with open(path, "a") as f:
        f.write('2}\n')
    assert lines.read() == [{"b": 2}]

def test_the_newest_messages_come_first_then_what_follows(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.folder, "TAIL", 3)
    monkeypatch.setattr(settings.folder, "TAIL_BYTES", 64)
    (tmp_path/"1_a").mkdir()
    write(tmp_path/"1_a"/"messages.jsonl", *({"n": i} for i in range(50)))
    write(tmp_path/"status.jsonl", {"event": "receiving", "id": 1, "time": 1.0, "folder": "1_a"})
    f = Folder(tmp_path)
    f.poll()
    tail = f.tail(1)
    assert [m["n"] for m in tail.read()] == [47, 48, 49]
    write(tmp_path/"1_a"/"messages.jsonl", {"n": 50})
    assert tail.read() == [{"n": 50}]
    assert f.tail(2) is None

def test_what_is_no_monitor_folder_is_refused(tmp_path):
    with pytest.raises(ValueError, match="rpps monitor"):
        Folder(tmp_path)

def test_nothing_imports_the_ui_but_the_command_line():
    src = Path(rp.__file__).resolve().parent
    bad = [str(p.relative_to(src)) for p in src.rglob("*.py") if p.relative_to(src).parts[0] not in ("ui", "cli")
           and any(w in p.read_text(encoding="utf-8") for w in ("rpps.ui", "from .ui", "from ..ui", "import ui"))]
    assert not bad, bad

def test_the_clock_moves_on_a_clock_line_and_on_the_spectrums_rows(tmp_path):
    write(tmp_path/"status.jsonl", APPEARED)
    f = Folder(tmp_path)
    f.poll()
    write(tmp_path/"status.jsonl", {"event": "clock", "time": 9.0}) # (nothing changed: status lines come only on change)
    assert f.poll()["monitor"]["time"] == 9.0 and f.poll() is None
    write(tmp_path/"spectrum.jsonl", {"time": 11.5, "lo": -90.0, "hi": -20.0, "mean": "AAA=", "peak": "//8="})
    assert f.poll()["monitor"]["time"] == 11.5

def test_the_sources_state_is_the_last_health_line(tmp_path):
    lines = [{"event": "health", "time": t, "samples": n, "rate": None, "lost": 0, "peak_dbfs": -6.0, "overload": 0.0,
              "gain_db": 32, "unlocked": False, "paused": False} for t, n in ((0.0, 65536), (1.0, 1_114_112))]
    (tmp_path/"status.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    f = Folder(tmp_path)
    f.poll()
    health = f.state()["monitor"]["health"]
    assert health["samples"] == 1_114_112 and health["gain_db"] == 32 and set(health) == set(lines[-1]) - {"event", "time"}

def test_a_bursts_span_grows_in_place_and_marks_the_signal_bursty(tmp_path):
    burst = {"event": "burst", "id": 1, "time": 0.7, "from": 0.4, "to": 0.45, "offset": 1.1e5, "width": 3e4}
    write(tmp_path/"status.jsonl", APPEARED, burst)
    f = Folder(tmp_path)
    update = f.poll()
    assert update["signals"][0]["bursty"]
    first = next(s for s in update["spans"] if s.get("burst"))
    assert (first["from"], first["to"], first["offset"], first["width"]) == (0.4, 0.45, 1.1e5, 3e4)
    write(tmp_path/"status.jsonl", {**burst, "to": 0.6}, {**burst, "from": 1.0, "to": 1.1})
    spans = f.poll()["spans"]
    assert [(s["n"] == first["n"], s["from"], s["to"]) for s in spans] == [(True, 0.4, 0.6), (False, 1.0, 1.1)]

def test_bursts_past_the_spans_kept_are_forgotten(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.folder, "SPANS", 3)
    write(tmp_path/"status.jsonl", APPEARED,
          *({"event": "burst", "id": 1, "time": t, "from": t, "to": t + 0.1, "offset": 1e5, "width": 2e4} for t in range(6)))
    f = Folder(tmp_path)
    f.poll()
    assert len(f.spans) == 3 and set(f._bursts) == {(1, 3), (1, 4), (1, 5)}

def test_a_signal_of_a_file_run_with_no_samples_kept_is_found_in_the_file(tmp_path):
    """The Monitor can open it from the file the run read: where it is, round it, and when"""
    (tmp_path/"signals.json").write_text(json.dumps({"rpps_signals": 1, "source": {"file": "a.sigmf-data", "Fs": 2e6, "cf": 1e8},
                                                      "signals": [{"id": 1, "offset": 1e5, "width": 2e4}]}))
    write(tmp_path/"status.jsonl", APPEARED, {"event": "gone", "id": 1, "time": 3.0})
    f = Folder(tmp_path)
    f.poll()
    assert f.signals[1]["source"] and not f.signals[1]["capture"]
    path, low, high, first, last = f.source_cut(1)
    assert path == tmp_path/"a.sigmf-meta" and low < 1e5 - 1e4 and high > 1e5 + 1e4 and (first, last) == (0.5, 3.0)
    with pytest.raises(ValueError):
        f.source_cut(2)

def test_a_radios_run_has_no_file_to_cut_from(tmp_path):
    signals(tmp_path, {"id": 1, "offset": 1e5, "width": 2e4})
    write(tmp_path/"status.jsonl", APPEARED)
    f = Folder(tmp_path)
    f.poll()
    assert not f.signals[1]["source"]
    with pytest.raises(ValueError, match="--keep"):
        f.source_cut(1)

def test_a_recording_a_killed_run_made_is_the_signals_though_signals_json_never_said(tmp_path):
    """A run killed before it wrote signals.json again leaves captures/<id>.sigmf on disk with no `capture` key"""
    signals(tmp_path, {"id": 1, "offset": 1e5, "width": 2e4}, {"id": 2, "offset": 2e5, "width": 2e4})
    (tmp_path/"captures").mkdir()
    (tmp_path/"captures"/"2.sigmf-meta").write_text("{}")
    (tmp_path/"captures"/"2.sigmf-data").write_bytes(b"")
    f = Folder(tmp_path)
    f.poll()
    assert [f.signals[k]["capture"] for k in (1, 2)] == [False, True]
    assert f.capture(2) == tmp_path/"captures"/"2.sigmf"
    with pytest.raises(ValueError, match="no samples"):
        f.capture(1)
