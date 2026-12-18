"""rpps.ui.figures: every plot gives a figure the page can draw, and says why where it cannot"""
import json

import numpy as np
import pytest

from rpps.ui import figures
from rpps.ui.plots import Plot

rng = np.random.default_rng(3)
N = 1 << 16
QPSK = np.exp(1j*np.pi*(np.arange(4)/2 + 0.25))

def samples():
    return (np.exp(2j*np.pi*0.05*np.arange(N)) + 0.05*(rng.standard_normal(N) + 1j*rng.standard_normal(N))).astype(np.complex64)

def bursty():
    x = 0.02*(rng.standard_normal(N*4) + 1j*rng.standard_normal(N*4))
    for k in range(20):
        a = k*12000 + 2000
        x[a:a + 5000] += np.exp(2j*np.pi*(0.1 if k % 2 else -0.2)*np.arange(5000))
    return x.astype(np.complex64)

def symbols():
    return (QPSK[rng.integers(0, 4, 8192)] + 0.05*(rng.standard_normal(8192) + 1j*rng.standard_normal(8192))).astype(np.complex64)

def bits():
    return rng.integers(0, 2, N).astype(np.uint8)

MESSAGES = [{"sample": k*1000, "kind": "frame", "crc_ok": k % 3 > 0, "fields": {"type": k % 2}} for k in range(30)]
CASES = [(Plot.AMPLITUDE, samples, {}), (Plot.PHASE, samples, {}), (Plot.FREQUENCY, samples, {}), (Plot.EYE, samples, {}),
         (Plot.ANALOG, samples, {}), (Plot.PERSISTENCE, samples, {}), (Plot.LINES, samples, {"law": "squared"}),
         (Plot.CYCLIC, samples, {}), (Plot.OFDM, samples, {}), (Plot.AUTOCORRELATION, bits, {}), (Plot.AUTOCORRELATION, samples, {}),
         (Plot.SYNC, bits, {"word": "0x7e"}), (Plot.SYNC, symbols, {"word": "0x7e"}), (Plot.COLUMNS, bits, {"width": "64"}),
         (Plot.EVM, symbols, {}), (Plot.SOFT, symbols, {}), (Plot.SYMBOL_RASTER, symbols, {}), (Plot.IMPULSE, symbols, {}),
         (Plot.BURSTS, bursty, {}), (Plot.HOPS, bursty, {}), (Plot.TIME_PLAN, bursty, {"period": "24"}), (Plot.BURST_STATS, bursty, {}),
         (Plot.TIMELINE, bits, {})]

def drawn(plot, x, asked, Fs=1e6):
    look = figures.Look(x, Fs, 8, asked, MESSAGES, lambda name: QPSK, ("qpsk",))
    return json.loads(figures.draw(plot, look))

def test_every_figure_is_tried():
    assert {plot for plot, *_ in CASES} == set(figures.FIGURES)

@pytest.mark.parametrize("plot, of, asked", CASES, ids=[f"{p}-{f.__name__}" for p, f, _ in CASES])
def test_a_figure_has_panels_to_draw(plot, of, asked):
    out = drawn(plot, of(), asked)
    assert out["panels"], out["note"]
    for p in out["panels"]:
        assert p["series"] and p["x"]["hi"] != p["x"]["lo"] and p["y"]["hi"] != p["y"]["lo"]

@pytest.mark.parametrize("plot", sorted(figures.FIGURES))
def test_a_figure_of_nothing_says_why(plot):
    look = figures.Look(np.zeros(0, np.complex64), 1e6, 8, {}, [], lambda name: QPSK, ())
    out = json.loads(figures.draw(plot, look))
    assert out["panels"] or out["note"]

def test_controls_stay_when_what_was_typed_cannot_be_used():
    out = drawn(Plot.SYNC, bits(), {"word": "not a word"})
    assert not out["panels"] and "hex" in out["note"] and out["controls"][0]["value"] == "not a word"

def test_the_page_draws_the_figures_there_are():
    from pathlib import Path
    js = (Path(figures.__file__).parent/"static"/"figure.js").read_text()
    named = js[js.index("new Set([") + 9:js.index("]);")]
    assert set(json.loads(f"[{named}]")) == set(figures.FIGURES)

def test_an_axis_may_run_down():
    from rpps.ui.figures import axis
    assert (axis(40, 0)["lo"], axis(40, 0)["hi"]) == (40, 0)
    assert (axis(3, 3)["lo"], axis(3, 3)["hi"]) == (2.5, 3.5)

def test_an_eye_finds_the_rate_nobody_gave():
    import json

    from rpps.ui import figures
    from rpps.ui.plots import Plot
    rng = np.random.default_rng(2)
    u = np.zeros(160000, complex)
    u[::8] = (rng.choice([-1, 1], 20000) + 1j*rng.choice([-1, 1], 20000))
    k = np.arange(-80, 81)/8
    x = np.convolve(u, np.sinc(k)*np.hanning(161), "same")
    look = figures.Look(x.astype(np.complex64), 800e3, 4.0, {}, assumed=True)
    said = json.loads(figures.draw(Plot.EYE, look))
    assert "8 samples a symbol, from the envelope" in said["note"]

def test_time_is_counted_from_where_the_view_begins():
    x = np.exp(0.3j*np.arange(4000)).astype(np.complex64)
    look = figures.Look(x, 1000.0, 4.0, {}, start=4300)
    p = json.loads(figures.draw(Plot.FREQUENCY, look))["panels"][0]
    assert p["x"]["lo"] == pytest.approx(4.3) and p["x"]["hi"] == pytest.approx(8.3)

def test_boxes_left_out_are_said(monkeypatch):
    from rpps.analysis.figures import Bursts
    from rpps.ui import settings
    monkeypatch.setattr(settings.figures, "BOXES", 5)
    t0 = np.arange(12.0)
    b = Bursts(t0, t0 + 0.5, np.zeros(12), np.full(12, 10.0), np.full(12, 20.0), np.zeros(12, int), np.zeros(1), 12.0)
    look = figures.Look(np.zeros(12000, np.complex64), 1000.0, 4.0, {}, found=lambda find: b)
    said = json.loads(figures.draw(Plot.BURSTS, look))
    assert "the first 5 bursts are drawn" in said["note"]

def test_burst_views_of_the_same_samples_look_once(tmp_path, monkeypatch):
    from rpps.analysis import figures as F
    from rpps.ui.workbench import Workbench
    path = tmp_path/"x.cf32"
    np.exp(0.3j*np.arange(50000)).astype(np.complex64).tofile(path)
    calls, real = [], F.bursts
    monkeypatch.setattr(F, "bursts", lambda *a: calls.append(1) or real(*a))
    with Workbench(path, fs=1e6) as w:
        for plot in ("bursts", "time_plan", "burst_stats"):
            w.view(0, plot)
    assert len(calls) == 1

def test_a_long_trace_keeps_a_short_event_and_gives_it_whole_when_zoomed_to():
    x = np.full(400000, 0.1, np.complex64)
    x[123456] = 5
    def line(**asked):
        return json.loads(figures.draw(Plot.AMPLITUDE, figures.Look(x, 1e6, 4.0, asked)))["panels"][0]
    whole = line()
    s = whole["series"][0]
    assert len(s["y"]) <= 1 << 14 and max(s["y"]) == 5
    near = line(view={"0": [0.1230, 0.1240]})
    s = near["series"][0]
    assert "x" not in s and s["dx"] == pytest.approx(1e-6) and 900 < len(s["y"]) < 1100 and max(s["y"]) == 5
    assert near["x"] == whole["x"] and near["y"] == whole["y"] # (the axes are the whole trace's: the zoom holds)

def _run():
    import base64
    b64 = lambda v: base64.b64encode(np.asarray(v, np.uint8).tobytes()).decode()
    rows = [{"time": k/2, "lo": -90.0, "hi": -20.0, "mean": b64(np.r_[np.full(32, 20), np.full(32, 200)]), "peak": b64(np.full(64, 230))} for k in range(40)]
    spans = [{"n": k, "id": k % 2, "from": k*0.5, "to": k*0.5 + 0.2, "offset": (-1)**k*100e3, "width": 20e3} for k in range(40)]
    spans.append({"n": 99, "id": 0, "from": 19.9, "to": None, "offset": 100e3, "width": 20e3}) # (still there)
    return {"monitor": {"Fs": 1e6, "time": 20.0}, "signals": [{"id": 0, "snr": 20.0}, {"id": 1, "snr": None}], "spans": spans, "spectrum": rows}

@pytest.mark.parametrize("plot", sorted(figures.RUN_FIGURES))
def test_every_plot_of_a_run_draws(plot):
    made = figures.of_run(plot, _run(), {"period": "1000"})
    assert made["panels"], made["note"]
    json.dumps(made, allow_nan=False)

@pytest.mark.parametrize("run", [None, {"monitor": {"Fs": None, "time": 0.0}, "signals": [], "spans": [], "spectrum": []}])
@pytest.mark.parametrize("plot", sorted(figures.RUN_FIGURES))
def test_a_plot_of_no_run_says_why(plot, run):
    made = figures.of_run(plot, run, {})
    assert not made["panels"] and made["note"]

def test_a_bursty_signal_counts_its_bursts_not_its_own_span():
    run = _run()
    run["signals"] = [{"id": 0, "snr": 20.0, "bursty": True}]
    span = {"id": 0, "offset": 0.0, "width": 1e4}
    run["spans"] = [{**span, "n": 0, "from": 0.0, "to": 9.0}, {**span, "n": 1, "from": 1.0, "to": 2.0, "burst": True}, {**span, "n": 2, "from": 5.0, "to": 6.0, "burst": True}]
    assert figures._run_bursts(run).t0.tolist() == [1.0, 5.0]

def test_the_plot_menu_has_every_view_the_workbench_shows():
    import re
    from pathlib import Path
    static = Path(figures.__file__).parent/"static"
    views = re.search(r"const VIEWS = \{(.*?)\};", (static/"workbench.js").read_text(), re.S).group(1)
    shown = {name for body in re.findall(r"\[(.*?)\]", views, re.S) for name in re.findall(r'"(\w+)"', body)}
    menu = (static/"plotmenu.js").read_text()
    described = set(re.findall(r'^        (\w+): \["', menu, re.M))
    grouped = re.search(r"const GROUPS = \[(.*?)\n    \];", menu, re.S).group(1)
    listed = {name for body in re.findall(r", \[(.*?)\]\]", grouped) for name in re.findall(r'"(\w+)"', body)}
    assert shown == described == listed
