"""The Workbench's plots that are figures: axes with lines, bars, dots, boxes or cells on them, which the page draws all
with one renderer (static/figure.js). Each plot is a function here of a `Look` (a layer's data and what the view's
controls say), which gives its panels from what rpps.analysis computes; FIGURES names them"""
import base64
import json
from dataclasses import dataclass, field

import numpy as np

from .. import _strings
from ..analysis import figures as F
from . import settings
from .plots import Plot

_s = _strings.of(__name__)

@dataclass
class Look:
    """What a figure is of: x, the layer's samples, symbols or bits from where the view begins; asked, the values of its
    controls; points, a function of a constellation's name ("" the chain's) to its points"""
    x: np.ndarray
    Fs: float
    sps: float
    asked: dict
    messages: list = field(default_factory=list)
    points: object = None
    constellations: tuple = ()
    start: int = 0 # where x begins in its layer: what axes of time and place count from
    found: object = None # a function of a function: what it gives, kept for the views that ask for the same
    whole: object = None # all of the layer's samples, which x is a stretch of
    assumed: bool = False # sps is a stand-in: nothing said how many samples a symbol has
    controls: list = field(default_factory=list)

    def number(self, key, label, usual, hint=""):
        said = str(self.asked.get(key) or "").strip()
        self.controls.append({"key": key, "label": label, "kind": "number", "value": said, "hint": hint or ("" if usual is None else f"{usual:g}")})
        if not said:
            return usual
        try:
            value = float(said)
        except ValueError:
            raise ValueError(_s.a_number_2(label=label)) from None
        if not np.isfinite(value):
            raise ValueError(_s.a_number_2(label=label))
        return value

    def text(self, key, label, hint):
        said = str(self.asked.get(key) or "").strip()
        self.controls.append({"key": key, "label": label, "kind": "text", "value": said, "hint": hint})
        return said

    def choice(self, key, label, options, first=None):
        options = [str(o) for o in options]
        said = str(self.asked.get(key) or "")
        value = said if said in options else (first if first is not None else options[0])
        self.controls.append({"key": key, "label": label, "kind": "select", "value": value, "options": options})
        return value

def _round(y):
    y = np.asarray(y, np.float64)
    return [float(f"{v:.5g}") if np.isfinite(v) else None for v in y.ravel()]

def axis(lo, hi, unit="", label="", names=None):
    lo, hi = float(lo), float(hi)
    if hi == lo: # (lo over hi is an axis that runs down: rows from the top)
        lo, hi = lo - 0.5, lo + 0.5
    return {"lo": lo, "hi": hi, "unit": unit, "label": label, **({"names": names} if names else {})}

def room(y, unit="", label="", zero=False):
    """An axis that holds y with a little room about it"""
    y = np.asarray(y, np.float64)
    y = y[np.isfinite(y)]
    lo, hi = (float(y.min()), float(y.max())) if y.size else (0.0, 1.0)
    pad = (hi - lo)*settings.figures.ROOM or 0.5
    return axis(0.0 if zero else lo - pad, hi + pad, unit, label)

def line(y, x0=0.0, dx=1.0, tone=0, name=""):
    """name: said in the panel's legend, where a click hides the line"""
    return {"as": "line", "x0": float(x0), "dx": float(dx), "y": _round(y), "tone": tone, **({"name": name} if name else {})}

def trace(look, y, x0=0.0, dx=1.0, tone=0, at=0):
    """A line of as many values as there are: of those in the stretch of x that panel `at` is zoomed to, and where that
    is still more than is sent, the lowest and highest of each few"""
    most = settings.figures.POINTS
    seen = look.asked.get("view")
    span = seen.get(str(at)) if isinstance(seen, dict) else None
    a, b = 0, len(y)
    if isinstance(span, list) and len(span) == 2 and all(isinstance(v, (int, float)) and np.isfinite(v) for v in span):
        a = int(np.clip(np.floor((min(span) - x0)/dx) - 1, 0, len(y)))
        b = int(np.clip(np.ceil((max(span) - x0)/dx) + 2, a, len(y)))
    part = np.asarray(y[a:b], np.float64)
    if len(part) <= most:
        return line(part, x0 + a*dx, dx, tone)
    step = -(-len(part)//(most//2))
    rows = np.pad(part, (0, -len(part) % step), constant_values=np.nan).reshape(-1, step)
    gap = np.isnan(rows)
    lo, hi = np.where(gap, np.inf, rows).min(axis=1), np.where(gap, -np.inf, rows).max(axis=1)
    empty = gap.all(axis=1)
    lo[empty] = hi[empty] = np.nan
    x = x0 + (a + (np.arange(len(rows))[:, None] + np.array([0.25, 0.75]))*step)*dx
    return {"as": "line", "x": [float(f"{v:.12g}") for v in x.ravel()], "y": _round(np.stack((lo, hi), 1)), "tone": tone}

def bars(y, x0=0.0, dx=1.0, tone=0):
    return {"as": "bars", "x0": float(x0), "dx": float(dx), "y": _round(y), "tone": tone}

def dots(x, y, tones):
    return {"as": "dots", "x": _round(x), "y": _round(y), "tones": [int(t) for t in tones]}

def rects(rows):
    return {"as": "rects", "r": [[*_round(r[:4]), int(r[4])] for r in rows]}

def cells(v):
    """v: rows x columns of 0..1, the first row at the top"""
    b = np.clip(np.asarray(v, np.float64)*255, 0, 255).astype(np.uint8)
    return {"as": "cells", "rows": int(b.shape[0]), "cols": int(b.shape[1]), "cells": base64.b64encode(b.tobytes()).decode()}

def panel(x, y, *series, marks=()):
    return {"x": x, "y": y, "series": list(series), "marks": list(marks)}

def _time(look):
    return (1/look.Fs, "s") if look.Fs else (1.0, "")

# ---- samples against time

def _part(look, what, unit, label):
    y = F.part(look.x, what, look.Fs or 1.0)
    note = ""
    if what is not F.Part.AMPLITUDE:
        on = F.present(look.x, look.whole)
        y = np.where(on, y, np.nan) # (of noise alone it is anything at all)
        if len(on) and not on.any():
            note = "only noise in this stretch: move From to where the signal is"
    dt, t = _time(look)
    t0 = look.start*dt
    u = unit if look.Fs or what is not F.Part.FREQUENCY else "of Fs"
    return [panel(axis(t0, t0 + len(y)*dt, t, "time" if t else "sample"), room(y, u, label, zero=what is F.Part.AMPLITUDE), trace(look, y, t0, dt))], note

def amplitude(look):
    return _part(look, F.Part.AMPLITUDE, "", "amplitude")

def phase(look):
    return _part(look, F.Part.PHASE, "°", "phase")

def frequency(look):
    return _part(look, F.Part.FREQUENCY, "Hz", "frequency")

def _rate(look):
    """Samples a symbol by the envelope's strongest line, or None"""
    if len(look.x) < 256 or not np.iscomplexobj(look.x):
        return None
    found = F.lines(look.x, 1.0)[2]
    return 1/found[0] if found and found[0] <= 0.5 else None

def eye(look):
    found = _rate(look) if look.assumed else None
    sps = look.number("sps", "samples a symbol", found or look.sps)
    what = look.choice("of", "of", ["auto", *F.Part])
    traces = F.eye(look.x, sps, None if what == "auto" else what, most=settings.figures.TRACES)
    how = ""
    if look.assumed and not look.asked.get("sps"):
        how = f"; {sps:.4g} samples a symbol, from the envelope" if found else f"; {sps:g} samples a symbol is assumed: type the right number"
    levels, columns = settings.figures.EYE
    v, lo, hi = _density(traces, levels, columns)
    return [panel(axis(0, 2, "symbols"), axis(lo, hi), cells(v))], f"{len(traces):,} traces{how}"

def _density(traces, levels, columns):
    """How often traces pass each place, as a scope with persistence shows them: ([levels, columns] of 0..1, the highest
    level first, lowest value, highest)"""
    n = traces.shape[1]
    at = np.linspace(0, n - 1, columns)
    i = np.minimum(at.astype(int), n - 2)
    u = at - i
    ends = np.concatenate((2*traces[:, :1] - traces[:, 1:2], traces, 2*traces[:, -1:] - traces[:, -2:-1]), axis=1)
    a, b, c, d = (ends[:, i + k] for k in range(4)) # (a cubic through the four samples about each column)
    y = b + 0.5*u*(c - a + u*(2*a - 5*b + 4*c - d + u*(3*(b - c) + d - a)))
    lo, hi = np.percentile(y, [0.2, 99.8])
    pad = (hi - lo)*0.15 or 0.5
    lo, hi = float(lo - pad), float(hi + pad)
    row = ((hi - y)*(levels/(hi - lo))).astype(int)
    ok = (row >= 0) & (row < levels)
    count = np.bincount((row*columns + np.arange(columns)[None, :])[ok], minlength=levels*columns).reshape(levels, columns)
    lit = np.log1p(count)/np.log1p(max(np.percentile(count, 99.7), 1))
    return np.minimum(lit, 1), lo, hi

def analog(look):
    from ..wave import demod
    mode = look.choice("mode", "as", ["fm", "am", "pm"])
    Fs = look.Fs or 1.0
    audio, afs, m = demod(np.asarray(look.x, np.complex128), Fs, mode, bw=Fs, audio_bw=Fs/2)
    y = np.asarray(audio, np.float64)
    if len(y) < 16:
        raise ValueError(_s.too_few_samples_to_demodulate())
    S = np.abs(np.fft.rfft((y - y.mean())*np.hanning(len(y))))**2
    db = 10*np.log10(S/max(S.max(), 1e-30) + 1e-12)
    tone = getattr(m, "tone_hz", None)
    t0 = look.start/Fs if look.Fs else 0.0
    return [panel(axis(t0, t0 + len(y)/afs, "s", "time"), room(y, "", mode.upper()), trace(look, y, t0, 1/afs)),
            panel(axis(0, afs/2, "Hz", "frequency"), axis(max(float(db.min()), -100), 5, "dB"), line(db, 0, afs/2/max(len(db) - 1, 1), 1))], \
        "" if tone is None else f"strongest tone {tone:.4g} Hz"

# ---- samples against frequency

def persistence(look):
    nfft = int(look.choice("fft", "bins", [256, 512, 1024, 2048], "512"))
    p = F.persistence(look.x, nfft)
    Fs = look.Fs or 1.0
    share = p["share"][::-1]
    lit = np.where(share > 0, 1 + np.log10(np.maximum(share, 1e-4))/4.3, 0) # (a rare pass still shows)
    dx = Fs/nfft
    return [panel(axis(-Fs/2, Fs/2, "Hz" if look.Fs else "of Fs", "frequency"), axis(p["lo"], p["hi"], "dB"),
                  cells(lit), line(p["mean"], -Fs/2, dx, 2, "mean"), line(p["max"], -Fs/2, dx, 1, "max hold"))], f"{p['frames']} spectra"

def lines(look):
    law = look.choice("law", "spectrum of the", list(F.Law))
    Fs = look.Fs or 1.0
    f, db, found = F.lines(look.x, Fs, law)
    note = "lines at " + ", ".join(f"{v:,.6g}" for v in found) + (" Hz" if look.Fs else " of Fs") if found else "no line stands out"
    keep = f >= 0 if law == F.Law.ENVELOPE else np.ones(len(f), bool)
    f, db = f[keep], db[keep]
    return [panel(axis(f[0], f[-1], "Hz" if look.Fs else "of Fs", "frequency"), room(db, "dB"), trace(look, db, f[0], f[1] - f[0]),
                  marks=[{"x": v} for v in found])], note

def cyclic(look):
    from ..analysis.spectrum.cyclic import alpha_profile
    nch = int(look.choice("channels", "channels", [32, 64, 128, 256], "64"))
    Fs = look.Fs or 1.0
    if len(look.x) < 16*nch:
        raise ValueError(_s.samples_channels_take(len_look_x=len(look.x), nch=nch, nch_2=16 * nch))
    a, prof = alpha_profile(np.asarray(look.x, np.complex128)[:settings.figures.SAMPLES], Fs, nch)
    keep = a > Fs/nch
    a, prof = a[keep], prof[keep]
    if not len(a):
        raise ValueError(_s.no_cycle_frequencies_at_this_resolution())
    prof = prof/max(float(prof.max()), 1e-30)
    top = float(a[int(np.argmax(prof))])
    return [panel(axis(a[0], a[-1], "Hz" if look.Fs else "of Fs", "cycle frequency"), axis(0, 1.05, "", "correlation"),
                  {"as": "line", "x": _round(a), "y": _round(prof), "tone": 0}, marks=[{"x": top}])], f"strongest at {top:,.6g}" + (" Hz" if look.Fs else " of Fs")

def ofdm(look):
    nfft = int(look.choice("fft", "FFT", [64, 128, 256, 512, 1024, 2048, 4096, 8192]))
    cp = look.number("cp", "cyclic prefix", nfft//8)
    offset = look.number("offset", "first symbol at", None, "found")
    P, cp, offset = F.resource_grid(look.x, nfft, int(cp), None if offset is None else max(0, int(offset)))
    db = 10*np.log10(P + 1e-20)
    hi = float(db.max())
    lo = max(float(np.percentile(db, 5)), hi - settings.plots.RANGE)
    return [panel(axis(-nfft/2, nfft/2, "", "subcarrier"), axis(len(P), 0, "", "symbol"), cells((db - lo)/max(hi - lo, 1)))], f"{len(P)} symbols from sample {offset}"

# ---- what repeats, and a word looked for

def autocorrelation(look):
    bits = look.x.dtype.kind in "bu"
    most = look.number("lags", "lags", min(len(look.x)//2, settings.figures.LAGS))
    r = F.autocorrelation(look.x, max(2, int(most)))
    found = F.peaks(r, first=2 if bits else F.settled(r))
    note = ("peaks at " + ", ".join(f"{k:,}" for k in found) + (" bits; click one to lay bits out that wide" if bits else "")) if found else "nothing repeats in these lags"
    top = float(r[2:].max()) if len(r) > 2 else 1.0
    p = panel(axis(0, len(r), "bits" if bits else "", "lag"), axis(0, max(top*1.15, 0.05), "", "alike"), line(r), marks=[{"x": k} for k in found])
    if bits:
        p["pick"] = "width"
    return [p], note

def sync(look):
    said = look.text("word", "word", "0x1acffc1d, 0111 1110, or a name")
    if not said:
        raise ValueError(_s.type_the_word_to_look_for())
    w = F.word(said)
    c = F.correlate(look.x, w)
    at = np.flatnonzero(c >= settings.figures.FOUND)
    note = f"{len(w)} bits; " + (f"{len(at):,} place{'s' if len(at) != 1 else ''} at {settings.figures.FOUND:.0%} or more" if len(at) else f"best {c.max():.0%}, at {int(c.argmax()):,}")
    if len(at) > 1:
        gaps, n = np.unique(np.diff(at), return_counts=True)
        note += f"; most often {int(gaps[np.argmax(n)]):,} apart"
    return [panel(axis(look.start, look.start + len(c), "", "place"), axis(0, 1.05, "", "match"), trace(look, c, look.start), marks=[{"y": settings.figures.FOUND}])], note

def columns(look):
    width = int(look.number("width", "bits a row", 256))
    ones, flips = F.columns(look.x, width)
    x = axis(-0.5, width - 0.5, "", "column")
    return [panel(x, axis(0, 1, "", "ones"), bars(ones, 0, 1, 0)), panel(x, axis(0, 1, "", "changes"), bars(flips, 0, 1, 1))], \
        f"{int(np.sum((ones == 0) | (ones == 1)))} columns constant"

# ---- symbols

def _points(look):
    name = look.choice("constellation", "constellation", ["the chain's", *look.constellations])
    return look.points("" if name == "the chain's" else name)

def evm(look):
    points = _points(look)
    e = F.evm(look.x[:settings.figures.SYMBOLS], points)
    rms = float(np.sqrt(np.mean(e**2)))
    top = min(float(e.max()), 2.5*float(np.percentile(e, 99)))*(1 + settings.figures.ROOM) or 1 # (a burst's first symbol may be anywhere)
    return [panel(axis(look.start, look.start + len(e), "", "symbol"), axis(0, top, "%", "error"), trace(look, e, look.start), marks=[{"y": rms}])], f"EVM {rms:.1f}% rms, {float(e.max()):.0f}% worst"

def soft(look):
    x = look.x[:settings.figures.SYMBOLS]
    if not len(x):
        raise ValueError(_s.no_symbols())
    both = np.iscomplexobj(x) and np.abs(np.imag(x)).max() > 1e-6*np.abs(x).max()
    parts = [("I", np.real(x))] + ([("Q", np.imag(x))] if both else [])
    out = []
    for k, (name, v) in enumerate(parts):
        lo, hi = np.percentile(v, [0.5, 99.5]) # (without the few at a burst's edges)
        pad = (hi - lo)*0.15 or 0.5
        n, edges = np.histogram(v, bins=settings.figures.BARS, range=(lo - pad, hi + pad))
        out.append(panel(axis(edges[0], edges[-1], "", name), axis(0, max(int(n.max()), 1)*1.1, "", "symbols"), bars(n, (edges[0] + edges[1])/2, edges[1] - edges[0], k)))
    return out, f"{len(x):,} symbols"

def symbol_raster(look):
    points = _points(look)
    width = int(look.number("width", "symbols a row", 128))
    if width < 1 or len(look.x) < width:
        raise ValueError(_s.fewer_than_one_row_of_symbols(width=width))
    rows = min(len(look.x)//width, settings.figures.ROWS)
    d = F.decide(look.x[:rows*width], points).reshape(rows, width)
    return [panel(axis(0, width, "", "position"), axis(rows, 0, "", "row"), cells((d + 0.5)/len(points)))], f"{rows:,} rows, colored by the point decided"

def impulse(look):
    delay, db = F.impulse(look.x, _points(look))
    echoes = [(int(d), float(v)) for d, v in zip(delay, db) if d != 0 and v > settings.figures.ECHO]
    echoes.sort(key=lambda e: -e[1])
    note = "; ".join(f"echo {v:.0f} dB at {d:+d} symbols" for d, v in echoes[:3]) or f"no echo over {settings.figures.ECHO:g} dB"
    return [panel(axis(delay[0] - 0.5, delay[-1] + 0.5, "symbols", "delay"), axis(-60, 5, "dB"), bars(np.maximum(db, -60) + 60, delay[0], 1))], note

# ---- bursts

def _bursts(look):
    if not look.Fs:
        raise ValueError(_s.bursts_are_found_in_time_give())
    find = lambda: F.bursts(look.x, look.Fs)
    return find() if look.found is None else look.found(find)

def _cut(count, what="bursts"):
    most = settings.figures.BOXES
    return f"; the first {most:,} {what} are drawn" if count > most else ""

def _band(look):
    return axis(-look.Fs/2, look.Fs/2, "Hz", "frequency")

def bursts(look):
    b = _bursts(look)
    t0 = look.start/look.Fs
    boxes = [(t0 + a, t0 + z, f - w/2, f + w/2, c) for a, z, f, w, c in zip(b.t0, b.t1, b.freq, b.width, b.channel)]
    return [panel(axis(t0, t0 + b.seconds, "s", "time"), _band(look), rects(boxes[:settings.figures.BOXES]))], \
        f"{len(b):,} bursts on {len(b.centers)} channel{'s' if len(b.centers) != 1 else ''}{_cut(len(b))}"

def hops(look):
    from ..analysis.spectrum.hopping import track
    nfft = int(look.choice("fft", "bins", [128, 256, 512, 1024, 2048], "256"))
    if not look.Fs:
        raise ValueError(_s.hops_are_found_in_time_give())
    snr = look.number("snr", "over the noise (dB)", settings.figures.HOP_SNR)
    h = track(look.x, look.Fs, nfft=nfft, snr_db=snr)
    t0, seconds = look.start/look.Fs, len(look.x)/look.Fs
    order = {f: k for k, f in enumerate(sorted(h.channels))}
    d = h.dwells[:settings.figures.BOXES]
    thick = max(h.spacing*0.3, look.Fs/nfft)
    visits = np.bincount([order[x.freq] for x in h.dwells], minlength=len(order)) if h.dwells else np.zeros(0)
    out = [panel(axis(t0, t0 + seconds, "s", "time"), _band(look), rects([(t0 + x.start, t0 + x.end, x.freq - thick, x.freq + thick, order[x.freq]) for x in d]))]
    if len(visits):
        out.append(panel(axis(-0.5, len(visits) - 0.5, "", "channel, lowest first"), axis(0, int(visits.max())*1.15, "", "visits"), bars(visits, 0, 1, 1)))
    return out, f"{h}{_cut(len(h.dwells), 'dwells')}"

def time_plan(look):
    b = _bursts(look)
    found = F.frame_period(b)
    ms = look.number("period", "period (ms)", None if found is None else found*1e3, "none found: type one" if found is None else "")
    if not ms or ms <= 0:
        raise ValueError(_s.bursts_and_no_period_they_repeat(len_b=len(b)))
    period = ms/1e3
    origin = look.number("origin", "starts at (ms)", 0.0)/1e3
    rows = int(np.ceil((b.seconds - origin)/period)) or 1
    boxes = []
    for a, z, c in zip(b.t0 - origin, b.t1 - origin, b.channel):
        k = int(np.floor(a/period))
        left = a - k*period
        boxes.append((left*1e3, min(left + z - a, period)*1e3, k, k + 0.9, c))
        if left + z - a > period: # (over the frame's end: the rest at the start of the next)
            boxes.append((0, (left + z - a - period)*1e3, k + 1, k + 1.9, c))
    how = "as found" if found is not None and abs(period - found) < 1e-9 else "as typed"
    return [panel(axis(0, ms, "ms", "time in the frame"), axis(rows, 0, "", "frame"), rects(boxes[:settings.figures.BOXES]))], \
        f"period {ms:,.6g} ms ({how}), {len(b):,} bursts, colored by channel{_cut(len(boxes))}"

def burst_stats(look):
    b = _bursts(look)
    if len(b) < 2:
        raise ValueError(_s.burst_statistics_take_two_or_more(len_b=len(b), s_if_len='s' if len(b) != 1 else ''))
    def spread(v, label, tone):
        n, edges = np.histogram(v*1e3, bins=settings.figures.BARS)
        return panel(axis(edges[0], edges[-1], "ms", label), axis(0, int(n.max())*1.15, "", "bursts"), bars(n, (edges[0] + edges[1])/2, edges[1] - edges[0], tone))
    length, gap = b.t1 - b.t0, np.diff(np.sort(b.t0))
    duty = b.duty()*100
    return [spread(length, "length", 0), spread(gap, "from one start to the next", 1),
            panel(axis(-0.5, len(duty) - 0.5, "", "channel, lowest first"), axis(0, float(duty.max())*1.2 or 1, "%", "time in use"), bars(duty, 0, 1, 2))], \
        f"{len(b):,} bursts; median {np.median(length)*1e3:.4g} ms long, {np.median(gap)*1e3:.4g} ms apart; band in use {min(float(duty.sum()), 100):.3g}%"

# ---- messages

def timeline(look):
    found = [m for m in look.messages if isinstance(m, dict) and m.get("sample") is not None]
    if not found:
        raise ValueError(_s.no_messages_that_say_where_they())
    keys = sorted({k for m in found for k, v in (m.get("fields") or {}).items() if isinstance(v, (str, int, bool))})
    by = look.choice("by", "a row for each", ["kind", "check", *keys])
    ROWS = {"kind": lambda m: str(m.get("kind") or "message"), "check": lambda m: {True: "passed", False: "failed"}.get(m.get("crc_ok"), "no check")}
    of = ROWS.get(by, lambda m: str((m.get("fields") or {}).get(by, "without it")))
    labels = [of(m) for m in found]
    names, n = np.unique(labels, return_counts=True)
    names = [str(v) for v in names[np.argsort(-n, kind="stable")][:settings.figures.LANES]]
    lane = {v: k for k, v in enumerate(names)}
    dt, unit = _time(look)
    at = [(m["sample"]*dt, lane[v]) for m, v in zip(found, labels) if v in lane]
    t = [a for a, _ in at]
    pad = (max(t) - min(t))*settings.figures.ROOM or 0.5
    return [panel(axis(min(t) - pad, max(t) + pad, unit, "time" if unit else "sample"), axis(len(names) - 0.5, -0.5, "", by, names),
                  dots(t, [k for _, k in at], [k for _, k in at]))], f"{len(found):,} messages"

# ---- of a monitored run: from what its folder says (rpps.ui.folder), there being no samples

def _run_persistence(look, run):
    from ..analysis.monitor.spectrum import powers
    rows = run["spectrum"]
    Fs = run["monitor"]["Fs"]
    if len(rows) < 2 or not Fs:
        raise ValueError(_s.no_spectrum_of_this_run_yet())
    said = [powers(r) for r in rows]
    bins = len(said[-1][0])
    said = [r for r in said if len(r[0]) == bins]
    mean, peak = np.array([m for m, _ in said]), np.array([p for _, p in said])
    levels = settings.figures.LEVELS
    lo, hi = float(mean.min()) - 3, float(peak.max()) + 3
    cell = np.clip(((mean - lo)*(levels/(hi - lo))).astype(int), 0, levels - 1)
    share = np.bincount((cell*bins + np.arange(bins)).ravel(), minlength=levels*bins).reshape(levels, bins)[::-1]/len(said)
    lit = np.where(share > 0, 1 + np.log10(np.maximum(share, 1e-4))/4.3, 0)
    dx = Fs/bins
    average = 10*np.log10(np.mean(10**(mean/10), axis=0))
    return [panel(axis(-Fs/2, Fs/2, "Hz", "frequency"), axis(lo, hi, "dB"), cells(lit), line(average, -Fs/2, dx, 2, "mean"),
                  line(peak.max(axis=0), -Fs/2, dx, 1, "max hold"))], f"{len(said):,} spectra, over {rows[-1]['time'] - rows[0]['time']:,.4g} s"

def _run_bursts(run):
    """The stretches each signal of the run was there for, as F.Bursts"""
    now = run["monitor"]["time"]
    snr = {s["id"]: s["snr"] or 0.0 for s in run["signals"]}
    bursty = {s["id"] for s in run["signals"] if s.get("bursty")}
    rows = [(e["from"], now if e["to"] is None else e["to"], e["offset"], e["width"] or 0.0, snr.get(e["id"], 0.0))
            for e in run["spans"] if e["from"] is not None and e["offset"] is not None
            and (e.get("burst") or e["id"] not in bursty)] # (a bursty signal's own span is round its bursts)
    v = np.array(sorted(r for r in rows if r[1] > r[0]), np.float64).reshape(-1, 5)
    of, centers = F.channels(v[:, 2], v[:, 3])
    return F.Bursts(*v.T, of, centers, max(now, float(v[:, 1].max()) if len(v) else 0.0))

def _of_bursts(figure):
    def draw_run(look, run):
        look.Fs = run["monitor"]["Fs"] or 0.0
        b = _run_bursts(run)
        look.found = lambda find: b
        return figure(look)
    return draw_run

RUN_FIGURES = {Plot.PERSISTENCE: _run_persistence, Plot.BURSTS: _of_bursts(bursts), Plot.TIME_PLAN: _of_bursts(time_plan),
               Plot.BURST_STATS: _of_bursts(burst_stats)}

def of_run(plot, run, asked):
    """The figure `plot` of a monitored run (rpps.ui.folder.Folder.state; None: none is shown), as plain data"""
    look = Look(np.zeros(0, np.complex64), 0.0, 0.0, asked)
    try:
        if run is None:
            raise ValueError(_s.no_run_is_shown())
        panels, note = RUN_FIGURES[Plot(plot)](look, run)
    except (ValueError, np.linalg.LinAlgError) as e:
        panels, note = [], str(e)
    return {"panels": panels, "note": note, "controls": look.controls}

FIGURES = {Plot.AMPLITUDE: amplitude, Plot.PHASE: phase, Plot.FREQUENCY: frequency, Plot.EYE: eye, Plot.ANALOG: analog,
           Plot.PERSISTENCE: persistence, Plot.LINES: lines, Plot.CYCLIC: cyclic, Plot.OFDM: ofdm,
           Plot.AUTOCORRELATION: autocorrelation, Plot.SYNC: sync, Plot.COLUMNS: columns,
           Plot.EVM: evm, Plot.SOFT: soft, Plot.SYMBOL_RASTER: symbol_raster, Plot.IMPULSE: impulse,
           Plot.BURSTS: bursts, Plot.HOPS: hops, Plot.TIME_PLAN: time_plan, Plot.BURST_STATS: burst_stats, Plot.TIMELINE: timeline}

def draw(plot, look):
    """The figure `plot` of `look`, as the bytes the page is sent: {"panels", "note", "controls"} as JSON. What cannot
    be drawn of this data is said in the note, with the controls that may change that"""
    try:
        panels, note = FIGURES[plot](look)
    except (ValueError, np.linalg.LinAlgError) as e:
        panels, note = [], str(e)
    return json.dumps({"panels": panels, "note": note, "controls": look.controls}, allow_nan=False).encode()
