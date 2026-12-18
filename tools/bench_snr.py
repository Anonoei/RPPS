"""How well each profile receives in noise and off frequency: frames against Es/N0, frames against carrier offset and,
where the modulation has a textbook curve, bit errors against Es/N0; charts and a baseline to catch a receiver getting worse

    python tools/bench_snr.py --core                        # ten profiles across the families; charts in .benchmarks/snr/charts/
    python tools/bench_snr.py                               # those and every other profile with a "loopback" block
    python tools/bench_snr.py --only ais dmr/lc             # cases by any part of their names
    python tools/bench_snr.py --core --update-baseline      # keep this run as the baseline
    python tools/bench_snr.py --core --check                # compare with it; exit 1 on a regression
    python tools/bench_snr.py --core --quick                # few frames a point: a look, not a comparison
    python tools/bench_snr.py --list

A profile transmits what its "loopback" block says (as `rpps check --loopback` does), or what tools/bench_profile.py sends
for it. It is received once clean, and what that gives is what counts as sent: the messages with a good check, or, of a
profile with no messages, the sent data found in its output in pieces. A point is that transmission many times over, each
with its own noise and its own quiet before it, received from the start by the profile's own receiver.

Es/N0 [dB] is per symbol at the profile's `baud` (a chip of a spread or pulse-position signal), the power taken where the
signal is on. The seed, the case and the trial fix the noise, and a trial's noise is the same at every Es/N0 (scaled), so
the same receiver gives the same counts: a difference between two runs is the code's.

Recorded, per case: the Es/N0 at which 90% of the frames come through; the carrier offsets, either way and in percent of
the symbol rate, to which 90% still do at 3 dB over that; and for a continuous BPSK or QPSK receiver the implementation
loss, the dB over theory its symbol decisions need for a bit error rate of 1e-2 (the noisy symbols aligned to the clean
run's, a block at a time: the carrier's ambiguity and slips are not counted).

A profile's own transmitter testing its own receiver flatters both: what the two have wrong together does not show. A case
`<profile>@independent` sends the same frames from a transmitter written from the standard, apart from the profile.
"""
import argparse
import importlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
import warnings
import zlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1") # (each worker one thread)

import numpy as np

import rpps as rp
from rpps.base.data import Data
from rpps.base.types import Rep
from rpps.profile import _check, settings

catalog = importlib.import_module("rpps.profile.catalogue") # (the package's `catalogue` is a function)

import _bench

TESTS = Path(__file__).resolve().parents[1]/"tests"

CORE = ("ais/vhf", "ais/vhf@independent", "ax25/afsk1200", "ble/adv", "dmr/lc", "p25/tsdu", "zwave/r2", "adsb/mode_s",
        "dvbs/qpsk_1_2", "dvbs2/normal", "ieee80211b/long")

TOP, BOTTOM = 30, -12                # Es/N0 [dB] looked between
TOPS = {"ieee80211a/ofdm": 42}       # ... further up, where a "symbol" is a whole OFDM symbol (64 samples: 64-QAM's 22 dB is 40)
PASS = 0.9                           # the share of frames a threshold and an offset range are read at
BER_AT = 1e-2
MARGIN = 3.0                         # dB over the threshold the offsets are tried at
OFFSETS = (0.2, 0.125, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002) # of the symbol rate, each way

# ---- what is sent and how it is received

class Link:
    """A case's clean transmission (x at Fs, `baud` symbols a second), and its receive: samples -> (frames got, frames sent)"""
    def __init__(self, x, Fs, baud, receive, unit="frames", sent_by="its own transmitter", symbols=None):
        self.x, self.Fs, self.baud, self.receive, self.unit, self.sent_by, self.symbols = x, Fs, baud, receive, unit, sent_by, symbols

def _good(messages):
    return Counter((m.kind, bytes(m.payload)) for m in messages if m.crc_ok is not False and m.payload is not None)

def _run(name, params, like, y):
    (out, messages), _, _ = _check._receive(name, params, like, [y], block=settings.check.BLOCK)
    return out, messages

def _quiet_noise(x, seed=7):
    """x between two quiet stretches, over a floor 50 dB down (detectors measure one)"""
    y = np.concatenate((np.zeros(3000, np.complex64), x, np.zeros(6000, np.complex64))).astype(np.complex64)
    rng = np.random.default_rng(seed)
    s = math.sqrt(_power(x)*1e-5/2)
    return (y + s*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64)

def _power(x):
    a = np.abs(x)
    on = a > 1e-3*a.max()
    return float(np.mean(a[on]**2))

def _by_messages(run, clean):
    ref = _good(run(clean)[1])
    if not ref:
        return None
    total = sum(ref.values())
    return lambda y: (sum((_good(run(y)[1]) & ref).values()), total)

def _by_text(run, clean, piece=8):
    """A text mode prints what it makes of the noise before and after too: the pieces of the clean run's text that are
    in what came out"""
    text = lambda y: b"".join(bytes(m.payload) for m in run(y)[1])
    ref = max((bytes(m.payload) for m in run(clean)[1]), key=len, default=b"")[piece:-piece]
    pieces = [ref[k:k + piece] for k in range(0, len(ref) - piece + 1, piece)]
    if not pieces:
        return None
    def receive(y):
        got = text(y)
        return sum(p in got for p in pieces), len(pieces)
    return receive

def _profile_link(name, params, like, x, sent, text=False):
    run = lambda y: _run(name, params, like, y)
    clean = _quiet_noise(x)
    receive, unit = (_by_text(run, clean), "text pieces") if text else (_by_messages(run, clean), "frames")
    if receive is None:
        found = _check._found(sent, *run(clean)) if sent else None
        if not found or not found[0]:
            raise ValueError("its receiver reads nothing of its clean transmission")
        def receive(y, total=found[0]):
            f = _check._found(sent, *run(y))
            return min(f[0], total), total
        unit = "data pieces"
    baud = catalog.info(name, **params).requires.get("baud") or float(like.Fs)/(like.sps or 1)
    symbols = lambda y: _symbols(name, params, like, y)
    return Link(x, float(like.Fs), float(baud), receive, unit, symbols=symbols)

def _from_loopback(name, spec, lead=0):
    params = dict(spec.get("params") or {})
    baud = catalog.info(name, **params).requires.get("baud")
    sent = []
    parts = list(_check.send(name, params, spec, baud, sent))
    if not parts:
        raise ValueError("nothing was transmitted")
    x = np.concatenate([np.asarray(p.data).reshape(-1) for p in parts]).astype(np.complex64)
    like = _check._like(parts[0])
    x = np.concatenate((np.ones(int(lead*(like.sps or 1)), np.complex64), x)) # (the carrier alone first, where a receiver needs that)
    return _profile_link(name, params, like, x, sent, text=spec.get("data") == "text")

def _from_bench_profile(name):
    import bench_profile as bp
    p, x, Fs, sps, _ = bp.SIGNALS[name](name, np.random.default_rng(1), 0.02)
    like = SimpleNamespace(Fs=Fs, sps=sps, REP=Rep.SAMPLES)
    return _profile_link(name, dict(p.params), like, np.asarray(x, np.complex64), [])

def _ax25():
    """Over its FM channel, through the Decoder: its loopback's bare tones are not what a radio hears"""
    rng = np.random.default_rng(1)
    call = lambda c, ssid, last: bytes(ord(ch) << 1 for ch in c.ljust(6)) + bytes([0x60 | ssid << 1 | last])
    enc = rp.profile.Encoder("ax25/afsk1200", rate=1200.0, kind="frame", gap=0.05)
    parts = [np.asarray(enc.packet(call("APRS", 0, 0) + call("N0CALL", 7, 1) + b"\x03\xf0" + bytes(rng.integers(32, 127, 24).astype(np.uint8))).data)
             for _ in range(4)]
    def run(y):
        return None, rp.profile.Decoder("ax25/afsk1200", Fs=48000.0).feed(y, flush=True)
    x = np.concatenate(parts).astype(np.complex64)
    return Link(x, 48000.0, 1200.0, _by_messages(run, _quiet_noise(x)))

def _ais_independent():
    """GMSK written from M.1371 (tests/unit/standards/test_ais.py)"""
    sys.path[:0] = [str(TESTS/"unit"/"standards"), str(TESTS)]
    import test_ais as T
    rng = np.random.default_rng(1)
    parts = []
    for i, m in enumerate(T.random_messages(rng, 8)):
        parts += [T.transmission(m, level=i & 1, first=i >> 1 & 1), np.zeros(int(0.012*48000))]
    x = np.concatenate(parts).astype(np.complex64)
    like = SimpleNamespace(Fs=48000.0, sps=5, REP=Rep.SAMPLES)
    link = _profile_link("ais/vhf", {}, like, x, [])
    link.sent_by = "an independent transmitter"
    return link

def _dvbs2():
    """One MODCOD (QPSK 1/2), so the curve is one receiver's, and frames enough that those lost acquiring don't decide it"""
    name, n = "dvbs2/normal", 24
    p = rp.profile.load(name)
    fields = {"modcod": 4, "pilots": 1}
    per = rp.profile.table("dvbs2/modcod").row({**fields, "short": 0})["kbch"] - 80
    bits = np.random.default_rng(1).integers(0, 2, n*per).astype(bool)
    o = p.tx()(Data(bits, Fs=1e6, sps=1, flush=True), fields=[dict(fields) for _ in range(n)])
    like = SimpleNamespace(Fs=o.Fs, sps=o.meta.sps, REP=Rep.SAMPLES)
    return _profile_link(name, {}, like, np.asarray(o.data, np.complex64), [])

def _tc_pm():
    """Its residual carrier is estimated before anything else: the carrier alone first (CCSDS CMM-1)"""
    name = "ccsds/tc_pm"
    return _from_loopback(name, catalog._definition(name)["loopback"], lead=4096)

SPECIAL = {"ccsds/tc_pm": _tc_pm, "ax25/afsk1200": _ax25, "ais/vhf@independent": _ais_independent, "dvbs2/normal": _dvbs2}

def cases():
    """{case: how its Link is made}, the core ones first"""
    out = {}
    for name in CORE:
        out[name] = SPECIAL.get(name)
    for name in sorted(_names()):
        out.setdefault(name, None)
    return out

def _names():
    out = []
    for name in (f"{family}/{mode}" for family, modes in rp.profile.ls().items() for mode in modes):
        try:
            obj = catalog._definition(name)
        except Exception:
            continue
        loop = obj.get("loopback")
        if loop is not None and not loop.get("unframed") and not obj.get("abstract") and not obj.get("receive_only"):
            out.append(name)
    return out

def link(case):
    if case in SPECIAL:
        return SPECIAL[case]()
    spec = catalog._definition(case).get("loopback")
    return _from_loopback(case, spec) if spec is not None else _from_bench_profile(case)

# ---- bit errors of a continuous BPSK or QPSK receiver, at its symbol decisions

THEORY = {2: lambda g: 0.5*math.erfc(math.sqrt(g)), 4: lambda g: 0.5*math.erfc(math.sqrt(g/2))} # BER by Es/N0 (linear), Gray

def _symbols(name, params, like, y):
    """(the symbols the profile's receiver puts into its constellation, its order), or None where that isn't one plain
    BPSK or QPSK decision on a stream"""
    rx = rp.profile.load(name, **params).rx()
    ops = getattr(rx, "ops", None)
    if not ops or any(type(op).__name__ in ("Burst", "Differential", "Despread", "Header") for _, op in ops):
        return None
    at = next((k for k, (_, op) in enumerate(ops) if type(op).__name__ == "Constellation"), None)
    if at is None:
        return None
    order = len(getattr(ops[at][1], "points", ())) or {"bpsk": 2, "qpsk": 4}.get(str(getattr(ops[at][1], "name", "")).split("/")[-1], 0)
    if order not in THEORY:
        return None
    d = Data(y, Fs=like.Fs, sps=like.sps, flush=True)
    for how, op in ops[:at]:
        d = d + op if how == "+" else d / op if how == "/" else d * op
        if isinstance(d, list): # (bursts, a list: there is no one stream to count bits on)
            return None
    return np.asarray(d.data).reshape(-1), order

def _lag(clean, noisy, take=16384):
    """How many symbols later than in `clean` the middle of it is in `noisy`"""
    take = min(take, len(clean)//2, len(noisy)//2)
    a = (len(clean) - take)//2
    n = 1 << (len(noisy) + take).bit_length()
    c = np.fft.ifft(np.fft.fft(noisy, n)*np.conj(np.fft.fft(clean[a:a + take], n)))[:len(noisy) - take + 1]
    return int(np.argmax(np.abs(c))) - a

def _bit_errors(clean, noisy, order, block=512):
    """(bit errors, bits) of noisy symbols against the clean run's, each block at its best lag and rotation"""
    errors = bits = 0
    lag = _lag(clean, noisy)
    for a in range(0, len(clean) - block, block):
        c = clean[a:a + block]
        if np.abs(c).min() < 0.3*np.median(np.abs(clean)): # (where the signal comes on or goes off there is nothing to decide)
            continue
        best = None
        for k in range(lag - 3, lag + 4):
            if a + k < 0 or a + k + block > len(noisy):
                continue
            z = np.vdot(c, noisy[a + k:a + k + block])
            if best is None or abs(z) > abs(best[1]):
                best = (k, z)
        if best is None:
            continue
        lag, z = best
        step = 2*np.pi/order
        w = noisy[a + lag:a + lag + block]*np.exp(-1j*step*np.round(np.angle(z)/step))
        if order == 2:
            errors += int(np.sum((w.real < 0) != (c.real < 0)))
            bits += block
        else:
            errors += int(np.sum((w.real < 0) != (c.real < 0)) + np.sum((w.imag < 0) != (c.imag < 0)))
            bits += 2*block
    return errors, bits

# ---- the sweeps

def noisy(L, esn0, trial, seed, offset=0.0):
    rng = np.random.default_rng([seed, trial])
    lead = int(rng.integers(2500, 6500))
    y = np.concatenate((np.zeros(lead, np.complex64), L.x, np.zeros(8000, np.complex64)))
    if offset:
        y = y*np.exp(2j*np.pi*offset/L.Fs*np.arange(len(y)))
    s = math.sqrt(_power(L.x)*L.Fs/L.baud/10**(esn0/10)/2)
    n = rng.standard_normal(2*len(y), np.float32)
    return (y + s*(n[:len(y)] + 1j*n[len(y):])).astype(np.complex64)

class Sweep:
    def __init__(self, L, case, opt):
        self.L, self.opt, self.t0 = L, opt, time.time()
        self.top = TOPS.get(case, TOP)
        self.seed = opt["seed"]*1_000_003 + zlib.crc32(case.encode())
        self.points = {}

    def share(self, esn0, offset=0.0):
        key = (esn0, offset)
        if key not in self.points:
            got = of = trial = 0
            while trial < self.opt["most"] and (of < self.opt["frames"] or trial < self.opt["least"]):
                if time.time() - self.t0 > self.opt["seconds"]:
                    raise TimeoutError(f"over {self.opt['seconds']:.0f} s")
                g, t = self.L.receive(noisy(self.L, esn0, trial, self.seed, offset))
                got, of, trial = got + g, of + t, trial + 1
            self.points[key] = (got, of)
        g, t = self.points[key]
        return g/t

    def curve(self):
        """[[Es/N0, share, frames]]: from where nothing comes through to where all does, 1 dB apart"""
        if self.share(self.top) == 0:
            return [[self.top, 0.0, self.points[self.top, 0.0][1]]]
        lo, hi = BOTTOM, self.top # half comes through somewhere between
        while hi - lo > 1:
            mid = (lo + hi)//2
            if self.share(mid) >= 0.5*self.share(self.top):
                hi = mid
            else:
                lo = mid
        e = hi
        while e > BOTTOM and self.share(e) > 0.02:
            e -= 1
        e, full = hi, 0
        while e < self.top and full < 2:
            e += 1
            full = full + 1 if self.share(e) >= max(0.99, self.share(self.top)) else 0
        return [[s, g/t, t] for (s, f), (g, t) in sorted(self.points.items()) if f == 0]

def threshold(points, target=PASS):
    """Es/N0 [dB] from which the share stays at `target` or over, between the points either side; None: it never does"""
    at = None
    for k, (x, v, _) in enumerate(points):
        if v < target:
            at = None
        elif at is None:
            at = k
    if at is None:
        return None
    if at == 0:
        return float(points[0][0])
    (x0, v0, _), (x1, v1, _) = points[at - 1], points[at]
    return x0 + (x1 - x0)*(target - v0)/(v1 - v0)

def offset_range(points):
    """[down, up] in percent of the symbol rate: how far each way PASS of what comes through on frequency still does"""
    share = {f: v for f, v in points}
    if not share.get(0.0):
        return None
    out = []
    for sign in (-1, 1):
        far = 0.0
        for f in sorted((f for f in share if f*sign > 0), key=abs):
            if share[f] < PASS*share[0.0]:
                break
            far = abs(f)
        out.append(100*far)
    return out

def ber_curve(L, seed, quick):
    clean = L.symbols(_quiet_noise(L.x)) if L.symbols else None
    if clean is None or len(clean[0]) < 4096:
        return None
    c, order = clean
    points = []
    for e in np.arange(0, 16.5, 1.0):
        errors = bits = 0
        for trial in range(2 if quick else 40):
            noisy_symbols = L.symbols(noisy(L, float(e), trial, seed))
            if noisy_symbols is None or len(noisy_symbols[0]) < 2048:
                break
            a, b = _bit_errors(c, noisy_symbols[0], order)
            errors, bits = errors + a, bits + b
            if bits >= (1e5 if quick else 1e6) or errors >= 2000:
                break
        if not bits:
            continue
        points.append([float(e), errors/bits, errors, bits])
        if errors/bits < 3e-4:
            break
    if len(points) < 2:
        return None
    loss = None
    for (x0, v0, *_), (x1, v1, *_) in zip(points, points[1:]):
        if v0 > BER_AT >= v1 > 0:
            at = x0 + (x1 - x0)*math.log(v0/BER_AT)/math.log(v0/v1)
            want = next(g for g in np.arange(-5, 20, 0.01) if THEORY[order](10**(g/10)) <= BER_AT)
            loss = float(at - want)
            break
    return {"order": order, "points": points, "loss": loss}

def run_case(job):
    case, opt = job
    t0 = time.time()
    out = {"name": case}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            L = link(case)
            if L.receive is None:
                raise ValueError("its receiver reads nothing of its clean transmission")
            s = Sweep(L, case, opt)
            out.update(baud=L.baud, unit=L.unit, sent_by=L.sent_by, frames=s.curve())
            out["threshold"] = threshold(out["frames"])
            out["offsets"] = out["range"] = None
            if out["threshold"] is not None:
                e = round(min(out["threshold"] + MARGIN, s.top), 1)
                pts = [(0.0, s.share(e))]
                for sign in (-1, 1): # outward, until it has failed twice in a row
                    failed = 0
                    for f in reversed(OFFSETS):
                        v = s.share(e, sign*f*L.baud)
                        pts.append((sign*f, v))
                        failed = failed + 1 if v < 0.5 else 0
                        if failed == 2:
                            break
                out["offsets"], out["offsets_at"] = sorted(pts), e
                out["range"] = offset_range(out["offsets"])
            out["ber"] = ber_curve(L, s.seed, opt["quick"])
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    out["seconds"] = time.time() - t0
    return out

# ---- charts

BLUE = "#2a78d6"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

def chart(c, base, where):
    """One PNG a case, or None without matplotlib"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    where.mkdir(parents=True, exist_ok=True)
    n = 1 + bool(c.get("offsets")) + bool(c.get("ber"))
    fig, axes = plt.subplots(1, n, figsize=(5.4*n + 0.6, 4.3), dpi=120, facecolor=SURFACE, squeeze=False)
    axes = list(axes[0])
    def panel(title, xlabel):
        ax = axes.pop(0)
        ax.set_facecolor(SURFACE)
        ax.set_title(title, color=INK, fontsize=10.5, loc="left")
        ax.set_xlabel(xlabel, color=INK2)
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.tick_params(colors=INK2, which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        return ax
    line = {"color": BLUE, "lw": 2, "marker": "o", "ms": 5, "zorder": 3, "label": "this run"}
    old = {"color": INK2, "lw": 1.2, "ls": "--", "zorder": 2, "label": "baseline"}
    ax = panel(f"{c['unit'].capitalize()} received [%]", "Es/N0 [dB]")
    ax.plot([p[0] for p in c["frames"]], [100*p[1] for p in c["frames"]], **line)
    if base.get("frames"):
        ax.plot([p[0] for p in base["frames"]], [100*p[1] for p in base["frames"]], **old)
    ax.axhline(100*PASS, color=INK2, lw=0.8, alpha=0.5)
    ax.set_ylim(-4, 104)
    if c.get("threshold") is not None:
        ax.annotate(f"90% at {c['threshold']:.1f} dB", (c["threshold"], 100*PASS), (8, -28), textcoords="offset points", color=INK, fontsize=9)
    if base.get("frames"):
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")
    if c.get("offsets"):
        ax = panel(f"{c['unit'].capitalize()} received [%], at {c['offsets_at']:g} dB", "Carrier offset [% of the symbol rate]")
        ax.set_xscale("symlog", linthresh=0.2)
        ax.plot([100*p[0] for p in c["offsets"]], [100*p[1] for p in c["offsets"]], **line)
        if base.get("offsets"):
            ax.plot([100*p[0] for p in base["offsets"]], [100*p[1] for p in base["offsets"]], **old)
        ax.axhline(100*PASS*dict(c["offsets"])[0.0], color=INK2, lw=0.8, alpha=0.5)
        ax.set_ylim(-4, 104)
        ticks = [t for t in (-20, -5, -1, -0.2, 0, 0.2, 1, 5, 20) if 100*c["offsets"][0][0] <= t <= 100*c["offsets"][-1][0]]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
    if c.get("ber"):
        b = c["ber"]
        ax = panel("Bit error rate at the symbol decisions", "Es/N0 [dB]")
        pts = [p for p in b["points"] if p[1] > 0]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], **line)
        x = np.linspace(pts[0][0], pts[-1][0], 80)
        ax.plot(x, [THEORY[b["order"]](10**(v/10)) for v in x], ":", color=INK, lw=1.4, label=f"theory, {'BPSK' if b['order'] == 2 else 'QPSK'}")
        ax.set_yscale("log")
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower left")
        if b["loss"] is not None:
            ax.text(0.98, 0.95, f"{b['loss']:.1f} dB over theory at {BER_AT:g}", transform=ax.transAxes, ha="right", color=INK, fontsize=9)
    fig.suptitle(c["name"], color=INK, fontsize=12.5, x=0.01, ha="left")
    fig.text(0.99, 0.965, f"sent by {c['sent_by']}", color=INK2, fontsize=9, ha="right")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    file = where / (c["name"].replace("/", "-") + ".png")
    fig.savefig(file, facecolor=SURFACE)
    plt.close(fig)
    return file

# ---- the run

def row(c):
    if "error" in c:
        return f"  {c['name']:34s} ERROR {c['error']}"
    t = "  never" if c["threshold"] is None else f"{c['threshold']:7.1f}"
    r = c["range"]
    more = lambda v: "+" if v >= 100*max(OFFSETS) else " " # (as far as is tried)
    off = "            -" if r is None else f"{-r[0]:+5.1f}{more(r[0])} {r[1]:+5.1f}{more(r[1])}"
    loss = c["ber"]["loss"] if c.get("ber") else None
    note = f"  best {100*max(p[1] for p in c['frames']):.0f}%" if c["threshold"] is None else ""
    return f"  {c['name']:34s} {t}  {off}  {'    -' if loss is None else f'{loss:5.1f}'}  {c['seconds']:5.0f} s{note}"

def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", nargs="+", help="cases by any part of their names")
    ap.add_argument("--core", action="store_true", help="the ten profiles across the families, and AIS from an independent transmitter")
    ap.add_argument("--list", action="store_true", help="the cases there are")
    ap.add_argument("--frames", type=int, default=200, help="frames a point, about (default 200)")
    ap.add_argument("--quick", action="store_true", help="40 frames a point")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=_bench.default_jobs(), help="cases at once")
    ap.add_argument("--seconds", type=float, default=900.0, help="give up on a case after this long")
    ap.add_argument("--db", type=float, default=0.5, help="a threshold this much higher [dB] is a regression (default 0.5)")
    _bench.add_args(ap)
    a = ap.parse_args(argv)
    every = cases()
    names = [n for n in (CORE if a.core else every) if not a.only or any(o.lower() in n.lower() for o in a.only)]
    if a.list or not names:
        print("\n".join(every))
        return 0 if a.list else 2
    opt = {"frames": 40 if a.quick else a.frames, "least": 4 if a.quick else 12, "most": 30 if a.quick else 120,
           "seed": a.seed, "seconds": a.seconds, "quick": a.quick}
    jobs = min(a.jobs, len(names))
    print(f"{len(names)} cases, {jobs} at once\n  {'case':34s} {'Es/N0':>7s}  {'offset [%]':>13s}  {'loss':>5s}")
    curves = {}
    with mp.get_context("spawn").Pool(jobs, maxtasksperchild=1) as pool:
        for c in pool.imap_unordered(run_case, [(n, opt) for n in names]):
            curves[c["name"]] = c
            print(row(c), flush=True)
    good = {n: c for n, c in curves.items() if "error" not in c}
    rec = _bench.Record("snr")
    for n in names:
        c = good.get(n, {})
        rec.add(f"{n} Es/N0 at 90% frames", c.get("threshold"), "dB", "lower", tol=a.db)
        r = c.get("range") or [None, None]
        rec.add(f"{n} offset down", r[0], "% baud", "higher", tol=0.01)
        rec.add(f"{n} offset up", r[1], "% baud", "higher", tol=0.01)
        if c.get("ber") and c["ber"]["loss"] is not None:
            rec.add(f"{n} loss at BER {BER_AT:g}", c["ber"]["loss"], "dB", "lower", tol=a.db)
    where = _bench.DIR / "snr"
    where.mkdir(parents=True, exist_ok=True)
    base = _read(where / "baseline_curves.json")
    (where / "curves.json").write_text(json.dumps(curves, indent=1))
    if len(names) < len(every): # the cases not run keep their baseline, and are not "gone" in a comparison
        kept = _read(Path(a.compare) if a.compare else where / "baseline.json").get("results", {})
        for k, v in kept.items():
            rec.results.setdefault(k, v)
    if a.update_baseline:
        (where / "baseline_curves.json").write_text(json.dumps({**base, **good}, indent=1))
    files = [f for n, c in good.items() if (f := chart(c, {} if a.update_baseline else base.get(n, {}), where / "charts"))]
    if files:
        print(f"{len(files)} charts in {(where / 'charts').relative_to(_bench.ROOT)}/")
    elif good:
        print("no charts: matplotlib is not installed (pip install -e \".[viz]\")")
    code = _bench.finish(a, rec)
    return code or (1 if len(good) < len(names) else 0)

if __name__ == "__main__":
    sys.exit(main())
