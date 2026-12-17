"""Beacon search and tracking: a signal repeats a known primary, a secondary says who sends it and where in the frame

    out = x + rp.sync.Beacon("lte", span=50e3)           samples cut into periods from a first frame of the cell,
    cells = rp.sync.beacons(x, 7.68e6, "lte")              its carrier offset taken off; every cell found, strongest first

A definition (config/beacon/<name>.json, `rp.sync.load_beacon`) names the OFDM map the synchronization signals are in
(`ofdm/lte/sync`: two symbols of known cells a period, the primary and the secondary, each a map of its own by a
`part` argument), the hypotheses (the primary's `hyp` over `values`: LTE's N_ID2; the secondary's: N_ID1), `layouts`
(map arguments: the places the pair can be in, FDD or TDD) and the identity the hypotheses add up to. What the search
needs of the signal comes from the map: where the primary and the secondary are (the symbols that have known cells), the
period they repeat in, and the lengths of the symbols between them (the prefixes). Nothing in the search is a standard's.
The primary and the secondary can each be a run of symbols instead of one (NB-IoT's are eleven): the primary is then
correlated whole, and its channel is carried to the secondary's subcarriers. `carrier` is for a signal whose subcarriers
are off the grid and start each symbol again at phase zero (NB-IoT's half subcarrier): that frequency [Hz], which the
`offset` searched about then includes.

Acquiring (on the first `acquire` seconds): the primary at a low rate (`search.fft` times the spacing) over a grid of
carrier offsets (`offset` +- `span`), its correlation folded on the period; then each primary at the full rate, the
fractional offset from the cyclic prefix, and the secondary of each, which votes on the secondary's hypothesis, the
variant and the label (which period of the frame it is). A cell found has its signals subtracted from the samples and the
search runs again about its carrier offset, so weaker cells on the same carrier are found too (`beacons` lists them;
`ident` says which one to receive, else the strongest). Tracking: each period's primary is found again near where the last
one put it (an alpha-beta loop on its position: the sample clock drifts) and the cyclic prefix trims the offset.

Out come the samples from the first period of the frame on, carrier offset taken off, cut into periods of exactly the
nominal length (a sample dropped or repeated between them as the clock drifts), so what follows sees the map's frames at
fixed places. Lost for `lose` periods, the cell is acquired again, and zeros stand in for the periods missed. Each frame
of a period publishes the fields the definition names (`sf`: its place in the cycle; `pci`: the identity; `variant`), and
`stream.est[name]` the lock: identity, hypotheses, variant, carrier offset, the clock's drift [ppm].
"""
from types import SimpleNamespace

import numpy as np
from pysdrlib import units

from .. import _config
from ..base import Stage
from ..base.control import anchor, publish
from ..base.types import Category, Rep
from ..errors import ConfigError
from ..signal.filters import convolve, correlate, correlate_bank, low_pass
from ..symbol.resource import load_map
from . import settings
from ..math.fft import fft, ifft
from .. import _strings
_s = _strings.of(__name__)


def ramp(n, start, step):
    """e^(-j 2 pi (start + step k)) for k = 0..n-1 (cycles): a derotation, complex64. Built from two short tables and their
    outer product (k = 128 a + b), not n exponentials: the phase is reduced to a cycle in float64 first, so it stays exact
    over a stream of any length"""
    b = np.arange(128)
    a = np.arange(-(-n//128))
    lo = np.exp(-2j*np.pi*((step*b) % 1.0))
    hi = np.exp(-2j*np.pi*((start + step*128*a) % 1.0))
    return (hi[:, None]*lo[None, :]).reshape(-1)[:n].astype(np.complex64)


# ---- the definition

class BeaconDefinition:
    """A beacon definition (config/beacon): the map, hypotheses and variants of a signal's synchronization"""
    def __init__(self, name, obj):
        self.name = name
        try:
            self.scs = float(obj["scs"])
            self.map = obj["map"]
            self.variants = {k: dict(v) for k, v in obj["layouts"].items()}
            self.primary, self.secondary = dict(obj["primary"]), dict(obj["secondary"])
        except KeyError as e:
            raise ConfigError(_s.beacon_needs(name=name, e_args=e.args[0])) from None
        self.n_ffts = [int(n) for n in obj.get("n_ffts", ())]
        self.identity = obj.get("identity", "0")
        self.search = {"fft": 128, "band": 0.47e6, **obj.get("search", {})}
        self.period = float(obj["period"]) if "period" in obj else None
        self.carrier = float(obj.get("carrier", 0.0))
        self.defaults = dict(obj.get("defaults", {})) # (what a stage searches with where it is not told: span, resolution, acquire, lose, gate)
        self.track = obj.get("track", "period") # "period": cut into periods; "slots": cut into slots, through a Doppler
        if self.track not in ("period", "slots"):
            raise ConfigError(_s.one_of(what=f"beacon {name}: track", choices=('period', 'slots'), got=self.track))
        if self.track == "slots":
            try:
                self.slot, self.patterns, self.auto = dict(obj["slot"]), dict(obj["patterns"]), dict(obj["auto"])
                self.frame = {k: obj["frame"][k] for k in ("subframe", "subframes", "half")}
            except KeyError as e:
                raise ConfigError(_s.beacon_tracking_in_slots_needs(name=name, e_args=e.args[0])) from None
            self.slot["scs"] = float(self.slot.get("scs", 15000.0))
        self.confirm = dict(obj["confirm"]) if "confirm" in obj else None # (how a profile's read of a block is run and read)
        self.fields = {"index": "sf", "identity": "pci", "variant": "variant", **obj.get("fields", {})}
        for part in (self.primary, self.secondary):
            n = part["values"]
            part["values"] = list(range(n)) if isinstance(n, int) else list(n)

    @staticmethod
    def load(name, obj):
        return BeaconDefinition(name, obj)

    def __repr__(self):
        return f"<beacon {self.name}: {units.format(self.scs, 'Hz')}, variants {list(self.variants)}>"

    def n_fft(self, fs):
        n = int(round(fs/self.scs))
        if abs(n*self.scs - fs) > 1 or (self.n_ffts and n not in self.n_ffts):
            have = ", ".join(f"{k*self.scs/1e6:g}" for k in self.n_ffts)
            raise ValueError(_s.is_not_a_rate_of_a(name=self.name, units_format_fs=units.format(fs, 'S/s'), units_format_scs=units.format(self.scs, 'Hz'), have=have))
        return n

    def identify(self, primary, secondary):
        return int(_config.evaluate(self.identity, {self.primary["hyp"]: primary, self.secondary["hyp"]: secondary}))


# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_config.declare_definition("beacon", {"scs": "float! the subcarrier spacing [Hz]", "map": "str! the OFDM map the signals are in",
    "layouts": "dict! the places the pair can be in: the map's arguments", "primary": "dict! hyp, values, args",
    "secondary": "dict! hyp, values, args", "n_ffts": "list the FFT sizes it takes", "identity": "str the hypotheses' sum",
    "search": "dict the primary's search: fft, band", "fields": "dict the published fields' names",
    "period": "float seconds the primary repeats in, where the map does not hold it",
    "carrier": "float Hz the subcarriers are off their grid by, each symbol starting at phase zero",
    "track": "str{period,slots} cut into periods, or into slots through a Doppler",
    "slot": "dict a slot's symbols and prefixes (tracking in slots)", "patterns": "dict where the candidate blocks start",
    "auto": "dict the pattern of each numerology",
    "frame": "dict a frame's timing: subframe [s], subframes, half (tracking in slots)",
    "confirm": "dict how a profile's read of a block is run and read: values, needs, result",
    "defaults": "dict what a stage searches with where it is not told: span, resolution, acquire, lose, gate"})

DOMAIN = _config.register_domain("beacon", {"beacon": BeaconDefinition.load})

def load_beacon(name, **params):
    """A beacon definition by name (config/beacon): `rp.sync.load_beacon("lte")`, `load_beacon("nr", scs=30000)`"""
    if isinstance(name, BeaconDefinition):
        return name
    return _config.load("beacon", name, params=params or None)


# ---- the definition at a sample rate

def _runs(symbols):
    """Symbols that follow one another, each as a list"""
    out = []
    for l in symbols:
        if out and l == out[-1][-1] + 1:
            out[-1].append(l)
        else:
            out.append([l])
    return out

class _Variant:
    """One variant at one FFT size: where the primary and the secondary are in a period, and what each is"""
    def __init__(self, spec, n_fft, args):
        self.spec, self.n_fft, self.args = spec, n_fft, args
        p, s = spec.primary, spec.secondary
        self.maps = {h: self._map(p, {p["hyp"]: h, s["hyp"]: 0}) for h in p["values"]}
        m0 = self.maps[p["values"][0]]
        sec = self._map(s, {p["hyp"]: p["values"][0], s["hyp"]: s["values"][0]})
        self.map = m0
        cycle = m0.frame*m0.frames
        prim = [l for l in range(cycle) if len(m0.symbol(l).pilots)]
        seco = [l for l in range(cycle) if len(sec.symbol(l).pilots)]
        if len(prim) < 1 or len(seco) < 1:
            raise ConfigError(_s.beacon_the_map_has_no_cells(spec_name=spec.name, spec_map=spec.map, primary_if_not='primary' if not prim else 'secondary'))
        p_runs, s_runs = _runs(prim), _runs(seco)
        self.p_run, self.s_run = p_runs[0], s_runs[0]
        self.multi = len(self.p_run) > 1 or len(self.s_run) > 1 or bool(spec.carrier)
        prim, seco = [r[0] for r in p_runs], [r[0] for r in s_runs]
        self.period_symbols = prim[1] - prim[0] if len(prim) > 1 else cycle
        self.p_sym = prim[0] % self.period_symbols
        # the secondary of the primary: the nearest one, before it or after (symbols, from the primary to it)
        half = self.period_symbols/2
        near = seco[0] - prim[0] if spec.period else (seco[0] - prim[0] + half) % self.period_symbols - half # (a period the map does not hold: no wrap)
        self.s_sym = self.p_sym + int(round(near))
        if near == 0:
            raise ConfigError(_s.beacon_the_secondary_and_the_primary(spec_name=spec.name))
        self.cycle = cycle//self.period_symbols # periods a frame cycle holds (what the secondary's label tells apart)
        self.seco = seco
        self.period = int(m0.offset(self.period_symbols))
        if spec.period:
            self.period = int(round(spec.period*n_fft*spec.scs)) # (a repetition the map does not hold: seconds)
        self.pss_off = int(m0.offset(self.p_sym) + m0.cp_of(self.p_sym))
        self.gap = int(m0.offset(self.p_sym) + m0.cp_of(self.p_sym) - m0.offset(self.s_sym) - m0.cp_of(self.s_sym))
        self.cp = int(m0.cp_of(self.p_sym))
        self.cp_symbols = int(args.get("cp_symbols", self.period_symbols))
        self.frames_per_period = self.period_symbols//m0.frame
        self.frame_len = int(m0.offset(m0.frame))
        c = m0.symbol(prim[0])
        self.bins = m0.bins[c.pilots] # the primary's bins (the secondary's are the same)
        self.pilot_idx = c.pilots # (and which of the map's carriers they are)
        self._tables = {}
        self.known = {h: m.symbol(prim[0]).values[m.symbol(prim[0]).pilots] for h, m in self.maps.items()}
        self.templates = {}
        for h, m in self.maps.items():
            X = np.zeros(n_fft, complex)
            X[self.bins] = self.known[h]
            self.templates[h] = ifft(X)
        if self.multi:
            self._spans(m0, sec)

    def _spans(self, m0, sec):
        """A primary and a secondary of several symbols: each symbol's useful start from its run's first, the turn that takes
        its carrier phase off, the primary's values symbol by symbol and whole in time"""
        fs = self.n_fft*self.spec.scs
        first = m0.offset(self.p_run[0]) + m0.cp_of(self.p_run[0])
        def places(run, origin):
            at = np.array([m0.offset(l) + m0.cp_of(l) for l in run], np.int64)
            return at - at[0], np.exp(2j*np.pi*((self.spec.carrier*(at - origin)/fs) % 1.0))
        self.p_at, self.p_turn = places(self.p_run, first)
        s_first = m0.offset(self.s_run[0]) + m0.cp_of(self.s_run[0])
        self.s_at, self.s_turn = places(self.s_run, first)
        c = sec.symbol(self.s_run[0])
        self.s_bins = m0.bins[c.pilots]
        mine, theirs = m0.active[self.pilot_idx], m0.active[c.pilots]
        self.take = np.argmin(np.abs(theirs[:, None] - mine[None, :]), axis=1) # (the nearest carrier the primary has)
        self.known, self.templates = {}, {}
        for h, m in self.maps.items():
            cells = [m.symbol(l) for l in self.p_run]
            self.known[h] = np.array([x.values[x.pilots] for x in cells])
            wave = np.zeros(int(self.p_at[-1]) + self.n_fft, complex)
            for l, at, turn, v in zip(self.p_run, self.p_at, self.p_turn, self.known[h]):
                X = np.zeros(self.n_fft, complex)
                X[self.bins] = v
                cp = int(m0.cp_of(l)) if at else 0
                wave[at - cp:at + self.n_fft] = ifft(X)[(np.arange(self.n_fft + cp) - cp) % self.n_fft]*np.conj(turn)
            self.templates[h] = wave

    def _map(self, part, hyps):
        extra = {k: v for k, v in self.args.items() if k != "cp_symbols"}
        return load_map(self.spec.map, n_fft=self.n_fft, **extra, **part.get("args", {}), **hyps)

    def table(self, h):
        """(the secondary's hypotheses x periods of the cycle, bins): every value it can hold, the hypothesis major"""
        t = self._tables.get(h)
        if t is None:
            s, p = self.spec.secondary, self.spec.primary
            rows = []
            for v in s["values"]:
                m = self._map(s, {p["hyp"]: h, s["hyp"]: v})
                for l in self.seco:
                    cells = [m.symbol(l + j) for j in range(len(self.s_run))]
                    rows.append(np.concatenate([c.values[c.pilots] for c in cells]))
            t = self._tables[h] = np.array(rows)
        return t

    def secondary_values(self, h, hyp2, label):
        t = self.table(h)
        return t[hyp2*self.cycle + label]


class _Geometry:
    """A definition at a sample rate: its variants' places, the low rate the primary is searched at"""
    def __init__(self, spec, fs):
        self.spec, self.fs = spec, fs
        self.n_fft = spec.n_fft(fs)
        self.variants = {k: _Variant(spec, self.n_fft, v) for k, v in spec.variants.items()}
        low = spec.search["fft"]
        self.low_rate = low*spec.scs
        first = next(iter(spec.variants.values()))
        self.low = _Variant(spec, low, first)
        self.low_templates = [self.low.templates[h] for h in spec.primary["values"]]

_GEOMETRY = {}

def _geometry(spec, fs):
    key = (spec.name, spec.scs, float(fs))
    g = _GEOMETRY.get(key)
    if g is None:
        if len(_GEOMETRY) >= settings.beacon.GEOMETRIES:
            _GEOMETRY.clear()
        g = _GEOMETRY[key] = _Geometry(spec, fs)
    return g


# ---- the search

def _find(y, guess, tmpl, half):
    """(position of the primary's useful start, normalized correlation) within +-half samples of guess, or None"""
    a = guess - half
    seg = y[max(a, 0):a + 2*half + len(tmpl)]
    if a < 0 or len(seg) < 2*half + len(tmpl):
        return None
    c = np.abs(correlate(seg, tmpl))
    j = int(np.argmax(c))
    e = np.sqrt(np.sum(np.abs(seg[j:j + len(tmpl)])**2)*np.sum(np.abs(tmpl)**2))
    return a + j, float(c[j]/max(e, 1e-30))

def _cp_places(V, n):
    """(the prefixes' samples of n symbols from a period start, each symbol's end among them, its prefix's end), kept"""
    got = _PLACES.get((id(V), n))
    if got is None or got[0] is not V:
        cps = np.array([V.map.cp_of(s) for s in range(n)], np.int64)
        starts = np.concatenate(([0], np.cumsum(cps + V.n_fft)))[:-1]
        inside = np.cumsum(cps) - cps
        at = np.arange(int(cps.sum())) + np.repeat(starts - inside, cps)
        if len(_PLACES) >= 64:
            _PLACES.clear()
        got = _PLACES[id(V), n] = (V, at, starts + cps + V.n_fft, np.cumsum(cps))
    return got[1:]

_PLACES = {}

def _cp_acc(y, start, V, n=None):
    """The prefixes of n symbols from a period start against their ends, summed: the phase between them is the residual offset's"""
    n = V.cp_symbols if n is None else n
    if start < 0 or n < 1:
        return 0j
    at, ends, upto = _cp_places(V, n)
    whole = int(np.searchsorted(ends, len(y) - start, side="right")) # symbols that are in y
    if not whole:
        return 0j
    idx = start + at[:upto[whole - 1]]
    return np.vdot(y[idx + V.n_fft], y[idx])

def _cp_offset(y, start, V, fs, n=None):
    """Residual carrier offset [Hz] from the cyclic prefixes of n symbols from a period start (+- half a spacing)"""
    acc = _cp_acc(y, start, V, n)
    return float(-np.angle(acc)/(2*np.pi*V.n_fft/fs)) if acc else 0.0

def _vote(y, p, V, h, geo):
    """(the secondary's hypothesis, its place in the cycle, metric) of the secondary before the primary of root h whose
    useful part starts at p, or None"""
    n = V.n_fft
    t6 = p - V.cp//4 # (a little early: inside the prefix; the same for both symbols, so the channel takes the ramp)
    t5 = t6 - V.gap
    if V.multi:
        return _vote_runs(y, t6, t5, V, h)
    if t5 < 0 or t5 + n > len(y) or t6 + n > len(y):
        return None
    Y6, Y5 = fft(y[t6:t6 + n])[V.bins], fft(y[t5:t5 + n])[V.bins]
    est = Y6/V.known[h]
    # Y5 matched to the channel times each hypothesis, normalized: 1 where Y5 is that times it, whatever the channel's shape
    m = np.abs(V.table(h) @ (Y5*np.conj(est)))/np.sqrt(max(np.sum(np.abs(Y5)**2)*np.sum(np.abs(est)**2), 1e-30))
    i = int(np.argmax(m))
    return i//V.cycle, i % V.cycle, float(m[i])

def _vote_runs(y, tp, ts, V, h):
    """`_vote` for runs of symbols: the primary's channel on each subcarrier from all its symbols, the secondary's symbols
    matched to it times each hypothesis"""
    n = V.n_fft
    if min(tp, ts) < 0 or max(tp + V.p_at[-1], ts + V.s_at[-1]) + n > len(y):
        return None
    P = np.stack([fft(y[tp + a:tp + a + n])[V.bins] for a in V.p_at])*V.p_turn[:, None]
    S = np.stack([fft(y[ts + a:ts + a + n])[V.s_bins] for a in V.s_at])*V.s_turn[:, None]
    est = np.mean(P/V.known[h], axis=0)[V.take]
    S, w = S.reshape(-1), np.tile(est, len(V.s_at))
    m = np.abs(np.conj(V.table(h)) @ (S*np.conj(w)))/np.sqrt(max(np.sum(np.abs(S)**2)*np.sum(np.abs(w)**2), 1e-30))
    i = int(np.argmax(m))
    return i//V.cycle, i % V.cycle, float(m[i])

def _candidates(x, fs, geo, offset, span, resolution, hyps):
    """Primary peaks of the samples, best first: (hypothesis index, offset [Hz], position mod a period at the full rate,
    peak/median). The samples are moved by `offset`, filtered to the primary's band and the span, and taken to the low
    rate once; each offset tried is then a turn of the templates"""
    spec, low = geo.spec, geo.low
    ratio = int(round(fs/geo.low_rate))
    period = low.period
    y0 = convolve(x*ramp(len(x), 0.0, offset/fs), low_pass(129, spec.search["band"] + span + 50e3, fs).filt, "same")[::ratio]
    guard = low.n_fft//2
    found = []
    offsets = np.arange(-span, span + resolution/2, resolution)
    # (an offset of the samples is the opposite one of the template: the same magnitudes, and the samples are transformed once)
    low_t = np.stack([geo.low_templates[r] for r in hyps])
    turns = np.exp(2j*np.pi*offsets[:, None]*np.arange(low_t.shape[1])/geo.low_rate)
    bank = correlate_bank(y0, (turns[:, None, :]*low_t[None]).reshape(-1, low_t.shape[1]))
    for d in offsets:
        for r in hyps:
            c = np.abs(next(bank))**2
            m = len(c)//period*period
            if m == 0:
                continue
            fold = c[:m].reshape(-1, period).mean(0)
            floor = max(np.median(fold), 1e-30)
            rest = fold.copy()
            for _ in range(spec.search.get("peaks", settings.beacon.PEAKS)): # a hypothesis's peaks: cells of one primary differ in timing
                j = int(np.argmax(rest))
                score = rest[j]/floor
                if score < spec.search.get("fold_min", settings.beacon.FOLD_MIN): # (chance is ~3-5)
                    break
                found.append((r, offset + d, j*ratio, float(score)))
                rest[(j + np.arange(-guard, guard + 1)) % period] = 0
    found.sort(key=lambda v: -v[3])
    out = []
    for v in found: # The best offset of each peak. A Zadoff-Chu root also peaks, moved in time, at offsets whole
        # subcarriers away, as high as at the true one: those are candidates of their own, the secondary tells them apart
        if not any(v[0] == w[0] and abs(v[1] - w[1]) <= 10e3
                   and min((v[2] - w[2]) % (period*ratio), (w[2] - v[2]) % (period*ratio)) <= guard*ratio for w in out):
            out.append(v)
    return out

def _lock(x, fs, geo, candidate, variant, gate, opts=None):
    """The lock on the cell at a primary peak (`_candidates`), or None where the secondary does not agree on one"""
    spec = geo.spec
    r, off, p0, _ = candidate
    h = spec.primary["values"][r]
    V0 = next(iter(geo.variants.values()))
    period, nfft = V0.period, geo.n_fft
    y = x*ramp(len(x), 0.0, off/fs)
    tmpl = V0.templates[h]
    pos, corr = [], []
    guess = p0
    while guess + len(tmpl) + 64 < len(y):
        f = _find(y, guess, tmpl, 64 if not pos else 8)
        if f is None and not pos: # (a peak at the very start: its next)
            guess += period
            continue
        if f is not None and f[1] >= gate:
            pos.append(f[0])
            corr.append(f[1])
            guess = f[0] + period
        else:
            guess += period
    if len(pos) < 2:
        return None
    # The variant and the secondary's hypothesis: the layout whose votes agree
    best = None
    for name in geo.variants if variant == "auto" else (variant,):
        V = geo.variants[name]
        votes = [(p, _vote(y, p, V, h, geo)) for p in pos]
        votes = [(p, v) for p, v in votes if v is not None]
        if not votes:
            continue
        n1s = [v[0] for _, v in votes]
        hyp2 = max(set(n1s), key=n1s.count)
        n = n1s.count(hyp2)
        if n >= max(2, len(n1s)//2 + 1) and (best is None or n/len(n1s) > best[0]):
            best = (n/len(n1s), name, hyp2, votes)
    if best is None:
        return None
    _, name, hyp2, votes = best
    V = geo.variants[name]
    if spec.search.get("pool"): # (a period holds few symbols: their prefixes of all the periods are summed, not each alone)
        acc = sum(_cp_acc(y, p - V.pss_off, V) for p in pos if p >= V.pss_off)
        if acc:
            off += float(-np.angle(acc)/(2*np.pi*nfft/fs))
    else:
        cps = [_cp_offset(y, p - V.pss_off, V, fs) for p in pos if p >= V.pss_off]
        if cps:
            off += float(np.median(cps))
    y = x*ramp(len(x), 0.0, off/fs)
    votes = [(p, v) for p, v in ((p, _vote(y, p, V, h, geo)) for p in pos) if v is not None and v[0] == hyp2]
    if len(votes) < 2:
        return None
    if spec.track == "slots" and opts is not None and opts.confirm is not None: # (the frame is found from the blocks, by what a read of the block says)
        from . import beacon_slots
        return beacon_slots.finish(x, fs, geo, V, name, h, hyp2, [p for p, _ in votes], off, corr, opts, ramp)
    # The place in the cycle of each primary: the secondary's label, made to count on (the majority of the agreeing ones decides)
    k0 = [(round((p - pos[0])/period) + v[1]) % V.cycle for p, v in votes]
    par = max(range(V.cycle), key=lambda c: sum(1 for k in k0 if k == c))
    first = next((p for p in pos if (round((p - pos[0])/period) + par) % V.cycle == 0 and p >= V.pss_off), None)
    if first is None: # (whose period starts in the buffer)
        return None
    return SimpleNamespace(hyp1=h, hyp2=hyp2, ident=spec.identify(h, hyp2), variant=name, f=off,
                           start=float(first - V.pss_off), period=float(period), label=0, miss=0, tmpl=tmpl, metric=0.0, usual=0.0,
                           corr=float(np.median(corr)), signals=pos, parity=par, pss_off=V.pss_off,
                           sss=float(np.mean([v[2] for _, v in votes])), cycle=V.cycle)

def _cancel(x, fs, geo, lk):
    """(x with the cell's signals taken out, their power): at each occurrence the channel on the bins (least squares,
    smoothed so what other cells put there stays) times the signal sent, subtracted"""
    x = np.array(x)
    V = geo.variants[lk.variant]
    nfft, cp = geo.n_fft, V.cp
    idx = np.arange(-cp, nfft) % nfft # a symbol with its prefix, of one period
    smooth = np.ones(settings.beacon.SMOOTH)
    norm = np.convolve(np.ones(len(V.bins)), smooth, "same")
    power = []
    for p in lk.signals:
        label = (round((p - lk.signals[0])/lk.period) + lk.parity) % V.cycle
        for at, seq in ((p, V.known[lk.hyp1]), (p - V.gap, V.secondary_values(lk.hyp1, lk.hyp2, label))):
            if at - cp < 0 or at + nfft > len(x):
                continue
            turn = ramp(nfft + cp, lk.f*(at - cp)/fs, lk.f/fs)
            W = fft(x[at:at + nfft]*turn[cp:])
            h = np.convolve(W[V.bins]*np.conj(seq)/np.abs(seq)**2, smooth, "same")/norm
            S = np.zeros(nfft, complex)
            S[V.bins] = h*seq
            x[at - cp:at + nfft] -= ifft(S)[idx]*np.conj(turn)
            power.append(float(np.mean(np.abs(h)**2)))
    return x, (float(np.mean(power)) if power else 0.0)

def _cells(x, fs, geo, offset, span, resolution, variant, gate, max_cells, opts=None):
    """The locks on the cells of the samples, strongest first, each taken out before the next is looked for"""
    x = np.asarray(x, complex)
    seen = set()
    carrier = None # the first cell's offset: the others on the carrier are within settings.beacon.SAME_CARRIER of it
    hyps = range(len(geo.spec.primary["values"]))
    while len(seen) < max_cells:
        # The strongest cell must stand out of the whole band at `gate`; one under it, once it is out, by less
        around, wide = (offset, span) if carrier is None else (carrier, settings.beacon.SAME_CARRIER)
        step = resolution if carrier is None else settings.beacon.SAME_CARRIER/2
        candidates = _candidates(x, fs, geo, around, wide, step, hyps)
        best = None
        for c in candidates[:settings.beacon.CANDIDATES]:
            if c[3] < 0.2*candidates[0][3]:
                break
            lk = _lock(x, fs, geo, c, variant, gate if carrier is None else min(gate, 0.05), opts)
            if (lk is not None and lk.ident not in seen and lk.sss >= settings.beacon.SECONDARY_MIN
                    and (best is None or lk.sss > best.sss)
                    and (carrier is None or abs(lk.f - carrier) <= settings.beacon.SAME_CARRIER)):
                best = lk
                if lk.sss >= settings.beacon.SECONDARY_SURE:
                    break
        if best is None:
            return
        best.power = 0.0
        if geo.spec.track == "period" and not geo.variants[best.variant].multi: # (a tracker in slots, or signals of several symbols, follows one cell)
            x, best.power = _cancel(x, fs, geo, best)
        seen.add(best.ident)
        carrier = best.f if carrier is None else carrier
        yield best

def beacons(x, fs, definition, offset=0.0, span=50e3, resolution=5e3, variant="auto", acquire=0.04, max_cells=8, gate=0.2):
    """The cells on a carrier, strongest first, from the start of x

    A list of dicts: ident, the hypotheses by name, variant, offset [Hz from the center], start (the first sample of a
    period of the cell's frame), strength (the mean secondary correlation, 1: clean), level_db (the signals' power
    against the strongest's). offset, span, resolution: the carrier offsets searched; acquire: seconds looked at; gate:
    the strongest cell's primary correlation at least"""
    spec = load_beacon(definition)
    fs = float(fs)
    geo = _geometry(spec, fs)
    x = np.asarray(x[:int(acquire*fs)], complex)
    out = []
    for lk in _cells(x, fs, geo, float(offset), float(span), float(resolution), variant, gate, int(max_cells)):
        V = geo.variants[lk.variant]
        out.append({"ident": lk.ident, spec.primary["hyp"]: lk.hyp1, spec.secondary["hyp"]: lk.hyp2, "variant": lk.variant,
                    "offset": float(lk.f), "start": int(round(lk.start)), "strength": lk.sss, "power": lk.power,
                    "period": V.period})
    top = max((c["power"] for c in out), default=1.0) or 1.0
    for c in out:
        c["level_db"] = float(10*np.log10(max(c.pop("power"), 1e-30)/top))
    return out


# ---- the stream

class Beacon(Stage):
    """A beacon search and tracker (see the module)

    definition: a config/beacon name; offset: where the carrier is expected [Hz from the center]; span, resolution: the
    offsets searched around it [Hz]; acquire: seconds of samples the acquisition looks at; lose: periods without the
    primary before acquiring again; gate: the primary's normalized correlation below which a period has none (those
    not given are the definition's `defaults`); ident: the cell to receive (-1: the strongest); variant: one of the
    definition's, or "auto" (the secondary says)"""
    CATEGORY = Category.SYNC
    CONTROLS = {}

    def __init__(self, definition, offset=0.0, span=None, resolution=None, acquire=None, lose=None, gate=None, ident=-1,
                 variant="auto", name="cell", confirm=None, pattern="auto", fc=0.0):
        self.spec = load_beacon(definition)
        base = {"span": 50e3, "resolution": 5e3, "acquire": 0.04, "lose": 20, "gate": 0.2, **self.spec.defaults}
        span, resolution, acquire, lose, gate = [base[k] if v is None else v for k, v in
                                                 (("span", span), ("resolution", resolution), ("acquire", acquire),
                                                  ("lose", lose), ("gate", gate))]
        self.opts = SimpleNamespace(confirm=confirm, pattern=pattern, fc=float(fc))
        self.fc = float(fc)
        if variant != "auto" and variant not in self.spec.variants:
            raise ValueError(_s.beacon_variant_auto(variant=variant, join_spec_variants=', '.join(self.spec.variants)))
        self.offset, self.span, self.resolution = float(offset), float(span), float(resolution)
        self.acquire, self.lose, self.gate, self.name = float(acquire), int(lose), float(gate), name
        self.ident, self.variant = int(ident), variant

    def __str__(self):
        return f"Beacon({self.spec.name}, {units.format(self.offset, 'Hz', sign=True)}{'' if self.ident < 0 else f', cell {self.ident}'})"

    def takes(self, encode=True):
        return {Rep.SAMPLES}

    def new_state(self, meta):
        return SimpleNamespace(buf=None, base=0, lock=None, out_count=0, slots_out=0, frames=0, lost=0, part=None, lock_size=0,
                               est={"locked": False, "acquired": 0, "lost": 0,
                                    **({"slots": 0} if self.spec.track == "slots" else {"periods": 0})})

    def _acquire(self, x, fs, geo):
        """The lock from a buffer of samples, or None"""
        n = 1 if self.ident < 0 else 8
        for lk in _cells(x, fs, geo, self.offset, self.span, self.resolution, self.variant, self.gate, n, self.opts):
            if self.ident < 0 or lk.ident == self.ident:
                # A cell under another correlates less over the whole band: tracked at half what it was found at
                lk.gate = self.gate if self.ident < 0 else min(self.gate, 0.5*lk.corr)
                return lk
        return None

    def step(self, x, st, meta):
        fs = meta.Fs
        geo = _geometry(self.spec, fs)
        if self.spec.track == "slots":
            from . import beacon_slots
            return beacon_slots.step(self, x, st, meta, geo, ramp, _find)
        out, made = [], 0
        for period, V, lk, at, length in self._periods(x, st, meta, geo):
            if period is None: # periods missed: zeros
                out.append(np.zeros(length, np.complex64))
            else:
                self._publish(meta, st, geo, V, lk, at, made)
                out.append(period)
            made += length
        meta.stream.est[self.name] = {k: v for k, v in st.est.items() if k not in ("next", "label")}
        return np.concatenate(out) if out else np.asarray(x)[:0].astype(np.complex64)

    def frames(self, x, st, meta):
        """What `step` finds in a block as whole frames, for a receiver that reads many at once (periods tracked, not slots):
        (samples (F, n) aligned and derotated, {field: (F,)} as published for each, their input positions (F,), the frames
        missed before each (F,)). Nothing is published or anchored"""
        geo = _geometry(self.spec, meta.Fs)
        if self.spec.track == "slots":
            from . import beacon_slots
            return beacon_slots.frames(self, x, st, meta, geo, ramp, _find)
        names = self.spec.fields
        unit_len = next(iter(geo.variants.values())).frame_len
        samples, index, ident, variant, count, at_, missed = [], [], [], [], [], [], []
        for period, V, lk, at, length in self._periods(x, st, meta, geo):
            if period is None:
                st.lost += length//unit_len # (kept until a frame follows, whatever block it is in)
                continue
            unit = V.frames_per_period
            for j in range(unit):
                samples.append(period[j*V.frame_len:(j + 1)*V.frame_len])
                at_.append(at + int(round(j*V.frame_len*lk.period/V.period)))
                index.append((lk.label*unit + j) % (lk.cycle*unit))
                ident.append(lk.ident)
                variant.append(list(self.spec.variants).index(lk.variant))
                count.append(st.frames + j)
                missed.append(st.lost)
                st.lost = 0
            st.frames += unit
        meta.stream.est[self.name] = {k: v for k, v in st.est.items() if k not in ("next", "label")}
        fields = {names["index"]: np.array(index), names["identity"]: np.array(ident), names["variant"]: np.array(variant),
                  "count": np.array(count)}
        stacked = np.stack(samples) if samples else np.zeros((0, unit_len), np.complex64)
        return stacked, fields, np.array(at_, np.int64), np.array(missed, np.int64)

    def _periods(self, x, st, meta, geo):
        """The tracking over a block: (period aligned and derotated, variant, lock, input position, its samples) for each,
        (None, None, None, 0, samples) for those missed before one acquired again. The lock goes on when asked for the next"""
        fs, nfft = meta.Fs, geo.n_fft
        x = np.asarray(x)
        if st.buf is None:
            st.buf, st.base = x[:0].astype(np.complex64), meta.pos
        st.buf = np.concatenate((st.buf, x.astype(np.complex64)))
        L = next(iter(geo.variants.values())).period
        while True:
            if st.lock is None:
                n = int(self.acquire*fs)
                if len(st.buf) < max(n, 2*L + 4096):
                    break
                lock = self._acquire(st.buf[:n].astype(np.complex128), fs, geo)
                if lock is None: # Nothing here: keep the last period's worth (a primary may straddle) and look again
                    keep = len(st.buf) - L
                    st.buf, st.base = st.buf[keep:], st.base + keep
                    continue
                lock.start += st.base
                if st.est.get("next") is not None: # Acquired again: zeros for the periods missed (so many it keeps the cycle)
                    gap = max(int(round((lock.start - st.est["next"])/L)), 0)
                    gap += (gap + st.est["label"]) % lock.cycle
                    st.frames += gap*next(iter(geo.variants.values())).frames_per_period
                    yield None, None, None, 0, gap*L
                st.lock = lock
                st.est.update(locked=True, acquired=st.est["acquired"] + 1, ident=lock.ident, variant=lock.variant,
                              **{self.spec.primary["hyp"]: lock.hyp1, self.spec.secondary["hyp"]: lock.hyp2})
            lk = st.lock
            V = geo.variants[lk.variant]
            a = int(round(lk.start)) - st.base
            if a < 0: # (behind the buffer: the clock ran fast past a cut; start at what is here)
                lk.start, a = float(st.base), 0
            need = a + L + V.pss_off + max(nfft, len(lk.tmpl)) + 16
            if len(st.buf) < need + 16:
                if meta.flush and len(st.buf) >= a + L: # The stream's last period: out as it is (no primary after it to track)
                    yield st.buf[a:a + L]*ramp(L, lk.f*(a + st.base)/fs, lk.f/fs), V, lk, st.base + a, L
                    st.buf, st.base = st.buf[a + L:], st.base + a + L
                    st.est["periods"] += 1
                break
            o = min(a, 16) # y[o] is the period's first sample
            y = (st.buf[a - o:need]*ramp(need - a + o, lk.f*(a - o + st.base)/fs, lk.f/fs)).astype(np.complex128)
            r = _find(y, o + V.pss_off, lk.tmpl, 6)
            # (the best of a few lags of noise passes a low gate: a tracked cell is also held to what it has been giving)
            if r is not None and r[1] >= max(lk.gate, settings.beacon.TRACK_FALL*lk.usual):
                lk.usual += (r[1] - lk.usual)/(settings.beacon.TRACK_MEAN if lk.usual else 1)
                e = r[0] - (o + V.pss_off)
                lk.start += 0.3*e
                lk.period += 0.02*e
                lk.miss, lk.metric = 0, r[1]
            else:
                lk.miss += 1
            a2 = int(round(lk.start)) - st.base
            o2 = o + (a2 - a)
            period = y[o2:o2 + L] if 0 <= o2 and o2 + L <= len(y) else y[o:o + L]
            yield period.astype(np.complex64), V, lk, int(round(lk.start)), L
            lk.f += 0.5*_cp_offset(y, o2 if 0 <= o2 else o, V, fs)
            lk.label = (lk.label + 1) % lk.cycle
            lk.start += lk.period
            st.est.update(periods=st.est["periods"] + 1, cfo=lk.f, ppm=(lk.period/L - 1)*1e6, metric=lk.metric,
                          next=lk.start, label=lk.label)
            drop = max(int(lk.start) - st.base - 64, 0)
            st.buf, st.base = st.buf[drop:], st.base + drop
            if lk.miss >= self.lose:
                st.lock = None
                st.est.update(locked=False, lost=st.est["lost"] + 1)

    def _publish(self, meta, st, geo, V, lk, at, made):
        """The fields of each frame of the period that starts at the input's absolute position `at`, made[0] its output
        item: its place in the cycle, the identity, the variant"""
        names = self.spec.fields
        unit = V.frames_per_period
        variant = list(self.spec.variants).index(lk.variant)
        for j in range(unit):
            here = at + int(round(j*V.frame_len*lk.period/V.period))
            anchor(meta, self, here, made + j*V.frame_len, rate=V.period/lk.period)
            publish(meta, self, {names["index"]: (lk.label*unit + j) % (lk.cycle*unit), names["identity"]: lk.ident,
                                 names["variant"]: variant, "count": st.frames + j}, at=here, out=made + j*V.frame_len,
                    span=int(round(V.frame_len*lk.period/V.period)))
        st.frames += unit
