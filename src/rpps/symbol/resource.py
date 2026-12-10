"""Resource maps: what each cell (carrier, OFDM symbol) of an OFDM signal holds

One description for every operator that needs it: `rp.symbol.Carriers` (data symbols <-> carrier values),
`rp.sync.PilotEqualizer` (the channel from the known cells), `rp.sync.PilotAlign` and `rp.sync.OFDMFrameSync` (integer
carrier offset and frame phase from them), `rp.wave.OFDMTx` / `OFDMRx` (the time structure). A new OFDM signal is a
definition, config/ofdm/<group>/<name>.json, `rp.symbol.load_map("<group>/<name>")`:

    {"n_fft": 64, "cp": 16,                    FFT size and cyclic prefix (samples)
     "carriers": {"from": -26, "to": 26},      the active carriers, signed (0: DC): a range (both ends included, "step"), a list
     "null": [0],                              carriers left out of it
     "cps": [96, 32, 0],                       the first symbols' own prefixes (of a frame, or of a burst); the rest: "cp"
     "covers": [{"block": 16, "signs": [1, -1, 1, 1, -1, -1, -1]}],   a sign each `block` samples of a symbol (prefix included),
                                               for the first symbols like "cps" (null: none): a training field repeated and
                                               covered (DECT-2020's STF); the symbol's FFT window has it taken off
     "frame": 76,                              symbols a frame: the layout repeats ("frames": after how many frames)
     "head": 3, "period": 127,                 no "frame" (a burst): "head" symbols once, then the layout repeats every "period"
     "gap": {"preamble": "preamble/..", "values": {...}},      before each frame's first symbol, samples that are no symbol:
                                               a count of them, or a preamble definition (rpps.sequence.repeated) with the
                                               values it is sent with (rpps.sync.RepeatedPreambleSync finds frames by it)
     "turn": "90*(k >= 0)",                    degrees everything on a carrier is sent turned by, cells' values before it
                                               (a channel's upper half): the estimators smooth the channel without it
     "scale": "(52/56)**0.5",                  amplitude everything the symbols send is sent with (a number or an expression
                                               of the params): a field normalized by its own carriers (802.11n's HT
                                               fields, 56, after the legacy ones' 52); receivers have it in the channel
     "differential": "time",                   data cells carry changes: from the same carrier one symbol before ("time"), or from
                                                the active carrier before in the symbol ("frequency")
     "cells": [group, ...]}                    in order, a later group overriding an earlier; active cells no group names are data

A group says which cells, their role, and what the known ones hold:

    {"role": "data" | "pilot" | "training" | "reserved" | "null",
     "symbols": 0 | [0, 1] | {"from": 3, "to": 9, "step": 2},      which symbols (default all; "to" excluded)
     "carriers": [-21, -7, 7, 21] | {"from": -26, "to": 26, "step": 4},   which carriers (default all active)
     "where": "(k + 852 - 3*(l % 4)) % 12 == 0",                   and an expression over k, i, l, m, s (symbols too)
     "value": 1 | [re, im],   or "values": [...]  or "phases": [...], "order": 4    (one for each carrier selected)
     or "phases": "an expression", "order": 1024,    each cell's phase by formula (below), in 1/order of a turn
     or "sequence": "name", "args": {...}, "index": "k + 852", "map": [1, -1],      a sequence's items (rpps.sequence)
     "bits": 2,                                                    items of that many bits (from bit index*bits) pick the
                                                                   value from "map" (2**bits of them: a QPSK pair)
     "times": [{value keys}, ...],                                 factors (a polarity from one sequence, symbol by symbol)
     "boost": "4/3",                                               amplitude factor (a number or an expression)
     "word": {"header": name, "fields": {field: expression},       a signalling word sent differentially along the
              "values": {name: number}},                           symbols of a frame: the header definition's bits for
                                                                   these fields (numbers, or expressions over m, the
                                                                   params and "values"; its CRC made), one a symbol from
                                                                   symbol 1, a 1 turning the cells' value over from there
                                                                   on (0: no word)
     "rank": "(i - 462) % 600",    data cells: the order they are taken in, by rank, then carrier (a standard that counts a
                                   channel's cells from inside the band, wrapping round); a cell with no rank has 0
     "frame_rank": "i0*14 + l",    data cells: the order across the frame's symbols (`ResourceMap.frame_order`), by rank then as given
     "units": {"by": "i // 4",     the cells as units (a resource element group): `by` gives a cell's unit, those of a symbol that
               "except": [maps],   share one make it; the units a listed map's data cells are in are dropped, `keep`
               "keep": "u % 2 == 0"}   (over u, the unit's number among those that remain in its symbol, n how many remain and
                                   counts, how many remain in each symbol of the frame) chooses among the rest; i0, the unit's
                                   first cell's carrier, and q, its `by`, are names for `rank` and `frame_rank`
     "raw": true,                  the group's "carriers" are left as received by the pilot equalizer: their data is read
                                   differentially, and no pilots near enough say their channel (`ResourceMap.raw`)
     "copy": -64}                  reserved cells that send what carrier k + copy of the symbol does, data or known (802.11n's
                                   legacy fields duplicated on a 40 MHz channel's upper half); receivers leave them

Roles: **data** cells carry the data symbols; **pilot** cells are known and estimate the channel; **training** cells are a
whole known reference (a preamble: the channel is taken from them, and frame timing is found by them); **reserved** cells
are sent with their values (or nothing) and used by neither (signalling carriers, a preamble nothing estimates from);
**null** cells are empty.

A definition's "params" work anywhere ({"param": ...}, {"expr": ...}; a group's "when" is the definition format's: the group
is there only where it holds for the parameters).

In expressions k is the carrier (an array, one per active carrier: combine conditions with & and |, not "and"/"or"), i its
index among the active ones, l the symbol of the frame (of the burst), m the frame of the "frames" cycle, s = l + m*frame, and
the definition's parameters (lists as arrays). "where", "index", "boost" and "phases" are such expressions, giving one
value for all the carriers or one for each. A table of phases is a parameter indexed a dimension at a time: DRM's gain
references (ES 201 980 8.4.4, mode B: n = l % 3, m = l // 3, p = (k - 1 - 2n) // 6, integers throughout, so `//`)

    {"role": "pilot", "where": "(k - 1 - 2*(l % 3)) % 6 == 0", "order": 1024, "boost": "2**0.5",
     "phases": "4*Z[l % 3][l // 3] + ((k - 1 - 2*(l % 3))//6)*W[l % 3][l // 3] + ((k - 1 - 2*(l % 3))//6)**2*(1 + l)*12"}

with "Z" and "W" the standard's tables, each a parameter's default (a list of rows).
"""
from typing import NamedTuple

import json

import numpy as np

from .. import _config
from ..errors import ConfigError
from . import settings
from ..math.fft import ifft

DATA, PILOT, TRAINING, RESERVED, NULL = range(5)
ROLES = ("data", "pilot", "training", "reserved", "null")
_GROUP_KEYS = {"role", "symbols", "carriers", "where", "value", "values", "phases", "order", "sequence", "args", "index",
               "map", "bits", "times", "boost", "raw", "word", "rank", "units", "frame_rank", "copy", "comment"}
_VALUE_KEYS = ("value", "values", "phases", "sequence")

class Cells(NamedTuple):
    """One OFDM symbol's layout over the active carriers: roles (ROLES' index), values (the known cells'; 0 elsewhere),
    and index arrays into the active carriers: data, pilots (pilot and training), training"""
    roles: np.ndarray
    values: np.ndarray
    data: np.ndarray
    pilots: np.ndarray
    training: np.ndarray

def _table(v):
    """A parameter in expressions: a list as an array, one whose rows differ in length as it is (indexed a dimension at a
    time)"""
    if not isinstance(v, list):
        return v
    try:
        return np.asarray(v)
    except ValueError:
        return v

def _span(spec, where, inclusive):
    """The integers of a list, a number or {"from", "to", "step"}"""
    if isinstance(spec, (int, np.integer)):
        return [int(spec)]
    if isinstance(spec, (list, tuple, np.ndarray)):
        return [int(x) for x in spec]
    if isinstance(spec, dict) and set(spec) <= {"from", "to", "step", "comment"} and "from" in spec and "to" in spec:
        return list(range(int(spec["from"]), int(spec["to"]) + bool(inclusive), int(spec.get("step", 1))))
    raise ConfigError(f"{where}: a number, a list or {{\"from\": a, \"to\": b, \"step\": s}}, not {spec!r}")

class ResourceMap:
    """An OFDM signal's cells (see the module). Build one from a definition (`load_map`), or from the same keys:
    `ResourceMap(64, 16, {"from": -26, "to": 26}, null=[0], cells=[...])`"""
    KEPT = 4096 # symbol layouts remembered

    def __init__(self, n_fft, cp, carriers, cells=(), null=(), cps=(), frame=None, frames=1, head=None, period=1,
                 differential=None, name="ofdm", params=None, gap=0, turn=None, scale=1, covers=()):
        self.name = name
        self.n_fft, self.cp = int(n_fft), int(cp)
        if self.n_fft < 2 or self.cp < 0:
            raise ConfigError(f"{name}: an FFT size and a prefix of 0 or more")
        out = set(_span(list(null), name, True))
        active = sorted(set(_span(carriers, f"{name} carriers", True)) - out)
        half = self.n_fft//2
        if not active or active[0] < -half or active[-1] > half or (active[0] == -half and active[-1] == half):
            raise ConfigError(f"{name}: the carriers don't fit an FFT of {self.n_fft}")
        self.active = np.array(active, dtype=np.int64)
        self.bins = self.active % self.n_fft
        self.cps = tuple(int(c) for c in cps)
        self.frame = None if frame is None else int(frame)
        self.frames = int(frames)
        self.covers = tuple(None if c is None else self._cover(c, j) for j, c in enumerate(covers))
        if len(self.covers) > len(self.cps):
            raise ConfigError(f"{name}: a cover for a symbol whose prefix is not its own (covers go with cps)")
        self.head = len(self.cps) if head is None else int(head)
        self.period = int(period)
        if (self.frame is not None and self.frame < 1) or self.frames < 1 or self.period < 1 or self.head < 0:
            raise ConfigError(f"{name}: frame, frames and period are at least 1")
        if self.frame is not None and len(self.cps) > self.frame:
            raise ConfigError(f"{name}: more prefixes than the frame has symbols")
        if differential not in (None, "time", "frequency"):
            raise ConfigError(f"{name}: differential is \"time\" or \"frequency\", not {differential!r}")
        self.differential = differential
        self.preamble, self._values_sent = None, {}
        if isinstance(gap, dict):
            from .. import sequence
            if set(gap) - {"preamble", "values", "comment"} or "preamble" not in gap:
                raise ConfigError(f"{name}: gap is a number of samples or {{\"preamble\": name, \"values\": {{...}}}}")
            self.preamble = sequence.load(gap["preamble"])
            self._values_sent = dict(gap.get("values", {}))
            gap = self.preamble.length
        self.gap = int(gap)
        if self.gap < 0 or (self.gap and self.frame is None):
            raise ConfigError(f"{name}: a gap of 0 or more samples, before each frame (\"frame\")")
        if turn is not None and differential:
            raise ConfigError(f"{name}: a turn and differential cells together")
        self.groups = [dict(g) for g in cells]
        for j, g in enumerate(self.groups):
            unknown = sorted(set(g) - _GROUP_KEYS)
            if unknown:
                raise ConfigError(f"{name} cells {j}: no key {unknown} (have {sorted(_GROUP_KEYS)})")
            if g.get("role") not in ROLES:
                raise ConfigError(f"{name} cells {j}: role is one of {ROLES}, not {g.get('role')!r}")
        self.raw = np.zeros(len(self.active), bool) # The active carriers a pilot equalizer leaves as received
        for j, g in enumerate(self.groups):
            if g.get("raw"):
                if "carriers" not in g:
                    raise ConfigError(f"{name} cells {j}: \"raw\" says which `carriers`")
                self.raw |= np.isin(self.active, _span(g["carriers"], f"{name} cells {j}", True))
        self.params = {k: _table(v) for k, v in (params or {}).items()}
        self.turn = None # The factor of each active carrier ("turn"), None: 1
        if turn is not None:
            names = {**self.params, "k": self.active, "i": np.arange(len(self.active))}
            degrees = np.broadcast_to(self._eval(turn, names, f"{name} turn"), (len(self.active),))
            self.turn = np.exp(1j*np.pi/180*degrees.astype(float))
        self.scale = float(self._eval(scale, dict(self.params), f"{name} scale")) if isinstance(scale, str) else float(scale)
        self._kept, self._sequences, self._words, self._frank, self._except, self._copies = {}, {}, {}, {}, {}, {}
        self._frame_ranked = False
        for l in range(min(self.cycle_end, 8)): # Mistakes show at load, not mid-stream
            self.symbol(l)

    # A map is its definition: what it remembers is only what that says, so copies of an operator (a burst's) share it
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        shape = f"frame {self.frame}" if self.frame else f"head {self.head}, period {self.period}"
        return f"<ResourceMap {self.name}: {self.n_fft} carriers ({len(self.active)} active), cp {self.cp}, {shape}>"

    # ---- time structure

    @property
    def cycle_end(self):
        """Symbols from the first after which the layout only repeats what came before"""
        return self.frame*self.frames if self.frame else self.head + self.period

    def key(self, l):
        """The symbol of the cycle that symbol l of a stream (a burst) is laid out as"""
        if self.frame:
            return l % (self.frame*self.frames)
        return l if l < self.head else self.head + (l - self.head) % self.period

    def cp_of(self, l):
        """Cyclic prefix [samples] of symbol l"""
        j = l % self.frame if self.frame else l
        return self.cps[j] if j < len(self.cps) else self.cp

    def length(self, l):
        """Samples of symbol l, its prefix included"""
        return self.n_fft + self.cp_of(l)

    def offset(self, l):
        """Samples before symbol l (of a frame), from the stream's (frame's) first, its gap included"""
        return self.gap + sum(self.length(j) for j in range(l))

    @property
    def frame_samples(self):
        if not self.frame:
            raise ConfigError(f"{self.name}: no frames (a burst's layout)")
        return self.offset(self.frame) # (the gap, then the symbols)

    def _cover(self, spec, j):
        if not isinstance(spec, dict) or set(spec) - {"block", "signs", "comment"} or {"block", "signs"} - set(spec):
            raise ConfigError(f"{self.name} covers {j}: {{\"block\": samples, \"signs\": [..]}} or null")
        block, signs = int(spec["block"]), tuple(float(x) for x in spec["signs"])
        if block < 1 or len(signs)*block != self.n_fft + self.cp_of(j):
            raise ConfigError(f"{self.name} covers {j}: {len(signs)} signs of {block} samples are not the symbol's "
                              f"{self.n_fft + self.cp_of(j)}")
        return block, signs

    def cover_of(self, l):
        """Symbol l's cover, a sign on each of its samples (prefix included), or None"""
        j = l % self.frame if self.frame else l
        c = self.covers[j] if j < len(self.covers) else None
        return None if c is None else np.repeat(np.array(c[1]), c[0])

    def timing(self):
        """The arguments rp.wave.OFDMTx and OFDMRx take"""
        out = {"n_fft": self.n_fft, "n_cp": self.cp, "cps": self.cps, "frame": self.frame}
        if any(c is not None for c in self.covers):
            out["covers"] = self.covers
        if self.gap:
            out["gap"] = self.gap if self.preamble is None else self.preamble_waveform()
        return out

    def preamble_waveform(self):
        """The gap's preamble as transmitted: at the mean power of the frame's first symbols, data cells of unit power"""
        power = np.mean([(np.sum(np.abs(c.values)**2) + len(c.data))/self.n_fft
                         for c in (self.symbol(l) for l in range(min(self.frame, 16)))])
        return (self.preamble.waveform(self._values_sent)*np.sqrt(power)).astype(np.complex64)

    # ---- cells

    def symbol(self, l):
        """The Cells of symbol l"""
        key = self.key(l)
        c = self._kept.get(key)
        if c is None:
            if len(self._kept) >= self.KEPT:
                self._kept.clear()
                self._copies.clear()
            c = self._kept[key] = self._make(key)
        return c

    def _make(self, key):
        l, m = (key % self.frame, key//self.frame) if self.frame else (key, 0)
        n = len(self.active)
        roles = np.zeros(n, np.int8)
        values = np.zeros(n, np.complex128)
        copies = np.full(n, -1)
        rank, ranked, frank = np.zeros(n), False, np.zeros(n)
        names = {**self.params, "l": l, "m": m, "s": key, "k": self.active, "i": np.arange(n)}
        for j, g in enumerate(self.groups):
            where = f"{self.name} cells {j}"
            at = self._candidates(g, l, names, where)
            if at is None:
                continue
            if "units" in g:
                at, names_at = self._units(j, g, key, l, m, at, names, where)
            else:
                names_at = names
            role = ROLES.index(g["role"])
            has = any(k in g for k in (*_VALUE_KEYS, "boost", "times")) or bool(g.get("word"))
            if role in (DATA, NULL) and has:
                raise ConfigError(f"{where}: {g['role']} cells hold no known value")
            if role in (PILOT, TRAINING) and not any(k in g for k in _VALUE_KEYS):
                raise ConfigError(f"{where}: {g['role']} cells need a value: one of {_VALUE_KEYS}")
            if "rank" in g:
                if role != DATA:
                    raise ConfigError(f"{where}: rank is the order of data cells, not of {g['role']} cells")
                rank[at] = self._each(g["rank"], at, names_at, where)
                ranked = True
            if "frame_rank" in g:
                if role != DATA:
                    raise ConfigError(f"{where}: frame_rank is the order of data cells, not of {g['role']} cells")
                frank[at] = self._each(g["frame_rank"], at, names_at, where)
                self._frame_ranked = True
            roles[at] = role
            values[at] = self._values(g, at, names, where) if has else 0
            if "copy" in g:
                if role != RESERVED or has:
                    raise ConfigError(f"{where}: \"copy\" cells are reserved ones that hold no value of their own")
                src = np.searchsorted(self.active, self.active[at] + int(g["copy"]))
                if np.any(src >= n) or np.any(self.active[np.minimum(src, n - 1)] != self.active[at] + int(g["copy"])):
                    raise ConfigError(f"{where}: copy {g['copy']} names carriers that aren't active")
                copies[at] = src
            else:
                copies[at] = -1
            if g.get("word"):
                values[at] *= self._word(j, g["word"], l, m, where)
        data = np.flatnonzero(roles == DATA)
        if ranked: # (in increasing rank, equal ranks by carrier)
            data = data[np.argsort(rank[data], kind="stable")]
        pilots = np.flatnonzero((roles == PILOT) | (roles == TRAINING))
        if np.any(values[pilots] == 0):
            raise ConfigError(f"{self.name} symbol {l}: a pilot cell with the value 0")
        out = Cells(roles, values, data, pilots, np.flatnonzero(roles == TRAINING))
        for a in out:
            a.flags.writeable = False
        self._frank[key] = frank[data]
        dst = np.flatnonzero(copies >= 0)
        self._copies[key] = (dst, copies[dst]) if len(dst) else None
        return out

    def copies(self, l):
        """Symbol l's copied cells: (theirs, the cells they send), indices into the active carriers; None: none"""
        self.symbol(l)
        return self._copies.get(self.key(l))

    def _candidates(self, g, l, names, where):
        """The carriers (indices into the active ones) a group's `symbols`, `carriers` and `where` pick in symbol l, or None
        when the group is not in this symbol"""
        n = len(self.active)
        sym = g.get("symbols")
        if sym is not None:
            inside = l in (range(int(sym["from"]), int(sym.get("to", 1 << 62)), int(sym.get("step", 1)))
                           if isinstance(sym, dict) else _span(sym, where, False))
            if not inside:
                return None
        if "carriers" in g:
            k = np.array(_span(g["carriers"], where, True), dtype=np.int64)
            at = np.minimum(np.searchsorted(self.active, k), n - 1)
            found = self.active[at] == k
            if not found.all():
                if isinstance(g["carriers"], list):
                    raise ConfigError(f"{where}: carriers {k[~found][:8].tolist()} are not active")
                at = at[found] # (a range may step over carriers left out)
        else:
            at = np.arange(n)
        if "where" in g:
            keep = np.broadcast_to(self._eval(g["where"], names, where), (n,)).astype(bool)
            at = at[keep[at]]
        return at

    def _units(self, j, g, key, l, m, at, names, where):
        """A group's cells in units (a resource element group of a standard, a bundle): `at`, kept to the units that stay
        (the `units` of the group, see the module), and the expression names of the cells that stay: u, i0 and n as there"""
        spec = g["units"]
        if not isinstance(spec, dict) or set(spec) - {"by", "except", "keep", "comment"} or "by" not in spec:
            raise ConfigError(f"{where}: units is {{\"by\": expression, \"except\": [maps], \"keep\": expression}}, not {spec!r}")
        ids, firsts, remain = self._unit_cells(j, g, key, l, at, names, where)
        counts = None
        if "counts" in str(spec.get("keep", "")):
            counts = [len(self._unit_cells(j, g, m*self.frame + q if self.frame else q, q, None, None, where)[2])
                      for q in range(self.frame or self.cycle_end)]
        keepers = np.arange(len(remain))
        if "keep" in spec:
            unit_names = {**self.params, "l": l, "m": m, "s": key, "u": np.arange(len(remain)), "n": len(remain), "counts": counts}
            keepers = np.flatnonzero(np.broadcast_to(self._eval(spec["keep"], unit_names, f"{where} units keep"),
                                                     (len(remain),)).astype(bool))
        kept = {int(remain[u]): u for u in keepers}
        stay = np.array([c for c, uid in zip(at, ids) if int(uid) in kept], dtype=np.int64)
        u_of, i0_of, q_of = (np.zeros(len(self.active), np.int64) for _ in range(3))
        for c, uid in zip(at, ids):
            if int(uid) in kept:
                u_of[c], i0_of[c], q_of[c] = kept[int(uid)], firsts[int(uid)], uid
        return stay, {**names, "u": u_of, "i0": i0_of, "q": q_of, "n": len(remain)}

    def _unit_cells(self, j, g, key, l, at, names, where):
        """(unit id of each cell of `at`, first carrier of each unit, the units that remain: those no excepted map's data
        cell is in), for symbol l. `at` None: the group's cells of that symbol are worked out here"""
        n = len(self.active)
        if at is None:
            lnames = {**self.params, "l": l, "m": key//self.frame if self.frame else 0, "s": key, "k": self.active, "i": np.arange(n)}
            at = self._candidates(g, l, lnames, where)
            names = lnames
            if at is None:
                return np.zeros(0, np.int64), {}, np.zeros(0, np.int64)
        by = g["units"]["by"]
        ids = np.broadcast_to(np.asarray(self._eval(by, names, f"{where} units by")), (n,))[at].astype(np.int64)
        firsts = {}
        for c, uid in zip(at, ids):
            firsts.setdefault(int(uid), int(c))
        blocked = set()
        for other in self._excepted(j, g, where):
            if other.frame != self.frame or other.frames != self.frames:
                raise ConfigError(f"{where}: units except {other.name!r}, which has another frame structure")
            theirs = np.zeros(n, bool)
            theirs[other.symbol(key).data] = True
            blocked |= {int(uid) for c, uid in zip(at, ids) if theirs[c]}
        remain = np.array([uid for uid in firsts if uid not in blocked], dtype=np.int64)
        return ids, firsts, remain

    def _excepted(self, j, g, where):
        """The maps a group's units are not in (loaded with this map's parameters)"""
        got = self._except.get(j)
        if got is None:
            got = []
            for ref in g["units"].get("except", ()):
                if isinstance(ref, str):
                    file = _config.find("ofdm", ref)
                    declared = set(_config.read(file).get("params") or {}) if file is not None else set()
                    got.append(load_map(ref, **{k: v for k, v in self.params.items() if k in declared}))
                else:
                    got.append(load_map(ref, **self.params))
            self._except[j] = got
        return got

    def frame_order(self, m=0):
        """How the data cells of frame m of the cycle, symbol after symbol as `Carriers` gives them, are put in the order the
        map's `frame_rank` says (increasing, ties as they are): an index array over those cells, or None when no group has one"""
        if not self.frame:
            return None
        keys = [m*self.frame + l for l in range(self.frame)]
        for k in keys:
            self.symbol(k)
        if not self._frame_ranked:
            return None
        return np.argsort(np.concatenate([self._frank[k] for k in keys]), kind="stable")

    @staticmethod
    def _eval(expr, names, where):
        try:
            return _config.evaluate(expr, names, where)
        except ValueError as e: # numpy: an array in `and`, `or`, a chained comparison
            raise ConfigError(f"{where}: {expr!r}: combine conditions over carriers with & and | ({e})") from None
        except IndexError as e:
            raise ConfigError(f"{where}: {expr!r}: {e}") from None

    def _each(self, expr, at, names, where):
        """An expression's values on the carriers `at`: it gives one for every active carrier, or one for all of them"""
        x = np.asarray(self._eval(expr, names, where))
        try:
            return np.broadcast_to(x, (len(self.active),))[at]
        except ValueError:
            raise ConfigError(f"{where}: {expr!r} gives {x.shape} values, not one for each carrier") from None

    def _values(self, g, at, names, where):
        n = len(at)
        src = [k for k in _VALUE_KEYS if k in g]
        v = np.ones(n, np.complex128)
        if len(src) > 1:
            raise ConfigError(f"{where}: one of {_VALUE_KEYS}, not {src}")
        if src:
            src = src[0]
            if src == "value":
                x = g["value"]
                v = v*(complex(*x) if isinstance(x, (list, tuple)) else complex(x))
            elif src == "phases" and isinstance(g[src], str):
                if "order" not in g:
                    raise ConfigError(f"{where}: phases need their `order` (M of M-PSK)")
                x = self._each(g[src], at, names, where)
                v = np.exp(2j*np.pi*np.mod(x, g["order"]).astype(float)/g["order"])
            elif src in ("values", "phases"):
                x = g[src]
                if len(x) != n:
                    raise ConfigError(f"{where}: {len(x)} {src} for {n} carriers")
                if src == "values":
                    v = np.array([complex(*a) if isinstance(a, (list, tuple)) else complex(a) for a in x])
                else:
                    if "order" not in g:
                        raise ConfigError(f"{where}: phases need their `order` (M of M-PSK)")
                    v = np.exp(2j*np.pi*np.asarray(x, float)/g["order"])
            else:
                v = self._sequence(g, at, names, where)
        for t in g.get("times", ()):
            v = v*self._values(t, at, names, where)
        if "boost" in g:
            b = g["boost"]
            v = v*(self._each(b, at, names, where) if isinstance(b, str) else b)
        return v

    def _word(self, j, spec, l, m, where):
        """The sign of a "word" group's cells at symbol l of frame m: over from every 1 among the word's bits so far"""
        if (j, m) not in self._words:
            if not isinstance(spec, dict) or set(spec) - {"header", "fields", "values", "comment"} or "header" not in spec:
                raise ConfigError(f"{where}: word is {{\"header\": name, \"fields\": {{...}}}}, not {spec!r}")
            from .. import link
            head = link.load(f"header/{spec['header']}")
            names = {**self.params, **(spec.get("values") or {}), "m": m}
            fields = {k: self._eval(v, names, f"{where} word {k}") if isinstance(v, str) else v
                      for k, v in (spec.get("fields") or {}).items()}
            if unknown := sorted(set(fields) - set(head.values)):
                raise ConfigError(f"{where}: header {spec['header']!r} has no field {unknown}")
            bits = np.asarray(head.build({**head.values, **fields}), dtype=np.int64)
            if not self.frame or len(bits) >= self.frame:
                raise ConfigError(f"{where}: a word of {len(bits)} bits needs a frame of {len(bits) + 1} symbols or more")
            self._words[(j, m)] = 1.0 - 2.0*(np.concatenate(([0], np.cumsum(bits))) % 2)
        w = self._words[(j, m)]
        return w[min(l, len(w) - 1)]

    def _sequence(self, g, at, names, where):
        from .. import sequence
        args = {k: (int(self._eval(v["calc"], names, f"{where} args {k}")) if isinstance(v, dict) and "calc" in v else v)
                for k, v in g.get("args", {}).items()} # (a "calc": worked out for this symbol)
        key = (g["sequence"], repr(args))
        s = self._sequences.get(key)
        if s is None:
            s = self._sequences[key] = sequence.load(g["sequence"], **args)
        if "index" not in g:
            raise ConfigError(f"{where}: a sequence needs the `index` of each cell's item")
        index = np.asarray(self._each(g["index"], at, names, where), dtype=np.int64)
        if len(index) and index.min() < 0:
            raise ConfigError(f"{where}: index {g['index']!r} goes below 0")
        if hasattr(s, "symbols"):
            seq = np.asarray(s.symbols, np.complex128)
            return seq[index % len(seq)]
        if hasattr(s, "value"): # A word
            bits = np.asarray(s.bits, np.int64)
            index = index % len(bits)
            n = 1
        else:
            n = int(g.get("bits", 1))
            bits = np.asarray(s.bits((int(index.max(initial=0)) + 1)*n), np.int64)
        values = g.get("map", [1, -1])
        values = np.array([complex(*a) if isinstance(a, (list, tuple)) else complex(a) for a in values])
        if len(values) != 2**n:
            raise ConfigError(f"{where}: {n} bits a cell pick one of {2**n} values, `map` has {len(values)}")
        if n == 1:
            return values[bits[index]]
        pairs = bits[index[:, None]*n + np.arange(n)] # (cells, n): the first bit the most significant
        return values[pairs @ (1 << np.arange(n - 1, -1, -1))]

    def grid(self, l):
        """The known values of symbol l on all n_fft bins, as sent ("turn"; data and empty cells 0)"""
        g = np.zeros(self.n_fft, np.complex128)
        g[self.bins] = self.symbol(l).values if self.turn is None else self.symbol(l).values*self.turn
        return g

    def waveform(self, l):
        """Symbol l's samples (prefix included) from its known values alone, as rp.wave.OFDMTx sends them"""
        t = ifft(self.grid(l))*(np.sqrt(self.n_fft)*self.scale)
        x = t[(np.arange(self.length(l)) - self.cp_of(l)) % self.n_fft]
        cover = self.cover_of(l)
        return (x if cover is None else x*cover).astype(np.complex64)

    @property
    def data_per_symbol(self):
        """Data cells of a data symbol; the layout's symbols that carry data all carry as many, else an error"""
        counts = {len(self.symbol(l).data) for l in range(self.cycle_end)} - {0}
        if len(counts) != 1:
            raise ConfigError(f"{self.name}: its symbols carry {sorted(counts)} data cells each, not one number")
        return counts.pop()

    def data_cells(self, first=0, count=None):
        """Data cells of `count` symbols from `first` (default: a cycle's)"""
        count = self.cycle_end if count is None else count
        return sum(len(self.symbol(l).data) for l in range(first, first + count))

    def has_training(self):
        return any(len(self.symbol(l).training) for l in range(self.cycle_end))

    def pattern_period(self):
        """Symbols after which the pilots and training cells (their places and values) come round again"""
        T = self.frame*self.frames if self.frame else self.period
        base = 0 if self.frame else self.head
        known = []
        for l in range(base, base + T):
            c = self.symbol(l)
            known.append((c.pilots.tobytes(), c.values[c.pilots].tobytes()))
        for q in range(1, T):
            if T % q == 0 and all(known[i] == known[i % q] for i in range(q, T)):
                return q
        return T


# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_config.declare_definition("ofdm", {"n_fft": "int! FFT size", "cp": "int! cyclic prefix", "carriers": "dict|list! the carriers used",
    "cells": "list pilots, preambles, reserved cells", "null": "list empty carriers", "cps": "list each symbol's prefix",
    "covers": "list a sign each block of a first symbol", "frame": "int symbols a frame", "frames": "int|list frames that differ", "head": "int symbols before",
    "period": "int a pattern's period", "differential": "str differential cells", "gap": "dict a gap before a frame",
    "turn": "str the cells' turn", "scale": "float|str amplitude sent"})

DOMAIN = _config.register_domain("ofdm", {"ofdm": lambda name, obj: _load(name, obj)})

_KEYS = ("n_fft", "cp", "carriers", "cells", "null", "cps", "covers", "frame", "frames", "head", "period", "differential", "gap", "turn", "scale")

def _load(name, obj):
    for k in ("n_fft", "cp", "carriers"):
        if k not in obj:
            raise ConfigError(f"ofdm {name}: needs '{k}'")
    declared = _config.declared(obj)
    params = _config.chosen(obj, declared, f"ofdm {name}") if declared else {}
    return ResourceMap(name=name, params=params, **{k: obj[k] for k in _KEYS if k in obj})

_MAPS: dict = {} # (file, params) -> (the files it came from, the map): a map is its definition, so steps share one

def load_map(ref, **params):
    """A resource map: a definition's name (`load_map("dvbt/2k", cp=64)`, config/ofdm), a definition as a dict, or a
    `ResourceMap` (given back)"""
    if isinstance(ref, ResourceMap):
        return ref
    if isinstance(ref, dict):
        return _config.load_obj("ofdm", "inline", {"base": "ofdm", **ref}, params or None)
    file = _config.find("ofdm", ref)
    if file is None:
        return _config.load("ofdm", ref, params=params) # (says what there is)
    try:
        key = (str(file), json.dumps(params, sort_keys=True))
    except (TypeError, ValueError):
        return _config.load("ofdm", ref, params=params)
    stamp = _config.stamp(file)
    hit = _MAPS.get(key)
    if hit is None or hit[0] != stamp or _config.is_recording():
        if len(_MAPS) >= settings.resource.MAPS_KEPT:
            _MAPS.clear()
        hit = _MAPS[key] = (stamp, _config.load("ofdm", ref, params=params))
    return hit[1]
