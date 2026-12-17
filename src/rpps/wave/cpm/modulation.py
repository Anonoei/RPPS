"""A continuous-phase modulation as a definition (config/cpm): alphabet, modulation indices, frequency pulse, precoder"""
from fractions import Fraction
from math import gcd

import numpy as np

from ... import _config
from ...errors import ConfigError
from ...signal.filters import shaping
from .. import settings
from ... import _strings
_s = _strings.of(__name__)

def _lcm(a, b):
    return a*b//gcd(a, b)

class Precoder:
    """What turns input symbols (0 .. M-1) into the frequency symbols a CPM modulator sends: a state machine made of
    stages, applied in order, the same at the transmitter and in the receiver's trellis. config/cpm/precoder:

        {"type": "precoder", "stages": [
           {"differential": {"lag": 1, "invert": [1, 0]}},        y_n = (x_n + y_(n-lag) + invert[n % len]) mod M
           {"map": {"memory": 2, "table": [[8 values], [8 values]]}}]}
                          a_n = table[n % rows][x_n + M x_(n-1) + M^2 x_(n-2)]: usually the last stage, its values the
                          frequency symbols (a ternary -1 0 +1, say)

    Without a map the symbols go on as 2 y - (M - 1). The past before the first symbol is zeros. period: the symbols
    after which the stages repeat"""
    def __init__(self, stages, M=2, name="precoder"):
        self.name, self.M, self.stages = name, int(M), []
        self.period = 1
        for i, s in enumerate(stages):
            if not isinstance(s, dict) or len(s) != 1 or next(iter(s)) not in ("differential", "map"):
                raise ConfigError(_s.a_stage_is_differential_or_map(name=name, s=s))
            kind, args = next(iter(s.items()))
            extra = sorted(set(args) - ({"lag", "invert"} if kind == "differential" else {"memory", "table"}))
            if extra:
                raise ConfigError(_s.a_stage_takes_no(name=name, kind=kind, extra=extra))
            if kind == "differential":
                lag = int(args.get("lag", 1))
                inv = np.asarray(args.get("invert", [0]), dtype=np.int64).reshape(-1)
                if lag < 1 or not len(inv):
                    raise ConfigError(_s.differential_needs_lag_1_and_a(name=name))
                self.stages.append((kind, lag, inv))
                self.period = _lcm(self.period, len(inv))
            else:
                mem = int(args.get("memory", 0))
                tab = np.asarray(args.get("table"), dtype=np.int64)
                tab = tab[None] if tab.ndim == 1 else tab
                if mem < 0 or tab.ndim != 2 or tab.shape[1] != self.M**(mem + 1):
                    raise ConfigError(_s.a_map_of_memory_has_rows(name=name, mem=mem, m_mem=self.M ** (mem + 1)))
                if i != len(stages) - 1 and (tab.min() < 0 or tab.max() >= self.M):
                    raise ConfigError(_s.a_map_another_stage_follows_gives(name=name, m=self.M - 1))
                self.stages.append((kind, mem, tab))
                self.period = _lcm(self.period, len(tab))

    @classmethod
    def load(cls, name, obj):
        if obj.get("type") != "precoder":
            raise ConfigError(_s.cpm_a_precoder_s_type_is(name=name))
        return cls(obj["stages"], int(obj.get("alphabet", 2)), name)

    def __repr__(self):
        return f"Precoder({self.name})"

    @property
    def reset(self):
        """The state before the first symbol: for each stage the values it remembers, the newest last"""
        return tuple((0,)*s[1] for s in self.stages)

    @property
    def memory(self):
        """Input symbols the state reaches back over, in all"""
        return sum(s[1] for s in self.stages)

    @property
    def alphabet(self):
        """The frequency symbols it can send"""
        if self.stages and self.stages[-1][0] == "map":
            return np.unique(self.stages[-1][2])
        return 2*np.arange(self.M) - (self.M - 1)

    def apply(self, x, state, n):
        """(frequency symbols, state after them) of input symbols x, the first of them symbol n of the stream"""
        x = np.asarray(x, dtype=np.int64)
        new, mapped = [], False
        for (kind, mem, tab), past in zip(self.stages, state):
            if kind == "differential":
                past = np.asarray(past, dtype=np.int64)
                v = x + tab[(n + np.arange(len(x))) % len(tab)]
                y = np.empty_like(x)
                for j in range(mem): # Each chain of symbols `mem` apart accumulates on its own
                    y[j::mem] = (past[j] + np.cumsum(v[j::mem])) % self.M
                new.append(tuple(int(i) for i in np.concatenate((past, y))[-mem:]))
                x = y
            else:
                ext = np.concatenate((np.asarray(past, dtype=np.int64), x))
                new.append(tuple(int(i) for i in ext[len(ext) - mem:]))
                idx = np.zeros(len(x), np.int64)
                for j in range(mem + 1):
                    idx += ext[mem - j:mem - j + len(x)]*self.M**j
                x = tab[(n + np.arange(len(x))) % len(tab), idx]
                mapped = True
        if not mapped or self.stages[-1][0] != "map":
            x = 2*x - (self.M - 1)
        return x, tuple(new)

def _definition(resource, ref, what):
    """A definition named by `ref` below config/<resource>, as its object"""
    f = _config.find(resource, ref)
    if f is None:
        raise ConfigError(_s.no_in_config(what=what, ref=ref, resource=resource))
    return _config.read(f)

class Modulation:
    """A continuous-phase modulation (rpps.wave.cpm): `rp.wave.cpm.load("soqpsk/irig106")`

    M: the input alphabet (a power of 2); h: the modulation index, a fraction ("1/2"), or several used in turn
    (multi-h: ["4/16", "5/16"]); pulse: a frequency pulse definition (config/pulse, by name or its dict); precoder: a
    `Precoder`, or None: the symbols are 2 u - (M - 1); mapping: "natural" or "gray", the input bits (the first most
    significant) to u; reduce: the symbols of the pulse a receiver's trellis spans by default (None: all L)"""
    def __init__(self, pulse, h="1/2", M=2, precoder=None, mapping="natural", reduce=None, name="cpm"):
        self.name = name
        self.M = int(M)
        k = int(round(np.log2(self.M))) if self.M > 1 else 0
        if self.M < 2 or 1 << k != self.M:
            raise ConfigError(_s.the_alphabet_is_a_power_of(name=name, m=M))
        self.bits_per_symbol = k
        hs = h if isinstance(h, (list, tuple)) else [h]
        try:
            self.h = tuple(Fraction(v).limit_denominator(256) for v in hs)
        except (ValueError, TypeError) as exc:
            raise ConfigError(_s.h_is_a_fraction_1(name=name, h=h)) from exc
        if not self.h or any(v <= 0 for v in self.h):
            raise ConfigError(_s.a_modulation_index_is_above(name=name, h=h))
        self.P = 1
        for v in self.h:
            self.P = _lcm(self.P, v.denominator)
        self.K = np.array([int(v*self.P) for v in self.h], dtype=np.int64) # h_k = K_k / P
        if isinstance(pulse, str):
            self.pulse_name = pulse
            pulse = _definition("pulse", pulse, name)
        else:
            self.pulse_name = pulse.get("type", "pulse")
        self.pulse = {k_: pulse[k_] for k_ in ("type", "bt", "span", "rho", "b", "t1", "t2") if k_ in pulse}
        if self.pulse.get("type") not in shaping.FREQUENCY_TYPES:
            raise ConfigError(_s.pulse_is_not_a_finite_frequency(name=name, pulse_name=self.pulse_name, join_shaping_frequency_types=', '.join(shaping.FREQUENCY_TYPES)))
        try:
            self.span = shaping.pulse_span(self.pulse)
        except KeyError as exc:
            raise ConfigError(_s.pulse_lacks(name=name, pulse_name=self.pulse_name, exc=exc)) from exc
        self.L = max(1, int(np.ceil(self.span - 1e-9)))
        self._grid = settings.modulation.GRID # as the table below was built
        n = self.L*self._grid
        g = shaping.frequency_pulse(self.pulse, (np.arange(n) + 0.5)/self._grid)
        q = np.concatenate(([0.0], np.cumsum(g)))
        self._q = 0.5*q/q[-1]
        if isinstance(precoder, str):
            obj = _definition("cpm", f"precoder/{precoder}" if "/" not in precoder else precoder, name)
            precoder = Precoder.load(precoder, _config.join_comments(obj, precoder))
        elif isinstance(precoder, dict):
            precoder = Precoder(precoder["stages"], precoder.get("alphabet", self.M), f"{name} precoder")
        if precoder is not None and precoder.M != self.M:
            raise ConfigError(_s.a_precoder_of_symbols_for_an(name=name, precoder_m=precoder.M, m=self.M))
        self.precoder = precoder
        self.period = len(self.h) if precoder is None else _lcm(len(self.h), precoder.period)
        if mapping not in ("natural", "gray"):
            raise ConfigError(_s.one_of(what=f"{name}: mapping", choices=('natural', 'gray'), got=mapping))
        self.mapping = mapping
        u = np.arange(self.M)
        labels = u if mapping == "natural" else u ^ (u >> 1)
        self.bit_table = ((labels[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.uint8) # (M, k): u's bits
        self._of_bits = np.argsort(labels) # bits as a number -> u
        if reduce is not None and not 1 <= int(reduce) <= self.L:
            raise ConfigError(_s.reduce_is_1_symbols_not(name=name, l=self.L, reduce=reduce))
        self.reduce = None if reduce is None else int(reduce)
        self._receivers = {}

    @classmethod
    def load(cls, name, obj):
        if obj.get("type") != "cpm":
            raise ConfigError(_s.cpm_type_cpm_a_precoder_goes(name=name))
        if "pulse" not in obj:
            raise ConfigError(_s.cpm_needs_a_pulse(name=name))
        return cls(obj["pulse"], obj.get("h", "1/2"), obj.get("alphabet", 2), obj.get("precoder"),
                   obj.get("mapping", "natural"), obj.get("reduce"), name)

    def __repr__(self):
        h = ", ".join(str(v) for v in self.h)
        pre = "" if self.precoder is None else f", precoder {self.precoder.name}"
        return f"Modulation({self.name}: M={self.M}, h={h}, {self.pulse_name} L={self.L}{pre})"

    def q(self, t):
        """The phase pulse at times t (symbols from the pulse's start): 0 before it, 1/2 from its end"""
        t = np.asarray(t, dtype=np.float64)
        return np.interp(t*self._grid, np.arange(len(self._q)), self._q, left=0.0, right=0.5)

    def frequency(self, t):
        """The frequency pulse g(t) (per symbol, area 1/2) at times t"""
        g = shaping.frequency_pulse(self.pulse, t)
        n = self.L*self._grid
        area = shaping.frequency_pulse(self.pulse, (np.arange(n) + 0.5)/self._grid).sum()/self._grid
        return 0.5*g/area

    def inputs(self, bits):
        """The input symbols u of bits (a whole number of symbols)"""
        k = self.bits_per_symbol
        b = np.asarray(bits).reshape(-1, k).astype(np.int64)
        return self._of_bits[b @ (1 << np.arange(k - 1, -1, -1))]

    def idle(self, n):
        """The frequency symbols "sent" before the first one, at symbols n < 0: a precoder's map of an all-zero past, else
        that of u = 0"""
        n = np.asarray(n, dtype=np.int64)
        pre = self.precoder
        if pre is not None and pre.stages[-1][0] == "map":
            tab = pre.stages[-1][2]
            return tab[n % len(tab), 0]
        return np.full(n.shape, -(self.M - 1), np.int64)

    @property
    def reset(self):
        """The precoder's state before the first symbol"""
        return () if self.precoder is None else self.precoder.reset

    def symbols(self, u, state, n):
        """(frequency symbols, precoder state after them) of input symbols u, the first of them symbol n"""
        u = np.asarray(u, dtype=np.int64)
        if self.precoder is None:
            return 2*u - (self.M - 1), state
        return self.precoder.apply(u, state, n)

    @property
    def alphabet(self):
        """The frequency symbols"""
        return 2*np.arange(self.M) - (self.M - 1) if self.precoder is None else self.precoder.alphabet

    def modulate(self, bits, sps):
        """One-shot: complex baseband of bits at `sps` samples a symbol, unit amplitude, phase 0 at the start, with the
        L - 1 symbols in which the last pulses finish (`rp.wave.CPM` is the stream stage)"""
        m = Modulator(self, sps)
        bits = np.asarray(bits).reshape(-1)
        k = self.bits_per_symbol
        y = m.run(self.inputs(bits[:len(bits)//k*k]))
        return np.concatenate((y, m.tail()))

    def receiver(self, ns, reduce=None):
        """The receiver's trellis and waveforms at `ns` samples a symbol, spanning `reduce` symbols of the pulse
        (rpps.wave.cpm.trellis.Receiver), made once"""
        from .trellis import Receiver
        Lr = (self.reduce or self.L) if reduce is None else int(reduce)
        key = (int(ns), Lr)
        if key not in self._receivers:
            self._receivers[key] = Receiver(self, *key)
        return self._receivers[key]

class Modulator:
    """The transmitter's state across blocks. The phase of the finished symbols is kept as a whole number of pi / P, so
    the output does not depend on how the symbols are cut"""
    def __init__(self, mod, sps):
        if int(sps) != sps or sps < 1:
            raise ValueError(_s.cpm_whole_samples_a_symbol_not(sps=sps))
        self.mod, self.sps = mod, int(sps)
        self.n = 0
        self.state = mod.reset
        # Before the first symbol the transmitter is at rest, sending `mod.idle`: those symbols' share of the phase is
        # gone once their pulses end
        before = -np.arange(mod.L - 1, 0, -1)
        self.hist = mod.K[before % len(mod.K)]*mod.idle(before) # K a of the symbols still shaping the phase, oldest first
        self.acc = int(-np.sum(self.hist)) % (2*mod.P) # the settled phase, units of pi / P, mod 2 P
        self.qtab = mod.q(np.arange(self.sps)[None, :]/self.sps + np.arange(mod.L)[:, None]) # (L, sps)

    def _phase(self, ha):
        """Samples of the symbols whose K a are ha, after the history"""
        mod, L = self.mod, self.mod.L
        N = len(ha)
        h = np.concatenate((self.hist, ha))
        acc = (self.acc + np.concatenate(([0], np.cumsum(h[:N])))) % (2*mod.P)
        win = np.stack([h[L - 1 - j:L - 1 - j + N] for j in range(L)], axis=1).astype(np.float64) # (N, L)
        theta = np.pi/mod.P*(acc[:N, None] + 2*np.einsum("nj,ji->ni", win, self.qtab))
        self.acc, self.hist = int(acc[N]), h[N:].copy()
        return np.exp(1j*theta).astype(np.complex64).reshape(-1)

    def run(self, u, chunk=1 << 14):
        """The samples of input symbols u"""
        mod = self.mod
        out = []
        for a in range(0, len(u), chunk):
            part = u[a:a + chunk]
            alpha, self.state = mod.symbols(part, self.state, self.n)
            K = mod.K[(self.n + np.arange(len(part))) % len(mod.K)]
            out.append(self._phase(K*alpha))
            self.n += len(part)
        return np.concatenate(out) if out else np.zeros(0, np.complex64)

    def tail(self):
        """The L - 1 symbol times in which the last symbols' pulses finish (nothing new sent); empty before any symbol"""
        if not self.n or self.mod.L < 2:
            return np.zeros(0, np.complex64)
        return self._phase(np.zeros(self.mod.L - 1, np.int64))

# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_config.declare_definition("cpm", {"alphabet": "int symbols' levels", "h": "float|str|list modulation index, or several in turn",
    "pulse": "str! the frequency pulse (config/pulse)", "precoder": "str the precoder", "reduce": "int|any a reduced receiver",
    "mapping": "any the symbols' bit map"}, "cpm", "cpm")
_config.declare_definition("cpm", {"alphabet": "int symbols' levels", "h": "float|str|list modulation index, or several in turn",
    "pulse": "str! the frequency pulse (config/pulse)", "precoder": "str the precoder", "reduce": "int|any a reduced receiver",
    "mapping": "any the symbols' bit map"}, None, "cpm")
_config.declare_definition("cpm", {"alphabet": "int levels in", "stages": "list! the precoder's steps"}, "precoder", "precoder")

DOMAIN = _config.register_domain("cpm", {"cpm": Modulation.load, "precoder": Precoder.load})

def load(ref, path=None, **params):
    """A modulation (config/cpm/<group>/<name>.json: `load("soqpsk/irig106")`) or a precoder ("precoder/gsm")"""
    return _config.load("cpm", str(ref), None, path, params=params)
