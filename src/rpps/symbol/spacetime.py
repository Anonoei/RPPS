"""Space-time and space-frequency block codes: symbols <-> the symbols of P transmit ports over T slots

A code is a definition (config/spacetime/<name>.json, `rp.symbol.load_spacetime("alamouti")`): a design matrix, one row
a slot, one column a port, each entry 0 or a sum of terms in the K symbols s0..sK-1 and their conjugates ("s0*"):

    {"matrix": [["s0", "s1"],
                ["-s1*", "s0*"]],
     "normalize": true}                 scale it so a slot's total power over the ports is 1 for unit-power symbols
                                        (default; false: sent as written)

Terms: a sign, an optional real or imaginary coefficient ("0.5", "j", "0.5j"), the symbol, "*" for its conjugate:
"-0.5s0 + 0.5s0* - js1*". The design must be orthogonal (a symbol at most once a slot; over a channel constant for the
block, the symbols separate), which the loader checks: the matched filter is then the maximum likelihood detector.
A slot is whatever the caller's items are: time (symbols in turn) or frequency (carriers in turn).
"""
import re

import numpy as np

from .. import _config
from ..errors import ConfigError, StreamError
from ..base import Mod, dtype
from ..base.types import Category, Rep
from ..base.rpps import align, align_csi
from .modulation import Modulation

_TERM = re.compile(r"\s*([+-])?\s*(\d+(?:\.\d*)?)?\s*(j)?\s*s(\d+)\s*(\*)?")

class SpaceTimeCode:
    """A block code's design (module docstring): T slots, P ports, K symbols; `A[t, p, k]` multiplies s_k and `B[t, p, k]`
    its conjugate, before `scale`. active[p]: the slots port p sends in"""
    def __init__(self, matrix, normalize=True, name="spacetime"):
        self.name = name
        rows = [list(r) for r in matrix]
        if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
            raise ConfigError(f"{name}: the matrix is rows (slots) of one entry per port")
        parsed = {(t, p): self._entry(e) for t, row in enumerate(rows) for p, e in enumerate(row)}
        symbols = {k for terms in parsed.values() for _, k, _ in terms}
        if not symbols or symbols != set(range(max(symbols) + 1)):
            raise ConfigError(f"{name}: the symbols are s0, s1, ... without gaps, not {sorted(symbols)}")
        self.T, self.P, self.K = len(rows), len(rows[0]), max(symbols) + 1
        self.A = np.zeros((self.T, self.P, self.K), np.complex128)
        self.B = np.zeros_like(self.A)
        for (t, p), terms in parsed.items():
            for coef, k, conj in terms:
                (self.B if conj else self.A)[t, p, k] += coef
        used = (self.A != 0) | (self.B != 0)
        if np.any(used.sum(axis=1) > 1):
            raise ConfigError(f"{name}: a symbol is in one entry of a slot at most (the design is not orthogonal)")
        self.active = tuple(tuple(int(t) for t in np.flatnonzero(used[:, p].any(axis=1))) for p in range(self.P))
        if not all(self.active):
            raise ConfigError(f"{name}: a port sends nothing")
        self.scale = float(np.sqrt(self.T/(used*(np.abs(self.A)**2 + np.abs(self.B)**2)).sum())) if normalize else 1.0
        # The matched filter's terms of each symbol, the plain ones first: (slot, port, coefficient, conjugated)
        self.terms = tuple(
            tuple((t, p, complex(M[t, p, k]), conj) for conj, M in ((False, self.A), (True, self.B))
                  for t in range(self.T) for p in range(self.P) if M[t, p, k] != 0)
            for k in range(self.K))
        self._check()

    def _entry(self, e):
        """[(coefficient, symbol, conjugated)] of an entry"""
        text = str(e).strip()
        if text in ("0", ""):
            return []
        out, at = [], 0
        while at < len(text):
            m = _TERM.match(text, at)
            if m is None or (out and m[1] is None):
                raise ConfigError(f"{self.name}: can't read the entry {text!r} (terms like \"-s1*\", \"0.5js0\", or \"0\")")
            coef = complex(float(m[2] or 1.0))*(1j if m[3] else 1)*(-1 if m[1] == "-" else 1)
            out.append((coef, int(m[4]), bool(m[5])))
            at = m.end()
        return out

    def _check(self):
        """Orthogonal over any channel: the real model's columns (each symbol's I and Q) are orthogonal, a symbol's two
        equally long"""
        rng = np.random.default_rng(1)
        for _ in range(3):
            h = rng.standard_normal(self.P) + 1j*rng.standard_normal(self.P)
            cols = [self.matrix(np.eye(self.K)[k]*v) @ h for k in range(self.K) for v in (1.0, 1j)]
            M = np.array([np.concatenate((c.real, c.imag)) for c in cols])
            G = M @ M.T
            d = np.diag(G)
            if np.abs(G - np.diag(d)).max() > 1e-9*d.max() or np.abs(d[0::2] - d[1::2]).max() > 1e-9*d.max():
                raise ConfigError(f"{self.name}: the design is not orthogonal")

    def matrix(self, s):
        """The (..., T, P) values sent for symbols s (..., K), before `scale`"""
        s = np.asarray(s)
        return np.einsum("tpk,...k->...tp", self.A, s) + np.einsum("tpk,...k->...tp", self.B, np.conj(s))

    def __repr__(self):
        return f"<SpaceTimeCode {self.name}: {self.K} symbols in {self.T} slots on {self.P} ports>"

    def combine(self, y, h, gain=True):
        """The matched filter, unscaled: (z, g), both (blocks, K), for received y (blocks T, R) over the channel h
        (blocks T, R, P) of the design as written. A port's channel is its mean over the slots it sends in (one channel a
        block); z_k = g_k s_k + noise of variance g_k sigma^2, g_k the channel's power the symbol went through, summed over
        the receive channels. z has the inputs' precision. gain: False leaves g None"""
        T = self.T
        n = len(y)//T
        one = y.shape[1] == 1 # (one receive channel: 1-D all through, which the cellular downlink's rate depends on)
        if one:
            y, h = y[:n*T, 0], h[:n*T, 0]
        else:
            y, h = y[:n*T], h[:n*T]
        mean = []
        for p, slots in enumerate(self.active):
            m = h[slots[0]::T, ..., p]
            if len(slots) > 1:
                for t in slots[1:]:
                    m = m + h[t::T, ..., p]
                m = m/len(slots)
            mean.append(m)
        z = np.empty((n, self.K), np.result_type(y.dtype, h.dtype))
        for k, terms in enumerate(self.terms):
            total = None
            for t, p, coef, conj in terms:
                c = mean[p]
                if coef != 1:
                    c = -c if coef == -1 else c*coef
                v = c*np.conj(y[t::T]) if conj else np.conj(c)*y[t::T]
                total = v if total is None else total + v
            z[:, k] = total if one else total.sum(axis=1)
        if not gain:
            return z, None
        power = [np.abs(m)**2 if one else np.sum(np.abs(m)**2, axis=1) for m in mean]
        g = np.zeros((n, self.K))
        for k, terms in enumerate(self.terms):
            for _, p, coef, _ in terms:
                g[:, k] += abs(coef)**2*power[p]
        return z, g

# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_config.declare_definition("spacetime", {"matrix": "list! slots by ports, of symbols and conjugates", "normalize": "bool unit power"})

DOMAIN = _config.register_domain("spacetime", {"spacetime": lambda name, obj: _load(name, obj)})

def _load(name, obj):
    if "matrix" not in obj:
        raise ConfigError(f"spacetime {name}: needs 'matrix'")
    return SpaceTimeCode(obj["matrix"], obj.get("normalize", True), name)

def load_spacetime(ref, **params):
    """A space-time block code: a definition's name (`load_spacetime("alamouti")`, config/spacetime), a definition as a
    dict, or a `SpaceTimeCode` (given back)"""
    if isinstance(ref, SpaceTimeCode):
        return ref
    if isinstance(ref, dict):
        return _config.load_obj("spacetime", "inline", {"base": "spacetime", **ref}, params or None)
    return _config.load("spacetime", ref, params=params)

class SpaceTime(Modulation):
    """A space-time (or space-frequency) block code: symbols (n,) <-> the ports' symbols (m, P)

        ports = symbols * rp.symbol.SpaceTime("alamouti")                   # (n, 2): each column an antenna's
        rx = ...                                                            # (n, R), with the channel in rx.csi (n, R, P)
        symbols = rx / rp.symbol.SpaceTime("alamouti")                      # combined: one stream, with weights

    Receiving needs the channel (Data.csi, from `rp.sync.PortEstimator` or `PortTraining`) and takes (n,) or (n, R)
    received symbols, any number of receive channels. The output is each symbol's estimate (the transmitted one plus noise)
    with its reliability (Data.weights): the block's noise variance over the weight, for the soft demapper. A block's
    channel is each port's mean over the block.

    code: a definition's name, its dict, or a `SpaceTimeCode`. step: the slots of a block are this many items apart, over
    groups of T*step items (1: neighbouring items, time or neighbouring carriers; the data cells per OFDM symbol: a block
    over successive OFDM symbols on one carrier). The K symbols of the blocks are taken in the same layout: groups of
    K*step, symbol k of block j at k*step + j. A flush pads the last group (encoding) or drops it (decoding)."""
    BATCH = "anywhere" # (rpps.profile.batch)
    name = "SpaceTime"
    CONTROLS = {**Modulation.CONTROLS, "name": "restart"} # (the code a cell's port count says)

    def __init__(self, code, step=1, **params):
        super().__init__()
        self.code = load_spacetime(code, **params)
        self.step = int(step)
        if self.step < 1:
            raise ValueError("SpaceTime: step is at least 1")

    def __str__(self):
        return f"SpaceTime:{self.code.name}"

    def takes(self, encode):
        return {Rep.SYMBOLS}

    def pos_rate(self, decode):
        return self.code.K/self.code.T if decode else self.code.T/self.code.K

    def encode(self, data):
        c, S = self.code, self.step
        ctx = dict(data.ctx)
        x = np.asarray(data.data)
        if x.ndim != 1:
            raise StreamError(f"{self} encodes one stream of symbols, not {x.shape}")
        x = align(ctx, (self, True), x, c.K*S, pad=True)
        s = x.reshape(-1, c.K, S).transpose(0, 2, 1) # (groups, blocks, K)
        out = (c.scale*c.matrix(s)).transpose(0, 2, 1, 3).reshape(-1, c.P) # (groups, T, blocks, P): slots S apart
        return data.derive(out.astype(np.complex64), Category.SYMBOL, dtype.SYMBOLS, Mod, ctx, rep=Rep.SYMBOLS)

    def decode(self, data):
        c, S = self.code, self.step
        ctx = dict(data.ctx)
        y, h = align_csi(ctx, (self, False), data, c.T*S, pad=False, log=self.log)
        if y.ndim == 1:
            y = y[:, None]
        if h is None or not len(y):
            z, g = np.zeros((0, c.K), np.complex64), np.zeros((0, c.K))
        else:
            if h.ndim != 3 or h.shape[1:] != (y.shape[1], c.P):
                raise StreamError(f"{self}: the channel is (n, {y.shape[1]} receive, {c.P} ports), not {h.shape}")
            if S > 1: # Blocks to the front: (groups, T, blocks, ...) -> (groups, blocks, T, ...)
                y = y.reshape(-1, c.T, S, y.shape[1]).swapaxes(1, 2).reshape(y.shape)
                h = h.reshape(-1, c.T, S, *h.shape[1:]).swapaxes(1, 2).reshape(h.shape)
            z, g = c.combine(y, h)
        w = c.scale**2*g
        z = c.scale*z/np.maximum(w, 1e-30)
        order = lambda a: a.reshape(-1, S, c.K).swapaxes(1, 2).reshape(-1)
        res = data.derive(order(z).astype(np.complex64), Category.SYMBOL, dtype.SYMBOLS, Mod, ctx, rep=Rep.SYMBOLS)
        res.weights = order(w).astype(np.float32)
        return res
