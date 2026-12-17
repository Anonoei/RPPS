"""Trellises and the soft-in soft-out (SISO) algorithm on them

A `Trellis` is one description of a time-varying finite state machine: S states, M branches out of every state (one
per input symbol), the state each branch reaches and the **label** it carries, an index into whatever the branch
sends: a code word, a constellation point, the expected sample of an intersymbol interference channel or of a
continuous phase modulation. Sections may repeat with a period P. Every decoder here is built on it: `viterbi` and
`fsm` (survivor paths), `bcjr`, `trellis` (a linear block code's syndrome trellis) and `turbo` (`siso`).

`siso` is the forward-backward (BCJR / MAP) algorithm. It knows nothing of codes: it takes a **branch metric** per
step and label (a log-likelihood, larger is better), or samples and a table of what each label sends, and returns the
a-posteriori log-probability of every input symbol (and of every label) at every step. So a binary code, a
duo-binary one (M = 4), a sequence estimator over a channel's memory (MLSE: the table holds the noiseless outputs, the
metric is the distance) and a CPM demodulator differ only in the trellis and the metrics. Priors on the input
symbols, the state metrics at both ends (in and out, to chain windows) and circular (tail-biting) blocks are what an
iterative receiver needs of it.

Unlike Viterbi it gives soft outputs (usable by an iterative decoder) and it minimises the symbol error rate rather
than the sequence error rate. LLRs are log(P(0)/P(1)), positive means 0, as everywhere else. In the log domain
(`maxlog=False`) the metrics have to be true log-likelihoods: scale them wrong and the output is over or under
confident. `maxlog=True` is the cheap approximation (Viterbi-like) and does not care about scale.
"""
from functools import cached_property
from typing import NamedTuple

import numpy as np
from ...math import gf2

from ... import _accel
from .. import settings
from ... import _strings
_s = _strings.of(__name__)

LIMIT = 1e30        # Metrics beyond this (infinities included) are clipped to it

def _word_labels(words):
    """(labels, bits table) of branch words (..., L) of bits: the word as an integer, first bit most significant (L <= 12),
    else an index into the distinct words"""
    L = words.shape[-1]
    if L <= 12:
        label = words.astype(np.int64) @ (1 << np.arange(L - 1, -1, -1))
        return label, ((np.arange(1 << L)[:, None] >> np.arange(L - 1, -1, -1)) & 1).astype(np.uint8)
    bits, label = np.unique(words.reshape(-1, L), axis=0, return_inverse=True)
    return label.reshape(words.shape[:-1]), bits.astype(np.uint8)

class Trellis:
    """A trellis of S states with M branches out of each, periodic over P sections

    next: (S, M), or (P, S, M): the state each state's branch of input symbol u reaches; step t uses section t % P
    label: the same shape: the label (0 .. C-1) each branch carries. Default: every branch of a section its own,
        s*M + u (what a channel with memory sends)
    bits: optionally (C, L): the L bits of each label (`from_words`), for labelled-bit posteriors and LLR metrics
    """
    def __init__(self, next_state, label=None, bits=None):
        nxt = np.asarray(next_state, dtype=np.int64)
        nxt = nxt[None] if nxt.ndim == 2 else nxt
        if nxt.ndim != 3 or not nxt.size:
            raise ValueError(_s.trellis_next_states_are_s_m(shape_next_state=np.shape(next_state)))
        self.P, self.S, self.M = nxt.shape
        if nxt.min() < 0 or nxt.max() >= self.S:
            raise ValueError(_s.trellis_a_next_state_is_out())
        if label is None:
            label = np.broadcast_to(np.arange(self.S*self.M).reshape(self.S, self.M), nxt.shape)
        label = np.asarray(label, dtype=np.int64)
        label = label[None] if label.ndim == 2 else label
        if label.shape != nxt.shape:
            raise ValueError(_s.trellis_labels_for_branches(label_shape=label.shape, nxt_shape=nxt.shape))
        self.bits = None if bits is None else np.asarray(bits, dtype=np.uint8)
        self.C = int(label.max()) + 1 if self.bits is None else len(self.bits)
        if label.min() < 0 or label.max() >= self.C:
            raise ValueError(_s.trellis_a_label_is_out_of())
        self.next, self.label = np.ascontiguousarray(nxt), np.ascontiguousarray(label)
        self._next32 = np.ascontiguousarray(nxt, dtype=np.int32) # (for rpps._native)
        self._label32 = np.ascontiguousarray(label, dtype=np.int32)

    @classmethod
    def from_words(cls, next_state, words):
        """words: (S, M, L) or (P, S, M, L), the L coded bits each branch carries"""
        label, bits = _word_labels(np.asarray(words, dtype=np.uint8))
        return cls(next_state, label, bits)

    @classmethod
    def feedforward(cls, generator):
        """A rate 1/n feed-forward convolutional code, generator (n, K) taps: `generator[j][i]` multiplies the input
        delayed by i. State: the last K-1 input bits, the newest most significant. Words: the n coded bits"""
        gen = np.asarray(generator, dtype=np.uint8)
        n, K = gen.shape
        S = 1 << (K - 1)
        state = np.arange(S)
        reg = np.zeros((S, 2, K), dtype=np.uint8) # [input, newest past bit, ..., oldest]
        reg[:, :, 0] = np.arange(2)[None, :]
        for i in range(1, K):
            reg[:, :, i] = ((state >> (K - 1 - i)) & 1)[:, None]
        words = (np.einsum("sik,nk->sin", reg, gen) & 1).astype(np.uint8)
        nxt = (np.arange(2)[None, :] << (K - 1) >> 1) | (state[:, None] >> 1)
        return cls.from_words(nxt, words)

    @classmethod
    def recursive(cls, feedback, forward, inject):
        """A recursive systematic convolutional code with I input bits a step over a register of m stages

        feedback: m + 1 taps, D^0 first: stage i's output (D^i) is added into the first stage's input where taps[i] is 1
        forward: for each parity bit, m + 1 taps over (the first stage's input, stage 1, ... stage m)
        inject: for each input bit, m flags: the adders it enters, i = in front of stage i + 1 (a binary code's one input
            is [1, 0, ..., 0]; a duo-binary code's second input enters further ones too)
        Input symbol: the I bits, the first most significant. State: the register, stage 1 most significant. Words: the
        I input bits, then the parity bits"""
        fb = np.asarray(feedback, dtype=np.uint8)
        m = len(fb) - 1
        fwd = np.asarray(forward, dtype=np.uint8).reshape(-1, m + 1)
        inj = np.asarray(inject, dtype=np.uint8)
        if inj.ndim != 2 or inj.shape[1] != m:
            raise ValueError(_s.recursive_an_input_s_connections_are(m=m))
        I = len(inj)
        S, M = 1 << m, 1 << I
        reg = ((np.arange(S)[:, None] >> np.arange(m - 1, -1, -1)) & 1).astype(np.uint8)  # (S, m), stage 1 first
        u = ((np.arange(M)[:, None] >> np.arange(I - 1, -1, -1)) & 1).astype(np.uint8)    # (M, I)
        add = (u @ inj) & 1                                                               # (M, m)
        node = ((reg @ fb[1:]) & 1)[:, None] ^ add[None, :, 0]                            # (S, M): the first stage's input
        shifted = np.broadcast_to(reg[:, None, :-1], (S, M, m - 1)) ^ add[None, :, 1:]    # stage i's output into i + 1
        new = np.concatenate((node[:, :, None], shifted), axis=2)
        nxt = new.astype(np.int64) @ (1 << np.arange(m - 1, -1, -1))
        tapped = np.concatenate((node[:, :, None], np.broadcast_to(reg[:, None, :], (S, M, m))), axis=2)
        parity = gf2.matmul(tapped, fwd.T)                                                  # (S, M, n)
        words = np.concatenate((np.broadcast_to(u[None], (S, M, I)), parity), axis=2)
        return cls.from_words(nxt, words)

    @classmethod
    def syndrome(cls, H):
        """Syndrome trellis (Wolf's) of a parity-check matrix H (m, n): sections are coded bits, states the partial
        syndrome, the input symbol and the word the coded bit. 2^m states: short codes only"""
        H = np.asarray(H, dtype=np.uint8)
        m, n = H.shape
        if m > settings.trellis.MAX_STATE_BITS:
            raise ValueError(_s.syndrome_trellis_needs_2_states_too(m=m, settings_trellis_max_state_bits=settings.trellis.MAX_STATE_BITS))
        cols = (H.astype(np.int64) * (1 << np.arange(m - 1, -1, -1))[:, None]).sum(axis=0) # Each column as an integer
        states = np.arange(1 << m)
        nxt = np.stack([np.stack((states, states ^ cols[t]), axis=1) for t in range(n)])
        return cls(nxt, np.broadcast_to(np.arange(2), nxt.shape), [[0], [1]])

    @property
    def words(self):
        """(P, S, M, L): the bits each branch carries (a trellis with `bits`)"""
        return self.bits[self.label]

    @cached_property
    def llr_table(self):
        """(C, L) table that turns the L coded bits' LLRs (positive = 0) into each label's log-likelihood, with `siso`'s dot
        metric: +1/2 for a 0 bit, -1/2 for a 1 bit"""
        return 0.5 - self.bits.astype(np.float64)

    # ------------------------------------------------------------------ predecessors
    @cached_property
    def _pred(self):
        """(states, inputs, valid), each (P, S, D): the branches into each state, ordered by (state, input), D the most any
        state has; a state with fewer repeats its own (valid False there; one with none is nowhere valid)"""
        D = max(int(np.bincount(self.next[p].reshape(-1), minlength=self.S).max()) for p in range(self.P))
        ps, pu = np.zeros((self.P, self.S, D), dtype=np.int64), np.zeros((self.P, self.S, D), dtype=np.int64)
        valid = np.zeros((self.P, self.S, D), dtype=bool)
        for p in range(self.P):
            flat = self.next[p].reshape(-1)
            order = np.argsort(flat, kind="stable")
            count = np.bincount(flat, minlength=self.S)
            first = np.cumsum(count) - count
            j = np.arange(D)[None, :]
            has = count[:, None] > 0
            src = np.where(has, order[np.minimum(first[:, None] + j % np.maximum(count, 1)[:, None], len(order) - 1)], 0)
            ps[p], pu[p] = src // self.M, src % self.M
            valid[p] = j < count[:, None]
        return ps, pu, valid

    @property
    def pred_state(self):
        """(P, S, D): the state each branch into a state comes from"""
        return self._pred[0]

    @property
    def pred_input(self):
        """(P, S, D): that branch's input symbol"""
        return self._pred[1]

    @property
    def pred_valid(self):
        """(P, S, D): False where a state with fewer than D branches into it repeats one"""
        return self._pred[2]

    @cached_property
    def regular(self):
        """Do exactly M branches lead into every state (as in a code's trellis)?"""
        return self.pred_valid.shape[2] == self.M and bool(self.pred_valid.all())

    @cached_property
    def _pred32(self):
        """(states, inputs) of a regular trellis for rpps._native, else empty arrays"""
        if not self.regular:
            return np.zeros((0, 0, 0), np.int32), np.zeros((0, 0, 0), np.int32)
        return (np.ascontiguousarray(self.pred_state, dtype=np.int32), np.ascontiguousarray(self.pred_input, dtype=np.int32))

    def __repr__(self):
        return f"Trellis(S={self.S}, M={self.M}, C={self.C}, P={self.P})"

def _clip(a):
    """NaN an erasure (0), infinities clipped"""
    if np.isfinite(a).all():
        return a
    return np.nan_to_num(a, nan=0.0, posinf=LIMIT, neginf=-LIMIT)

def bit_llrs(logp, bits, maxlog=False):
    """LLRs (positive = 0) of the bits of a symbol (a label, an input) from the symbol's log-probabilities

    logp: (..., C); bits: (C, L), the bits of each symbol. Returns (..., L)"""
    logp = np.asarray(logp)
    bits = np.asarray(bits).astype(bool)
    comb = np.maximum if maxlog else np.logaddexp
    out = np.empty(logp.shape[:-1] + (bits.shape[1],))
    for i in range(bits.shape[1]):
        zero, one = logp[..., ~bits[:, i]], logp[..., bits[:, i]]
        with np.errstate(invalid="ignore"):
            out[..., i] = comb.reduce(zero, axis=-1, initial=-np.inf) - comb.reduce(one, axis=-1, initial=-np.inf)
    return np.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)

class Posterior(NamedTuple):
    """What `siso` gives. Log-probabilities are relative: the likeliest of a step is 0, an impossible one -inf"""
    inputs: np.ndarray  # (W, T, M): of each input symbol at each step
    labels: np.ndarray  # (W, T, C): of each label (asked for with labels=True), else None
    alpha: np.ndarray   # (W, S): the forward state metrics after the last step: `start` of what follows
    beta: np.ndarray    # (W, S): the backward state metrics before the first step: `end` of what came before

    def llr(self):
        """(W, T) a-posteriori LLRs of a binary input: log P(0) / P(1), clipped to +-1e4 where one is impossible"""
        with np.errstate(invalid="ignore"):
            out = self.inputs[..., 0] - self.inputs[..., 1]
        return np.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)

def siso(trellis, x, table=None, *, metric="dot", scale=1.0, prior=None, start=None, end=None, circular=False, labels=False,
         maxlog=False):
    """Forward-backward (BCJR, MAP) over a trellis, for W independent words of T steps

    x: with `table` None, the branch metrics (W, T, C): the log-likelihood of each label at each step. With a table,
        (W, T, m) received values (real or complex) and the table (C, m) of what each label sends:
        metric "dot": the correlation sum_i x_i tab_i (Re x conj(tab) when complex): coded bits' LLRs against
            `trellis.llr_table`, matched filter outputs against waveforms
        metric "distance": -sum_i |x_i - tab_i|^2: amplitudes, points, a channel's outputs in Gaussian noise
    scale: factor on the metrics (distance: 1 / (2 sigma^2), sigma^2 the noise of one real dimension)
    prior: optional (W, T, M) log-probabilities of the input symbols (any offset), added to their branches
    start / end: what is known of the state before the first / after the last step: None (nothing), a state, or state
        log-metrics (S,) or (W, S), as another call's `alpha` / `beta`
    circular: the block is tail-biting (it ends in the state it started in): the metrics at each end are first warmed up
        on the other end of the block, over all of it (True) or that many steps. T must be a multiple of the period
    labels: also give each label's posterior (`bit_llrs` of it with `trellis.bits`: the labelled bits')
    maxlog: max-log-MAP (no log-sum-exp; the metrics' scale does not matter)
    A NaN in x is an erasure (0). Memory: S floats per step for each word being decoded. Returns a `Posterior`"""
    tr = trellis
    x = np.asarray(x)
    if x.ndim != 3:
        raise ValueError(_s.siso_x_is_words_steps_values(x_shape=x.shape))
    if metric not in ("dot", "distance"):
        raise ValueError(_s.siso_metric_dot_or_distance(metric=metric))
    if table is None:
        if x.shape[2] != tr.C or x.dtype.kind == "c":
            raise ValueError(_s.siso_branch_metrics_are_words_steps(tr_c=tr.C, x_shape=x.shape))
        kind, tab = -1, np.zeros((tr.C, 0))
    else:
        tab = np.asarray(table)
        tab = tab[:, None] if tab.ndim == 1 else tab
        if tab.shape != (tr.C, x.shape[2]):
            raise ValueError(_s.siso_table_for_labels_of_values(tab_shape=tab.shape, tr_c=tr.C, x_shape=x.shape[2]))
        kind = 1 if metric == "dot" else 0
        if x.dtype.kind == "c" or tab.dtype.kind == "c": # As real coordinates: the sums are the same
            x, tab = (np.stack((a.real, a.imag), axis=-1).reshape(a.shape[:-1] + (2*a.shape[-1],)) for a in
                      (x.astype(np.complex128), tab.astype(np.complex128)))
        tab = np.ascontiguousarray(tab, dtype=np.float64)
    x = _clip(np.ascontiguousarray(x, dtype=np.float64))
    W, T = x.shape[:2]
    if prior is None:
        pri = np.zeros((0, 0, 0))
    else:
        pri = np.ascontiguousarray(prior, dtype=np.float64)
        if pri.shape != (W, T, tr.M):
            raise ValueError(_s.siso_prior_is_not(w_t_tr=(W, T, tr.M), pri_shape=pri.shape))
        pri = _clip_prior(pri)
    a0, bT = _state_metrics(start, W, tr.S, "start"), _state_metrics(end, W, tr.S, "end")
    wrap = 0
    if circular:
        wrap = T if circular is True else int(circular)
        if not 0 < wrap <= T and T:
            raise ValueError(_s.siso_circular_over_1_steps_not(t=T, wrap=wrap))
        if T % tr.P:
            raise ValueError(_s.siso_a_circular_block_of_steps(t=T, tr_p=tr.P))
    if _accel.native is not None: # The words on several threads
        ps, pu = tr._pred32
        inputs, lab, alpha, beta = _accel.native.siso(x, tab, kind, float(scale), tr._next32, tr._label32, tr.C, ps, pu, pri,
                                                      a0, bT, wrap, bool(maxlog), bool(labels))
        return Posterior(inputs, lab if labels else None, alpha, beta)
    return _siso(tr, x, tab, kind, scale, pri, a0, bT, wrap, maxlog, labels)

def _clip_prior(p):
    """A prior's NaN says nothing (0); -inf (impossible) stays"""
    if np.isfinite(p).all():
        return p
    return np.where(np.isneginf(p), -np.inf, np.nan_to_num(p, nan=0.0, posinf=LIMIT))

def _state_metrics(v, W, S, name):
    """(W, S) log-metrics of "start" / "end": None, a state, or metrics"""
    if v is None:
        return np.zeros((W, S))
    if np.ndim(v) == 0:
        if not 0 <= int(v) < S:
            raise ValueError(_s.siso_state_of(name=name, v=v, s=S))
        out = np.full((W, S), -np.inf)
        out[:, int(v)] = 0.0
        return out
    out = np.asarray(v, dtype=np.float64)
    if out.shape not in ((S,), (W, S)):
        raise ValueError(_s.siso_metrics_are_or_not(name=name, s=S, w=W, out_shape=out.shape))
    return _clip_prior(np.ascontiguousarray(np.broadcast_to(out, (W, S))))

def _normalised(a):
    """Metrics (W, n) less each word's largest, where it has one"""
    mx = a.max(axis=1, keepdims=True)
    return a - np.where(np.isfinite(mx), mx, 0.0)

def _siso(tr, x, tab, kind, scale, pri, a0, bT, wrap, maxlog, labels):
    """`siso` in numpy: the reference the kernel (rpps._native.siso) is tested against"""
    W, T = x.shape[:2]
    S, M, C, P = tr.S, tr.M, tr.C, tr.P
    comb = np.maximum if maxlog else np.logaddexp
    ps, pu, valid = tr.pred_state, tr.pred_input, tr.pred_valid

    def gamma(t):
        """(W, S, M) metric of every branch of step t"""
        if kind < 0:
            cost = x[:, t]*scale
        elif kind == 1:
            cost = np.einsum("wm,cm->wc", x[:, t], tab)*scale
        else:
            cost = ((x[:, t, None, :] - tab[None])**2).sum(axis=2)*-scale
        g = cost[:, tr.label[t % P]]
        return g + pri[:, t, None, :] if pri.size else g

    def forward(a, t):
        p = t % P
        c = a[:, ps[p]] + gamma(t)[:, ps[p], pu[p]]                    # (W, S, D)
        return _normalised(comb.reduce(np.where(valid[p], c, -np.inf), axis=2))

    def backward(b, g, t):
        return _normalised(comb.reduce(g + b[:, tr.next[t % P]], axis=2))

    a, b = a0.copy(), bT.copy()
    if wrap and T:
        for t in range(T - wrap, T):
            a = forward(a, t)
        for t in range(wrap - 1, -1, -1):
            b = backward(b, gamma(t), t)
    alpha = np.empty((T + 1, W, S))
    alpha[0] = a
    for t in range(T):
        alpha[t+1] = forward(alpha[t], t)
    inputs = np.empty((W, T, M))
    lab = np.empty((W, T, C)) if labels else None
    for t in range(T-1, -1, -1):
        p = t % P
        g = gamma(t)
        m = alpha[t][:, :, None] + g + b[:, tr.next[p]]                # (W, S, M)
        inputs[:, t] = _normalised(comb.reduce(m, axis=1))
        if labels:
            lab[:, t] = _normalised(np.stack([comb.reduce(m[:, tr.label[p] == c], axis=1, initial=-np.inf) for c in range(C)],
                                             axis=1))
        b = backward(b, g, t)
    return Posterior(inputs, lab, alpha[T].copy(), b)
