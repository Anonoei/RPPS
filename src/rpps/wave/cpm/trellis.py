"""The receiver's description of a modulation: its trellis, the waveforms its branches send, and their rotations

A CPM phase over symbol n is that of the settled symbols (older than the pulse) plus what the last L shape:

    theta(n + tau) = pi / P * sum_{k <= n-L} K_k a_k  +  2 pi / P * sum_{j < L} K_{n-j} a_{n-j} q(tau + j),   h_k = K_k / P

so a branch is a **waveform** (the second term: a window of the last L symbols) turned by a **phase state** (the first,
a whole number of pi / P). The frequency symbols have one offset c from a grid of spacing d (M-ary: odd numbers, d = 2);
c's part of the phase state is a known function of n (the **tilt**), leaving a state v that steps in multiples of d.
The trellis state is (precoder state, the window's older symbols, v). It is built by following the transmitter's own
state machine, per section of a period (multi-h, a precoder that depends on the symbol's parity), then minimized
(states whose branches send the same and lead to equal states are one), so MIL-STD SOQPSK comes out with its 4 states.

**Reduced state** (pulse truncation; E. Perrins, M. Rice, IEEE Trans. Comm. 55(7), 2007): a receiver spanning Lr < L
symbols reads the phase pulse's middle, q(tau + j + (L - Lr)/2) for j < Lr, taking what lies outside as 0 or 1/2. Its
symbol n then lies (L - Lr)/2 symbols later in the samples (`delay`).
"""
import numpy as np

from ... import _accel
from ...code.types import Trellis
from .. import settings
from ... import _strings
_s = _strings.of(__name__)

class Receiver:
    """Of `mod` at `ns` samples a symbol, spanning Lr symbols

    trellis: sections `mod.period`, branches the M input symbols, a label per (waveform, phase state)
    waves: (W, ns) complex, the waveforms. wave_of (C,), turn (C,): label c sends waves[wave_of[c]] * turn[c] * tilt(n)
    delay: samples from a symbol's start to the samples its section reads. start: (S,) log metrics of section 0 at the
    start of a transmission (the precoder at rest, the idle symbols behind it). ambiguity: the smallest carrier turn (radians) that maps the
    trellis onto itself, so that a carrier is only needed modulo this (2 pi: it must be known whole)"""
    def __init__(self, mod, ns, Lr):
        if not 1 <= Lr <= mod.L:
            raise ValueError(_s.cpm_receiver_1_symbols_of_the(mod_l=mod.L, lr=Lr))
        if ns < 2:
            raise ValueError(_s.cpm_receiver_2_samples_a_symbol(ns=ns))
        D = (mod.L - Lr)/2
        if abs(D*ns - round(D*ns)) > 1e-9:
            raise ValueError(_s.cpm_receiver_of_symbols_shifts_by(lr=Lr, mod_l=mod.L))
        self.mod, self.ns, self.Lr = mod, ns, Lr
        self.delay = int(round(D*ns))
        alphabet = mod.alphabet
        d = int(np.gcd.reduce(alphabet - alphabet[0])) or 1
        c = int(alphabet[0] % d)
        self.d, self.c = d, c
        P, K, H, T, M = mod.P, [int(k) for k in mod.K], len(mod.K), mod.period, mod.M

        cache = {}
        def step(p, s):
            """The M branches of state s in section p: ((window, v), next state)"""
            key = (p, s[0], s[1])
            if key not in cache:
                out = []
                for u in range(M):
                    a, ps = mod.symbols([u], s[0], p)
                    win = (K[p % H]*int(a[0]),) + s[1]
                    old = K[(p - Lr + 1) % H]
                    out.append((win, ps, (win[-1] - c*old) % (2*P)))
                cache[key] = out
            v = s[2]
            return [((win, v), (ps, win[:-1], (v + dv) % (2*P))) for win, ps, dv in cache[key]]

        # All that follows from the start of a transmission: the precoder at rest, the idle symbols in the window. Their
        # share of the phase state is given back as they leave it
        idle = [K[(-1 - j) % H]*int(mod.idle(-1 - j)) for j in range(Lr - 1)] # newest first
        v0 = -sum(a - c*K[(-1 - j) % H] for j, a in enumerate(idle)) % (2*P)
        begin = [(mod.reset, tuple(idle), v0)]
        reach = [set() for _ in range(T)]
        reach[0] |= set(begin)
        todo = [(0, s) for s in begin]
        total = len(begin)
        while todo:
            p, s = todo.pop()
            q = (p + 1) % T
            for _, n in step(p, s):
                if n not in reach[q]:
                    reach[q].add(n)
                    todo.append((q, n))
                    total += 1
                    if total > settings.trellis.MAX_STATES*T:
                        raise ValueError(_s.cpm_receiver_of_more_than_states(mod_name=mod.name, settings_trellis_max_states=settings.trellis.MAX_STATES))
        states = [sorted(r) for r in reach]
        index = [{s: i for i, s in enumerate(l)} for l in states]
        labels = {}
        nxt, lab = [], []
        for p in range(T):
            n_p, l_p = [], []
            for s in states[p]:
                br = step(p, s)
                n_p.append([index[(p + 1) % T][n] for _, n in br])
                l_p.append([labels.setdefault(l, len(labels)) for l, _ in br])
            nxt.append(np.array(n_p))
            lab.append(np.array(l_p))
        # Minimize: refine the classes until a state's labels and its successors' classes agree within each
        cls = [np.unique(l, axis=0, return_inverse=True)[1].reshape(-1) for l in lab]
        count = -1
        while count != sum(int(k.max()) + 1 for k in cls):
            count = sum(int(k.max()) + 1 for k in cls)
            for p in range(T - 1, -1, -1):
                key = np.concatenate((cls[p][:, None], lab[p], cls[(p + 1) % T][nxt[p]]), axis=1)
                cls[p] = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)
        S = max(int(k.max()) + 1 for k in cls)
        next_t = np.zeros((T, S, M), np.int64)
        label_t = np.zeros((T, S, M), np.int64)
        for p in range(T):
            first = np.unique(cls[p], return_index=True)[1] # one state of each class, in class order
            next_t[p, :len(first)] = cls[(p + 1) % T][nxt[p][first]]
            label_t[p, :len(first)] = lab[p][first]
        self.states = np.array([int(k.max()) + 1 for k in cls])
        self.trellis = Trellis(next_t, label_t)
        used = self.trellis.C
        self.start = np.full(S, -np.inf)
        self.start[cls[0][[index[0][s] for s in begin]]] = 0.0

        windows = {}
        order = [None]*len(labels)
        for l, i in labels.items():
            order[i] = l
        order = order[:used]
        self.wave_of = np.array([windows.setdefault(w, len(windows)) for w, _ in order], dtype=np.int32)
        self.turn = np.exp(1j*np.pi/P*np.array([v for _, v in order]))
        tau = np.arange(ns)[None, :]/ns + np.arange(Lr)[:, None] + D # (Lr, ns)
        q = mod.q(tau)
        wins = np.array(sorted(windows, key=windows.get), dtype=np.float64) # (W, Lr)
        self.waves = np.exp(2j*np.pi/P*(wins @ q))
        turn, image = self._turns(order)
        self.ambiguity = np.pi*turn/P
        # A start whose carrier is a turn off (not told apart) is the start's image there
        for _ in range(0, 2*P, turn):
            now = np.flatnonzero(self.start == 0.0)
            self.start[image[now][image[now] >= 0]] = 0.0
        # The tilt: pi c / P times the sum of K over the symbols older than the window, known from n alone
        self._prefix = np.concatenate(([0], np.cumsum(K)))

    def _turns(self, order):
        """The smallest phase-state step r (pi r / P) by which the signals can be turned and still be ones the trellis
        sends, from the same section: each turned state matches some state branch for branch (by what is sent, not by the
        inputs: a differential code gives other bits that mean the same, or the same)"""
        P, T = self.mod.P, self.trellis.P
        ident = {l: i for i, l in enumerate(order)}
        nxt, lab, S = self.trellis.next, self.trellis.label, self.states
        for r in range(1, 2*P):
            turned = np.array([ident.get((w, (v + r) % (2*P)), -1) for w, v in order])
            if turned.min() < 0:
                continue
            L2, N2, cls = [], [], []
            for p in range(T):
                l = np.concatenate((lab[p, :S[p]], turned[lab[p, :S[p]]]))
                n = np.concatenate((nxt[p, :S[p]], nxt[p, :S[p]] + S[(p + 1) % T]))
                by = np.argsort(l, axis=1, kind="stable")
                L2.append(np.take_along_axis(l, by, 1))
                N2.append(np.take_along_axis(n, by, 1))
                cls.append(np.unique(L2[p], axis=0, return_inverse=True)[1].reshape(-1))
            count = -1
            while count != sum(int(k.max()) + 1 for k in cls):
                count = sum(int(k.max()) + 1 for k in cls)
                for p in range(T - 1, -1, -1):
                    key = np.concatenate((cls[p][:, None], L2[p], cls[(p + 1) % T][N2[p]]), axis=1)
                    cls[p] = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)
            if all(np.isin(cls[p][S[p]:], cls[p][:S[p]]).all() for p in range(T)):
                same = cls[0][S[0]:, None] == cls[0][None, :S[0]] # (turned state i behaves as state j)
                image = np.full(self.trellis.S, -1)
                image[:S[0]] = np.argmax(same, axis=1)
                return r, image
        return 2*P, np.arange(self.trellis.S)

    def __repr__(self):
        return (f"Receiver({self.mod.name}: {self.trellis.S} states, {len(self.waves)} waveforms, {self.Lr} of "
                f"{self.mod.L} symbols, {self.ns} samples a symbol)")

    def tilt(self, n):
        """The known phase (radians) of symbols n (counted from a transmission's first)"""
        H = len(self.mod.K)
        m = np.asarray(n, dtype=np.int64) - self.Lr + 1 # (negative: the idle symbols still in the window, taken back)
        total = (m//H)*self._prefix[H] + self._prefix[m % H]
        return np.pi/self.mod.P*((self.c*total) % (2*self.mod.P))

    def correlate(self, x, derot):
        """(T, W): each waveform against each of the T symbols of x (T, ns), symbol t turned by derot[t]"""
        if _accel.native is not None:
            return _accel.native.cpm_correlate(x, self.waves, derot)
        return np.einsum("ti,wi->tw", x, np.conj(self.waves))*derot[:, None]

    def metrics(self, corr, gain=1.0):
        """(T, C) branch metrics of correlations already turned back by the carrier and the tilt"""
        if _accel.native is not None:
            return _accel.native.cpm_metrics(corr, self.wave_of, self.turn, float(gain))
        return gain*(corr.real[:, self.wave_of]*self.turn.real + corr.imag[:, self.wave_of]*self.turn.imag)

    def reference(self, corr, logp):
        """(T,): the correlation of each symbol with what was sent, averaged over the labels' posteriors (`siso`'s
        log-probabilities logp (T, C))"""
        if _accel.native is not None:
            return _accel.native.cpm_reference(corr, self.wave_of, self.turn, logp)
        post = np.where(logp < -40.0, 0.0, np.exp(logp))
        v = post*np.conj(self.turn)
        z = np.sum(v*corr[:, self.wave_of], axis=1)
        return z/np.maximum(np.sum(post, axis=1), 1e-300)
