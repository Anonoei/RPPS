"""How much of a sync word has to match (rpps.sync.solve_word)

A match rule trades two chances against each other: noise passing for the word (more likely the looser the rule) and the
word being missed for its own bit errors (more likely the stricter). Both are exact here, for three rules: at most
`errors` wrong bits over the whole word; at least `run` right bits in a row somewhere in it; or the two together. Noise
within the error count mostly has its right bits scattered, so asking for a run too takes false matches out, which buys
more allowed errors at the same false-alarm rate. With errors in bursts a run alone can find words the count gives up on.
"""
from dataclasses import dataclass
from math import expm1, log1p

import numpy as np

from . import settings
from ..math.prob import log_binom_half_cdf

@dataclass(frozen=True)
class WordRule:
    """One rule and what it costs: false_alarm, the matches random bits give in a search (an upper bound on the chance of
    any); miss, the chance the word itself fails the rule"""
    errors: int | None # wrong bits allowed (None: no limit)
    run: int | None # right bits in a row needed (None: none)
    false_alarm: float
    miss: float

    def __str__(self):
        parts = ([] if self.errors is None else [f"at most {self.errors} wrong"]) + ([] if self.run is None else [f"{self.run} right in a row"])
        return " and ".join(parts)

@dataclass(frozen=True)
class WordSolution:
    """What solve_word found: the rules of each kind (`both`: for each error count, the run that misses least within the
    target), and the best of each that keeps false matches under the target"""
    bits: int
    ber: float
    burst: float
    positions: int
    target: float
    polarity: bool
    errors: tuple
    runs: tuple
    both: tuple

    def _best(self, rules):
        ok = [r for r in rules if r.false_alarm <= self.target]
        return min(ok, key=lambda r: (r.miss, r.false_alarm)) if ok else None

    @property
    def count(self):
        """The whole-word rule to use (None: even an exact match is too likely from noise)"""
        return self._best(self.errors)

    @property
    def run(self):
        """The in-a-row rule to use (None: even the whole word in a row is too likely from noise)"""
        return self._best(self.runs)

    @property
    def joint(self):
        """The rule of both together to use (None: none keeps under the target, or the word is over
        settings.solve.JOINT_BITS)"""
        return self._best(self.both)

    @property
    def best(self):
        """Whichever of `count`, `run` and `joint` misses least (the simpler where they tie)"""
        found = [r for r in (self.count, self.run, self.joint) if r is not None]
        return min(found, key=lambda r: r.miss) if found else None

    def __str__(self):
        bursts = f" in bursts of {self.burst:g}" if self.burst > 1 else ""
        head = [f"{self.bits}-bit word, BER {self.ber:g}{bursts}, {self.positions} places a search"
                f"{', either polarity' if self.polarity else ''}, false matches under {self.target:g} a search"]
        if self.best is None:
            return "\n".join(head + ["no rule: noise matches even the whole word too often; search fewer places, take a "
                                     "longer word, or ask for it again a frame later"])
        head.append(f"use: {self.best}  (false {self.best.false_alarm:.2g}, missed {self.best.miss:.2g})")
        sections = (("wrong bits allowed", self.errors, self.count, lambda r: str(r.errors)),
                    ("right in a row", self.runs, self.run, lambda r: str(r.run)),
                    ("wrong + in a row", self.both, self.joint, lambda r: f"{r.errors} + {r.run}"))
        for title, rules, pick, name in sections:
            if not rules:
                continue
            head += ["", f"{title:>18}  {'false a search':>14}  {'word missed':>11}"]
            for r in _around(rules, pick):
                head.append(f"{name(r):>18}  {r.false_alarm:>14.2g}  {r.miss:>11.2g}{'  <' if r is pick else ''}")
        return "\n".join(head)

def _around(rules, pick, each=4):
    i = len(rules)//2 if pick is None else rules.index(pick)
    lo = max(0, min(i - each, len(rules) - 2*each - 1))
    return rules[lo:lo + 2*each + 1]

def _channel(ber, burst):
    """(P(first bit wrong), P(wrong | last right), P(wrong | last wrong)) of errors at rate `ber` in bursts of mean
    length `burst` (a two-state Markov chain; 1: independent)"""
    if burst <= 1:
        return ber, ber, ber
    stay = 1 - 1/burst
    start = ber*(1 - stay)/(1 - ber)
    if start > 1:
        raise ValueError(f"solve_word: no errors at BER {ber:g} come in bursts as short as {burst:g}")
    return ber, start, stay

def _too_many_errors(n, first, after_right, after_wrong):
    """P(more than e wrong bits in n) for every e in 0..n"""
    right, wrong = np.zeros(n + 1), np.zeros(n + 1) # (by errors so far, by what the last bit was)
    right[0], wrong[1] = 1 - first, first
    for _ in range(n - 1):
        w = np.zeros(n + 1)
        w[1:] = right[:-1]*after_right + wrong[:-1]*after_wrong
        right, wrong = right*(1 - after_right) + wrong*(1 - after_wrong), w
    p = right + wrong
    above = np.cumsum(p[::-1])[::-1] # (summed from the small end: a miss of 1e-12 stays 1e-12)
    return np.append(above[1:], 0.0)

def _has_run(n, run, first, after_right, after_wrong):
    """(P(a run of `run` right bits in n), P(none))"""
    s = np.zeros(run) # s[k]: no run yet, the last k bits right
    s[0] = first
    done = 0.0
    if run == 1:
        done = 1 - first
    else:
        s[1] = 1 - first
    for _ in range(n - 1):
        t = np.zeros(run)
        t[0] = s[0]*after_wrong + s[1:].sum()*after_right
        right = np.concatenate(([s[0]*(1 - after_wrong)], s[1:]*(1 - after_right)))
        t[1:] = right[:-1]
        done += right[-1]
        s = t
    return min(1.0, done), min(1.0, s.sum())

def _joint(n, run, first, after_right, after_wrong):
    """(P(a run of `run` right bits and e wrong bits), P(no such run and e wrong bits)) for every e in 0..n"""
    none = np.zeros((run, n + 1)) # none[k, e]: no run yet, the last k bits right, e wrong so far
    right, wrong = np.zeros(n + 1), np.zeros(n + 1) # a run already, by what the last bit was
    none[0, 1] = first
    if run == 1:
        right[0] = 1 - first
    else:
        none[1, 0] = 1 - first
    for _ in range(n - 1):
        open_ = none[1:].sum(axis=0)
        t = np.zeros_like(none)
        t[0, 1:] = (none[0]*after_wrong + open_*after_right)[:-1]
        r = right*(1 - after_right) + wrong*(1 - after_wrong)
        if run == 1:
            r += none[0]*(1 - after_wrong)
        else:
            t[1] = none[0]*(1 - after_wrong)
            t[2:] = none[1:-1]*(1 - after_right)
            r += none[-1]*(1 - after_right)
        w = np.zeros(n + 1)
        w[1:] = (right*after_right + wrong*after_wrong)[:-1]
        none, right, wrong = t, r, w
    return right + wrong, none.sum(axis=0)

def _both(n, places, target, ch):
    """For each error count, the rule with a run too that misses least while noise stays under the target"""
    best = {}
    for run in range(1, n + 1):
        false = places*np.cumsum(_joint(n, run, 0.5, 0.5, 0.5)[0])
        has, none = _joint(n, run, *ch)
        total = has + none
        miss = np.cumsum(none) + np.append(np.cumsum(total[::-1])[::-1][1:], 0.0) # (sums of what fails: no cancellation)
        for e in np.nonzero(false[:n - run + 1] <= target)[0]:
            e = int(e)
            if e not in best or miss[e] < best[e].miss:
                best[e] = WordRule(e, run, float(false[e]), float(miss[e]))
    return tuple(best[e] for e in sorted(best))

def solve_word(bits, ber=0.01, positions=1, false_alarm=1e-3, polarity=False, burst=1.0):
    """How many bits of a sync word to require: "at most e wrong", "r right in a row" and the two together, each with its
    false matches and its misses, and the best of them

        plan = rp.sync.solve_word(32, ber=0.02, positions=8160)
        plan.best.errors, plan.best.run      # what to search with: a Delimiter's `errors` and `run` (None: not asked)
        print(plan)                          # the trade-off, each rule

    bits: the word's length, or the word (anything with a length). ber: the bit error rate the word arrives at. positions:
    places a search tries the word (a frame's bits, when it restarts every frame; 1: a place already known, only
    confirmed). false_alarm: matches random bits may give a search. polarity: the inverted word matches too. burst: the
    mean length of a run of bit errors (1: independent; a Viterbi decoder's output comes in bursts of several). The two
    together are solved for words of up to settings.solve.JOINT_BITS bits (a longer word needs no help)"""
    n = int(bits) if isinstance(bits, (int, np.integer)) else len(bits)
    if n < 1:
        raise ValueError(f"solve_word: a word of 1 bit or more, not {n}")
    if not 0 <= ber < 0.5:
        raise ValueError(f"solve_word: a BER from 0 to under 0.5, not {ber:g}")
    if burst < 1:
        raise ValueError(f"solve_word: a burst is 1 bit or more, not {burst:g}")
    places = max(1, int(positions))*(2 if polarity else 1)
    ch = _channel(float(ber), float(burst))
    noise = np.exp(np.atleast_1d(log_binom_half_cdf(n, np.arange(n + 1))))
    missed = _too_many_errors(n, *ch)
    errors = tuple(WordRule(e, None, float(places*noise[e]), float(missed[e])) for e in range(n + 1))
    runs = tuple(WordRule(None, r, float(places*_has_run(n, r, 0.5, 0.5, 0.5)[0]), float(_has_run(n, r, *ch)[1]))
                 for r in range(1, n + 1))
    both = _both(n, places, float(false_alarm), ch) if n <= settings.solve.JOINT_BITS else ()
    return WordSolution(n, float(ber), float(burst), max(1, int(positions)), float(false_alarm), bool(polarity), errors, runs, both)
