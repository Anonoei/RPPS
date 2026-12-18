"""What the monitor holds of each signal of the file, over its comings and goings"""
from collections import defaultdict
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any


@dataclass
class Track:
    """One signal. Positions are samples of the stream"""
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    # Where it is
    since: int = None       # where this appearance began (None: not here)
    seen: int = None        # where it was last there
    left: int = None        # where it was last found to be gone
    flaps: int = 0          # how many times in a row it has come back soon after
    looks: list = field(default_factory=list) # (position, whether the survey found it) of the last `capture` seconds
    burst: tuple = None     # (from, to) of its newest burst that can be read, of one that comes and goes
    blip: int = None        # where its newest burst ended, however short it was
    # What it is
    made: bool = False      # its demod was made here (not written by hand, or by an earlier run)
    job: Future = None      # identify, under way
    answers: int = 0        # identify's answers, this appearance
    answered: int = 0       # where the last came
    unread: bool = False    # the last read nothing of it
    snr: float = 0.0        # its SNR then [dB]
    trial: Future = None    # a trial of received demods, under way
    tried: int = 0          # how many of those learned have been tried
    trials: int = 0         # trials this appearance
    tried_at: int = 0       # where the last began
    # Its receiver
    demod: dict = None      # what it runs (None: none runs)
    good: int = 0           # good messages (or bits) so far
    grew: int = 0           # where that last grew
    before: dict = field(default_factory=dict) # the file's `received` when the receiver started
    failed: dict = None     # the demod a receiver failed with (not started with it again)
    told: bool = False      # why it waits has been said
    twin: int = None        # the signal it was last said to be received as

    def gone(self):
        """This appearance is over"""
        self.since = None
        self.looks.clear()
        self.answers = self.tried = self.trials = 0
        self.told = False

class Tracks(defaultdict):
    """{id: Track}, one made when first asked for"""
    def __init__(self):
        super().__init__(Track)

    def here(self):
        """(id, Track) of those present"""
        return [(k, t) for k, t in self.items() if t.since is not None]

    def running(self):
        """(id, Track) of those with a receiver"""
        return [(k, t) for k, t in self.items() if t.demod is not None]

def ranked(keys, entry, first=()):
    """`keys` by priority (entry(key): the signals file's), those in `first` before others of theirs, then the strongest"""
    e = {k: entry(k) or {} for k in keys}
    return sorted(keys, key=lambda k: (-(e[k].get("priority") or 0), k not in first, -(e[k].get("snr") or 0.0), k))
