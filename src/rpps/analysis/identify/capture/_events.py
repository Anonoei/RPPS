"""The events rp.analysis.identify.signals gives its `progress` (rpps.events)"""
from pysdrlib import units

from ....events import Event


class SignalEvent(Event):
    """An event of work on the signals of a capture. Beside Event's: `signal` (its survey index) and `freq` (its center
    [Hz] as the survey lists it), both None for what concerns the whole capture; `signals`, the survey's, on a "survey"
    event. `profile` is the signal's SignalID. Kinds of its own:

        survey    the signals found (`signals`), `what` how many are profiled
        acquired  a signal's modulation and symbol rate

    "read" counts blocks of the capture; "done" comes once for each profile returned"""
    __slots__ = ("signal", "freq", "signals")

    def __init__(self, kind, what="", *, signal=None, freq=None, signals=None, **kw):
        super().__init__(kind, what, **kw)
        self.signal, self.freq, self.signals = signal, freq, signals

    def where(self):
        if self.freq is None:
            return ""
        return f"signal {'?' if self.signal is None else self.signal} ({units.format(self.freq, 'Hz', precision=4, prefix='M', sign=True)})"
