"""A box of a capture picked out: a band and a time of it, to keep the signals in it or to take it out of the samples

    r = rp.analysis.Region(100e3, 300e3, 2.0, 3.5)     # Hz from the capture's center, seconds from its start
    r.of(rp.analysis.survey(x, Fs))                    # the survey's signals in it
    start, count = r.span(Fs, len(x))                  # its samples of the capture
    steps, sps, rate = r.steps(Fs, sps=4)              # profile steps that take its band out
"""
from dataclasses import dataclass
from fractions import Fraction

from ... import _strings
from .. import settings

_s = _strings.of(__name__)

@dataclass(frozen=True)
class Region:
    """low, high: the band [Hz from the center]; t0, t1: the time [s from the start]; a None bound is open"""
    low: float = None
    high: float = None
    t0: float = None
    t1: float = None

    def __post_init__(self):
        for a, b, what in ((self.low, self.high, "band"), (self.t0, self.t1, "time")):
            if a is not None and b is not None and not b > a:
                raise ValueError(_s.a_region_s_ends_past_where(what=what))

    def holds(self, signal):
        """Whether a signal (a survey's Signal or Burst: `mid`, and `t0`, `t1` where it is not steady) is in it: its
        center in the band, and on for some of the time"""
        if (self.low is not None and signal.mid < self.low) or (self.high is not None and signal.mid > self.high):
            return False
        on, off = getattr(signal, "t0", None), getattr(signal, "t1", None)
        return not ((self.t1 is not None and on is not None and on >= self.t1)
                    or (self.t0 is not None and off is not None and off <= self.t0))

    def of(self, signals):
        """Those of `signals` it holds"""
        return [s for s in signals if self.holds(s)]

    def span(self, Fs, total):
        """(start, count): its samples of a capture of `total` at Fs"""
        start = 0 if self.t0 is None else max(0, min(int(round(self.t0*Fs)), total))
        end = total if self.t1 is None else max(start, min(int(round(self.t1*Fs)), total))
        return start, end - start

    def steps(self, Fs, sps):
        """The steps that take its band out of samples at Fs (`sps` a symbol): a shift to the center and a resampling
        to settings.region.RATE times its width, whose own filter drops what is further off. No narrow low-pass: the
        searches read the noise floor beside a signal, which one takes away.
        -> (steps, sps to use of the input [as sps, or raised so the band is not left 1 sample a symbol], the new rate),
        or None where the band is open or too wide to resample"""
        S = settings.region
        low = -Fs/2 if self.low is None else self.low
        high = Fs/2 if self.high is None else self.high
        ratio = Fraction(S.RATE*(high - low)/Fs).limit_denominator(S.RATIO)
        if not 0 < ratio < 1:
            return None
        steps = [{"signal": "shift", "freq": round(-(low + high)/2, 1)},
                 {"signal": "resample", "up": ratio.numerator, "down": ratio.denominator}]
        # (1 sample a symbol is a layer of symbols; the capture's guess says nothing of this signal's)
        if sps*ratio < S.SPS/2:
            sps = float(S.SPS/ratio)
        return steps, sps, float(Fs*ratio)
