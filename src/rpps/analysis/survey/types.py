"""What the finder gives: Signal, Burst, Survey (and a Signal's way to baseband, Channel)"""
from collections import namedtuple

import numpy as np
from pysdrlib import units

from ... import _strings
from ...math.fft import fft, ifft
from .. import settings

_s = _strings.of(__name__)

Channel = namedtuple("Channel", "front Fs decimation delay settle")

Channel.__doc__ = """What brings a Signal to baseband: `block + channel.front` is the signal at Fs `Fs` (the capture's Fs / `decimation`)

delay: the front's group delay [s] (what a block's `meta.delay` gains through it)
settle: output samples a new stream starts with before every filter is full of signal (its start-up transient: the
    filters are linear phase, so twice the delay); a display drops these from a stream's first block"""

def _whole(samps):
    """samps as complex, cut (by under 4%) to a length whose FFT is fast: under 64 times a power of two"""
    x = np.asarray(samps)
    s = max(len(x).bit_length() - 6, 0)
    return x[:(len(x) >> s) << s].astype(np.complex128)

class Signal:
    """A signal found in a spectrum

    mid: center [Hz, from the capture's center], freq: center [Hz] absolute (cf + mid)
    width: occupied bandwidth [Hz] (the span holding `occupied` of its power), lo/hi: its edges [Hz from the capture's center]
    bottom: noise floor [dB] (global), height: peak above the floor [dB], snr: in-band power over noise power in that band [dB]
    power: total in-band power [dB], peak_freq: strongest bin [Hz from the capture's center]
    carrier, cn0: its power without the band's noise [dBFS], C/N0 [dB-Hz]
    duty: fraction of the time it is on (1: continuous, less: bursty)
    resolved: there were enough bins across it to trust the edges. False means read more samples
    clipped: it runs into the edge of the capture's band, so its width and center are only what is inside
    baud_est / baud_strength: symbol rate from the |x|^2 line of the channelized signal (None: no clear line)
    holds: how many other signals stand on it (a transponder's pedestal, or a carrier with a narrower signal on it: which
        one, the spectrum can't tell; its own symbol-rate line can). over: the one it stands on, when it stands on one
    line: a line (a tone, an unmodulated carrier, a spur): seen, not a signal to process (find: in Survey.lines)
    t0/t1, bursts: when it is on
    score: dB over the threshold that found it
    id: its number, kept from survey to survey by `Survey.match`
    merged: join_boxes': ([(mid, width)] of the boxes joined into this one, their symbol rate or None, why: text)
    refit: refit_boxes': (mid, width) before it was fitted again
    stale, seen: a Finder's: not found in the last block, kept (its hold) as last seen; when it was last found [s]
    Fs, cf, bin_hz: the capture's rates and the spectrum's resolution
    A signal on only part of the time is a Burst.
    """
    def __init__(self, mid, width, bottom, height, snr=None, *, lo=None, hi=None, power=None, peak_freq=None,
                 duty=None, resolved=True, Fs=None, cf=0.0, bin_hz=None, clipped=False):
        self.mid = mid
        self.width = width
        self.bottom = bottom
        self.height = height
        self.snr = snr
        self.lo = mid - width/2 if lo is None else lo
        self.hi = mid + width/2 if hi is None else hi
        self.power = power
        self.peak_freq = mid if peak_freq is None else peak_freq
        self.duty = duty
        self.resolved = resolved
        self.clipped = clipped
        self.Fs, self.cf, self.bin_hz = Fs, cf, bin_hz
        self.baud_est = None
        self.baud_strength = 0.0
        self.holds = 0
        self.line = False        # a line (a tone, an unmodulated carrier, a spur): seen, not a signal to process
        self.id = None
        self.t0 = self.t1 = None # when it is on [s from the capture's start]; bursts: [(t0, t1)], None when steady
        self.bursts = None
        self.over = None         # the signal it stands on (a pedestal, a carrier it jams), or None
        self.score = None        # dB over the threshold that found it
        self.merged = None       # (join_boxes': what was joined)
        self.refit = None        # (refit_boxes': the box before)
        self.stale = False       # (a Finder's: not found this block, kept as last seen)
        self.seen = None         # (a Finder's: when it was last found [s from the stream's start])

    @property
    def freq(self):
        return self.cf + self.mid

    def channel(self, oversample=4.0, guard=1.3, atten_db=50.0):
        """The filters that bring this signal to baseband at about `oversample` times its width

        Shift + multi-stage decimation (rp.signal.channelize), then a sharp filter at the low rate to drop the neighbors
        the decimation lets through: passband to `guard`*width/2 (the pulse skirts reach past the 99% width).
        Returns Channel(front, Fs, decimation, delay, settle): `block + channel.front`.
        """
        from ...base import Pipeline
        from ...signal import channelize as _channel
        from ...signal.filters import low_pass_kaiser
        if self.Fs is None:
            raise ValueError(_s.this_signal_doesn_t_know_its())
        front, Fs, D = _channel(self.mid, self.width, self.Fs, oversample)
        if self.width*guard < Fs:
            sel = low_pass_kaiser(0.5*self.width*guard, 0.2*self.width, atten_db, Fs)
            front = Pipeline(front, sel)
        from ...base import Data
        delay = (Data(np.zeros(1, np.complex64), Fs=self.Fs) + front).meta.delay # (a stream of its own: front holds no state)
        return Channel(front, Fs, D, delay, int(np.ceil(2*delay*Fs)))

    @property
    def carrier(self):
        """The carrier's power [dB of the samples' |x|^2: dBFS where |x| = 1 is full scale]: `power` less the noise in
        its band (None without snr)"""
        if self.power is None or self.snr is None:
            return None
        return float(self.power + 10*np.log10(10**(self.snr/10)/(1 + 10**(self.snr/10))))

    @property
    def cn0(self):
        """C/N0 [dB-Hz]: the carrier over the noise density, snr over the band's width (None without snr)"""
        if self.snr is None or not self.width:
            return None
        return float(self.snr + 10*np.log10(self.width))

    def esn0_db(self, baud=None):
        """Es/N0 [dB] from the in-band SNR: the noise in the signal's width (snr) is that density times width, the
        symbol energy is the power over the symbol rate, so Es/N0 = snr + 10log10(width/baud). `baud` defaults to
        baud_est. The spectrum can't tell signal from noise inside the band, so this is the guide, the measured one
        (rp.sync.quality.measure on the locked symbols) the answer"""
        baud = baud or self.baud_est
        if baud is None or self.snr is None:
            return None
        return self.snr + 10*np.log10(self.width/baud)

    def estimate_baud(self, samps, min_strength=4.0, spectrum=None):
        """Fill baud_est from samples of the capture (this signal is channelized first)

        spectrum: np.fft.fft of `_whole(samps)`, when the caller has it (a survey: one for all its signals)"""
        from ...sync.rate import find_baud
        X = fft(_whole(samps)) if spectrum is None else spectrum
        x, Fs = self._baseband(X)
        if len(x) < 512:
            return None
        x = x[:settings.capture.BAUD_SAMPLES]
        # (a channel far wider than the box holds its rate under Fs/2.5: find_baud's pass above it is skipped)
        hi = Fs/2.5 if Fs >= settings.capture.ONE_PASS*self.width else None
        baud, strength = find_baud(x, Fs, hi=hi)
        self.baud_strength = strength
        self.baud_est = baud if strength >= min_strength else None
        return self.baud_est

    def _baseband(self, X):
        """(samples, rate) of this signal from the spectrum X of a stretch of the capture: `channel`'s rate, passband and
        transition, taken as its bins of X. For measuring on a stretch: its ends wrap into each other"""
        n = len(X)
        D = self.channel().decimation
        m = max(1, int(round(n/D)))
        k0 = int(round(self.mid*n/self.Fs))
        off = np.fft.fftfreq(m)*m # 0..m/2-1, -m/2..-1: the bins around the center, in IFFT order
        f = off*self.Fs/n + (k0*self.Fs/n - self.mid)
        passed = 0.55*self.width # `channel`'s selection: half the amplitude at 0.65 widths, over a 0.2 width transition
        stop = max(min(0.75*self.width, 0.5*m*self.Fs/n), passed + 1e-9)
        w = 0.5*(1 + np.cos(np.pi*np.clip((np.abs(f) - passed)/(stop - passed), 0.0, 1.0)))
        x = ifft(X[(k0 + off).astype(np.int64) % n]*w)*(m/n)
        return x.astype(np.complex64), m*self.Fs/n

    def describe(self):
        bits = [f"{units.format(self.freq, 'Hz', precision=4, prefix='M', sign=True)}", f"{units.format(self.width, 'Hz', precision=1, prefix='k')} wide"]
        if self.snr is not None:
            bits.append(f"snr {self.snr:.1f} dB")
            if self.cn0 is not None:
                bits.append(f"C/N0 {self.cn0:.1f} dB-Hz")
            if self.carrier is not None:
                bits.append(f"{self.carrier:.1f} dBFS")
        if self.baud_est:
            bits.append(f"baud ~{self.baud_est/1e3:.1f} k")
        if self.duty is not None and self.duty < 0.9:
            bits.append(f"bursty ({self.duty*100:.0f}% on)")
        if not self.resolved:
            bits.append("unresolved")
        if self.clipped:
            bits.append("cut by band edge")
        if self.line:
            bits.append("a line (a tone, an unmodulated carrier or a spur): not a signal to process")
        if self.holds:
            bits.append(f"holds {self.holds} other signal{'s' if self.holds > 1 else ''}")
        if self.over is not None:
            bits.append(f"on the {units.format(self.over.width, 'Hz', precision=0, prefix='k')} signal at {units.format(self.over.freq, 'Hz', precision=4, prefix='M', sign=True)}")
        return ", ".join(bits)

    def __repr__(self):
        snr = "" if self.snr is None else f", snr {self.snr:.1f} dB"
        return f"<Signal {units.format(self.mid, 'Hz', precision=4, prefix='M', sign=True)}, {units.format(self.width, 'Hz', precision=1, prefix='k')} wide{snr}>"

class Burst(Signal):
    """A Signal on part of the time

    bursts: [(t0, t1)] in seconds, in what was looked at, duty (the fraction on), last (the latest burst), period (the median
    start to start [s], None under 3 bursts)"""

    @classmethod
    def of(cls, sig):
        """sig as a Burst (the same object, its class changed)"""
        sig.__class__ = cls
        return sig

    @property
    def last(self):
        return self.bursts[-1] if self.bursts else None

    @property
    def period(self):
        if not self.bursts or len(self.bursts) < 3:
            return None
        return float(np.median(np.diff([b[0] for b in self.bursts])))

    def __repr__(self):
        snr = "" if self.snr is None else f", snr {self.snr:.1f} dB"
        duty = "" if self.duty is None else f", {self.duty*100:.0f}% on"
        return f"<Burst {units.format(self.mid, 'Hz', precision=4, prefix='M', sign=True)}, {units.format(self.width, 'Hz', precision=1, prefix='k')} wide{snr}{duty}>"

class Survey(list):
    """The signals found in a capture (a list of Signal, by frequency), and the spectrum they came from

    Fs, cf: the capture's rates. nfft, K, bin_hz: the spectrum's size, averages and resolution
    freq, db: the spectrum [Hz from the center, dB], floor: its noise floor [dB]
    head: the samples the survey looked at (a Device can't rewind: feed these first)
    lines: the lines seen (Signal.line: a tone, an unmodulated carrier, a spur), by frequency: not among the signals
    """
    def __init__(self, signals=(), Fs=1.0, cf=0.0, nfft=0, K=0, freq=None, db=None, floor=0.0, head=None):
        super().__init__(signals)
        self.Fs, self.cf, self.nfft, self.K = Fs, cf, nfft, K
        self.bin_hz = Fs/nfft if nfft else 0.0
        self.freq, self.db, self.floor, self.head = freq, db, floor, head
        self.lines = []      # [Signal]: the lines seen, not signals
        self.lost = []       # [(Signal, surveys since seen)]: what `match` remembers of signals that went missing
        self.next_id = None  # The id `match` gives the next new signal (ids are never reused)

    def pick(self, near=None, freq=None, index=None, strongest=False):
        """One signal. near: closest to this offset from the capture's center [Hz], freq: closest to this absolute
        frequency [Hz], index: by position, strongest: highest in-band SNR, not total power, which a wide pedestal under the
        carriers would win (also the default for one argument less)"""
        if not len(self):
            raise ValueError(_s.no_signals_to_pick_from())
        if index is not None:
            return self[index]
        if freq is not None:
            return min(self, key=lambda s: abs(s.freq - freq))
        if near is not None:
            return min(self, key=lambda s: abs(s.mid - near))
        return max(self, key=lambda s: s.snr if s.snr is not None else s.height)

    def match(self, previous, near=0.5, ratio=(0.75, 4/3), hold=8):
        """Carry signal ids over from the survey before this one of the same band (frame to frame): ids are a signal's
        own, stable however others come and go.

        A signal is the earlier one whose center is within `near` of its width and whose width is within `ratio` of its own
        (the closest such); each earlier signal is matched once. One that went missing (not found for a survey or a few:
        too weak for a moment) is remembered for `hold` surveys and gets its id back when it returns. A new signal gets an
        id never used before in the chain of surveys, so a signal appearing never renumbers the others. Sets Signal.id in
        place (and `lost`, `next_id` for the next match) and returns self"""
        known = [(p, 0) for p in previous if p.id is not None] + list(getattr(previous, "lost", []))
        nxt = getattr(previous, "next_id", None)
        if nxt is None:
            nxt = max((p.id for p, _ in known), default=-1) + 1
        taken = set()
        order = sorted(self, key=lambda s: -s.snr if s.snr is not None else -s.height) # Strongest choose first
        cand = [[] for _ in order]
        if known and order: # (the pairs near enough and of about the width, at once)
            pf = np.array([p.freq for p, _ in known], float)
            pw = np.array([p.width for p, _ in known], float)
            sf = np.array([s.freq for s in order], float)[:, None]
            sw = np.array([s.width for s in order], float)[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                r = sw/pw[None, :]
            ok = (np.abs(pf[None, :] - sf) <= near*sw) & (ratio[0] <= r) & (r <= ratio[1])
            cand = [np.flatnonzero(row).tolist() for row in ok]
        for s, cs in zip(order, cand):
            best = None
            for j in cs:
                p, age = known[j]
                if p.id in taken:
                    continue
                d = abs(p.freq - s.freq)
                if best is None or (age, d) < best[0]:
                    best = ((age, d), p) # (one seen in the last survey before one remembered)
            if best is None:
                s.id, nxt = nxt, nxt + 1
            else:
                s.id = best[1].id
                taken.add(s.id)
        self.lost = [(p, age + 1) for p, age in known if p.id not in taken and age + 1 <= hold]
        self.next_id = nxt
        return self

    def plot(self, ax=None, chosen=None):
        """Draw the spectrum with every signal shaded and numbered. Returns the axes"""
        from ...viz.plots.survey import survey as _plot
        return _plot(ax, self, chosen)

    def choose(self):
        """Show the survey and wait for a click (or a number key) on the signal to process. Returns the Signal

        Without an interactive backend (CI, a script run headless) it can't ask: the strongest signal is taken and said so.
        """
        import matplotlib
        import matplotlib.pyplot as plt
        if not len(self):
            raise ValueError(_s.no_signals_to_choose_from())
        backend = matplotlib.get_backend().lower()
        try:
            from matplotlib.backends import BackendFilter, backend_registry  # pyright: ignore[reportPrivateImportUsage]
            headless = backend in backend_registry.list_builtin(BackendFilter.NON_INTERACTIVE)
        except ImportError: # Matplotlib before 3.9
            headless = backend in matplotlib.rcsetup.non_interactive_bk
        if headless:
            sig = self.pick(strongest=True)
            print(_s.no_interactive_backend_taking_the_strongest(backend=backend, sig_describe=sig.describe()))
            return sig
        fig, ax = plt.subplots(layout="constrained")
        self.plot(ax)
        ax.set_title("Click a signal (or press its number) to process it")
        picked = []
        def hit(sel):
            picked.append(sel)
            self.plot(ax, sel)
            fig.canvas.draw_idle()
        def on_click(ev):
            if ev.inaxes is ax and ev.xdata is not None:
                x = ev.xdata*1e6 - self.cf # The axis is MHz, absolute
                inside = [s for s in self if s.lo <= x <= s.hi]
                hit(min(inside or self, key=lambda s: abs(s.mid - x)))
        def on_key(ev):
            if ev.key and ev.key.isdigit() and int(ev.key) < len(self):
                hit(self[int(ev.key)])
        fig.canvas.mpl_connect("button_press_event", on_click)
        fig.canvas.mpl_connect("key_press_event", on_key)
        plt.show(block=False)
        while not picked and plt.fignum_exists(fig.number):
            plt.pause(0.05)
        if not picked:
            raise RuntimeError(_s.the_survey_was_closed_without_choosing())
        plt.pause(0.3) # Show the choice
        plt.close(fig)
        return picked[0]

    def __repr__(self):
        return f"<Survey {len(self)} signals, {units.format(self.Fs, 'S/s')} at {units.format(self.cf, 'Hz')}, {self.bin_hz:.0f} Hz bins>"
