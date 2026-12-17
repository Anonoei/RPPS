"""A selected signal's samples to a profile's messages, block by block: for a program that shows what a signal carries

    dec = rp.profile.Decoder("adsb/mode_s", Fs=20e6, offset=-3.2e6, cf=1093.2e6)
    for start, x, t in blocks:                       # the analyzer's blocks: its own sample index, the block's time
        for m in dec.feed(x, start=start, time=t):   # rp.profile.Message, placed in the caller's index and time
            print(m.kind, m.crc_ok, m.fields)
    dec.status                                       # {"state": "searching" | "measuring" | "locked" | "lost", "why", ...}

The Decoder brings the signal at `offset` from the samples' center to the profile's rate (rp.profile.info: requires):
a shift and staged decimation (rp.signal.channelize), then a fractional resampler (FractionalPolyphase) to the exact rate;
an FM demodulator between them for a profile that takes an FM channel's audio (AX.25). A profile whose symbol rate the
standard leaves open (DVB-S, CCSDS) takes `baud`, or the Decoder measures it first (rp.sync.Lock.find on the channel, `bw`
wide), holding the samples until it can, and feeds them through once it has.

Blocks need not follow on: `start` is the caller's index of each block's first sample. An overlap is cut off; a gap up to
`fill` seconds is filled with zeros (the profile's loops coast, frames keep their place, the frames in it are lost); a
longer one, or a step back of more than the block, is a seek: the frames the profile holds come out, and its
stream starts over (a measured rate is kept). Work is about proportional to the samples fed (and
the zeros of a filled gap); `status["load"]` is the time a feed took over the time its samples span.

A signal whose spectrum is turned over (a high-side mix, I and Q swapped) takes `inverted_spectrum=True`.

A param that says "from" (rpps.profile.matched) and isn't given takes the choice that matches, the default where none
does. "bw", "cf" and a "baud" given pick at once (the width and carrier only when the Decoder is told them); the
modulation, the roll-off (the pulse's fit among the profile's: rpps.sync.rolloff) and a rate not given are measured
first, as an open rate is. A stream that ends sooner is measured on what there is.

From identification (rpps.analysis.identify.signals): `Decoder.from_demod(q.demod, Fs)`.

One Decoder for one signal; not thread-safe. A retune, a new sample rate or another signal: `reset()` or a new Decoder.
"""
import time as _time

import numpy as np
from pysdrlib import units

from .. import _strings
from ..errors import NoLock
from ..sync import settings as sync_settings
from . import settings
from .catalogue import info as _info
from .catalogue import matched as _matched
from .catalogue import picked as _picked
from .catalogue import rolloffs as _rolloffs
from .catalogue import searched as _searched
from .message import _plain
from .runner import outputs

_s = _strings.of(__name__)

class Decoder:
    """A profile's receiver behind a front end that brings a selected signal to it (see module)

    name: the profile; Fs: the rate of the samples fed; offset: the signal's center from the samples' center [Hz];
    cf: the samples' center frequency [Hz] (for Message.freq, and the params that follow from it: BLE's channel, NR's fc);
    baud: the symbol rate, for a profile that leaves it open; bw: the channel's width when there is no rate to work it out
    from (for measuring one: the selected signal's width); sync: the profile's sync settings; fill: the longest gap filled
    with zeros [s]; kinds: the message kinds wanted (ProfileInfo.kinds), None for all: only the steps they need run
    (Profile.rx), and `status` counts only those; data: called with the data bits (bool) as they come out of the profile
    (one that branches: its last branch's; with a burst step: a call a burst);
    inverted_spectrum: the signal's spectrum is turned over in these samples (they are conjugated first; `offset` stays
    where the signal is in them); gather: seconds of samples the front end collects before the profile runs on them: each
    run of a profile costs however short, so many short blocks (a wideband stream's) cost much less with 0.02 or so, and
    their messages come that much later (a flush gives what is held); params: the profile's params (those `cf` would give, given here, win)
    Raises ValueError when Fs can't hold what the profile needs, ConfigError for a kind it doesn't give.
    """
    WINDOW = 2.0 # A good message within this many messages' worth of samples (min_samples)...
    WINDOW_S = 2.0 # ...or seconds, whichever is longer, is "locked" (a bursty signal: squitters, advertisements)

    def __init__(self, name, Fs, offset=0.0, cf=None, baud=None, bw=None, sync=None, fill=0.05, kinds=None,
                 inverted_spectrum=False, data=None, gather=0.0, **params):
        self.data = data
        self.gather = float(gather)
        self.inverted_spectrum = bool(inverted_spectrum)
        self.name, self.Fs, self.offset, self.cf = name, float(Fs), float(offset), cf
        self.sync, self.fill = sync, float(fill)
        self.kinds = None if kinds is None else frozenset(kinds)
        self._given = dict(params)
        self._baud, self._bw = baud, None if bw is None else float(bw)
        # The params measurements pick ("from"), but those given. What the Decoder is told picks now; the modulation, the
        # roll-off and a rate not given are measured before the receiver is built (self._pending)
        wanted = {k: what for k, what in _picked(name).items() if k not in params and k not in _searched(name)}
        told = {"baud": baud, "bw": self._bw, "cf": None if cf is None else float(cf) + self.offset}
        if wanted:
            picks = _matched(name, told)
            params.update({k: picks[k] for k in wanted if k in picks})
        self._pending = {k: what for k, what in wanted.items() if what in ("mod", "rolloff") or what == "baud" and baud is None}
        desc = _info(name, baud=baud, **params) # Checks the params and the rate
        self.info = desc
        req = desc.requires
        if cf is not None and req["from_cf"]: # Params the carrier gives, unless given
            from .. import _config
            values = {**{k: v["default"] for k, v in desc.params.items()}, **params, "cf": float(cf) + self.offset}
            for k, e in req["from_cf"].items():
                if k not in params:
                    params[k] = _config.evaluate(e, values, f"profile/{name} from_cf")
            desc = _info(name, baud=baud, **params)
        if self.kinds is not None and not self.kinds <= set(desc.kinds): # (before a rate is measured)
            from ..errors import ConfigError
            raise ConfigError(_s.profile_no_message_kinds_gives(name=name, sorted_kinds_set=sorted(self.kinds - set(desc.kinds)), desc_kinds=desc.kinds))
        self.params, self.req = params, desc.requires
        self.bw = self._bw if self._bw is not None else self.req["bw"]
        if self._bw is None and "baud" in self._pending.values():
            self.bw = self._widest(self.bw)
        if self.bw is not None and self.bw > self.Fs:
            raise ValueError(_s.needs_of_channel_samples_at_hold(name=name, units_format_bw=units.format(self.bw, 'Hz'), units_format_fs=units.format(self.Fs, 'S/s'), units_format_fs_2=units.format(self.Fs, 'Hz')))
        if self.bw is None: # No channel said: what the profile's rate holds, or the samples as they are
            self.bw = min(self.req["Fs"] or self.Fs, self.Fs)
        self._load = None
        self._counts = {"messages": 0, "good": 0, "failed": 0}
        self.reset()

    def _widest(self, bw):
        """The widest channel the choices a measured rate picks among take (and `bw`): what the rate is measured on"""
        for k in (k for k, what in self._pending.items() if what == "baud"):
            for c in self.info.params[k]["choices"]:
                w = _info(self.name, **{**self.params, k: c}).requires["bw"]
                if w is not None and (bw is None or w > bw):
                    bw = w
        return bw

    def front(self, samples):
        """(what the front end makes of the whole of `samples`, its rate [Hz]): the signal at `offset`, at the rate the profile's
        first step takes, without running the profile (rp.profile.trace of a capture that is not there yet). ValueError where
        the rate has to be measured first"""
        from ..base import Data
        if self._front is None:
            raise ValueError(_s.leaves_the_symbol_rate_open_give(name=self.name))
        x = np.asarray(samples)
        if self.inverted_spectrum:
            x = np.conj(x)
        y = Data(x.astype(np.complex64), Fs=self.Fs, sps=1, flush=True) + self._front
        return np.asarray(y.data), self._Fs_req

    @classmethod
    def from_demod(cls, demod, Fs, cf=None, **kwargs):
        """The Decoder for what rpps.analysis.identify says receives a signal (SignalID.demod, or the same read back from
        JSON): {"profile", "params", "offset", "baud", "bw", "inverted_spectrum"}, offset from the center of samples at
        Fs. cf: that center's frequency [Hz]; kwargs: more of the Decoder's own (fill, kinds, sync)"""
        d = dict(demod)
        name, params = d.pop("profile"), d.pop("params", {})
        if unknown := sorted(set(d) - {"offset", "baud", "bw", "inverted_spectrum"}):
            raise ValueError(_s.demod_unknown_keys(unknown=unknown))
        return cls(name, Fs, cf=cf, **d, **kwargs, **params)

    @property
    def _shift(self):
        """Where the signal is in the samples the front end takes: the other side when they are conjugated"""
        return -self.offset if self.inverted_spectrum else self.offset

    # ---- the stream

    def reset(self):
        """Start the profile's stream over (a seek, a pause, a retune): the next block starts a new one. A measured rate
        is kept; the times blocks were given and the last good message are forgotten. Frames the profile holds are
        dropped: `close()` first to have them"""
        self._anchors, self._last_good = [], None
        self._front = self._rx = self._stream = None
        self._gathered = []    # The front end's output the profile has not run on yet
        self._next = None      # The caller's index the next sample should have
        self._seg = None       # The caller's index of the profile stream's first sample
        self._held, self._held_at, self._why = [], None, None
        if self.req["baud"] is not None and not self._pending:
            self._build()

    def _build(self):
        """The front end and the profile's receiver, once the rate is known"""
        from .. import signal
        from ..signal.sample.fractional import FractionalPolyphase
        from ..wave import FMDemod
        from .profile import load
        req = self.req
        Fs_req = req["Fs"]
        bw = self.bw or req["bw"]
        if self.Fs < bw:
            raise ValueError(_s.needs_of_channel_samples_at_hold(name=self.name, units_format_bw=units.format(bw, 'Hz'), units_format_fs=units.format(self.Fs, 'S/s'), units_format_fs_2=units.format(self.Fs, 'Hz')))
        front, Fs_mid, _ = signal.channelize(self._shift, bw, self.Fs,
                                             **({} if Fs_req is None else {"oversample": max(Fs_req/bw, 1.0)}))
        stages = [front]
        if req["input"] == "audio":
            # The channel filtered before the discriminator, which takes whatever else the samples hold as noise
            # (channelize filters only as far as it decimates)
            edge = settings.decoder.AUDIO_TRANSITION*bw
            if 0.5*bw + edge < 0.5*Fs_mid:
                stages.append(signal.filters.low_pass_kaiser(0.5*bw, edge, 50.0, Fs_mid))
            stages.append(FMDemod(gain=1.0)) # The channel's audio (rad/sample: the profile scales it itself)
        if Fs_req is None: # No rate said: the profile takes what the front end gives
            Fs_req = Fs_mid
        elif not np.isclose(Fs_req, Fs_mid, rtol=1e-9):
            stages.append(FractionalPolyphase(Fs_req/Fs_mid))
        from ..base import Pipeline
        self._front = Pipeline(*stages)
        self._Fs_req = Fs_req
        p = load(self.name, sync=self.sync, **self.params)
        self._rx = p.message_rx(self.kinds) if self.data is None else p.rx(kinds=self.kinds)
        self._stream = None
        self._delay = None

    # ---- feeding

    def feed(self, samples, start=None, time=None, flush=False):
        """The messages the samples complete (rp.profile.Message, in the caller's index and time). Each call has a cost
        of its own: blocks of 10 ms or more cost a fraction of what ones of 1 ms do, a sample

        start: the caller's index of samples[0] (None: right after the last block); time: its time [s] (a radio's
        timestamp, the host clock), so messages carry it; flush: the stream ends here (frames held come out)"""
        t_wall = _time.perf_counter()
        x = np.asarray(samples)
        if x.ndim != 1:
            raise ValueError(_s.samples_one_channel_a_1_d())
        if self.inverted_spectrum:
            x = np.conj(x)
        if start is None:
            start = self._next if self._next is not None else 0
        start = int(start)
        msgs = []
        if self._next is not None and start != self._next: # Not where the last block ended
            gap = start - self._next
            if gap < 0 and -gap <= len(x): # An overlap: what was fed already is cut off
                x = x[min(-gap, len(x)):]
                start = self._next
            elif 0 < gap <= self.fill*self.Fs and self._rx is not None:
                x = np.concatenate((np.zeros(gap, np.complex64), x.astype(np.complex64)))
                start = self._next
            else: # A long gap, or a seek back
                msgs = self._restart()
        if time is not None:
            self._anchors = (self._anchors + [(start, float(time))])[-64:]
        if self._seg is None:
            self._seg = start
        self._next = start + len(x)
        if self._rx is None: # The rate, or a param, is not known yet: measure it on what has come
            x = self._measure(x, start, flush)
            if self._rx is None:
                return msgs
            start = self._seg
        msgs += self._run(x, flush)
        span = len(samples)/self.Fs
        if span > 0:
            load = (_time.perf_counter() - t_wall)/span
            self._load = load if self._load is None else 0.8*self._load + 0.2*load
        return msgs

    def close(self):
        """The end of the stream: what the profile holds comes out (a stream still being measured is measured on what
        there is)"""
        x = np.zeros(0, np.complex64)
        if self._rx is None:
            if self._held_at is None:
                return []
            x = self._measure(x, self._next, True)
            if self._rx is None:
                return []
        return self._run(x, True)

    def _restart(self):
        """The profile's stream over, at a long gap or a seek: the frames it holds come out first (returned)"""
        out = self._run(np.zeros(0, np.complex64), True) if self._rx is not None else []
        keep = not self._pending and (self._rx is not None or self.req["baud"] is not None)
        self._front = self._rx = self._stream = None
        self._gathered = []
        self._next = self._seg = None
        self._held, self._held_at = [], None
        self._anchors, self._last_good = [], None
        if keep:
            self._build()
        return out

    def _run(self, x, flush):
        from ..base import Data
        sps = {**{k: v["default"] for k, v in self.info.params.items()}, **self.params}.get("sps") or self.req.get("sps")
        if self.req["Fs"] is None: # (no rate said: what the samples hold a symbol, whatever the rate comes to)
            sps_in = self.Fs/self.req["baud"] if self.req["baud"] else 0.0
        else:
            sps_in = sps*self.Fs/self._Fs_req if sps else 0.0 # (the stages scale it with the rate)
        d = Data(x.astype(np.complex64), Fs=self.Fs, sps=sps_in, cf=(self.cf + self.offset) if self.cf is not None else 0.0,
                 stream=self._stream, flush=flush)
        self._stream = d.stream
        y = d + self._front
        if self._delay is None and len(y):
            self._delay = y.meta.delay
        if self.gather:
            y = self._collect(y, flush)
            if y is None:
                return []
        got = self._rx(y)
        if self.data is not None:
            self._give(got)
        out = []
        for m in self._rx.take_messages():
            out.append(self._place(m))
        return out

    def _collect(self, y, flush):
        """The front end's output, held until there is `gather` seconds of it or the stream ends: one block of them all,
        or None"""
        if len(y):
            self._gathered.append(y)
        if not flush and sum(len(a) for a in self._gathered) < self.gather*self._Fs_req:
            return None
        if len(self._gathered) > 1:
            first = self._gathered[0]
            y = first.derive(np.concatenate([np.asarray(a.data) for a in self._gathered]), first.CAT, first.DT)
        elif self._gathered:
            y = self._gathered[0]
        y.flush = flush
        self._gathered = []
        return y

    def _give(self, got):
        """The runner's output to `data`, as hard bits"""
        for o in outputs(got):
            x = np.asarray(o.data)
            if len(x):
                self.data(x < 0 if x.dtype.kind == "f" else x.astype(bool))

    def _place(self, m):
        """A message from the profile's stream (its rate, from its start) in the caller's index and time"""
        here = lambda k: self._seg + (k/self._Fs_req - (self._delay or 0.0))*self.Fs
        m = m.placed(here(m.sample), self.Fs, start=None if m.start is None else here(m.start))
        anchors = [a for a in self._anchors if a[0] <= m.sample] or self._anchors[:1]
        if anchors:
            s0, t0 = anchors[-1]
            m.time = t0 + (m.sample - s0)/self.Fs
        else:
            m.time = m.sample/self.Fs
        m.freq = (self.cf + self.offset) if self.cf is not None else None
        self._counts["messages"] += 1
        if m.crc_ok is False:
            self._counts["failed"] += 1
        elif m.crc_ok or m.crc_ok is None:
            self._counts["good"] += 1
            self._last_good = m.sample
        return m

    # ---- a rate, or params a measurement picks

    def _measure(self, x, start, end=False):
        """Hold the channel until Lock.find gives the rate, and the modulation and roll-off that pick params; then build
        the receiver and give back what was held (from its start, which becomes the stream's). end: the stream ends
        here, so what is held is measured as it is; where that locks on nothing, a rate that is known is read with the
        params' defaults (the next stream is measured again)"""
        from .. import signal, sync
        from ..sync.rolloff import fit_rolloff
        if self._held_at is None:
            self._held_at = start
            self._meas, self._Fs_meas, _ = signal.channelize(self._shift, self.bw, self.Fs, oversample=4.0)
            self._meas_stream, self._meas_x = None, []
            self._lock = self._failed = None # (the lock, kept while a roll-off's longer look fills; why the last failed)
        self._held.append(x)
        from ..base import Data
        d = Data(x.astype(np.complex64), Fs=self.Fs, stream=self._meas_stream)
        self._meas_stream = d.stream
        self._meas_x.append(np.asarray((d + self._meas).data))
        need = int(max((self.req["min_samples"] or 0)*self._Fs_meas/self.Fs*4, 16384))
        what = "signal" if self._pending else "symbol rate"
        have = sum(len(a) for a in self._meas_x)
        while self._lock is None: # The oldest window that locks, so that how the stream is cut doesn't say which
            if have < need and not end:
                self._why = f"measuring the {what}: {have} of {need} samples" + (f" ({self._failed})" if self._failed else "")
                return x[:0]
            z = np.concatenate(self._meas_x)
            try:
                # (a rate given needs no search, and then only the modulation's evidence tells a signal from noise)
                rate = None if "baud" in self._pending.values() else self.req["baud"]
                self._lock = sync.Lock.find(z[:need], self._Fs_meas, baud=rate, min_samples=1024,
                                            min_evidence=settings.decoder.EVIDENCE if self._pending else None)
                self._meas_x = [z]
            except NoLock as e:
                self._why = self._failed = e.reason
                if end and have <= need: # (no later window to try)
                    return self._start() if self.req["baud"] is not None else x[:0]
                drop = need//2 # Half a window on
                self._meas_x, have = [z[drop:]], have - drop
                raw = np.concatenate(self._held)
                gone = min(int(drop*self.Fs/self._Fs_meas), len(raw))
                self._held_at += gone
                self._held = [raw[gone:]]
        lk = self._lock
        measured = {"mod": lk.det.mod, "baud": self._baud or lk.det.baud}
        if "rolloff" in self._pending.values():
            long = int(np.ceil((sync_settings.rolloff.FIT_SYMBOLS + 32)*self._Fs_meas/lk.det.baud)) # (and the pulse's reach)
            if have < long and not end:
                self._why = f"measuring the roll-off: {have} of {long} samples"
                return x[:0]
            z = np.concatenate(self._meas_x)[:long]
            measured["rolloff"] = fit_rolloff(z, self._Fs_meas, lk.det.baud, lk.det.mod, _rolloffs([self.name]))
        picks = _matched(self.name, measured)
        self.params = {**self.params, **{k: picks[k] for k in self._pending if k in picks}} # (no match: the default)
        self._pending = {}
        open_rate = _info(self.name, **self.params).requires["baud"] is None
        self.info = _info(self.name, baud=(self._baud or lk.det.baud) if open_rate else self._baud, **self.params)
        self.req = self.info.requires
        if self._bw is None and self.req["bw"] is not None:
            self.bw = self.req["bw"] # (the picked setup's channel)
        self.measured = lk
        return self._start()

    def _start(self):
        """Build the receiver; what was held for measuring, which its stream starts with"""
        self._why = None
        self._build()
        held, at = np.concatenate(self._held), self._held_at
        self._held, self._held_at = [], None
        self._seg = at
        return held

    # ---- what is going on

    @property
    def status(self):
        """{"state": "measuring" (the rate) | "searching" (no good message yet) | "locked" (one lately) | "lost" (none
        lately), "why": the reason when there is one, "baud", "Fs": the profile's rate, "load": a feed's time over its
        samples' time, "messages"/"good"/"failed": counts, "est": the profile's estimates (plain values)}"""
        if self._rx is None:
            state = "measuring"
        elif self._last_good is None:
            state = "searching"
        else:
            window = max(self.WINDOW*(self.req["min_samples"] or 0)*self.Fs/self._Fs_req, self.WINDOW_S*self.Fs)
            state = "locked" if (self._next or 0) - self._last_good <= window else "lost"
        est = {}
        if self._stream is not None:
            est = {k: _plain(v) for k, v in self._stream.est.items() if isinstance(v, dict)}
        return {"state": state, "why": self._why, "baud": self.req["baud"], "Fs": self.req["Fs"], "load": self._load,
                **self._counts, "est": est}

