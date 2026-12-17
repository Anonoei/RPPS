"""A profile around a `{"sync": "burst"}` step: per-burst demodulation (BurstRunner), and burst transmission (BurstTxRunner)

A `{"sync": "find_pattern"}` step (rpps.sync.PatternSearch) cuts the stream the same way, a block per detection (its fields in
`ctx["detection"]` and the messages' "detection"); transmitting, rpps.sync.SearchTx frames each burst with the pattern.

A burst's fields (a plan's tx type's: what it is) drive its own steps as any header's do (`"drive"`), and may load
them too: the entry's `"params"` ({profile parameter: source}) give parameters the profile is loaded with for that
burst's chain (a waveform's id choosing its layout, code and lengths together), over those it was loaded with; those
the fields do not give take their defaults, or a "table" parameter's row. A burst whose fields load nothing is passed
over (`runner.refused`).

The steps before the burst step run on the stream, as any profile's do. The burst step cuts the stream into its bursts
(rpps.sync.Burst), and every burst runs through the steps after it in a runner of its own, built for it: whatever a stage,
a decoder, a marker or a header holds starts over on every burst (each burst is a stream of its own: a packet acquired
fresh), and the controls whose header comes after the burst step drive that burst's steps only.

A call gives a list, one output per burst that ended in the block (Blocks flattens it: `for pdu in src(n) + p.rx()`).

Transmitting is the mirror: every burst through a runner of its own of the steps after the burst step, the bursts placed
on one stream (rpps.sync.BurstTx: gaps, start times, ramps, a carrier each), the steps before it on that stream.

The rest of the burst code: rpps.sync.burst, rpps.sync.plan (the stages), rpps.analysis.burst (bursts demodulated blind;
plans learned and checked: its docstring maps it all).
"""
import logging

from .. import events
from .runner import Reporting
from . import settings
from ..errors import ConfigError
from .. import _strings
_s = _strings.of(__name__)

_log = logging.getLogger("rpps.profile")


class BurstRunner(Reporting):
    """pre: the runner of the steps before the burst step (None when there are none), burst: the rpps.sync.Burst,
    make_post(params=None): a new runner of the steps after it (of the profile loaded with a burst's own `params`).
    `last` is the runner of the last burst (its controls, reports)"""
    kinds = None # The message kinds handed out (Profile.rx(kinds=...)), None: all

    def __init__(self, pre, burst, make_post, name, entry=None):
        self.pre, self.burst, self.make_post, self.name = pre, burst, make_post, name
        self.entry = entry # The controls entry of the burst step: its fields per burst (rpps.sync.Bursts) drive the burst's steps
        self._start()

    def _start(self):
        self.last = None
        self.bursts = 0
        self.refused = 0 # Bursts passed over: no chain could be loaded with their fields (controls "params")
        self._msgs, self._input, self._said = [], (1.0, 0.0, None), ()

    def reset(self):
        """Ready for a new stream (Runner.reset); each burst's runner is made anew as ever"""
        if self.pre is not None:
            self.pre.reset()
        self._start()
        return self

    @property
    def ops(self):
        """[(how, operator)] of every step: those on the stream, the burst step, those of a burst (a runner built to show them)"""
        from .steps import STAGE
        return (list(self.pre.ops) if self.pre is not None else []) + [(STAGE, self.burst)] + list(self.make_post().ops)

    def __iter__(self):
        return iter(self.ops)

    def __repr__(self):
        return f"<BurstRunner {self.name}: {self.pre!r} | {self.burst} | per burst>"

    def _call(self, data, fields=None):
        if fields is not None:
            raise ConfigError(_s.fields_are_for_transmitting(name=self.name))
        self._input = (data.meta.Fs or 1.0, data.meta.cf, data.meta.stream.t0)
        self._delay0 = data.meta.delay or 0.0
        if self.pre is not None:
            data = self.pre(data)
        out = []
        key = getattr(self.burst, "FIELDS", "burst") # A block's ctx and its messages' field: "burst", a search's "detection"
        for b in data + self.burst:
            r = self.run_burst(b, key)
            if r is not None:
                out.append(self._take(r, b, data, key))
        return out

    def run_burst(self, b, key):
        """One burst through the steps after the burst step: (output, messages, where its preamble was, the runner), or None
        for a burst no chain could be loaded for"""
        fields = b.ctx.get(key)
        driven = fields and self.entry is not None and self.entry.on in ("both", "rx")
        try:
            run = self.make_post(self.entry.load_values(fields) if driven and self.entry.params else None)
        except (ConfigError, ValueError) as e: # (fields the profile cannot be loaded with: the burst passed over)
            if not self.refused:
                _log.warning(_s.a_burst_passed_over(name=self.name, error=e))
            self.refused += 1
            return None
        run._delay0 = getattr(self, "_delay0", 0.0) # (a burst carries the delay of the steps before the cut: they are in its messages' positions)
        if driven:
            run.inject(self.entry, fields, b.meta.pos, ("burst", b.meta.pos))
        events.report("burst", "cut", step=self.name, sample=int(b.meta.pos))
        out = run(b)
        start = self._preamble_at(run, b) if fields and hasattr(self.burst, "feedback") else None
        msgs = run.take_messages() # (a burst's positions are absolute in the burst step's input)
        if fields:
            for m in msgs: # Where the burst was: its carrier, and its place in a plan
                m.fields.setdefault(key, dict(fields))
        return out, msgs, start, run

    def _take(self, r, b, data, key):
        """What one burst gave, kept by the runner: its output (given back), its messages and preamble position"""
        out, msgs, start, run = r
        if start is not None:
            self.burst.feedback(data.meta, b.ctx, start)
        self._msgs += msgs
        del self._msgs[:-settings.runner.MESSAGES] # (never taken: the newest are kept)
        release = getattr(self.last, "release", None) # (the runner before is kept as `last` until the next is made)
        if release is not None:
            release(self.last)
        self.last = run
        self.bursts += 1
        return out

    @staticmethod
    def _preamble_at(run, b):
        """Where the burst's frame sync found its preamble [s from the capture's first sample], or None"""
        from ..sync import FrameSync
        from ..base.control import of
        log = of(run._stream).log if run._stream is not None else []
        for e in log:
            slots = run.step_slots.get(e["step"], [])
            op = run.slots[slots[0]].op if slots else None
            if isinstance(op, FrameSync) and "frame" in e["fields"]:
                pos = run.back(e["at"], slots[0], 0) # (the burst's input: samples of its carrier's stream)
                delay = run._stream.est.get(op.name, {}).get("delay", b.meta.delay) # (all the delay before the frame sync)
                return pos/b.meta.Fs - delay
        return None

    def _new_messages(self):
        """The frames decoded since the last call, every burst's, placed in the stream given"""
        Fs, cf, t0 = self._input
        out = list(self.pre.take_messages()) if self.pre is not None else []
        for m in self._msgs:
            back = self.pre.to_input if self.pre is not None else (lambda k: k)
            out.append(m.placed(back(m.sample), Fs, cf, t0, start=None if m.start is None else back(m.start)))
        self._msgs = []
        return sorted((m for m in out if self.kinds is None or m.kind in self.kinds), key=lambda m: m.sample)

    def __radd__(self, data):
        """`block + runner`, as a runner goes where a stage does"""
        return self(data)


class ParallelBurstRunner(BurstRunner):
    """A BurstRunner whose bursts run on an executor (rpps.parallel.bursts): the same outputs and messages, in order"""
    def __init__(self, pre, burst, make_post, name, entry, executor, worker):
        super().__init__(pre, burst, make_post, name, entry)
        from ..parallel.executor import make
        self.executor = make(executor.executor, **(executor.kw or {}))
        self.executor.prepare(worker)
        self._serial = hasattr(burst, "feedback") # (told where each preamble was: the detection after it needs that)

    def close(self):
        self.executor.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _call(self, data, fields=None):
        from ..parallel.bursts import frame_of
        if fields is not None:
            raise ConfigError(_s.fields_are_for_transmitting(name=self.name))
        self._input = (data.meta.Fs or 1.0, data.meta.cf, data.meta.stream.t0)
        if self.pre is not None:
            data = self.pre(data)
        key = getattr(self.burst, "FIELDS", "burst")
        out, pending = [], []
        for n, b in enumerate(data + self.burst):
            pending.append((self.executor.submit([frame_of(n, b)]), b))
            if self._serial: # (its preamble goes back to the burst step before the next burst is cut)
                self._finish(pending.pop(), data, key, out)
        for p in pending:
            self._finish(p, data, key, out)
        return out

    def _finish(self, pending, data, key, out):
        fut, b = pending
        r = fut.result()[0]
        if r.refused:
            self.refused += r.refused
        else:
            from ..parallel.bursts import unpack
            out.append(self._take((unpack(r.out, b), r.msgs, r.start, None), b, data, key))

class BurstTxRunner:
    """The transmit side of a profile with a burst step: a call sends one burst

        tx = p.tx()
        out = tx(rp.Data(bits, Fs=1e6, sps=1), fields={"type": 2})       # the samples up to this burst's start
        out = tx(rp.Data(bits2, Fs=1e6, sps=1), at=4e-3, freq=2e6, flush=True)  # the rest: the stream ends

    Each burst runs through a runner of its own of the steps after the burst step (make_post(): built anew, so every
    scrambler, header, marker and pulse starts over, and the burst ends whole: its data is sent as a stream of its own,
    flushed). The burst step's rpps.sync.BurstTx places it on the output stream: `at` [s from the stream's start], else
    `gap_s` after the burst before; `freq` [Hz from the centre], else the step's `hop`. The steps before the burst step
    (pre, None for none) run on that stream. With a plan (rpps.sync.PlanTx) the burst's fields name its window: it goes
    there, at its symbol rate, and its window's fields (its tx type's) drive the burst's steps. A call gives the samples no later burst can reach any more; `flush=True` (or
    `flush()`) gives the rest and ends the stream. A list of blocks is sent burst by burst (fields, at, freq: one each, or
    one for all). `last` is the runner of the last burst, `sent` the BurstTx's record: (start sample, samples, freq)"""

    def __init__(self, make_post, burst_tx, pre, name, entry=None):
        self.make_post, self.burst_tx, self.pre, self.name = make_post, burst_tx, pre, name
        self.entry = entry # The controls entry of the burst step: a plan's fields of the burst's window drive its steps
        self.last = None
        self.bursts = 0
        self.rate = None # (a frame of branches: items a second, as rpps.profile.branch_tx takes it)
        burst_tx.reset()

    @property
    def sent(self):
        return self.burst_tx.sent

    @property
    def ops(self):
        """[(how, operator)] in the order they run: a burst's steps, the burst step's BurstTx, those on the stream"""
        from .steps import STAGE
        return list(self.make_post().ops) + [(STAGE, self.burst_tx)] + (list(self.pre.ops) if self.pre is not None else [])

    def __iter__(self):
        return iter(self.ops)

    def __repr__(self):
        return f"<BurstTxRunner {self.name}: per burst | {self.burst_tx} | {self.pre!r}>"

    def __call__(self, data, fields=None, at=None, freq=None, flush=False, rate=None):
        from ..base.data import DataBlock
        if rate is not None:
            self.rate = float(rate)
        if isinstance(data, (DataBlock, dict)):
            self._send(data, fields, at, freq)
        else:
            data = list(data)
            each = lambda v: list(v) if isinstance(v, (list, tuple)) else [v]*len(data)
            fields, at, freq = each(fields), each(at), each(freq)
            if not len(fields) == len(at) == len(freq) == len(data):
                raise ValueError(_s.one_fields_at_and_freq_a(name=self.name))
            for d, f, a, fr in zip(data, fields, at, freq):
                self._send(d, f, a, fr)
        return self._take(flush)

    def flush(self):
        """The rest of the stream, ending it"""
        return self._take(True)

    def _send(self, data, fields, at, freq):
        from ..base.data import DataBlock
        if isinstance(data, dict): # Steps after the burst step that end in branches: a frame of {branch: bits} a burst
            return self._send_branches(data, fields, at, freq)
        if not isinstance(data, DataBlock):
            raise TypeError(_s.a_burst_is_a_data_block(name=self.name, type_data_name=type(data).__name__))
        d = data.derive(data.data, data.CAT, data.DT, rep=data.REP) # A stream of its own, ended: the burst goes out whole
        d.weights, d.csi = data.weights, data.csi
        from ..base.meta import Meta
        m = data.meta
        w = None
        if at is None and freq is None and hasattr(self.burst_tx, "where"): # A plan places it (rpps.sync.PlanTx), at its rate
            at, freq, w = self.burst_tx.where(fields)
        d.meta = Meta(m.Fs if w is None else w.symbol_rate, m.sps, m.cf, m.delay)
        d.flush = True
        driven = self.entry is not None and self.entry.on in ("both", "tx")
        if driven and self.entry.params:
            given = {**(w.fields(self.burst_tx.plan) if w is not None else {}), **(fields or {})}
            run = self.make_post(self.entry.load_values(given))
        else:
            run = self.make_post()
        if w is not None and self.entry is not None and self.entry.on in ("both", "tx"): # its window's fields drive its steps
            run.inject(self.entry, {**w.fields(self.burst_tx.plan), **(fields or {})}, d.meta.pos, ("burst", self.bursts))
        own = fields
        if w is not None: # (the fields that name the window placed the burst: the rest are the steps')
            own = {k: v for k, v in fields.items() if k not in ("sequence", "superframe", "frame", "slot") or k in self._headers(run)} or None
        out = run(d, fields=own)
        if w is not None: # The plan's burst start is its first symbol's: the samples before it (a pulse's tail) go earlier
            at -= out.meta.delay or 0.0
        self.burst_tx.add(out, at, freq)
        self.last = run
        self.bursts += 1

    @staticmethod
    def _headers(run):
        """The fields a burst's transmit controls take"""
        taken = set()
        for e in getattr(run, "controls", None) or ():
            if getattr(e, "on", None) in ("both", "tx"):
                for targets in (getattr(e, "drive", None) or {}).values():
                    taken |= set(targets.values()) if isinstance(targets, dict) else set()
        return taken

    def _send_branches(self, frame, fields, at, freq):
        if self.rate is None:
            raise ValueError(_s.burst_rate_the_items_a_second_of(name=self.name))
        w = None
        if at is None and freq is None and hasattr(self.burst_tx, "where"):
            at, freq, w = self.burst_tx.where(fields)
        run = self.make_post()
        out = run(frame, fields=fields, rate=self.rate, flush=True)
        if w is not None:
            at -= out.meta.delay or 0.0
        self.burst_tx.add(out, at, freq)
        self.last = run
        self.bursts += 1

    def _take(self, flush):
        out = self.burst_tx.take(flush)
        return self.pre(out) if self.pre is not None else out
