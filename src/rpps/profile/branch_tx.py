"""A profile's transmit side that ends in branches: every frame's branches encoded, placed in the frame, the trunk inverted

    tx = rp.profile.load("p25/tsdu").tx()
    out = tx({"nid": nid_bits, "tsbk": blocks}, rate=9600)          one frame: {branch: its bits}
    out = tx([frame0, frame1], fields=[fields0, fields1])          or several, their fields one each (a dict: all of them)
    out = tx(flush=True)                                           the end: what is held goes out, padded

A frame is {branch: bits}: what each branch's first transmit step takes (a link header's payload), through the branch's
steps inverted. `fields` is {step id: {field: value}}: a header's fields as sent, and what the receiver's sync steps
would say of the frame ({"fs": {"word": "bs_data"}}). The branch step's `select` rules, read over them, say which
branches a frame has (a branch given bits that isn't one is refused); its `take` ranges, fixed or signalled, where each
branch's items go. The controls drive the steps as their headers' fields do on receive, each frame's from its start, in
the trunk and in the branches; a sync step's entry, which has no transmit side, drives its steps with {"frame": k}.

A frame's bits are encoded as they are given, and a branch's items fill its frames in order: a frame goes out once
every branch of it has enough, so a code that spans frames, or payloads that don't come to whole frames, leave the last
ones waiting for more (or for the end). A selected branch given no bits sends what its headers make of none (a
signalling field).

What the receiver doesn't say, the branch step's `"tx"` does:

    "tx": {"frame": items of a frame, a number or {"calc": over the fields}, where the receiver's frames have no fixed
                    `frame` (without it a frame ends where its ranges do, an open one after the bits it was given)
           "fill": [{"range": [a, b], "sequence": name | "word": "0xF628", "bits": 16, "if": expression over the
                     fields}, ...]    items no branch reads: a sync word among them (zeros without an entry)
                   or {"after": branch, "scramble": name, "args": {...}}: from the branch's last item to the frame's end
                     (padding), the scrambler's sequence from its start (zeros, scrambled)
           "plan": a periodic plan (rpps.plan.periodic), its name or its definition: `tx({name: bits}, frames=n)`
                    sends the next n frames of it, the bits those it names
           "combine": "overlay"}  branches without `take` share the frame's items, a later one's non-zero items over an
                    earlier's (each its own cells of OFDM symbols, the pilots in both)
           "receive_only": [branch, ...]}  branches that read again what another sends (DMR's CSBK, among the data
                    bursts' bits): given no bits, writing nothing
"""
import numpy as np

from .. import _config
from ..base.data import Data, _Data
from ..errors import ConfigError
from .runner import Runner
from .branch import TakeRule, signalled, take_spec, take_index, select_rules

_TX_KEYS = {"frame", "fill", "combine", "plan", "receive_only", "comment"}
_FILL_KEYS = {"range", "after", "sequence", "word", "bits", "order", "scramble", "args", "if", "comment"}


class _Fill:
    """One entry of "tx" "fill": where (range, or after a branch), when, and items(n) it puts there"""
    __slots__ = ("range", "after", "when", "items")


class _Chain:
    """One branch's transmit runner, its stream, and the items it gave that no frame has taken yet"""
    def __init__(self, runner, steps):
        self.runner, self.steps = runner, steps
        self.stream = None
        self.pos = 0       # input items given
        self.held = None   # np array of output items
        self.given = 0     # output items so far
        self.like = None   # a block of its output (the form of the frames)
        self.read = 0      # frames it was in


class BranchTxRunner:
    """trunk: the runner of the trunk's steps inverted (None: none); chains: {name: _Chain} in receive order"""

    def __init__(self, trunk, chains, name, spec, step_id, entries, steps):
        self.trunk, self.chains, self.name = trunk, chains, name
        self.step_id, self.entries = step_id, entries
        self._trunk_ids = {st.id for st in steps}
        self._steps = {st.id: st for st in steps}
        self._steps.update({st.id: st for c in chains.values() for st in c.steps})
        self.frame = None if spec.get("frame") is None else int(spec["frame"])
        tx = dict(spec.get("tx") or {})
        if set(tx) - _TX_KEYS:
            raise ConfigError(f"{name}: the branch step's \"tx\" takes {sorted(_TX_KEYS)}, not {sorted(set(tx) - _TX_KEYS)}")
        self.length, self.combine = tx.get("frame"), tx.get("combine")
        if self.combine not in (None, "overlay"):
            raise ConfigError(f"{name}: \"tx\" \"combine\" is \"overlay\", not {self.combine!r}")
        self.fill = [self._fill(f) for f in tx.get("fill", ())]
        self.plan = None
        if tx.get("plan") is not None:
            self.use(tx["plan"])
        self.receive_only = set(tx.get("receive_only", ()))
        if bad := sorted(self.receive_only - set(chains)):
            raise ConfigError(f"{name}: \"tx\" \"receive_only\" names no branch {bad}")
        self.take, self.rules = {}, {}
        for b, t in (spec.get("take") or {}).items():
            if b not in chains:
                continue
            if signalled(t):
                self.take[b] = TakeRule(t, f"{name}: take of {b!r}")
            else:
                self.take[b] = take_spec(t, f"{name}: take of {b!r}")
        for b, first in (spec.get("select") or {}).items():
            if b in chains:
                self.rules[b] = select_rules(first)
        self.frames = 0      # frames sent
        self.items = 0       # items given to the trunk
        self._open = []      # frames encoded and waiting for their items: (k, active branches, fields, items each gave)
        self._encoded = 0
        self._history = {}   # {frame: its fields}, as far back as a rule with "delay" can still ask
        self._started, self._latched = set(), set()
        self.stream = None   # the trunk's
        self.rate = None     # items a second of a frame
        self._like = None    # the last block given to the trunk, and the rate that came out of it
        self._Fs = None

    def __repr__(self):
        return f"<BranchTxRunner {self.name}: " + ", ".join(f"{k}: {c.runner!r}" for k, c in self.chains.items()) + \
            f" | {self.trunk!r}>"

    def use(self, plan):
        """Take frames from `plan`: a periodic plan (rpps.plan.PeriodicPlan), its name, or its definition"""
        from .. import plan as _plan
        if isinstance(plan, str):
            plan = _plan.load(plan)
        elif isinstance(plan, dict):
            plan = _plan.init(f"{self.name} tx plan", {"base": "periodic", **plan})
        if not isinstance(plan, _plan.PeriodicPlan):
            raise ConfigError(f"{self.name}: a branch transmitter takes a periodic plan, not {plan!r}")
        if bad := sorted(set(plan.branches) - set(self.chains)):
            raise ConfigError(f"{self.name}: the plan names branches {bad}, not of {list(self.chains)}")
        self.plan = plan

    def _planned(self, data, count, fields):
        """The `count` frames of the plan from where the transmitter is: [{branch: bits}], their fields"""
        if self.plan is None:
            raise ConfigError(f"{self.name}: frames= counts the frames of a plan (\"tx\": {{\"plan\"}}, or tx(plan=))")
        data = dict(data or {})
        if bad := sorted(set(data) - set(self.plan.data)):
            raise ValueError(f"{self.name}: the plan takes {list(self.plan.data)}, not {bad}")
        frames, each = [], []
        for k in range(self._encoded, self._encoded + int(count)):
            e = self.plan.entry(k)
            if missing := sorted({n for n in e.branches.values() if n is not None and n not in data}):
                raise ValueError(f"{self.name}: frame {k} carries {missing}: give them by name")
            frames.append({b: None if n is None else data[n] for b, n in e.branches.items()})
            given = dict(fields or {})
            each.append({s: {**e.fields.get(s, {}), **given.get(s, {})} for s in {*e.fields, *given}})
        return frames, each

    @property
    def ops(self):
        return [op for c in self.chains.values() for op in c.runner.ops] + \
            (list(self.trunk.ops) if self.trunk is not None else [])

    def __iter__(self):
        return iter(self.ops)

    # ---- one call

    def __call__(self, data=None, fields=None, rate=None, flush=False, frames=None):
        """frames: send that many frames of the plan, `data` then {name: bits} of what it carries"""
        if rate is not None:
            self.rate = float(rate)
        if frames is not None:
            data, fields = self._planned(data, frames, fields)
        if data is not None:
            frames = [data] if isinstance(data, dict) else list(data)
            each = list(fields) if isinstance(fields, (list, tuple)) else [fields]*len(frames)
            if len(each) != len(frames):
                raise ValueError(f"{self.name}: {len(frames)} frames, fields for {len(each)}")
            for blocks, f in zip(frames, each):
                if not isinstance(blocks, dict) or set(blocks) - set(self.chains):
                    raise ValueError(f"{self.name}: a frame is {{branch: bits}} of the branches {list(self.chains)}")
                f = dict(f or {})
                if bad := sorted(k for k in f if k not in self._steps and k != self.step_id):
                    raise ValueError(f"{self.name}: fields are {{step id: {{field: value}}}}: no step {bad}")
                self._encode(blocks, f)
        elif fields is not None:
            raise ValueError(f"{self.name}: fields go with their frames' data ({{}} for a frame of headers alone)")
        if flush: # What each branch's codes still hold
            for c in self.chains.values():
                if c.stream is not None:
                    self._feed(c, np.zeros(0, bool), True)
        out = []
        while self._open:
            frame = self._assemble(flush)
            if frame is None:
                break
            out.append(frame)
        return self._send(out, flush)

    def flush(self):
        """What is held, ending the stream"""
        return self(flush=True)

    # ---- a frame's branches

    def _fields_of(self, sid, fields):
        """The fields of step `sid` for a frame: what its header holds unless told, the controls entry's defaults, the
        caller's"""
        out = {}
        st = self._steps.get(sid)
        given = fields.get(sid, {})
        if isinstance(given, list): # (several headers a frame: the first speaks for the frame)
            given = given[0] if given else {}
        if st is not None:
            for _, op in st.tx:
                out.update(getattr(op, "values", None) if isinstance(getattr(op, "values", None), dict) else {})
            out.update(st.spec.get("select") or {} if st.category == "link" else {})
        entry = self.entries.get(sid)
        if entry is not None:
            out.update({k: v for k, v in entry.defaults.items() if v is not None})
        out.update(given)
        return out

    def _rule_fields(self, rule, steps, k):
        """The fields a `select` or signalled `take` rule reads for frame k ("delay": those of a frame before)"""
        delay = rule.get("delay", 0)
        if k - delay < 0:
            return {}
        fields = self._history[k - delay]
        out = {}
        for sid in steps:
            out.update(self._fields_of(sid, fields))
        return {"age": 0, **out} if out else {}

    def _holds(self, name, rule, fields, key):
        if not fields:
            return bool(rule.get("missing"))
        try:
            return bool(_config.evaluate(rule[key], {**(rule.get("values") or {}), **fields},
                                         f"{self.name} select {name}"))
        except ConfigError:
            return False

    def _selected(self, name, k):
        out = True
        for j, rule in enumerate(self.rules.get(name, ())):
            fields = self._rule_fields(rule, [rule["step"]], k)
            here = self._holds(name, rule, fields, "when")
            if "start" in rule and (name, j) not in self._started:
                here = here and self._holds(name, rule, fields, "start")
                if here:
                    self._started.add((name, j))
            if rule.get("latch"):
                if here:
                    self._latched.add((name, j))
                here = (name, j) in self._latched
            out = out and here
        return out

    def _encode(self, blocks, fields):
        k = self._encoded
        self._encoded += 1
        self._history[k] = fields
        delays = [r.get("delay", 0) for rules in self.rules.values() for r in rules]
        delays += [t.spec.get("delay", 0) for t in self.take.values() if isinstance(t, TakeRule)]
        oldest = (self._open[0][0] if self._open else k) - max(delays, default=0) # (frames not yet assembled ask too)
        while next(iter(self._history)) < oldest:
            del self._history[next(iter(self._history))]
        active = []
        for name in self.chains:
            if name in self.receive_only:
                if name in blocks:
                    raise ValueError(f"{self.name}: branch {name!r} only receives (\"tx\" \"receive_only\")")
                continue
            if name in self.rules:
                if not self._selected(name, k):
                    if name in blocks:
                        raise ValueError(f"{self.name}: frame {k}: bits for branch {name!r}, which its fields don't select "
                                         f"({[r['when'] for r in self.rules[name]]})")
                    continue
            elif name not in blocks and name not in self.take:
                continue # (a branch that reads whole frames is in those it is given bits for)
            active.append(name)
        gave = {}
        for name in active:
            c = self.chains[name]
            before = c.given
            self._run(name, blocks.get(name), fields, k)
            gave[name] = c.given - before
        self._open.append((k, active, fields, gave))

    def _run(self, name, block, fields, k):
        """Branch `name` on frame k's bits, its controls and its headers' fields applied from where they go in"""
        c = self.chains[name]
        pos = c.pos
        ids = {st.id for st in c.steps}
        for header, entry in self.entries.items():
            if header != self.step_id and ids & set(entry.drive) and (header in fields or header in self._trunk_ids):
                c.runner.inject(entry, {**self._fields_of(header, fields), "frame": k}, pos, (header, k))
        headers = {} # step id -> the fields of its headers, one a header sent
        for st in c.steps:
            op = st.tx[0][1] if st.tx else None
            if st.category == "link" and st.kind == "header" and op is not None:
                given = fields.get(st.id, {})
                headers[st.id] = [{f: v for f, v in {**(st.spec.get("select") or {}), **g}.items() if f in op.values}
                                  for g in (given if isinstance(given, list) else [given])]
        first = c.runner.slots[0].step.id if c.runner.slots else None
        many = headers.get(first, [{}])
        if bad := sorted(s for s, g in headers.items() if s != first and len(g) > 1):
            raise ValueError(f"{self.name}: branch {name!r}: only its first header ({first!r}) is sent several times a "
                             f"frame, not {bad}")
        blocks = block if isinstance(block, list) else [block] + [None]*(len(many) - 1)
        if isinstance(block, list) and len(many) == 1:
            many = many*len(blocks)
        if len(blocks) != len(many):
            raise ValueError(f"{self.name}: branch {name!r}: {len(blocks)} payloads for {len(many)} headers")
        for sid, g in headers.items():
            if sid != first:
                c.runner.drive(sid, {"frame": k, **g[0]}, c.pos, ("tx", sid, k))
        for i, (values, bits) in enumerate(zip(many, blocks)):
            if first in headers:
                c.runner.drive(first, {"frame": k, **values}, c.pos, ("tx", first, k, i))
            self._feed(c, self._bits(bits), False)

    @staticmethod
    def _bits(block):
        if block is None:
            block = np.zeros(0, bool)
        if isinstance(block, _Data):
            block = block.bits() if hasattr(block, "bits") else np.asarray(block.data)
        elif isinstance(block, (bytes, bytearray)):
            block = np.unpackbits(np.frombuffer(bytes(block), np.uint8))
        return np.asarray(block).astype(bool).reshape(-1)

    def _feed(self, c, bits, flush):
        d = Data(bits, Fs=1.0, sps=1, stream=c.stream, flush=flush)
        c.stream = d.stream
        c.pos += len(bits)
        out = c.runner(d)
        y = np.asarray(out.data)
        if len(y):
            c.like = out
            c.given += len(y)
            c.held = y if c.held is None else np.concatenate((c.held, y))

    # ---- the frame

    def _assemble(self, ending):
        """The oldest frame's items once every branch of it has enough (ending: padded), else None"""
        k, active, fields, gave = self._open[0]
        length = self._length(fields, active)
        parts, short = {}, False
        for name in active:
            c = self.chains[name]
            have = 0 if c.held is None else len(c.held)
            t = self.take.get(name)
            if t is None:
                idx = np.arange(gave[name] if length is None else length)
            elif isinstance(t, TakeRule):
                if length is None:
                    raise ConfigError(f"{self.name}: a signalled take needs the frame's length: \"tx\": {{\"frame\": ...}}")
                values = {}
                for sid in t.steps:
                    values.update(self._rule_fields({**t.spec, "step": sid}, [sid], k))
                idx, why = t.index(values, length, c.read)
                if idx is None:
                    raise ValueError(f"{self.name}: frame {k}: branch {name!r}: {why}")
            else:
                ranges, unit, every = t
                if every is not None and length is None:
                    raise ConfigError(f"{self.name}: branch {name!r}: a take with \"every\" needs the frame's length")
                if length is not None:
                    idx = take_index(ranges, unit, length, every)
                    if idx is None:
                        raise ValueError(f"{self.name}: frame {k} of {length} items is short of branch {name!r}'s ranges")
                else: # An open frame: its open range takes what the branch was given
                    fixed = sum(e - a for a, e in ranges if e is not None)
                    opens = [a for a, e in ranges if e is None]
                    if opens:
                        n = max((gave[name]//unit)*unit, fixed)
                        idx = take_index(ranges, 1, opens[0] + n - fixed) if len(opens) == 1 else None
                        if idx is None:
                            raise ConfigError(f"{self.name}: branch {name!r}: one open range a branch, or \"tx\" \"frame\"")
                    else:
                        idx = take_index(ranges, unit, max(e for _, e in ranges))
            short |= have < len(idx)
            parts[name] = idx
        if short and not ending:
            return None
        if length is None:
            ends = [int(i.max()) + 1 for i in parts.values() if len(i)]
            ends += [f.range[1] for f in self.fill if f.range is not None]
            length = max(ends, default=0)
        like = next((self.chains[n].like for n in active if self.chains[n].like is not None),
                    next((c.like for c in self.chains.values() if c.like is not None), None))
        if like is None: # (nothing has come out of any branch to say what a frame is made of)
            return None
        whole = [n for n in active if n not in self.take]
        if len(whole) > 1 and self.combine is None:
            raise ConfigError(f"{self.name}: frame {k}: branches {whole} each give whole frames: \"tx\" \"combine\": "
                              f"\"overlay\" lays one over another")
        frame = np.zeros((length,) + np.asarray(like.data).shape[1:], np.asarray(like.data).dtype)
        for f in self.fill:
            if f.when is not None and not self._fill_holds(f.when, fields):
                continue
            if f.range is not None:
                a, b = f.range
            else: # padding: after what the branch placed, none of it when the frame doesn't have the branch
                idx = parts.get(f.after)
                if idx is None or not len(idx):
                    continue
                a, b = int(idx.max()) + 1, length
            b = min(b, length)
            if a < b:
                frame[a:b] = self._filled(f.items(b - a), frame.dtype)
        for name, idx in parts.items():
            c = self.chains[name]
            n = len(idx)
            got = c.held[:n] if c.held is not None else frame[:0]
            if len(got):
                if name in whole and self.combine == "overlay":
                    used = got != 0
                    frame[idx[:len(got)][used]] = got[used]
                else:
                    frame[idx[:len(got)]] = got
            c.held = None if c.held is None else c.held[len(got):]
            c.read += 1
        self._open.pop(0)
        self.frames += 1
        return like, frame, fields

    def _length(self, fields, active):
        if self.frame is not None:
            return self.frame
        if self.length is None:
            return None
        if not isinstance(self.length, dict):
            return int(self.length)
        scope = {}
        for sid in self._steps:
            scope.update(self._fields_of(sid, fields))
        return int(_config.evaluate(self.length["calc"], scope, f"{self.name} tx frame"))

    # ---- fill

    def _fill(self, spec):
        where = f"{self.name}: \"tx\" \"fill\""
        given = [k for k in ("sequence", "word", "scramble") if isinstance(spec, dict) and k in spec]
        if not isinstance(spec, dict) or set(spec) - _FILL_KEYS or ("range" in spec) == ("after" in spec) or len(given) != 1:
            raise ConfigError(f"{where}: {{\"range\": [a, b] or \"after\": branch, one of \"sequence\", \"word\" "
                              f"(with \"bits\") and \"scramble\", \"if\"}}, not {spec!r}")
        out = _Fill()
        out.when, out.after = spec.get("if"), spec.get("after")
        out.range = None if "range" not in spec else tuple(int(v) for v in spec["range"])
        if out.after is not None and out.after not in self.chains:
            raise ConfigError(f"{where}: \"after\" names a branch of {list(self.chains)}, not {out.after!r}")
        if "scramble" in spec:
            from .. import code
            ref, args = spec["scramble"], spec.get("args") or {}
            def items(n):
                op = code.scram.load(ref, **args) # (from its start each time)
                return np.asarray((Data(np.zeros(n, bool), flush=True) * op).data).astype(bool)
            out.items = items
            return out
        if "sequence" in spec:
            from .. import sequence
            s = sequence.load(spec["sequence"], **(spec.get("args") or {}))
            held = np.asarray(s.bits if hasattr(s, "bits") else s.symbols)
        else:
            from ..sequence.word import word_bits
            held = np.asarray(word_bits(spec["word"], spec["bits"], spec.get("order", "msb")))
        if out.range is not None and len(held) != out.range[1] - out.range[0]:
            raise ConfigError(f"{where}: range {list(out.range)} holds {out.range[1] - out.range[0]} items, its word "
                              f"{len(held)}")
        def items(n):
            if n > len(held):
                raise ConfigError(f"{where}: {n} items to fill from {len(held)}")
            return held[:n]
        out.items = items
        return out

    def _fill_holds(self, when, fields):
        scope = {}
        for sid in fields:
            scope.update(self._fields_of(sid, fields))
        try:
            return bool(_config.evaluate(when, scope, f"{self.name} tx fill"))
        except ConfigError:
            return False

    def _filled(self, items, kind):
        if kind.kind == "c" and items.dtype.kind != "c":
            raise ConfigError(f"{self.name}: \"tx\" \"fill\": the frame holds symbols: fill them from a sequence with symbols")
        return items.astype(kind)

    # ---- the trunk

    def _send(self, frames, flush):
        """The frames built, through the trunk"""
        out = []
        for i, (like, x, fields) in enumerate(frames):
            k = self.frames - len(frames) + i
            last = flush and i == len(frames) - 1
            if self.rate is None:
                raise ValueError(f"{self.name}: rate= the items a second of a frame (the trunk's first transmit step's input)")
            if self.trunk is not None:
                for header, entry in self.entries.items():
                    if header in fields or header in self._trunk_ids:
                        self.trunk.inject(entry, {**self._fields_of(header, fields), "frame": k}, self.items, (header, k),
                                          lead=True)
            out.append(self._through(like, x, last))
        if flush and not frames and self.stream is not None:
            out.append(self._through(self._like, self._like.data[:0], True))
        if not out:
            return Data(np.zeros(0, np.complex64), Fs=self._Fs or self.rate or 1.0)
        if len(out) == 1:
            return out[0]
        return Runner._join(out)

    def _through(self, like, x, flush):
        """Items of whole frames through the trunk, `like` a branch's block saying their form"""
        self._like = like
        d = Data(np.zeros(0, bool), Fs=self.rate, sps=1, stream=self.stream, flush=flush)
        self.stream = d.stream
        meta = d.meta
        meta.pos = self.items
        d = type(like)(x, like.CAT, like.DT, dict(d.ctx), meta, like.REP)
        self.items += len(x)
        out = self.trunk(d) if self.trunk is not None else d
        self._Fs = out.meta.Fs
        return out
