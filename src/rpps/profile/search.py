"""`try`: whole frames read under several hypotheses, the first whose check passes taken

A receiver that does not know a parameter of a frame (a cell's antenna ports, which quarter of a code word a frame holds)
reads the frame once for each guess and keeps the one whose check holds:

    {"code": "try", "id": "pbch", "frame": 240,
     "each": {"ports": [1, 2, 4], "quarter": [0, 1, 2, 3]},      the hypotheses: every combination ...
     "hypotheses": [{"ports": 1, "quarter": 0}, ...],            ... and those listed
     "steps": [{"symbol": "spacetime", "name": {"hyp": "diversity"}},      the chain each is read by (a profile's steps), with
               {"link": "header", "args": {"mask": {"hcalc": "ports*3"}}}]}      its values for {"hyp": name} or {"hcalc": expression}

`frame` items at a time (a partial frame waits). The first hypothesis whose chain emits a frame that checks gives the step's
output, its message (the hypothesis's values in its fields) and what it published, the values besides, for a profile's
`controls`; a frame none passes gives a failed message. A chain reads a frame alone (a stream of its own, flushed), with
the frame's channel estimates (`csi`) and weights.
With `all`, hypotheses that read one place give one message each only when they name different message kinds
(`"kind"` in a hypothesis: the runner hands out one message a place and kind): a header whose whitening is not known
checks under several of them, and each is shown."""
from types import SimpleNamespace

import copy
import itertools
import re

import numpy as np

from .. import _config
from ..code import sharing
from ..base.rpps import Pipe, FLUSH
from ..base.types import Category, Rep, dtype
from ..base.data import Digital
from ..base.control import publish, emit
from ..base.meta import timed, Stream
from ..errors import ConfigError
from ..logger import Logger
from .batch import alone
from .steps._core import STAGE, DECODE


def _hypotheses(each=None, listed=(), calc=None):
    """The hypotheses a step names: the combinations of `each` ({name: values}; values a list or {"range": [first, end, step]}),
    then those listed, as dicts; `calc` ({name: expression over the values before it}) gives each one more values"""
    out = []
    if each:
        names = list(each)
        def values(v):
            if isinstance(v, dict):
                if set(v) != {"range"}:
                    raise ConfigError(f"try: an each value is a list or {{\"range\": [first, end, step]}}, not {v}")
                return list(range(*map(int, v["range"])))
            return v
        out += [dict(zip(names, combo)) for combo in itertools.product(*(values(each[n]) for n in names))]
    out += [dict(h) for h in listed]
    if not out:
        raise ConfigError("try: needs hypotheses (\"each\" or \"hypotheses\")")
    for h in out:
        for name, expr in (calc or {}).items():
            h[name] = _config.evaluate(expr, dict(h), f"try calc {name}")
    return out


def _substitute(spec, hyp, where="try"):
    """A step's spec with `{"hyp": name}` and `{"hcalc": expression}` replaced by the hypothesis's values"""
    if isinstance(spec, dict):
        if set(dict.keys(spec)) == {"hyp"}:
            name = dict.get(spec, "hyp")
            if name not in hyp:
                raise ConfigError(f"{where}: no hypothesis value {name!r} (have {sorted(hyp)})")
            return hyp[name]
        if set(dict.keys(spec)) == {"hcalc"}:
            return _config.evaluate(dict.get(spec, "hcalc"), dict(hyp), where)
        return {k: _substitute(v, hyp, where) for k, v in dict.items(spec)}
    if isinstance(spec, (list, tuple)):
        return [_substitute(v, hyp, where) for v in spec]
    return spec


class Try(Pipe):
    """Frames of `frame` items read by each hypothesis's chain until one's check passes (see the module).
    chains: [(hypothesis dict, [(how, operator)])] in the order tried; rep: what a frame is (the chains' first step takes it)"""
    CATEGORY = Category.CODE
    CONTROLS = {"frame": "live"}
    EMITS = True # Every frame is a message (rpps.profile.message)
    RECENT = 8 # The hypotheses tried first: the last that checked

    def __init__(self, hypotheses, prepare, make, frame, rep, name="try", every=False, params=(), span=False, accept="checked", partial=False):
        """hypotheses: [dict]; prepare(values) -> the chain's steps for a hypothesis's values (and the live ones), make(steps) ->
        [(how, operator)]: a chain is made once for steps that are the same, whatever the values that made them"""
        self.hypotheses, self.prepare, self.make, self.frame, self.rep, self.name, self.every = hypotheses, prepare, make, int(frame), rep, name, bool(every)
        if accept not in ("checked", "unfailed"):
            raise ConfigError(f"try {name}: accept is \"checked\" (a frame whose check passes: the default) or \"unfailed\" (one that was not "
                              f"failed, for a chain with no check of its own after a code's), not {accept!r}")
        self.accept = accept
        self.partial = bool(partial) # the last, short frame of a stream that ends is read too (hypotheses `slice` what it holds)
        self.span = bool(span) # what it publishes holds for the frame it was read from, then goes back to the defaults
        if self.frame < 1:
            raise ConfigError(f"try {name}: a frame of 1 item or more")
        self.CONTROLS = {"frame": "live", **{p: "live" for p in params}}
        self.live, self._chains, self.params = {}, {}, tuple(params)
        # The live parameters a chain or an `only` can read (named in the steps or the hypotheses): what is worked out for
        # them is kept by their values alone (a running count among the others would never come round again)
        said = repr(hypotheses) + repr(prepare.spec)
        self.reads = tuple(p for p in sorted(params) if re.search(rf"\b{re.escape(p)}\b", said))
        self._made = {} # (hypothesis, the live values read) -> its chain
        self._screen = {} # (frame length, live values) -> what can be screened
        # Chains that nothing live decides are made now, and any mistake shows when the profile loads. Not within a blind
        # search (the definitions it tries are not what is being written): most of the profiles it builds never see a frame
        if not params and _config.search_memo() is None:
            with sharing(): # (the definitions the hypotheses name are read once, not once a hypothesis)
                for hyp in hypotheses:
                    self._chain(hyp)

    def __deepcopy__(self, memo):
        """Another receiver's copy (a burst's, rpps.profile.burst): live values of its own; the hypotheses (read only) and
        the chains made for them shared, as `make` shares them (a chain holds no stream's state). Copied, the chains
        were made again: `_made` is keyed by the hypotheses' ids, and a burst profile's copy took tens of ms"""
        new = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        shared = ("hypotheses", "prepare", "make", "_made", "_chains", "_screen")
        for k, v in self.__dict__.items():
            new.__dict__[k] = v if k in shared else copy.deepcopy(v, memo)
        return new

    @property
    def chains(self):
        out = []
        for h in self.hypotheses:
            if self.live and not self._applies(h):
                continue
            try:
                out.append((h, self._chain(h)))
            except ConfigError: # (a live value no control has given yet, which the chain needs: no frame can be read yet)
                if any(self.live.get(p) is None for p in self.params):
                    continue
                raise
        return out

    @property
    def check_name(self):
        """The check behind a message's crc_ok: that of the header that ended the first chain made (the chains of a try check alike)"""
        for ops in self._chains.values():
            for _, op in reversed(ops):
                name = op.check_name
                if name:
                    return name
        return None

    def _applies(self, hyp):
        """A hypothesis's `only` holds for the live parameters (it does not while a control has not given one it reads)"""
        if "only" not in hyp:
            return True
        try:
            return bool(_config.evaluate(hyp["only"], {**hyp, **self.live}, f"try {self.name} only"))
        except (ConfigError, TypeError): # (a name no control has given yet, or one it gave as nothing)
            return False

    def _chain(self, hyp):
        """The operators a hypothesis is read by, made once for its values and the live ones"""
        # (asked for each frame and hypothesis: the steps are worked out only for values not seen before)
        at = (id(hyp), tuple((k, self.live[k]) for k in self.reads if k in self.live))
        try:
            got = self._made.get(at)
        except TypeError: # (a live value that can't be a key)
            at = got = None
        if got is not None:
            return got
        steps = self.prepare({**hyp, **self.live})
        key = repr(steps)
        got = self._chains.get(key)
        if got is None:
            got = self._chains[key] = self.make(steps)
        if at is not None:
            if len(self._made) >= 8192:
                self._made.clear()
            self._made[at] = got
        return got

    def control(self, frame=None, **live):
        """A control gives the items of the frames from here on (a control region that follows the CFI), and the live
        parameters hypotheses may read (`params`)"""
        if frame is not None:
            if int(frame) < 1:
                raise ConfigError(f"try {self.name}: a frame of 1 item or more, not {frame}")
            self.frame = int(frame)
        self.live.update(live)

    def __str__(self):
        return f"Try({self.name}: {len(self.hypotheses)} hypotheses)"

    def takes(self, encode=False):
        return {self.rep}

    def new_state(self, meta):
        return SimpleNamespace(held=None, recent=[], est={"frames": 0, "decoded": 0, "failed": 0, "tried": 0, "chance": 0.0, "last": None})

    def __radd__(self, data):
        from ..base.data import DataBlock, expect
        if not isinstance(data, DataBlock):
            return NotImplemented
        expect(self, data, self.takes(), True)
        return timed(data.meta.stream, self, self._read, data)

    def _read(self, data):
        meta = data.meta
        st = meta.state_of(self)
        items = [np.asarray(data.data), data.csi, data.weights]
        pos0 = meta.pos
        if st.held is not None and len(st.held[0]):
            pos0 -= len(st.held[0])
            items = [h if h is None else np.concatenate((h, x)) for h, x in zip(st.held, items)]
        n = len(items[0])//self.frame
        out, stream = [], meta.stream
        om = meta.fork()
        om.pos = stream.out_pos.get(self, 0)
        made = 0
        for i in range(n):
            at = slice(i*self.frame, (i + 1)*self.frame)
            got = self._frame(data, [None if x is None else x[at] for x in items], pos0 + i*self.frame, meta, made)
            if got is not None:
                out.append(got)
                made += len(got)
        cut = n*self.frame
        if self.partial and (meta.flush or data.ctx.get(FLUSH)) and len(items[0]) > cut: # (a stream's end: a frame shorter than `frame`, as a packet is)
            got = self._frame(data, [None if x is None else x[cut:] for x in items], pos0 + cut, meta, made)
            if got is not None:
                out.append(got)
            cut = len(items[0])
        st.held = [None if x is None else x[cut:] for x in items]
        meta.stream.est[self.name] = dict(st.est)
        y = np.concatenate(out) if out else np.zeros(0, bool)
        stream.out_pos[self] = om.pos + len(y)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, dict(data.ctx), meta=om, rep=Rep.DATA)

    def _piece(self, data, frame):
        """One frame as a block of its own, on a stream of its own: what a chain reads"""
        x, csi, weights = frame
        return alone(data, x, csi, weights)

    def _restart(self, d):
        """What a chain's leading steps gave, on a stream of its own for the rest of another chain"""
        meta = d.meta.fork()
        stream = Stream(d.meta.stream.src_Fs)
        meta.stream, meta.gen, meta.flush = stream, stream.gen, True
        piece = type(d)(d.data, d.CAT, d.DT, dict(d.ctx), meta, d.REP)
        piece.csi, piece.weights = d.csi, d.weights
        return piece

    def _screenable(self, n):
        """[(index, leading steps run one at a time, operators run many words at a time, slice)] of the hypotheses
        `_hopeless` can screen on a frame of n items, worked out once for each set of live values"""
        try:
            key = (n, tuple((k, self.live[k]) for k in self.reads if k in self.live))
            got = self._screen.get(key)
        except TypeError:
            key = got = None
        if got is not None:
            return got
        got, whole = [], True
        for i, hyp in enumerate(self.hypotheses):
            if not self._applies(hyp):
                continue
            try:
                ops = self._chain(hyp)
            except ConfigError:
                whole = False
                continue
            if len(ops) < 2 or ops[-1][0] != DECODE or not hasattr(ops[-1][1], "screens"):
                continue
            j = len(ops) - 1
            while j and ops[j - 1][0] == DECODE and hasattr(ops[j - 1][1], "batch_key"):
                j -= 1
            if j == len(ops) - 1:
                continue
            a, b = hyp.get("slice", (0, n))
            if b <= n:
                got.append((i, ops[:j], [op for _, op in ops[j:]], slice(a, b)))
        if key is not None and whole:
            if len(self._screen) >= 8192:
                self._screen.clear()
            self._screen[key] = got
        return got

    def _hopeless(self, data, frames, lives=None):
        """For each frame the hypotheses whose check cannot pass on it, found many at once: those whose chain is decoders
        that take a word at a time (`batch_key`) ending in a header that `screens`. They need not run.
        frames: [[items, csi, weights]]; lives: the live parameters each is read under (None: the ones in force)"""
        out = [set() for _ in frames]
        if self.accept != "checked":
            return out
        work, live = [], self.live
        for f, frame in enumerate(frames):
            if lives is not None:
                self.live = lives[f]
            x = np.asarray(frame[0])
            done = {} # (the slice, the leading steps run) -> what they gave: hypotheses share them
            for i, lead, ops, at in self._screenable(len(x)):
                d, key = None, (at.start, at.stop)
                for how, op in lead:
                    key += ((how, id(op)),)
                    if key not in done:
                        d = self._piece(data, [None if v is None else v[at] for v in frame]) if d is None else self._restart(d)
                        done[key] = self._quiet(d, how, op)
                    d = done[key]
                    if d is None:
                        break
                if (d.DT if d is not None else data.DT if not lead else None) != dtype.LLR: # (the words are soft bits)
                    continue
                work.append((f, i, ops, np.asarray(d.data) if lead else x[at])) # (frame, hypothesis, chain, word)
        self.live = live
        level = 0
        while work:
            groups, last = {}, {}
            for item in work:
                ops, word = item[2], item[3]
                if level == len(ops) - 1:
                    last.setdefault((id(ops[level]), len(word)), []).append(item)
                    continue
                key = ops[level].batch_key(len(word))
                if key is not None: # (else this one runs as it would)
                    groups.setdefault(key, []).append(item)
            for (_, n), items in last.items():
                header = items[0][2][-1]
                if header.screens(n):
                    for item, ok in zip(items, header.passes(np.stack([it[3] for it in items]))):
                        if not ok:
                            out[item[0]].add(item[1])
            work = []
            for items in groups.values():
                words = items[0][2][level].decode_words(np.stack([it[3] for it in items]))
                work += [(*it[:3], y) for it, y in zip(items, words)]
            level += 1
        return out

    @staticmethod
    def _quiet(d, how, op):
        """d through a step, or None where the step says something (which only its hypothesis' own run may)"""
        from ..base import control
        op.mark_frame()
        out = d + op if how == STAGE else d / op if how == DECODE else d * op
        sub = control.of(out.meta.stream)
        return None if sub.published or sub.messages or sub.reports else out

    def read_frames(self, data, lengths, controls, positions):
        """Frames one after another in `data` (their `lengths`), each read as a block of its own would be, under the
        controls (`control`'s arguments) and at the input position given for it: screened all together, then one by one.
        Each frame's messages go on data's stream; gives what each frame gave (None: not one to read)"""
        st, meta = data.meta.state_of(self), data.meta
        items = [np.asarray(data.data), data.csi, data.weights]
        starts = np.concatenate(([0], np.cumsum(lengths)))
        frames = [[None if x is None else x[a:b] for x in items] for a, b in zip(starts[:-1], starts[1:])]
        lives = []
        for c in controls:
            self.control(**c)
            lives.append(dict(self.live))
        hopeless = self._hopeless(data, frames, lives)
        out, made = [], 0
        for frame, live, skip, pos in zip(frames, lives, hopeless, positions):
            self.live = live
            got = self._frame(data, frame, pos, meta, made, skip)
            made += 0 if got is None else len(got)
            out.append(got)
        meta.stream.est[self.name] = dict(st.est)
        return out

    def _chance(self, n):
        """Checks that would pass by chance on a frame of n items of noise: 2^-bits for each hypothesis that applies and
        fits, of the check its chain ends in (one that doesn't say its bits counts nothing). Many hypotheses against a
        short check pass often, so what reads the passes as evidence weighs them by this"""
        total = 0.0
        for hyp in self.hypotheses:
            if not self._applies(hyp) or hyp.get("slice", (0, n))[1] > n:
                continue
            try:
                bits = getattr(self._chain(hyp)[-1][1], "fcs_bits", 0)
            except ConfigError:
                continue
            if bits:
                total += 2.0**-bits
        return total

    def _frame(self, data, frame, pos, meta, n_out, hopeless=None):
        from ..base import control
        st = meta.state_of(self)
        st.est["frames"] += 1
        found, seen, out, tried = [], set(), [], 0
        order = range(len(self.hypotheses))
        if not self.every and st.recent: # (the first to check is taken: those that did lately are tried first, as a cell's block
            order = [*st.recent, *(i for i in order if i not in st.recent)] # index, or a frame's size, stays what it was)
        if hopeless is None:
            hopeless = self._hopeless(data, [frame])[0]
        done = {} # (a slice, the leading steps run on it) -> what they gave: hypotheses often differ in their last steps only
        for i in order:
            hyp = self.hypotheses[i]
            if i in hopeless: # (it applies, fits and cannot check: tried, and no more to do)
                tried += 1
                st.est["tried"] += 1
                continue
            if not self._applies(hyp):
                continue
            try:
                ops = self._chain(hyp)
            except ConfigError: # (a live value no control has given yet, which the chain needs: this frame cannot be read)
                if any(self.live.get(p) is None for p in self.params):
                    continue
                raise
            tried += 1
            st.est["tried"] += 1
            part = frame
            if "slice" in hyp:
                a, b = hyp["slice"]
                if b > len(frame[0]):
                    continue # (a read past the frame's end)
                part = [None if x is None else x[a:b] for x in frame]
            keys, key = [], (tuple(hyp.get("slice", ())),)
            for how, op in ops:
                key += ((how, id(op)),)
                keys.append(key)
            at = next((k for k in range(len(ops) - 1, 0, -1) if keys[k - 1] in done), 0) # the steps already run
            d = self._restart(done[keys[at - 1]]) if at else self._piece(data, part)
            for how, op in ops[at:]: # (a frame starts here, for the steps that take it from a control)
                op.mark_frame()
            for k in range(at, len(ops)):
                how, op = ops[k]
                d = d + op if how == STAGE else d / op if how == DECODE else d * op
                sub = control.of(d.meta.stream)
                if k < len(ops) - 1 and not (sub.published or sub.anchors or sub.messages or sub.log or sub.reports):
                    done[keys[k]] = d # (kept only while it has said nothing: another stream can go on from it)
            sub = control.of(d.meta.stream)
            if self.accept == "unfailed":
                ok = [m for m in sub.messages if m[4] is not False] if not any(m[4] is False for m in sub.messages) else []
            else:
                ok = [m for m in sub.messages if m[4] is True]
            if not ok:
                continue
            fields = ok[0][2] or {}
            key = repr(sorted(fields.items(), key=str)) + repr(sorted(((k, v) for k, v in hyp.items() if k not in ("slice", "again")), key=str))
            if key in seen: # (the same frame found by two hypotheses)
                continue
            seen.add(key)
            said = {k: v for _, f, *_ in sub.published for k, v in f.items() if k != "frame_bits"}
            found.append(({**self.live, **hyp}, said, fields, ok[0][3])) # (with the live values it was read under)
            out.append(np.asarray(d.data, bool))
            if not self.every:
                st.recent = [i, *(j for j in st.recent if j != i)][:self.RECENT]
                break
        if not tried: # (no hypothesis applies to this frame: it is not one to read)
            st.est["frames"] -= 1
            return None
        st.est["chance"] += self._chance(len(frame[0]))
        if not found:
            st.est["failed"] += 1
            emit(meta, self, None, {}, None, False, pos)
            return None
        publish(meta, self, {**found[0][0], **found[0][1]}, at=pos, out=n_out, span=len(frame[0]) if self.span else None)
        if self.every and len({(f[0].get("kind"), f[0].get("slice", (0,))[0]) for f in found}) < len(found):
            Logger().Child("try").warn(f"{self.name}: {len(found)} hypotheses read one frame and some share a place and a message kind: "
                                          f"the runner keeps one message a place and kind (give each hypothesis a \"kind\" to keep them all)")
        for hyp, _, fields, bits in found:
            emit(meta, self, hyp.get("kind"), {k: v for k, v in {**hyp, **fields}.items() if k != "kind"}, bits, True,
                 pos + hyp.get("slice", (0, 0))[0]) # (where it was read from; a hypothesis's "kind" names its message: a frame read two ways at one place is two)
        st.est["decoded"] += len(found)
        st.est["last"] = dict(found[0][0])
        return np.concatenate(out)
