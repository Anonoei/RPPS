"""Parameters found at acquisition: a profile's "detect" (DetectRunner, given by `Profile.rx()`)

What the whole chain depends on (an OFDM system's FFT size and guard, which resource map) cannot follow a header mid-stream:
the receiver tries the candidates on the first samples, takes the one that checks out, and builds its chain once.

    "detect": {
      "params": ["mode", "guard"],        the params searched, each with "choices": every combination is a candidate
      "try": {"differential": [0, 12]},   optional: further params searched, with the values given here (one whose
                                          value the signalling then says, and whose "choices", if any, are more)
      "window": 1500000,                  samples judged at once: a number, or {"calc": expression of the params} (the
                                          largest over the candidates, so all are judged on the same samples)
      "rank": {"n_fft": {"calc": "mode.n"}, "n_cp": {"calc": "mode.n//guard.d"}, "keep": 2, "symbols": 32},
                                          optional: candidates ordered by their cyclic prefix (rpps.sync.cp_modes), those
                                          of the "keep" best (FFT size, prefix) pairs tried (default 2). Judged on the
                                          window's first "symbols" of each: enough to pass a silent start
      "accept": {"message": "fac", "count": 2},     a candidate is taken when its probe gives so many messages of that kind
                                          that check out; or, or also, an estimate: {"est": "pattern.metric", "min": 0.4} (a list: any of them). "unchecked":
                                          true counts messages with no check too (a signalling block with a code but no
                                          CRC: one whose code failed still does not count)
      "until": "tps",                     optional: the probe runs the steps this one needs, not the whole chain
      "learn": {"message": "tps", "params": {"rate": {"calc": "['1/2', '2/3'][code_rate]"}}},
                                          optional (one rule, or a list): params from the fields of the probe's first
                                          message of a kind (a field's name, or {"calc"} over the fields). A rule after
                                          one that changed a param reads a probe made again with it
      "lost": {"windows": 4, "message": "tps"}      optional: after this many windows in a row without a message that checks
                                          out (of that kind, else of any; "unchecked": true counts messages with no check), detect again. "rewind": true: the new chain
                                          starts back at the last window with a good message (the change may be inside it),
                                          the search judging the one after it (each window is gone back over once; a good message already handed out is not handed out again, other output of the chain is)
    }

The rules, which make the result independent of how the stream is cut:

  * Windows are counted from the stream's first sample. Each is judged once it is whole (the last at a flush): a probe, a
    receiver of the candidate's own, runs it as a stream that ends with it. The accepted candidate with the best metric
    wins (the estimate when "accept" names one, else the number of good messages; a tie: the first ranked).
  * The chosen chain starts at the window's first sample, so nothing of the window is lost; the probes' messages and output
    are dropped.
  * A param given to `load` is pinned: it is not searched and not learned. With every searched and learned param given, the
    receiver is the plain one.
  * Only with "lost" is the search made again, from a window's boundary (the chain before it is flushed first).
  * Candidates share the input's sample rate. One whose "requires" gives another "baud" than the profile as loaded is
    given its own samples a symbol.
  * `tx()` ignores "detect" (it sends the params given, or their defaults). Not with a parallel region.

A call gives a list: the chain's outputs for the pieces it ran ([] while searching). `found` holds the params in use (None
while searching), also in `stream.est["detect"]`; `take_messages()` gives the chosen chain's messages. The profile must be
loaded by name (rp.profile.load).
"""
import numpy as np

from .runner import Reporting
from . import settings
from .. import _config
from ..base.control import of
from ..base.meta import Stream
from ..base.rpps import FLUSH
from ..errors import ConfigError

_KEYS = {"params", "try", "window", "rank", "accept", "until", "learn", "lost", "comment"}
_BAD = (ConfigError, TypeError, ValueError, ArithmeticError, IndexError, KeyError)
_UNSET = object()


def _only(obj, keys, need, where):
    if not isinstance(obj, dict) or set(obj) - set(keys) - {"comment"} or set(need) - set(obj):
        raise ConfigError(f"{where}: takes {sorted(keys)}" + (f" and needs {sorted(need)}" if need else "") + f", not {obj!r}")
    return obj


class Detect:
    """A profile's "detect", checked (see module)"""
    def __init__(self, obj, decl, steps, kinds, where):
        where = f"{where}: detect"
        _only(obj, _KEYS, ("params", "window", "accept"), where)
        self.params = list(obj["params"])
        for p in self.params:
            if p not in decl or not isinstance(decl[p], dict) or not decl[p].get("choices"):
                raise ConfigError(f"{where}: {p!r} is not a param with \"choices\"")
        tries = obj.get("try") or {}
        if not isinstance(tries, dict) or not all(k in decl and isinstance(v, list) and v and k not in self.params
                                                  for k, v in tries.items()):
            raise ConfigError(f"{where}: \"try\" is {{param: [values]}} of params not among \"params\", not {tries!r}")
        self.tries = dict(tries)
        self.params += list(tries)
        self.window = obj["window"]
        self.rank = obj.get("rank")
        if self.rank is not None:
            _only(self.rank, ("n_fft", "n_cp", "keep", "symbols"), ("n_fft", "n_cp"), f"{where} rank")
        self.accept = _only(obj["accept"], ("message", "count", "est", "min", "unchecked"), (), f"{where} accept")
        if "message" not in self.accept and "est" not in self.accept:
            raise ConfigError(f"{where} accept: a \"message\" kind, an estimate (\"est\"), or both")
        est = self.accept.get("est", [])
        if "est" in self.accept and (any("." not in e for e in ([est] if isinstance(est, str) else est) or [""]) or "min" not in self.accept):
            raise ConfigError(f"{where} accept: \"est\" is \"<step id>.<key>\" of stream.est (or a list: any of them), with its \"min\"")
        learn = obj.get("learn") or []
        self.learn = [dict(r) for r in ([learn] if isinstance(learn, dict) else learn)]
        for r in self.learn:
            _only(r, ("message", "params"), ("message", "params"), f"{where} learn")
            if bad := sorted(set(r["params"]) - set(decl)):
                raise ConfigError(f"{where} learn: {bad} are not params of the profile")
        self.lost = obj.get("lost")
        if self.lost is not None:
            _only(self.lost, ("windows", "message", "unchecked", "rewind"), ("windows",), f"{where} lost")
        self.until = obj.get("until")
        if self.until is not None and self.until not in {st.id for st in steps}:
            raise ConfigError(f"{where}: until {self.until!r}: no such step")
        named = [self.accept.get("message"), (self.lost or {}).get("message")] + [r["message"] for r in self.learn]
        if bad := sorted({k for k in named if k is not None} - set(kinds)):
            raise ConfigError(f"{where}: no message kinds {bad} (the profile gives {sorted(kinds)})")

    def searching(self, given):
        """Whether a profile loaded with the params `given` has anything to find"""
        learned = {p for r in self.learn for p in r["params"]}
        return bool((set(self.params) | learned) - set(given))


class DetectRunner(Reporting):
    """The receive side of a profile with "detect" (see module). profile: the Profile; how: keyword arguments of
    `Profile._receiver` for its candidates' runners"""
    def __init__(self, profile, how, kinds=None):
        self.profile, self.spec, self.how = profile, profile.detect, dict(how)
        self.kinds = kinds
        self.name = f"{profile.name} rx (detect)"
        if not profile._loaded:
            raise ConfigError(f"profile {profile.name}: \"detect\" needs a profile loaded by name (rp.profile.load)")
        self.candidates, self.window = self._candidates()
        self._profiles, self._ratios, self._probes = {}, {}, {}
        self.reset()

    def reset(self):
        """Ready for a new stream: it searches again (the candidates' loaded profiles are kept)"""
        self._said = ()
        self.found = None       # The params in use, None while searching
        self.chain = None       # The chosen receiver
        self._held = None       # Samples from `_at` not yet run
        self._at = None         # Position of the first held sample
        self._meta = None       # The latest block's Meta
        self._type = None
        self._sub = None        # The chain's stream
        self._start = 0         # Position the chain started at
        self._good = self._misses = 0
        self._msgs = []
        self._missed = []       # The windows in a row without a good message ("rewind"), and the one being run
        self._window = []
        self._good_window = []  # The last window with a good message: the change may be inside it
        self._skip = 0          # Samples of it, before the window the next search judges
        self._handed = {}       # (kind, position) of the messages handed out that a rewind could read again
        self._done = 0          # Position up to which a lost chain's windows have been gone back over
        return self

    def __repr__(self):
        return f"<DetectRunner {self.name}: " + (f"{self.found}, {self.chain!r}>" if self.chain else
                                                 f"{len(self.candidates)} candidates>")

    @property
    def ops(self):
        return list((self.chain or self._load(self.candidates[0])._receiver(**self.how)).ops)

    def __iter__(self):
        return iter(self.ops)

    # ---- candidates

    def _candidates(self):
        """([params], window): every combination of the searched params' choices, the given ones pinned"""
        from .catalogue import combinations
        p, spec = self.profile, self.spec
        raw = _config.read(_config.find("profile", p.name))
        decl = raw.get("params") or {}
        free = [k for k in spec.params if k not in p.given]
        tried = {k: {**(decl[k] if isinstance(decl[k], dict) else {"default": decl[k]}), "choices": v}
                 for k, v in spec.tries.items()}
        out = combinations({**decl, **tried}, free, 4096)
        self._values, windows = [], []
        for c in out:
            values = {**_config.declared(raw), **p.given, **c}
            _config.typed(raw, values, f"profile/{p.name}")
            values = _config.chosen(raw, values, f"profile/{p.name}")
            self._values.append(values)
            windows.append(int(self._calc(spec.window, values, "window")))
        if min(windows) < 1:
            raise ConfigError(f"{self.name}: a window of at least one sample")
        return out, max(windows)

    def _calc(self, v, values, what):
        if isinstance(v, dict):
            return _config.evaluate(v["calc"], values, f"{self.name} {what}")
        return v

    def _load(self, params):
        from .profile import load
        key = tuple(sorted((k, str(v)) for k, v in params.items()))
        if key not in self._profiles:
            sync = {k: dict(dict.items(v)) for k, v in self.profile._sync.items()}
            self._profiles[key] = load(self.profile.name, sync, **{**self.profile.given, **params})
        return self._profiles[key]

    def _ranked(self, x):
        """The candidates in the order to try, those a cyclic prefix rules out left out"""
        rank = self.spec.rank
        order = list(range(len(self.candidates)))
        from ..base.types import Rep
        if rank is None or self.how.get("start", Rep.SAMPLES) != Rep.SAMPLES:
            return [self.candidates[i] for i in order]
        from ..sync import cp_modes
        modes = [(int(self._calc(rank["n_fft"], v, "rank")), int(self._calc(rank["n_cp"], v, "rank"))) for v in self._values]
        _, scores = cp_modes(x, list(dict.fromkeys(modes)), int(rank.get("symbols", 32)))
        keep = sorted(scores, key=lambda m: -scores[m])[:int(rank.get("keep", 2))]
        order = sorted((i for i in order if modes[i] in keep), key=lambda i: -scores[modes[i]])
        return [self.candidates[i] for i in order]

    # ---- probing

    def _sps(self, params):
        """The profile's samples a symbol over a candidate's: its "requires" baud against the one loaded (1: the same,
        or none said)"""
        from .catalogue import info
        key = tuple(sorted((k, str(v)) for k, v in params.items()))
        if key not in self._ratios:
            base = info(self.profile.name, **self.profile.params).requires["baud"]
            own = info(self.profile.name, **{**self.profile.given, **params}).requires["baud"]
            self._ratios[key] = float(base)/float(own) if base and own else 1.0
        return self._ratios[key]

    def _data(self, x, pos, stream, flush, params):
        meta = self._meta.fork()
        meta.pos, meta.stream, meta.gen, meta.flush = pos, stream, stream.gen, bool(flush)
        meta.state, meta.op = self._meta.state.copy(), self._meta.op.copy()
        if (ratio := self._sps(params)) != 1.0:
            meta.state.sps = meta.op.sps = self._meta.sps*ratio
        cls, cat, dt, ctx, rep = self._type
        return cls(x, cat, dt, {**ctx, FLUSH: bool(flush)}, meta, rep)

    def _stream(self):
        s = Stream(self._meta.stream.src_Fs)
        s.t0 = self._meta.stream.t0
        return s

    def _listen(self, params, x, pos):
        """(messages, stream) of a candidate's probe over a window, run as a stream that ends with it"""
        prof = self._load(params)
        run = self._probes.get(prof)
        if run is None: # (a candidate's built once: building costs more than running it on a window)
            run = self._probes[prof] = prof._receiver(until=self.spec.until, **self.how)
        else:
            run.reset()
        stream = self._stream()
        run(self._data(x, pos, stream, True, params))
        return run.take_messages(), stream

    def _probe(self, params, x, pos):
        """(metric, params to build with) of a candidate on a window, None when it is not accepted"""
        spec, out = self.spec, dict(params)
        try:
            msgs, stream = self._listen(out, x, pos)
            metric = None
            acc = spec.accept
            if "message" in acc:
                good = (True, None) if acc.get("unchecked") else (True,)
                metric = sum(m.kind == acc["message"] and m.crc_ok in good for m in msgs)
                if metric < int(acc.get("count", 1)):
                    return None
            if "est" in acc:
                named = [e.partition(".") for e in ([acc["est"]] if isinstance(acc["est"], str) else acc["est"])]
                got = [v for name, _, key in named if (v := stream.est.get(name, {}).get(key)) is not None]
                if not got or not max(got) >= acc["min"]:
                    return None
                metric = float(max(got))
            stale = False # (a rule learned params the probe was not made with: the rules after it read a new one's)
            for rule in spec.learn:
                want = {k: src for k, src in rule["params"].items() if k not in self.profile.given}
                if not want:
                    continue
                if stale:
                    msgs, stream = self._listen(out, x, pos)
                    stale = False
                m = next((m for m in msgs if m.kind == rule["message"] and m.crc_ok is not False), None)
                if m is None:
                    return None
                for k, src in want.items():
                    v = m.fields[src] if isinstance(src, str) else _config.evaluate(src["calc"], m.fields, "detect learn")
                    if out.get(k, _UNSET) != v:
                        out[k], stale = v, True
            self._load(out) # (params the signalling gives that the profile refuses: no candidate)
        except (*_BAD, FileNotFoundError) as e:
            of(self._meta.stream).reports.append({"what": "detect", "params": out, "at": pos, "error": str(e)})
            return None
        return metric, out

    def _search(self, x, pos):
        """The best candidate of a window: its params, or None"""
        best = None
        for params in self._ranked(x):
            hit = self._probe(params, x, pos)
            if hit is not None and (best is None or hit[0] > best[0]):
                best = hit
        return None if best is None else best[1]

    # ---- the stream

    def _call(self, data, fields=None):
        if fields is not None:
            raise ConfigError(f"{self.name}: fields are for transmitting")
        x = np.asarray(data.data)
        self._meta = data.meta
        self._type = (type(data), data.CAT, data.DT, data.ctx, data.REP)
        if self._held is None:
            self._held, self._at = x, data.meta.pos
        else:
            self._held = np.concatenate((self._held, x))
        flush, W, out = data.flush, self.window, []
        while True:
            if self.chain is None:
                n, skip = len(self._held), self._skip
                if n < skip + W and not (flush and n):
                    break
                if n <= skip:
                    skip = 0
                window = self._held[skip:skip + W]
                params = self._search(window, self._at + skip)
                self._skip = 0
                if params is None:
                    self._advance(skip + len(window))
                    continue
                self._begin(params)
            # The chosen chain, window by window
            edge = self._start + ((self._at - self._start)//W + 1)*W
            n = min(len(self._held), edge - self._at)
            last = flush and n == len(self._held)
            if n or last:
                if (self.spec.lost or {}).get("rewind"):
                    self._window.append(self._held[:n])
                out.append(self._run(self._held[:n], last))
                self._advance(n)
            if last or self._at < edge:
                break
            if self.spec.lost is not None:
                if edge <= self._done:
                    self._missed, self._good_window = [], []
                elif self._good:
                    self._missed, self._good_window = [], self._window
                else:
                    self._missed += self._window
                self._window = []
                oldest = self._at - (int(self.spec.lost["windows"]) + 3)*W
                self._handed = {k: at for k, at in self._handed.items() if at >= oldest}
                self._misses = 0 if self._good else self._misses + 1
                self._good = 0
                if self._misses >= int(self.spec.lost["windows"]):
                    out.append(self._run(self._held[:0], True))
                    if self._missed: # (back to the first of them: the next candidate reads them too)
                        self._done = self._at
                        self._skip = sum(len(v) for v in self._good_window)
                        back = np.concatenate(self._good_window + self._missed)
                        self._held, self._at = np.concatenate((back, self._held)), self._at - len(back)
                        self._missed, self._good_window = [], []
                    of(self._meta.stream).reports.append({"what": "detect", "params": None, "at": self._at})
                    self.chain = self.found = None
        data.meta.stream.est["detect"] = {"found": self.found is not None, **(self.found or {})}
        return out

    def __radd__(self, data):
        return self(data)

    def _advance(self, n):
        self._held, self._at = self._held[n:], self._at + n

    def _begin(self, params):
        self.found = {k: params[k] for k in params}
        for k in (*self.spec.params, *(k for r in self.spec.learn for k in r["params"])):
            if k in self.profile.given:
                self.found[k] = self.profile.given[k]
        kinds = None
        if self.kinds is not None:
            kinds = set(self.kinds)
            if self.spec.lost is not None and self.spec.lost.get("message"):
                kinds.add(self.spec.lost["message"])
        self.chain = self._load(params)._receiver(kinds=kinds, **self.how)
        self._sub, self._start = self._stream(), self._at
        self._good = self._misses = 0
        of(self._meta.stream).reports.append({"what": "detect", "params": dict(self.found), "at": self._at})

    def _run(self, x, flush):
        out = self.chain(self._data(x, self._at, self._sub, flush, self.found))
        want = (self.spec.lost or {}).get("message")
        good = (True, None) if (self.spec.lost or {}).get("unchecked") else (True,)
        for m in self.chain.take_messages():
            if m.crc_ok in good and (want is None or m.kind == want):
                self._good += 1
            if (self.spec.lost or {}).get("rewind"):
                if (m.kind, m.sample) in self._handed:
                    continue # (read a second time)
                if m.crc_ok in good: # (one that failed may read well the second time)
                    self._handed[m.kind, m.sample] = self._at
            if self.kinds is None or m.kind in self.kinds:
                self._msgs.append(m)
        del self._msgs[:-settings.runner.MESSAGES] # (never taken: the newest are kept)
        self._meta.stream.est.update(self._sub.est)
        return out

    def _new_messages(self):
        """The frames the chosen chain decoded since the last call, by position"""
        out, self._msgs = self._msgs, []
        return sorted(out, key=lambda m: m.sample)
