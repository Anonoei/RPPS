"""The driver: a capture read in blocks, every chosen signal's chain run on it (rpps.analysis.identify.capture)"""
import contextlib
import functools
import time

import numpy as np
from pysdrlib import units

from .... import events
from ....code import sharing
from ... import settings
from ...survey import join_boxes
from . import _broadcast, _tone
from ._chain import _Chain
from ._receive import receive_steps
from ._result import GUESS, UNSOLVED, SignalID, Step
from ._systems import name_systems
from ._verify import _named, _Shipped, keyed_lines


@sharing() # (the profiles a search loads share their codes)
def _profile(source, signals, freq=None, blocks=450, block=16384, blind=True, survey=None, symbols=2**18, max_blocks=None,
             jobs=1, hint=None, prepared=False, budget=None, fan_out=None, bank_n=None):
    """`profile`, the reading in blocks: the survey's boxes, one spread signal the survey cut into several merged
    (`_prepare`). prepared: what a worker of `_parallel` is given, the signals as `_prepare` made them, and bank_n, the
    channel bank's length all of them take (`bank_length`). fan_out: what profiles them in `jobs` processes
    (_jobs._parallel)"""
    sv, picked = _choose(source, signals, freq, survey)
    index = {id(s): i for i, s in enumerate(sv)}
    cap = max(blocks, max_blocks if max_blocks is not None else 8*blocks)
    if not prepared:
        events.emit("survey", f"{len(sv)} signals, profiling {len(picked)}", signals=list(sv))
        if events.watched():
            events.emit("trying", _will_try())
        events.check()
    if jobs > 1 and len(picked) > 1:
        return fan_out(source, picked, sv, jobs, dict(blocks=blocks, block=block, blind=blind, symbols=symbols,
                                                        max_blocks=max_blocks, hint=hint, budget=budget), index,
                         (block, blocks, cap))
    if prepared: # (made by the process that dealt them out: its names, its boxes)
        for s in picked:
            index.setdefault(id(s), getattr(s, "index_hint", None))
    analog = []
    if not prepared:
        picked = _prepare(source, picked, sv, index)
        bank_n = bank_length(source.Fs, picked) # (of all of them: the others' channels don't depend on what is analog)
        analog, picked = _analog(source, picked, sv, index)
    reading = _Reading(source, picked, index, block, blocks, cap, blind=blind, symbols=symbols, hint=hint, budget=budget,
                       bank_n=bank_n)
    return _merged(analog, reading.solve() if picked or not analog else [])

def _merged(analog, rest):
    """The analog signals' results among the others', by frequency"""
    if not analog:
        return rest
    return sorted(analog + rest, key=lambda p: getattr(p.signal, "mid", 0.0))

def _analog(source, picked, sv, index):
    """(the results of the picked signals that are on an FM broadcast station, the signals that are not)"""
    found = _broadcast.stations(source, list({id(s): s for s in [*picked, *sv]}.values()))
    analog, rest = [], []
    cf = float(getattr(source, "cf", 0.0) or 0.0)
    for s in picked:
        station = _broadcast.on(s, found)
        if station is None:
            rest.append(s)
            continue
        p = _broadcast.result(s, station, index.get(id(s)), cf)
        with events.on(**_about((index.get(id(s)), cf + s.mid))):
            events.emit("done", _headline(p), profile=p)
        analog.append(p)
    return analog, rest

def bank_length(Fs, signals):
    """The channel bank's length for these signals together (rp.signal.FFTBank.size; None: none has a band to read)"""
    from ....signal import FFTBank
    widths = [s.width for s in signals if not getattr(s, "holds", 0) and s.width]
    return FFTBank.size(Fs, widths) if widths else None

def _choose(source, signals, freq, survey):
    """(the survey, the signals of it to profile)"""
    from ...survey import survey as _survey
    sv = survey
    if signals is not None and not isinstance(signals, (int, np.integer)) and all(hasattr(s, "channel") for s in signals):
        picked = list(signals)
        sv = sv if sv is not None else picked
    else:
        if sv is None:
            found = _survey(source)
            sv = list(found)
            if not sv and freq is None and signals is None:
                sv = keyed_lines(source, getattr(found, "lines", ()))
        if freq is not None:
            picked = [sv[nearest(sv, freq)]] if len(sv) else []
        elif signals is None:
            picked = list(sv)
        else:
            idx = [signals] if isinstance(signals, (int, np.integer)) else list(signals)
            picked = [sv[i] for i in idx]
    return sv, picked

class _Reading:
    """One process's reading of a capture: the picked signals' chains fed from it, their profiles built, retried and
    finished. read: samples a block; blocks, cap: how many every chain reads, and the most one short of a decided code does"""
    def __init__(self, source, picked, index, read, blocks, cap, *, blind, symbols, hint, budget, bank_n=None):
        self.source, self.picked, self.index, self.bank_n = source, picked, index, bank_n
        self.read, self.blocks, self.cap = read, blocks, cap
        self.blind, self.symbols, self.hint, self.budget = blind, symbols, hint, budget
        self.cf = float(getattr(source, "cf", 0.0) or 0.0)
        self.look = _Shipped(source)
        self.far = {} # How far each signal is, 0-1 of settings.run.SHARE's stages: the run's percent is their mean
        self.share = settings.run.SHARE
        self.chains = [] # The first pass's

    def chains_for(self, sigs, bauds, mods=None, owners=None):
        """Chains for these signals, their channels from one rp.signal.FFTBank (one FFT of the capture a hop for all
        of them), and which bank channel each reads (its index); mods: the constellations each one's Acquire tries (None: all)"""
        from ....signal import FFTBank
        from ...survey import Channel
        live = [s for s in sigs if not getattr(s, "holds", 0)]
        # (the length every reading of this capture takes, or more for carriers narrower than all its boxes: a signal's
        # channel is then the same whichever others share the bank, so whatever the jobs)
        n = None if self.bank_n is None or not live else max(self.bank_n, FFTBank.size(self.source.Fs, [s.width for s in live]))
        bank = FFTBank(self.source.Fs, [(s.mid, s.width) for s in live], n=n) if live else None
        slot, out, nbank = {}, [], 0
        for s, b, m, own in zip(sigs, bauds, mods or [None]*len(sigs), owners or [None]*len(sigs)):
            ch, key = None, None
            if getattr(s, "holds", 0):
                pass
            elif bank is not None:
                ch, key, nbank = Channel(None, bank.Fs_out[nbank], bank.D[nbank], 0.0, 0), nbank, nbank + 1
            h = (self.hint(s) if self.hint is not None else None) or {}
            c = _Chain(s, self.source.Fs, self.blind and h.get("blind", True), baud=b or h.get("baud"), ch=ch, codes=h.get("codes"),
                       mods=m, named=functools.partial(self.look, s), cf=getattr(self.source, "cf", None) or None)
            c.tag = (self.index.get(id(s)) if own is None else own, self.cf + s.mid) # (as the survey lists it)
            c.clean = self.look.clean
            if ch is not None:
                slot[id(c)] = key
            out.append(c)
        return out, bank, slot

    def reach(self, tag, share):
        self.far[tag] = max(self.far.get(tag, 0.0), share)
        events.advance(100*sum(self.far.values())/max(len(self.picked), len(self.far), 1))

    def span(self, tag, lo, hi):
        """events.within for one signal's stage from `lo` to `hi`"""
        n = max(len(self.picked), len(self.far), 1)
        base = 100*(sum(self.far.values()) - self.far.get(tag, 0.0))/n
        return events.within(base + 100*lo/n, base + 100*hi/n)

    def spent(self, ch):
        return self.budget is not None and ch.seconds > self.budget

    def run(self, chains, bank, slot, what="the capture"):
        fed = [ch for ch in chains if not ch.dead and id(ch) in slot]
        if not fed:
            return
        def give(ch, y, last=False): # A chain's channel samples as the bank gives them (its stages don't mind the cut)
            if len(y) or last:
                if self.spent(ch):
                    return
                t0 = time.monotonic()
                with events.on(**_about(ch.tag)):
                    ch.step(y, last=last)
                ch.seconds += time.monotonic() - t0
        def read_one(i):
            total = self.blocks if i < self.blocks else self.cap
            for ch in fed:
                self.reach(ch.tag, self.share[0]*min(1.0, (i + 1)/self.blocks))
            if i + 1 == total or 100*(i + 1)//total != 100*i//total: # (about one a percent)
                # (one signal left, or a worker's one: its own line)
                with events.on(**_about(fed[0].tag)) if len(fed) == 1 else contextlib.nullcontext():
                    events.emit("read", what if len(fed) == 1 else f"{what}, {len(fed)} signals", done=i + 1, total=total)
            events.check()
        if bank is None:
            return
        for i, blk in enumerate(self.source(self.read)):
            if i >= self.cap:
                break
            if i >= self.blocks: # Past the common stretch: only the chains still short of a decided code
                for ch in [ch for ch in fed if not ch.wants(self.symbols)]:
                    give(ch, np.zeros(0, np.complex64), last=True)
                    fed.remove(ch)
                if not fed:
                    return
            outs = bank.step(blk.data, active=[slot[id(ch)] for ch in fed])
            for ch in fed:
                give(ch, outs[slot[id(ch)]])
            read_one(i)
        outs = bank.flush(active=[slot[id(ch)] for ch in fed]) # The end of the stream for those still reading
        for ch in fed:
            give(ch, outs[slot[id(ch)]], last=True)

    def build(self, ch):
        s = ch.sig
        j = self.index.get(id(s))
        name = f"signal {j if j is not None else '?'}: {units.format((self.cf + s.mid), 'Hz', precision=4, prefix='M', sign=True)}, {units.format(s.width, 'Hz', precision=0, prefix='k')} wide"
        t0 = time.monotonic()
        try:
            with events.on(**_about(ch.tag)), self.span(ch.tag, self.share[0], self.share[0] + self.share[1]):
                p = ch.profile(name)
        except Exception as e:
            p = SignalID(name, s)
            p.add("profile", "building the profile", UNSOLVED, note=f"{type(e).__name__}: {e}")
            return p
        finally:
            ch.seconds += time.monotonic() - t0
        p.seconds = ch.seconds
        self.reach(ch.tag, self.share[0] + self.share[1])
        receive_steps(p, self.source)
        if getattr(s, "merged", None) and p.steps:
            parts, _, why = s.merged
            p.steps.insert(1, Step("box", f"{len(parts)} of the survey's boxes as one signal, {units.format(s.width, 'Hz', precision=0, prefix='k')} wide: {why}",
                                   GUESS, note="boxes " + ", ".join(f"{units.format(m, 'Hz', precision=3, prefix='M', sign=True)} {units.format(w, 'Hz', precision=0, prefix='k')}" for m, w in parts)))
        if getattr(s, "refit", None) and p.steps:
            m0, w0 = s.refit
            p.steps.insert(1, Step("box", f"fitted to the signal: center {units.format((s.mid - m0), 'Hz', precision=1, prefix='k', sign=True)}, {units.format(s.width, 'Hz', precision=0, prefix='k')} wide "
                                          f"(the survey's box {units.format(w0, 'Hz', precision=0, prefix='k')})", GUESS,
                                   note="a fine spectrum of the capture (its 95th percentile over time), edges 10 dB under the top"))
        return p

    def solve(self):
        """Every picked signal read, profiled, and read again where a second pass may get further: [SignalID]"""
        chains, bank, slot = self.chains_for(self.picked, [None]*len(self.picked))
        self.chains = chains
        self.run(chains, bank, slot)
        out = [None]*len(chains)
        # A signal at a time: its profile, and where the chain found no rate (or a doubtful one) and the cyclic spectrum sees
        # another, a second pass at that rate; the rest are finished at once
        again = {}
        for k, ch in enumerate(chains):
            p = out[k] = self.untoned(k, self.build(ch))
            ch = chains[k]
            events.check()
            baud = ch.cyclic_rate(p) if not p.solved else None
            if baud and not (ch.stream.det is not None and abs(baud - ch.stream.det.baud) < 0.01*baud): # (not the same again)
                again[k] = (ch.sig, baud)
                continue
            out[k] = self.finish(self.retry(k, p), ch.tag)
        if again:
            self.second_pass(chains, out, again)
        events.advance(100)
        return out

    def untoned(self, k, p):
        """Signal k read again without the strongest line in its band, where no modulation was read in it (_tone): the
        reading that gives one, whose chain then stands for the signal, else p. Bursts are not read again: canceling a
        tone leaves them bursts, and their code search is the long part"""
        ch = self.chains[k]
        linear = lambda q: q.ofdm is None and q.symbol_steps()[0] is not None # (the retry is for a modulation of one carrier)
        if ch.dead or p.fsk or p.bursts or p.solved or p.profile_name or self.spent(ch) or linear(p):
            return p
        x, width = ch.samples(), getattr(ch.sig, "width", None)
        if not width or (freq := _tone.find(x, ch.ch.Fs, width)) is None:
            return p
        what = f"with the tone at {units.format(freq, 'Hz', precision=1, prefix='k', sign=True)} of its center canceled"
        with events.on(**_about(ch.tag)):
            events.emit("trying", what)
        c = _Chain(ch.sig, self.source.Fs, ch.blind, ch=ch.ch, mods=ch.mods, named=ch.named,
                   cf=getattr(self.source, "cf", None) or None)
        c.tag, c.clean = ch.tag, ch.clean
        with events.on(**_about(c.tag)):
            c.step(_tone.cancelled(x, ch.ch.Fs), last=True)
        q = self.build(c)
        ch.seconds += c.seconds
        q.tone = freq
        if not linear(q):
            p.seconds = ch.seconds
            return p
        q.steps.insert(1, Step("tone", what, GUESS, note="no modulation was read with it"))
        c.seconds = q.seconds = ch.seconds
        self.chains[k] = c
        return q

    def second_pass(self, chains, out, again):
        """The signals to read again at another rate (`again`: {chain: (signal, rate)}), put into out"""
        owners = [chains[k].tag[0] for k in again]
        redo, bank2, slot2 = self.chains_for([v[0] for v in again.values()], [v[1] for v in again.values()], owners=owners)
        for k, (_, baud) in again.items():
            with events.on(**_about(chains[k].tag)):
                events.emit("trying", f"{baud/1e3:.6g} kBd from the cyclic spectrum: a second pass")
        self.run(redo, bank2, slot2, what="a second pass")
        for k, ch in zip(again, redo):
            q = self.build(ch)
            if _further(q, out[k]):
                q.steps.insert(1, Step("rate", f"{ch.baud/1e3:.6g} kBd from the cyclic spectrum (rpps.analysis.spectrum.cyclic)",
                                       GUESS, note="the first pass found " + (out[k].steps[1].what if len(out[k].steps) > 1
                                                                              else "nothing")))
                out[k] = q
            out[k] = self.finish(out[k], chains[k].tag)

    def retry(self, k, p):
        """A good lock no code fits: other readings of it (the runner-up constellation, 2x and 1/2 the rate), the one
        that gets furthest kept (rpps._effort "retries")"""
        from .... import _effort
        p = self.smaller(k, p)
        ch = self.chains[k]
        tries = [] if self.spent(ch) else ch.retries(p, _effort.get("retries"))
        for j, (b, m) in enumerate(tries):
            what = f"{m[0].upper()} instead" if m else f"{b/1e3:.6g} kBd ({b/ch.stream.det.baud:g}x the rate first read)"
            with events.on(**_about(ch.tag)), self.span(ch.tag, self.share[0] + self.share[1], 1.0):
                events.emit("trying", f"another reading: {what}", done=j + 1, total=len(tries))
            events.check()
            c, q = self.again(ch, b, m)
            p.seconds = ch.seconds
            if (q.solved or q.profile_name) and _further(q, p) and not (m and c.on_subset(ch.stream.det.mod)): # (a code or a name: no more steps before the same end)
                q.steps.insert(1, Step("retry", what, GUESS, note="the first reading locked but no code fit: " +
                                       (p.unsolved.what if p.unsolved is not None else "")))
                p, p.seconds = q, ch.seconds
        return p

    def again(self, ch, b, m, betas=None):
        """A signal's chain read once more, as constellations `m` or at rate `b`: (chain, profile)"""
        # The channel samples the chain already filtered (`near`), not the capture through the bank once more; no blind
        # tools (a find on another reading is a guess of a guess) and no cyclic spectrum (the same samples')
        c = _Chain(ch.sig, self.source.Fs, False, baud=b, ch=ch.ch, mods=m, betas=betas,
                   named=functools.partial(self.look, ch.sig), cf=getattr(self.source, "cf", None) or None)
        c.retry, c.tag = True, ch.tag
        c.blind = True # (retries are a blind run's: the framing search stays on them)
        with events.on(**_about(c.tag)):
            for blk in ch.near:
                c.step(blk)
            c.step(np.zeros(0, np.complex64), last=True)
        q = self.build(c)
        ch.seconds += c.seconds
        return c, q

    def smaller(self, k, p):
        """Signal k read as a smaller constellation whose points are part of the one read (settings.measures.SMALLER),
        where its symbols sit on that many points and it locks: a code "found" on the larger one is the rule that says
        which points are used"""
        ch = self.chains[k]
        det = ch.stream.det if ch.blind and not ch.dead and hasattr(ch, "stream") else None
        if det is None or det.mod is None or p.profile_name or self.spent(ch) or not ch.near:
            return p
        name = settings.measures.SMALLER.get(det.mod.split("/")[-1])
        if name is None or not ch.on_subset(name):
            return p
        what = f"{name.split('/')[-1].upper()}: the symbols sit on half the points"
        with events.on(**_about(ch.tag)):
            events.emit("trying", f"another reading: {what}")
        c, q = self.again(ch, det.baud, [name], None if det.beta is None else (det.beta,))
        acq = next((st for st in q.steps if st.kind == "acquire"), None)
        p.seconds = ch.seconds
        if acq is None or acq.status == UNSOLVED or "doubtful" in (acq.note or ""):
            return p
        q.steps.insert(1, Step("retry", what, GUESS, note=f"first read as {det.mod.split('/')[-1].upper()}"))
        c.seconds, c.near = ch.seconds, ch.near
        q.seconds = ch.seconds
        self.chains[k] = c
        return q

    def finish(self, p, tag):
        """p named by a shipped profile where nothing else did, and said to be done"""
        if self.budget is not None and p.seconds > self.budget and not p.solved:
            p.add("budget", f"unfinished: {p.seconds:.1f} s spent of {self.budget:g}", UNSOLVED,
                  note="more of the capture, and other readings of it, were not looked at")
        t0 = time.monotonic()
        with events.on(**_about(tag)):
            q = _named(self.look, [p])[0]
            name_systems(q, self.cf)
            q.seconds = p.seconds + time.monotonic() - t0
            p = q
            self.reach(tag, 1.0)
            events.emit("done", _headline(p), profile=p)
        events.check()
        return p

def _will_try():
    """What the search has to try, in words (names only: loading each to say more costs as much as a short capture)"""
    from .... import _config, profile
    count = lambda found: sum(len(v) for v in found.values())
    return f"definitions: {count(profile.ls(blind=True))} profiles, {count(_config.ls('fec', blind=True))} codes"

def _about(tag):
    """A chain's (survey index, center frequency) as its events' fields"""
    return {"signal": tag[0], "freq": tag[1]}

def nearest(sv, freq):
    """The index of the signal of a survey (not empty) that `freq` (Hz from the capture's center) means: of those whose band
    holds it, one with no signals of its own on it before a floor or band that has some (their centers can be the same),
    then the nearest center"""
    def rank(i):
        s = sv[i]
        away = abs(s.mid - freq)
        inside = away <= s.width/2
        return (not inside, inside and bool(getattr(s, "holds", 0)), away)
    return min(range(len(sv)), key=rank)

def _headline(p):
    """A finished profile in a line"""
    if p.profile_name:
        return f"profile {p.profile_name}"
    if not p.carries_data:
        return p.analog or "no data"
    if p.solved:
        return "solved"
    return f"unsolved at {p.unsolved.kind}: {p.unsolved.what}" if p.unsolved is not None else "unsolved"

_JOB = None # What a forked worker of `_parallel` profiles (inherited, not pickled)

def _prepare(source, picked, sv, index):
    """The signals as `profile` runs them: one spread signal the survey cut into boxes (a spreading code's spectrum has
    notches: 802.11b's Barker code is 21 dB down at its center) merged; `index` gets the survey place of the merged ones
    (their names). The survey's boxes are otherwise what it reads"""
    merged = join_boxes(source, picked, sv)
    for m in merged:
        if getattr(m, "merged", None) and id(m) not in index:
            index[id(m)] = min((i for i, b in enumerate(sv) if (b.mid, b.width) in m.merged[0]), default=None)
    return merged

_MEMO = None # (the worker's search memo, kept open)
_QUEUE = None # (where its events go)

def _reach(x):
    """How far a profile got: solved, a profile, steps found before the first unsolved one"""
    n = next((i for i, st in enumerate(x.steps) if st.status == UNSOLVED), len(x.steps))
    return (x.solved, bool(x.profile_name), n)

def _further(q, p):
    """Whether profile q got further than p (`_reach`)"""
    return _reach(q) > _reach(p)
