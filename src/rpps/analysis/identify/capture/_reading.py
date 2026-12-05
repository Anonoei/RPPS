"""The driver: a capture read in blocks, every chosen signal's chain run on it (rpps.analysis.identify.capture)"""
import contextlib
import functools
import time
import numpy as np
from pysdrlib import units
from .... import events
from ....code import sharing
from ... import settings
from ...spectrum.boxes import carriers_in, join_boxes, refit_boxes, split_at_rate
from ._receive import receive_steps
from ._chain import _Chain
from ._result import GUESS, SignalID, Step, UNSOLVED
from ._verify import _Shipped, _named

@sharing() # (the profiles a search loads share their codes)
def _profile(source, signals, freq=None, blocks=450, block=16384, blind=True, survey=None, symbols=2**18, max_blocks=None,
             jobs=1, hint=None, gpu=False, channels=None, prepared=False, budget=None, fan_out=None):
    """`profile`, the reading in blocks. channels, prepared: what a worker of `_parallel` is given: the channel samples each
    signal's box comes to, and the signals as `_prepare` made them (merged, refitted). fan_out: what profiles them in
    `jobs` processes (_jobs._parallel)"""
    sv, picked = _choose(source, signals, freq, survey)
    index = {id(s): i for i, s in enumerate(sv)}
    cap = max(blocks, max_blocks if max_blocks is not None else 8*blocks)
    # (a GPU bank wants many hops at once: bigger blocks, the same samples read)
    step = max(1, settings.run.GPU_BLOCK//block) if gpu else 1
    read, blocks_n, cap_n = block*step, -(-blocks//step), -(-cap//step)
    if not prepared:
        events.emit("survey", f"{len(sv)} signals, profiling {len(picked)}", signals=list(sv))
        if events.watched():
            events.emit("trying", _will_try())
        events.check()
    if jobs > 1 and len(picked) > 1 and channels is None:
        return fan_out(source, picked, sv, jobs, dict(blocks=blocks, block=block, blind=blind, symbols=symbols,
                                                        max_blocks=max_blocks, hint=hint, gpu=gpu, budget=budget), index,
                         (read, blocks_n, cap_n))
    if prepared: # (made by the process that gave the channels: its names, its boxes)
        for s in picked:
            index.setdefault(id(s), getattr(s, "index_hint", None))
    else:
        events.emit("trying", "fitting the survey's boxes to their signals")
        picked = _prepare(source, picked, sv, index)
    reading = _Reading(source, picked, index, read, blocks_n, cap_n, blind=blind, symbols=symbols, hint=hint, gpu=gpu,
                       channels=channels, budget=budget)
    return reading.solve()

def _choose(source, signals, freq, survey):
    """(the survey, the signals of it to profile)"""
    from ...spectrum.boxes import survey as _survey
    sv = survey
    if signals is not None and not isinstance(signals, (int, np.integer)) and all(hasattr(s, "channel") for s in signals):
        picked = list(signals)
        sv = sv if sv is not None else picked
    else:
        sv = sv if sv is not None else list(_survey(source))
        if freq is not None:
            picked = [min(sv, key=lambda s: abs(s.mid - freq))] if len(sv) else []
        elif signals is None:
            picked = list(sv)
        else:
            idx = [signals] if isinstance(signals, (int, np.integer)) else list(signals)
            picked = [sv[i] for i in idx]
    return sv, picked

class _Reading:
    """One process's reading of a capture: the picked signals' chains fed from it, their profiles built, retried and
    finished. read: samples a block; blocks, cap: how many every chain reads, and the most one short of a decided code does"""
    def __init__(self, source, picked, index, read, blocks, cap, *, blind, symbols, hint, gpu, channels, budget):
        self.source, self.picked, self.index = source, picked, index
        self.read, self.blocks, self.cap = read, blocks, cap
        self.blind, self.symbols, self.hint, self.gpu = blind, symbols, hint, gpu
        self.channels, self.budget = channels, budget
        self.cf = float(getattr(source, "cf", 0.0) or 0.0)
        self.look = _Shipped(source)
        self.far = {} # How far each signal is, 0-1 of settings.run.SHARE's stages: the run's percent is their mean
        self.share = settings.run.SHARE
        self.chains = [] # The first pass's

    def chains_for(self, sigs, bauds, mods=None, owners=None):
        """Chains for these signals, their channels from one rp.signal.FFTBank (one FFT of the capture a hop for all
        of them), and which bank channel each reads (an index; a worker's, a key of `channels`: its channels came with
        it); mods: the constellations each one's Acquire tries (None: all)"""
        from ....signal import FFTBank
        from ...spectrum.boxes import Channel
        given = lambda s: self.channels is not None and (s.mid, s.width) in self.channels
        live = [s for s in sigs if not getattr(s, "holds", 0) and not given(s)]
        bank = FFTBank(self.source.Fs, [(s.mid, s.width) for s in live], gpu=self.gpu) if live else None
        slot, out, nbank = {}, [], 0
        for s, b, m, own in zip(sigs, bauds, mods or [None]*len(sigs), owners or [None]*len(sigs)):
            ch, key = None, None
            if getattr(s, "holds", 0):
                pass
            elif given(s):
                Fs_out, D, _ = self.channels[(s.mid, s.width)]
                ch, key = Channel(None, Fs_out, D, 0.0, 0), (s.mid, s.width)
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
        given = [ch for ch in fed if isinstance(slot[id(ch)], tuple)] # (a worker's: the bank's output, made before it)
        if given:
            cuts = {slot[id(ch)]: self.channels[slot[id(ch)]][2] for ch in given} # each input block's samples, then the flush's
            n = max(len(v) for v in cuts.values()) - 1
            for i in range(n):
                if i >= self.cap:
                    break
                if i >= self.blocks: # (as below)
                    for ch in [ch for ch in fed if not ch.wants(self.symbols)]:
                        give(ch, np.zeros(0, np.complex64), last=True)
                        fed.remove(ch)
                    if not fed:
                        return
                for ch in fed:
                    v = cuts[slot[id(ch)]]
                    give(ch, v[i] if i < len(v) - 1 else np.zeros(0, np.complex64))
                read_one(i)
            for ch in fed:
                v = cuts[slot[id(ch)]]
                give(ch, v[-1], last=True)
            return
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
            parts, R = s.merged
            why = (f"each shows one rate, {R/1e3:.6g} kHz, far under its width (a spreading code's period)" if R else
                   "OFDM on one subcarrier grid and one symbol clock across them")
            p.steps.insert(1, Step("box", f"{len(parts)} of the survey's boxes as one signal, {units.format(s.width, 'Hz', precision=0, prefix='k')} wide: {why}",
                                   GUESS, note="boxes " + ", ".join(f"{units.format(m, 'Hz', precision=3, prefix='M', sign=True)} {units.format(w, 'Hz', precision=0, prefix='k')}" for m, w in parts)))
        if getattr(s, "refit", None) and p.steps:
            m0, w0 = s.refit
            p.steps.insert(1, Step("box", f"fitted to the signal: centre {units.format((s.mid - m0), 'Hz', precision=1, prefix='k', sign=True)}, {units.format(s.width, 'Hz', precision=0, prefix='k')} wide "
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
        # one, what a second pass takes; the rest are finished at once
        again, parts, extra = {}, {}, []
        notched = set() # Boxes split at notches a fine spectrum shows: carriers, each listed
        for k, ch in enumerate(chains):
            p = out[k] = self.build(ch)
            events.check()
            subs = carriers_in(ch.sig, ch.samples(), ch.ch.Fs) if not ch.dead and not getattr(ch.sig, "merged", None) else [] # (a merged box: its dips are its own)
            if subs:
                parts[k] = [(s, None) for s in subs]
                notched.add(k)
                continue
            baud = ch.cyclic_rate(p) if not p.solved else None
            if baud:
                subs = split_at_rate(ch.sig, ch.samples(), ch.ch.Fs, baud) # A box holding carriers side by side: each of them on its own (its rate acquired
                if len(subs) > 1 or (subs and subs[0].width < 0.7*ch.sig.width): # alone in its channel: the box's line
                    parts[k] = [(s, None) for s in subs] # can be a beat between them), or the one carrier a too-wide box holds
                    continue
                if not (ch.stream.det is not None and abs(baud - ch.stream.det.baud) < 0.01*baud): # (not the same again)
                    again[k] = (ch.sig, baud)
                    continue
            out[k] = self.finish(self.retry(k, p), ch.tag)
        todo = list(again.values()) + [sb for v in parts.values() for sb in v]
        if todo:
            self.second_pass(todo, chains, out, again, parts, notched, extra)
        out += [self.finish(q, tag) for q, tag in extra]
        events.advance(100)
        return out

    def second_pass(self, todo, chains, out, again, parts, notched, extra):
        """The signals to read again (`again`: at another rate; `parts`: a box as several carriers), put into out and extra"""
        owners = [chains[k].tag[0] for k in again] + [chains[k].tag[0] for k, v in parts.items() for _ in v]
        redo, bank2, slot2 = self.chains_for([sb[0] for sb in todo], [sb[1] for sb in todo], owners=owners)
        for k, (_, baud) in again.items():
            with events.on(**_about(chains[k].tag)):
                events.emit("trying", f"{baud/1e3:.6g} kBd from the cyclic spectrum: a second pass")
        for k, v in parts.items():
            with events.on(**_about(chains[k].tag)):
                events.emit("trying", f"its box as {len(v)} carrier{'s'*(len(v) > 1)}: a second pass")
        self.run(redo, bank2, slot2, what="a second pass")
        split_chains = redo[len(again):]
        second = dict(zip(again, redo[:len(again)]))
        i = 0
        for k, subs in parts.items():
            mine = split_chains[i:i + len(subs)]
            i += len(subs)
            built = [self.build(c) for c in mine]
            what = (f"one of {len(subs)} carriers the survey's box held side by side" if len(subs) > 1 else
                    "the one carrier in a survey box wider than it")
            why = ("a fine spectrum of the box shows notches between them" if k in notched else
                   "its cyclic spectrum's rate needs well under the box")
            for q, c in zip(built, mine):
                q.steps.insert(1, Step("split", f"{what} ({why})", GUESS))
            box = out[k].name.split(":")[0] # "signal 16": each carrier in it is "signal 16.1", "signal 16.2"...
            for j, q in enumerate(built):
                q.name = f"{box}.{j + 1}: {units.format((self.cf + q.signal.mid), 'Hz', precision=4, prefix='M', sign=True)}, {units.format(q.signal.width, 'Hz', precision=0, prefix='k')} wide"
            best = max(range(len(built)), key=lambda j: _reach(built[j]))
            first = out[k]
            # A box the notches split is not a signal itself, unless it solved as one and no piece did, or it holds a
            # clean lock and no two pieces do (notches in one carrier's spectrum: repeating data makes them)
            whole = k in notched and ((first.solved and not any(q.solved for q in built)) or
                                      (chains[k].locked and sum(c.locked for c in mine) < 2))
            cut = k in notched and not whole
            if cut or (_further(built[best], first) and (not whole or (built[best].solved and not first.solved))):
                out[k] = built[best]
            # The rest, where they solved or went further than the box did (a piece that got nowhere is a lump of a
            # carrier's spectrum, or one the box's own profile already said as much of)
            # (carriers a notch separates are each a signal: all listed)
            more = [q for j, q in enumerate(built) if out[k] is not q and
                    (cut or q.solved or (not whole and _further(q, first)))]
            extra += [(q, (chains[k].tag[0], self.cf + q.signal.mid)) for q in more]
            out[k] = self.finish(out[k], chains[k].tag)
        for k, ch in second.items():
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
        ch = self.chains[k]
        tries = [] if self.spent(ch) else ch.retries(p, _effort.get("retries"))
        for j, (b, m) in enumerate(tries):
            what = f"{m[0].upper()} instead" if m else f"{b/1e3:.6g} kBd ({b/ch.stream.det.baud:g}x the rate first read)"
            with events.on(**_about(ch.tag)), self.span(ch.tag, self.share[0] + self.share[1], 1.0):
                events.emit("trying", f"another reading: {what}", done=j + 1, total=len(tries))
            events.check()
            # The channel samples the chain already filtered (`near`), not the capture through the bank once more; no blind
            # tools (a find on another reading is a guess of a guess) and no cyclic spectrum (the same samples')
            c = _Chain(ch.sig, self.source.Fs, False, baud=b, ch=ch.ch, mods=m,
                       named=functools.partial(self.look, ch.sig), cf=getattr(self.source, "cf", None) or None)
            c.retry, c.tag = True, ch.tag
            c.blind = True # (retries are a blind run's: the framing search stays on them)
            with events.on(**_about(c.tag)):
                for blk in ch.near:
                    c.step(blk)
                c.step(np.zeros(0, np.complex64), last=True)
            q = self.build(c)
            ch.seconds += c.seconds
            p.seconds = ch.seconds
            if (q.solved or q.profile_name) and _further(q, p): # (a code or a name: no more steps before the same end)
                q.steps.insert(1, Step("retry", what, GUESS, note="the first reading locked but no code fit: " +
                                       (p.unsolved.what if p.unsolved is not None else "")))
                p, p.seconds = q, ch.seconds
        return p

    def finish(self, p, tag):
        """p named by a shipped profile where nothing else did, and said to be done"""
        if self.budget is not None and p.seconds > self.budget and not p.solved:
            p.add("budget", f"unfinished: {p.seconds:.1f} s spent of {self.budget:g}", UNSOLVED,
                  note="more of the capture, and other readings of it, were not looked at")
        t0 = time.monotonic()
        with events.on(**_about(tag)):
            q = _named(self.look, [p])[0]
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
    """A chain's (survey index, centre frequency) as its events' fields"""
    return {"signal": tag[0], "freq": tag[1]}

def _headline(p):
    """A finished profile in a line"""
    if p.profile_name:
        return f"profile {p.profile_name}"
    if p.solved:
        return "solved"
    return f"unsolved at {p.unsolved.kind}: {p.unsolved.what}" if p.unsolved is not None else "unsolved"

_JOB = None # What a forked worker of `_parallel` profiles (inherited, not pickled)

def _prepare(source, picked, sv, index):
    """The signals as `profile` runs them: one spread signal the survey cut into boxes merged, each box fitted to its signal; `index`
    gets the survey place of the new ones (their names)"""
    merged = join_boxes(source, picked, sv) # (one spread signal over several boxes: their union)
    for m in merged:
        if getattr(m, "merged", None) and id(m) not in index:
            index[id(m)] = min((i for i, b in enumerate(sv) if (b.mid, b.width) in m.merged[0]), default=None)
    refit = refit_boxes(source, merged) # (each process its own: the survey's boxes are what it is given)
    for old, new in zip(merged, refit):
        if new is not old:
            index[id(new)] = index.get(id(old))
    return refit

_MEMO = None # (the worker's search memo, kept open)
_QUEUE = None # (where its events go)

def _reach(x):
    """How far a profile got: solved, a profile, steps found before the first unsolved one"""
    n = next((i for i, st in enumerate(x.steps) if st.status == UNSOLVED), len(x.steps))
    return (x.solved, bool(x.profile_name), n)

def _further(q, p):
    """Whether profile q got further than p (`_reach`)"""
    return _reach(q) > _reach(p)
