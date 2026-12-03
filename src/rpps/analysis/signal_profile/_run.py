"""Profiling a capture: every signal through the chain, in parallel (rpps.analysis.signal_profile)"""
import contextlib
import functools
import time
import warnings
from pathlib import Path

import numpy as np

from ... import _memory
from ... import events
from ...code import sharing
from .. import settings
from ._receive import receive_steps
from ._chain import _Chain
from ._events import SignalEvent
from ._result import FOUND, GUESS, SignalProfile, Step, UNSOLVED

def profile(source, signals=None, freq=None, *, seconds=None, max_seconds=None, blind=True, survey=None, symbols=2**18,
            progress=None, jobs=1, hint=None, paths=None, tags=None, gpu=False, budget=None, blocks=None, block=None, max_blocks=None):
    """Profiles of signals in a capture: [SignalProfile], in the order chosen

    source: an rp.source Source (File, Memory: a live device is best captured into Memory first, as the chains run slower
        than it does). It is read once, `seconds` of it, every chosen signal processed along the way.
    signals: which ones: None (every one the survey finds), an index or indices into the survey, or Signal objects
    freq: instead, the one nearest this frequency (Hz from the capture's centre)
    seconds: how much of the capture each signal's chain runs over (None: 450 blocks of 16384 samples)
    symbols, max_seconds: a signal whose code is not decided yet and that has fewer than `symbols` symbols keeps reading
        past `seconds`, up to `max_seconds` (default 8 x seconds): a narrow signal gets symbols enough for the code scans
        (and the layers inside a code) instead of the few thousand a fixed stretch of a wide capture holds
    blind: run the blind tools where no definition fits (tens of seconds a signal). False: no blind framing, block-code,
        burst or trellis search, no cyclic spectrum (nor a second pass from it), no other readings of a signal
    survey: the rp.analysis.survey of `source` already made (the indices refer to it; it isn't surveyed again)
    progress: called with an rp.analysis.SignalEvent as the work goes: what was found, what is being tried on which signal,
        and each profile as it is final (rpps.events: percent done and time left). progress=print shows it all. One that raises ends the run
    jobs: profile this many signals at once, each in a process with its own reading of the source from where this one
        starts (a File seeks back, Memory starts over). The processes are forked where the platform can, else spawned
        (Windows): `source` and `hint` must then pickle (a hint defined at a module's top level, not a lambda), a script
        needs its `if __name__ == "__main__"` guard, and definitions made in code stay with the parent (the config paths,
        selected tags and effort level go along)
    hint: hint(signal) -> None or {"baud": the symbol rate, "codes": the convolutional definitions to try (names in
        config/fec/conv), "blind": False to skip the blind tools}: what an earlier look at the same signal (another
        capture of it) found, so it is not searched for again
    paths, tags: narrow what is tried to these config paths / tags, for this call (rp.selecting); None: as selected. A
        path may be a directory not added yet: it is added (rp.add_config_path), and stays so. What those definitions
        use from others is still found
    budget: seconds of work a signal: once spent it is not read further, nor read other ways, and says it is unfinished
        (a step under way is finished first)
    gpu: the channel bank (every signal's baseband from one FFT per hop) on the GPU of rpps._accel.gpu() (the host
        without one), with blocks of settings.run.GPU_BLOCK samples. The first call in
        a process compiles the GPU's kernels, seconds. With `jobs` the bank runs once, in this process, and each worker is
        given its signals' channel samples (no worker reads the capture through a bank)
    blocks, block, max_blocks: deprecated (`seconds`, `max_seconds`), and gone the release after"""
    if blocks is not None or block is not None or max_blocks is not None:
        if (seconds is not None and blocks is not None) or (max_seconds is not None and max_blocks is not None):
            raise ValueError("give seconds or blocks, not both")
        warnings.warn("rp.analysis.profile: blocks, block and max_blocks are deprecated, use seconds and max_seconds",
                      DeprecationWarning, stacklevel=2)
    block = 16384 if block is None else block
    count = lambda t: max(1, int(np.ceil(t*source.Fs/block - 1e-9)))
    blocks = (450 if blocks is None else blocks) if seconds is None else count(seconds)
    if max_seconds is not None:
        max_blocks = count(max_seconds)
    narrowed = contextlib.nullcontext()
    if paths is not None or tags is not None:
        from ... import _config
        if paths is not None:
            paths = [_path_name(p) for p in ([paths] if isinstance(paths, str) else paths)]
        narrowed = _config.selecting(_config.KEEP if paths is None else paths, _config.KEEP if tags is None else tags)
    with narrowed, events.watching(progress, SignalEvent):
        return _profile(source, signals, freq, blocks, block, blind, survey, symbols, max_blocks, jobs, hint, gpu, budget=budget)

def _path_name(p):
    """The config path name `p` stands for: a name, or a directory (added when it is not one yet)"""
    from ... import _config
    names = dict(_config.config_paths())
    p = str(p)
    if p in names:
        return p
    d = Path(p)
    if not d.is_dir():
        return p # (refused by `selecting`, which says what there is)
    for name, have in _config.config_paths():
        if Path(have).resolve() == d.resolve():
            return name
    _config.add_config_path(d)
    return next(name for name, have in _config.config_paths() if Path(have) == d)

@sharing() # (the profiles a search loads share their codes)
def _profile(source, signals, freq=None, blocks=450, block=16384, blind=True, survey=None, symbols=2**18, max_blocks=None,
             jobs=1, hint=None, gpu=False, channels=None, prepared=False, budget=None):
    """`profile`, the reading in blocks. channels, prepared: what a worker of `_parallel` is given: the channel samples each
    signal's box comes to, and the signals as `_prepare` made them (merged, refitted)"""
    from ..spectrum.signal import survey as _survey
    cf = float(getattr(source, "cf", 0.0) or 0.0)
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
        return _parallel(source, picked, sv, jobs, dict(blocks=blocks, block=block, blind=blind, symbols=symbols,
                                                        max_blocks=max_blocks, hint=hint, gpu=gpu, budget=budget), index,
                         (read, blocks_n, cap_n))
    if prepared: # (made by the process that gave the channels: its names, its boxes)
        for s in picked:
            index.setdefault(id(s), getattr(s, "index_hint", None))
    else:
        events.emit("trying", "fitting the survey's boxes to their signals")
        picked = _prepare(source, picked, sv, index)

    blocks, cap = blocks_n, cap_n
    look = _Shipped(source)

    def chains_for(sigs, bauds, mods=None, owners=None):
        """Chains for these signals, their channels from one rp.signal.FFTBank (one FFT of the capture a hop for all
        of them), and which bank channel each reads (an index; a worker's, a key of `channels`: its channels came with
        it); mods: the constellations each one's Acquire tries (None: all)"""
        from ...signal import FFTBank
        from ..spectrum.signal import Channel
        given = lambda s: channels is not None and (s.mid, s.width) in channels
        live = [s for s in sigs if not getattr(s, "holds", 0) and not given(s)]
        bank = FFTBank(source.Fs, [(s.mid, s.width) for s in live], gpu=gpu) if live else None
        slot, out, nbank = {}, [], 0
        for s, b, m, own in zip(sigs, bauds, mods or [None]*len(sigs), owners or [None]*len(sigs)):
            ch, key = None, None
            if getattr(s, "holds", 0):
                pass
            elif given(s):
                Fs_out, D, _ = channels[(s.mid, s.width)]
                ch, key = Channel(None, Fs_out, D, 0.0, 0), (s.mid, s.width)
            elif bank is not None:
                ch, key, nbank = Channel(None, bank.Fs_out[nbank], bank.D[nbank], 0.0, 0), nbank, nbank + 1
            h = (hint(s) if hint is not None else None) or {}
            c = _Chain(s, source.Fs, blind and h.get("blind", True), baud=b or h.get("baud"), ch=ch, codes=h.get("codes"),
                       mods=m, named=functools.partial(look, s), cf=getattr(source, "cf", None) or None)
            c.tag = (index.get(id(s)) if own is None else own, cf + s.mid) # (as the survey lists it)
            c.clean = look.clean
            if ch is not None:
                slot[id(c)] = key
            out.append(c)
        return out, bank, slot

    # How far each signal is, 0-1 of settings.run.SHARE's stages: the run's percent is their mean
    far = {}
    def reach(tag, share):
        far[tag] = max(far.get(tag, 0.0), share)
        events.advance(100*sum(far.values())/max(len(picked), len(far), 1))

    def span(tag, lo, hi):
        """events.within for one signal's stage from `lo` to `hi`"""
        n = max(len(picked), len(far), 1)
        base = 100*(sum(far.values()) - far.get(tag, 0.0))/n
        return events.within(base + 100*lo/n, base + 100*hi/n)

    def spent(ch):
        return budget is not None and ch.seconds > budget

    def run(chains, bank, slot, what="the capture"):
        fed = [ch for ch in chains if not ch.dead and id(ch) in slot]
        if not fed:
            return
        def give(ch, y, last=False): # A chain's channel samples as the bank gives them (its stages don't mind the cut)
            if len(y) or last:
                if spent(ch):
                    return
                t0 = time.monotonic()
                with events.on(**_about(ch.tag)):
                    ch.step(y, last=last)
                ch.seconds += time.monotonic() - t0
        def read_one(i):
            total = blocks if i < blocks else cap
            for ch in fed:
                reach(ch.tag, share[0]*min(1.0, (i + 1)/blocks))
            if i + 1 == total or 100*(i + 1)//total != 100*i//total: # (about one a percent)
                # (one signal left, or a worker's one: its own line)
                with events.on(**_about(fed[0].tag)) if len(fed) == 1 else contextlib.nullcontext():
                    events.emit("read", what if len(fed) == 1 else f"{what}, {len(fed)} signals", done=i + 1, total=total)
            events.check()
        given = [ch for ch in fed if isinstance(slot[id(ch)], tuple)] # (a worker's: the bank's output, made before it)
        if given:
            cuts = {slot[id(ch)]: channels[slot[id(ch)]][2] for ch in given} # each input block's samples, then the flush's
            n = max(len(v) for v in cuts.values()) - 1
            for i in range(n):
                if i >= cap:
                    break
                if i >= blocks: # (as below)
                    for ch in [ch for ch in fed if not ch.wants(symbols)]:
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
        for i, blk in enumerate(source(read)):
            if i >= cap:
                break
            if i >= blocks: # Past the common stretch: only the chains still short of a decided code
                for ch in [ch for ch in fed if not ch.wants(symbols)]:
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

    def build(ch):
        s = ch.sig
        j = index.get(id(s))
        name = f"signal {j if j is not None else '?'}: {(cf + s.mid)/1e6:+.4f} MHz, {s.width/1e3:.0f} kHz wide"
        t0 = time.monotonic()
        try:
            with events.on(**_about(ch.tag)), span(ch.tag, share[0], share[0] + share[1]):
                p = ch.profile(name)
        except Exception as e:
            p = SignalProfile(name, s)
            p.add("profile", "building the profile", UNSOLVED, note=f"{type(e).__name__}: {e}")
            return p
        finally:
            ch.seconds += time.monotonic() - t0
        p.seconds = ch.seconds
        reach(ch.tag, share[0] + share[1])
        receive_steps(p, source)
        if getattr(s, "merged", None) and p.steps:
            parts, R = s.merged
            why = (f"each shows one rate, {R/1e3:.6g} kHz, far under its width (a spreading code's period)" if R else
                   "OFDM on one subcarrier grid and one symbol clock across them")
            p.steps.insert(1, Step("box", f"{len(parts)} of the survey's boxes as one signal, {s.width/1e3:.0f} kHz wide: {why}",
                                   GUESS, note="boxes " + ", ".join(f"{m/1e6:+.3f} MHz {w/1e3:.0f} kHz" for m, w in parts)))
        if getattr(s, "refit", None) and p.steps:
            m0, w0 = s.refit
            p.steps.insert(1, Step("box", f"fitted to the signal: centre {(s.mid - m0)/1e3:+.1f} kHz, {s.width/1e3:.0f} kHz wide "
                                          f"(the survey's box {w0/1e3:.0f} kHz)", GUESS,
                                   note="a fine spectrum of the capture (its 95th percentile over time), edges 10 dB under the top"))
        return p

    from ... import _effort
    share = settings.run.SHARE
    chains, bank, slot = chains_for(picked, [None]*len(picked))
    run(chains, bank, slot)
    out = [None]*len(chains)

    def retry(k, p):
        """A good lock no code fits: other readings of it (the runner-up constellation, 2x and 1/2 the rate), the one
        that gets furthest kept (rpps._effort "retries")"""
        ch = chains[k]
        tries = [] if spent(ch) else ch.retries(p, _effort.get("retries"))
        for j, (b, m) in enumerate(tries):
            what = f"{m[0].upper()} instead" if m else f"{b/1e3:.6g} kBd ({b/ch.stream.det.baud:g}x the rate first read)"
            with events.on(**_about(ch.tag)), span(ch.tag, share[0] + share[1], 1.0):
                events.emit("trying", f"another reading: {what}", done=j + 1, total=len(tries))
            events.check()
            # The channel samples the chain already filtered (`near`), not the capture through the bank once more; no blind
            # tools (a find on another reading is a guess of a guess) and no cyclic spectrum (the same samples')
            c = _Chain(ch.sig, source.Fs, False, baud=b, ch=ch.ch, mods=m,
                       named=functools.partial(look, ch.sig), cf=getattr(source, "cf", None) or None)
            c.retry, c.tag = True, ch.tag
            c.blind = True # (retries are a blind run's: the framing search stays on them)
            with events.on(**_about(c.tag)):
                for blk in ch.near:
                    c.step(blk)
                c.step(np.zeros(0, np.complex64), last=True)
            q = build(c)
            ch.seconds += c.seconds
            p.seconds = ch.seconds
            if (q.solved or q.profile_name) and _further(q, p): # (a code or a name: no more steps before the same end)
                q.steps.insert(1, Step("retry", what, GUESS, note="the first reading locked but no code fit: " +
                                       (p.unsolved.what if p.unsolved is not None else "")))
                p, p.seconds = q, ch.seconds
        return p

    def finish(p, tag):
        """p named by a shipped profile where nothing else did, and said to be done"""
        if budget is not None and p.seconds > budget and not p.solved:
            p.add("budget", f"unfinished: {p.seconds:.1f} s spent of {budget:g}", UNSOLVED,
                  note="more of the capture, and other readings of it, were not looked at")
        t0 = time.monotonic()
        with events.on(**_about(tag)):
            q = _named(look, [p])[0]
            q.seconds = p.seconds + time.monotonic() - t0
            p = q
            reach(tag, 1.0)
            events.emit("done", _headline(p), profile=p)
        events.check()
        return p

    # A signal at a time: its profile, and where the chain found no rate (or a doubtful one) and the cyclic spectrum sees
    # one, what a second pass takes; the rest are finished at once
    again, parts, extra = {}, {}, []
    notched = set() # Boxes split at notches a fine spectrum shows: carriers, each listed
    for k, ch in enumerate(chains):
        p = out[k] = build(ch)
        events.check()
        subs = ch.carriers() if not ch.dead and not getattr(ch.sig, "merged", None) else [] # (a merged box: its dips are its own)
        if subs:
            parts[k] = [(s, None) for s in subs]
            notched.add(k)
            continue
        baud = ch.cyclic_rate(p) if not p.solved else None
        if baud:
            subs = ch.split(baud) # A box holding carriers side by side: each of them on its own (its rate acquired
            if len(subs) > 1 or (subs and subs[0].width < 0.7*ch.sig.width): # alone in its channel: the box's line
                parts[k] = [(s, None) for s in subs] # can be a beat between them), or the one carrier a too-wide box holds
                continue
            if not (ch.stream.det is not None and abs(baud - ch.stream.det.baud) < 0.01*baud): # (not the same again)
                again[k] = (ch.sig, baud)
                continue
        out[k] = finish(retry(k, p), ch.tag)
    todo = list(again.values()) + [sb for v in parts.values() for sb in v]
    if todo:
        owners = [chains[k].tag[0] for k in again] + [chains[k].tag[0] for k, v in parts.items() for _ in v]
        redo, bank2, slot2 = chains_for([sb[0] for sb in todo], [sb[1] for sb in todo], owners=owners)
        for k, (_, baud) in again.items():
            with events.on(**_about(chains[k].tag)):
                events.emit("trying", f"{baud/1e3:.6g} kBd from the cyclic spectrum: a second pass")
        for k, v in parts.items():
            with events.on(**_about(chains[k].tag)):
                events.emit("trying", f"its box as {len(v)} carrier{'s'*(len(v) > 1)}: a second pass")
        run(redo, bank2, slot2, what="a second pass")
        split_chains = redo[len(again):]
        second = dict(zip(again, redo[:len(again)]))
        i = 0
        for k, subs in parts.items():
            mine = split_chains[i:i + len(subs)]
            i += len(subs)
            built = [build(c) for c in mine]
            what = (f"one of {len(subs)} carriers the survey's box held side by side" if len(subs) > 1 else
                    "the one carrier in a survey box wider than it")
            why = ("a fine spectrum of the box shows notches between them" if k in notched else
                   "its cyclic spectrum's rate needs well under the box")
            for q, c in zip(built, mine):
                q.steps.insert(1, Step("split", f"{what} ({why})", GUESS))
            box = out[k].name.split(":")[0] # "signal 16": each carrier in it is "signal 16.1", "signal 16.2"...
            for j, q in enumerate(built):
                q.name = f"{box}.{j + 1}: {(cf + q.signal.mid)/1e6:+.4f} MHz, {q.signal.width/1e3:.0f} kHz wide"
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
            extra += [(q, (chains[k].tag[0], cf + q.signal.mid)) for q in more]
            out[k] = finish(out[k], chains[k].tag)
        for k, ch in second.items():
            q = build(ch)
            if _further(q, out[k]):
                q.steps.insert(1, Step("rate", f"{ch.baud/1e3:.6g} kBd from the cyclic spectrum (rpps.analysis.spectrum.cyclic)",
                                       GUESS, note="the first pass found " + (out[k].steps[1].what if len(out[k].steps) > 1
                                                                              else "nothing")))
                out[k] = q
            out[k] = finish(out[k], chains[k].tag)
    out += [finish(q, tag) for q, tag in extra]
    events.advance(100)
    return out

def _will_try():
    """What the search has to try, in words (names only: loading each to say more costs as much as a short capture)"""
    from ... import _config, profile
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

class _Shipped:
    """The shipped profiles of a fixed rate that verify on a signal of `source` (_framed.shipped), each signal's worked
    out once: the chains ask before their blind tools, `_named` at the end"""
    def __init__(self, source, samples=2**22):
        self.source, self.samples = source, samples
        self._x, self._found, self._spectra = None, {}, {} # (the spectra: shared by the signals, rpps _framed._centre)
        self._clean = set() # Signals a linear chain locked onto cleanly

    def clean(self, sig):
        """A linear chain holds `sig` cleanly: it is that carrier, so no profile taking a channel far wider than its box
        (settings.framed.WIDER) is tried on it"""
        self._clean.add((sig.mid, sig.width))

    def __call__(self, sig):
        """[] too where the signal has no band of its own, or the source can't be looked at from its start"""
        if sig is None or getattr(sig, "holds", 0) or not getattr(sig, "width", None) or not hasattr(self.source, "peek"):
            return []
        key = (sig.mid, sig.width)
        if key not in self._found:
            if self._x is None:
                try:
                    self._x = np.asarray(self.source.peek(self.samples))
                except Exception:
                    return []
            from ._framed import shipped
            events.emit("trying", "shipped profiles of a fixed rate")
            self._found[key] = shipped(self._x, float(self.source.Fs), sig.mid, sig.width, budget=self.samples,
                                       spectra=self._spectra, cf=getattr(self.source, "cf", None) or None,
                                       widest=settings.framed.WIDER*sig.width if key in self._clean else None)
        return self._found[key]

def _named(look, profs):
    """Each profile no definition named, tried against the shipped profiles of a fixed rate its box may be (`look`, a
    _Shipped: each on its own channel, named when its own checks verify): a new profile from its channel step on, the
    one whose checks verified named (the linear chain's reading as a note)"""
    todo = [k for k, p in enumerate(profs) if not p.profile_name]
    for k in todo:
        p = profs[k]
        try:
            got = look(p.signal)
        except Exception as e:
            p.add("profile", "the shipped profiles of a fixed rate", UNSOLVED, note=f"{type(e).__name__}: {e}")
            continue
        if not got:
            continue
        name, params, ev = got[0]
        import copy
        sig = copy.copy(p.signal) # (the band the profile decoded, which the box may be a piece of)
        sig.mid, sig.width = float(ev["at"]), float(ev["width"])
        sig.lo, sig.hi = sig.mid - sig.width/2, sig.mid + sig.width/2
        q = SignalProfile(p.name, sig)
        q.symbols, q.det, q.fec = p.symbols, p.det, p.fec
        q.steps = [st for st in p.steps if st.kind in ("channel", "box", "split")][:3] or p.steps[:1]
        checked = ", ".join(f"{s} {ps}/{ps + fs}" for s, (ps, fs) in sorted(ev["checks"].items()))
        others = [t[0] for t in got[1:]]
        q.add("profile", f"{name}: its own receive, from the capture's samples, verifies ({sig.mid/1e6:+.4f} MHz, "
                         f"{sig.width/1e3:.0f} kHz: the band it decoded; the box {p.signal.mid/1e6:+.4f} MHz, "
                         f"{p.signal.width/1e3:.0f} kHz)", FOUND,
              candidates=[(t, 0.0, 0.0) for t in others],
              note=f"checks passed: {checked}" + (f"; the linear chain read: {p.unsolved.kind}: {p.unsolved.what}"
                                                   if p.unsolved is not None else ""))
        q.profile_name, q.profile_params = name, params
        profs[k] = q
    return profs

_JOB = None # What a forked worker of `_parallel` profiles (inherited, not pickled)

def _band(x, Fs, mid, width):
    """x shifted by -mid, filtered to `width` (in frequency) and decimated to about 1.3 x width: (samples, their rate)"""
    y = x*np.exp(-2j*np.pi*mid/Fs*np.arange(len(x)))
    Y = np.fft.fft(y)
    Y[np.abs(np.fft.fftfreq(len(y), 1/Fs)) > width/2] = 0
    D = max(1, int(Fs/(1.3*width)))
    return np.fft.ifft(Y)[::D], Fs/D

def _merge(source, sigs, sv, samples=2**20, gap=0.25, same=0.01, spread=2.0, ofdm_gap=0.5):
    """One spread signal the survey cut into several boxes, profiled as one: the run of adjacent boxes (of the survey `sv`:
    gaps under `gap` of the narrower) round each signal of `sigs` whose cyclic spectra (rpps.analysis.spectrum.cyclic)
    show one rate, the same within `same`, at under 1/`spread` of each box's width. A linear carrier's box is about 1.2
    to 1.35 x its rate; a direct-sequence signal's spectrum has dips (an 802.11b Barker code sums to -1: a dip at its
    centre) the survey splits it at, and every piece shows the spreading code's period (1 MHz, its 11 Mchip/s 4.4 x
    narrower than a piece). Carriers side by side at one rate each fill their own box, and stay apart. Returns `sigs`, a
    signal in such a run as a copy over the union (`merged`: the boxes' (mid, width) and the rate), once. Or OFDM on
    one subcarrier grid and symbol clock (`_one_ofdm`; gaps up to `ofdm_gap` of the wider: subcarriers left empty;
    `merged` then holds no rate)"""
    import copy
    if not sigs or not hasattr(source, "peek") or len(sv) < 2:
        return list(sigs)
    boxes = sorted((s for s in sv if getattr(s, "width", None) and not getattr(s, "holds", 0)), key=lambda s: s.mid)
    def cut(bs, g, of=min):
        out, cur = [], bs[:1]
        for b in bs[1:]:
            a = cur[-1]
            if b.lo - a.hi < g*of(a.width, b.width):
                cur.append(b)
            else:
                out.append(cur)
                cur = [b]
        return out + ([cur] if cur else [])
    keys = {(s.mid, s.width) for s in sigs}
    runs = [r for r in cut(boxes, ofdm_gap, max) if len(r) > 1 and any((q.mid, q.width) in keys for q in r)]
    if not runs:
        return list(sigs)
    try:
        x = np.asarray(source.peek(samples), dtype=np.complex128)
    except Exception:
        return list(sigs)
    if len(x) < 8192:
        return list(sigs)
    Fs = float(source.Fs)
    union = {}
    for r in runs:
        got = _one_ofdm(x, Fs, r)
        if got is not None:
            for part in got:
                m = copy.copy(max(part, key=lambda b: getattr(b, "snr", None) or 0.0))
                m.lo, m.hi = min(b.lo for b in part), max(b.hi for b in part)
                m.mid, m.width = (m.lo + m.hi)/2, m.hi - m.lo
                m.merged = ([(b.mid, b.width) for b in part], None)
                for b in part:
                    union[(b.mid, b.width)] = m
            continue
        for r in cut(r, gap):
            if len(r) < 2:
                continue
            _spread(x, Fs, r, same, spread, union)
    out, seen = [], set()
    for s in sigs:
        m = union.get((s.mid, s.width))
        if m is None:
            out.append(s)
        elif id(m) not in seen:
            seen.add(id(m))
            out.append(m)
    return out

def _spread(x, Fs, r, same, spread, union):
    """_merge's spread-spectrum test on a run of boxes: into `union` when they show one rate far under their widths"""
    import copy
    from ..spectrum.cyclic import features
    rates = []
    for b in r:
        y, F = _band(x, Fs, b.mid, b.width)
        try:
            f = features(y, F)
        except ValueError:
            f = None
        rates.append(None if f is None else f.baud)
    if any(v is None for v in rates):
        return
    R = float(np.median(rates))
    if all(abs(v/R - 1) < same for v in rates) and all(b.width > spread*R for b in r):
        m = copy.copy(max(r, key=lambda b: getattr(b, "snr", None) or 0.0))
        m.lo, m.hi = min(b.lo for b in r), max(b.hi for b in r)
        m.mid, m.width = (m.lo + m.hi)/2, m.hi - m.lo
        m.merged = ([(b.mid, b.width) for b in r], R)
        for b in r:
            union[(b.mid, b.width)] = m

def _one_ofdm(x, Fs, run, grid=0.05, clock=0.05, bin_s=0.5e-6):
    """The runs of `run` (adjacent boxes, in order) that are one OFDM signal: [[boxes]] of two or more, None when no two
    are. Each box's cyclic prefix (rpps.analysis.spectrum.waveform.ofdm) gives its Tu (a system's, when one fits), and
    its correlation at Tu (an exact lag: a phase ramp in frequency) the subcarriers' offset, modulo their spacing, from
    the capture's centre (the box's shift added back), and when its symbols start: that correlation's magnitude pulses
    in each prefix. Boxes of one signal share the Tu, the offset (to `grid` of a spacing) and the pulses (their
    envelopes, in `bin_s` bins, correlate over `clock`). Carriers side by side keep their own grid (a channel raster of
    100 kHz on 15 kHz subcarriers, of 10 MHz LTE carriers 9.9 MHz apart, keeps one grid: the clock tells them) and,
    from different transmitters, their own symbol clock. Not told apart: carriers of one site, time aligned, a gap
    narrower than the gap _merge allows between them. A box between two that agree, too narrow to show a prefix, goes
    with them"""
    from ..spectrum.waveform import ofdm, SYSTEMS
    rows = {name: (tu*1e-6, cp*1e-6) for name, tu, cp in SYSTEMS}
    reads = []
    for b in run:
        y, F = _band(x, Fs, b.mid, b.width)
        try:
            o = ofdm(y, F)
        except Exception:
            o = None
        if o is None or not o.tcp or len(y) < 4*o.tu*F:
            reads.append(None)
            continue
        sys_ = rows.get(o.systems[0][0]) if o.systems else None
        tu, tcp = sys_ if sys_ is not None and abs(sys_[0]/o.tu - 1) < 0.005 else (o.tu, o.tcp)
        f = np.fft.fftfreq(len(y), 1/F)
        later = np.fft.ifft(np.fft.fft(y)*np.exp(2j*np.pi*f*tu)) # y(t + Tu)
        c = (y*np.conj(later))[:len(y) - int(np.ceil(tu*F))]
        off = (-np.angle(np.sum(c))/(2*np.pi*tu) + b.mid) % (1/tu)
        C = max(1, int(round(tcp*F)))
        env = np.abs(np.convolve(c, np.ones(C)/C, mode="same")) # (in a prefix it adds up, elsewhere it doesn't)
        k = (np.arange(len(env))/F/bin_s).astype(np.int64)
        e = np.bincount(k, env)/np.maximum(np.bincount(k), 1)
        reads.append((tu, off, sys_ is not None, e))
    def same(a, b):
        if a is None or b is None or abs(a[0]/b[0] - 1) > 0.01:
            return False
        if a[2] and b[2]: # (the grid, with a system's exact Tu; an estimated one turns the phase across the box)
            df = 1/a[0]
            if abs((a[1] - b[1] + df/2) % df - df/2)*a[0] >= grid:
                return False
        n = min(len(a[3]), len(b[3])) - 2
        if n < 64:
            return False
        u, v = a[3][1:n] - a[3][1:n].mean(), b[3][1:n] - b[3][1:n].mean()
        r = float(np.dot(u, v)/max(np.sqrt(np.dot(u, u)*np.dot(v, v)), 1e-300))
        return r > clock
    out, cur, last = [], [], None
    def close():
        while cur and reads[run.index(cur[-1])] is None:
            cur.pop()
        if len(cur) > 1:
            out.append(list(cur))
    for b, rd in zip(run, reads):
        if rd is None:
            if cur:
                cur.append(b) # (held: kept if a box that agrees follows)
            continue
        if cur and last is not None and same(last, rd):
            cur.append(b)
        else:
            close()
            cur[:] = [b]
        last = rd
    close()
    return out or None

def _refit(source, sigs, samples=2**21, nfft=2**18, drop=10.0, q=95, move=0.08, widths=(0.8, 1.3)):
    """The survey's boxes fitted to their signals in a fine spectrum of the capture: `samples` read once (source.peek),
    the `q`th percentile over time of an `nfft`-bin spectrum (bursts and TDD carriers at their full level), each box's
    edges where it falls `drop` dB under the box's top (at most halfway down to the floor around it, a weak carrier's),
    walking out from its strongest point; a box under 6 dB over that floor keeps the survey's. The survey's own spectrum is
    short and coarse: it places some boxes off their signal (wider, narrower, beside it). A fit that runs out of the
    span looked at (1.5 box widths each side: the signal is part of something wider) or changes the width more than 3x
    keeps the survey's box; so does one that moves the centre under `move` of the width with the width within `widths`
    times (the two measure a carrier differently: occupied power, edges). Returns the boxes, refitted ones as copies
    (`refit` set). Checked by hand on recorded signals: boxes off their one signal mostly move onto it, well placed ones
    seldom move far, and a box's width comes to the carrier's -10 dB width, whatever share of its power the survey's box
    held"""
    import copy
    if not sigs or not hasattr(source, "peek"):
        return list(sigs)
    try:
        x = np.asarray(source.peek(samples))
    except Exception:
        return list(sigs)
    n = 1 << int(np.log2(max(16, min(nfft, len(x)//4))))
    if len(x) < 4*n or n < 4096:
        return list(sigs)
    Fs = float(source.Fs)
    seg = x[:len(x)//n*n].reshape(-1, n)[:16]
    w = np.hanning(n).astype(np.float32)
    P = np.empty((len(seg), n), np.float32)
    for j, v in enumerate(seg):
        P[j] = np.fft.fftshift(np.abs(np.fft.fft(v*w))**2)
    pk = 10*np.log10(np.percentile(P, q, axis=0) + 1e-30)
    del P
    f = np.fft.fftshift(np.fft.fftfreq(n, 1/Fs))
    out = []
    for s in sigs:
        if getattr(s, "holds", 0) or not getattr(s, "width", None) or getattr(s, "merged", None):
            out.append(s)
            continue
        span = np.flatnonzero(np.abs(f - s.mid) <= 1.5*s.width)
        inb = np.flatnonzero(np.abs(f - s.mid) <= s.width/2)
        if len(inb) < 8:
            out.append(s)
            continue
        k = max(1, len(span)//200)
        p = np.convolve(pk[span], np.ones(k)/k, mode="same")
        fs = f[span]
        box = (np.abs(fs - s.mid) <= s.width/2)
        top_i = int(np.flatnonzero(box)[np.argmax(p[box])])
        # Down `drop` dB, but not into the floor (the span's lowest): a weak carrier's edges are halfway down to it
        hi90, floor = np.percentile(p[box], 90), np.percentile(p, 10)
        if hi90 - floor < 6.0: # (too weak over the floor to place its edges)
            out.append(s)
            continue
        thr = max(hi90 - drop, floor + 0.5*(hi90 - floor))
        a = top_i
        while a > 0 and p[a - 1] > thr:
            a -= 1
        b = top_i
        while b < len(p) - 1 and p[b + 1] > thr:
            b += 1
        mid, width = 0.5*(fs[a] + fs[b]), fs[b] - fs[a]
        rest = box.copy()
        rest[a:b + 1] = False
        # More in the box than this signal (carriers side by side: the notch split's to cut, not this to drop)
        others = np.count_nonzero(p[rest] > thr) > 0.1*np.count_nonzero(box)
        wide = width > 2*s.width and abs(mid - s.mid) > 0.2*s.width # (widened far and moved: into a neighbour)
        if others or wide or a == 0 or b == len(p) - 1 or not (s.width/3 <= width <= 3*s.width) or \
           (abs(mid - s.mid) < move*s.width and widths[0] <= width/s.width <= widths[1]):
            out.append(s)
            continue
        r = copy.copy(s)
        r.mid, r.width = float(mid), float(width)
        r.lo, r.hi = r.mid - r.width/2, r.mid + r.width/2
        r.refit = (s.mid, s.width)
        out.append(r)
    return out

def _prepare(source, picked, sv, index):
    """The signals as `profile` runs them: one spread signal the survey cut into boxes merged, each box fitted to its signal; `index`
    gets the survey place of the new ones (their names)"""
    merged = _merge(source, picked, sv) # (one spread signal over several boxes: their union)
    for m in merged:
        if getattr(m, "merged", None) and id(m) not in index:
            index[id(m)] = min((i for i, b in enumerate(sv) if (b.mid, b.width) in m.merged[0]), default=None)
    refit = _refit(source, merged) # (each process its own: the survey's boxes are what it is given)
    for old, new in zip(merged, refit):
        if new is not old:
            index[id(new)] = index.get(id(old))
    return refit

def _parallel(source, picked, sv, jobs, kw, index, eff):
    """profile() of `picked` in `jobs` processes (forked, else spawned), results in their order: a box split into
    carriers gives more, listed after. A task is a batch of signals read through one channel bank, a batch a process (a
    task a signal would read and transform the whole capture once for each), the signals dealt out widest last so the
    batches cost alike. With `gpu` the capture goes through the GPU bank once, here, after
    the workers are forked (a fork copies the GPU runtime's mappings, which is slow), and each worker is given its
    signal's channel samples; else each worker reads the capture through a bank of its signal's channel"""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from ... import _config, _effort
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    start = getattr(source, "cur_samp", None)
    events.emit("trying", "fitting the survey's boxes to their signals")
    picked = _prepare(source, picked, sv, index) # (all together, as one process does: a merged box is one signal)
    for s in picked:
        s.index_hint = index.get(id(s))
    jobs = max(1, min(jobs, len(picked)))
    gpu = kw.get("gpu") and hasattr(source, "peek") and method == "fork"
    own = {**kw, "prepared": True}
    if gpu:
        read, blocks, cap = eff
        own.update(blocks=blocks, block=read, max_blocks=cap, gpu=False)
    ctx = mp.get_context(method)
    queue = ctx.Queue() if events.watched() else None
    job = (source, start, sv, own) # (forked: inherited; spawned: pickled)
    with ProcessPoolExecutor(jobs, mp_context=ctx, initializer=_parallel_init,
                             initargs=(job, _config.state(), _effort.level(), queue)) as ex:
        channels = {}
        if gpu:
            ex.submit(int).result() # (the workers forked before the GPU is touched)
            events.emit("read", f"the capture on the GPU, {len(picked)} signals")
            channels = _extract(source, picked, read, cap)
        if start is not None and hasattr(source, "seek"):
            source.seek(start)
        # The longest first (what a signal costs follows its channel's samples; without them, a narrow one reads longest)
        # so the workers are never left with one slow signal
        key = lambda s: (s.mid, s.width)
        cost = lambda s: sum(len(a) for a in channels[key(s)][2]) if key(s) in channels else -(s.width or 0)
        # (each signal's share of the run: by its channel's samples, else equal)
        weight = [max(cost(s), 0) or 1 for s in picked] if channels else [1]*len(picked)
        at = {id(s): k for k, s in enumerate(picked)}
        order = sorted(picked, key=cost, reverse=True)
        # (with the bank's output made here, a task has nothing to share: one a signal, the longest first)
        batches = [[s] for s in order] if channels else [b for b in (order[i::jobs] for i in range(jobs)) if b]
        asked = [ex.submit(_parallel_part, k, b, {key(s): channels[key(s)] for s in b if key(s) in channels} or None)
                 for k, b in enumerate(batches)]
        weight = [sum(weight[at[id(s)]] for s in b) for b in batches]
        try:
            _wait(asked, queue, weight)
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        first, extra = {}, {} # (a task's profiles: its signals', then what their boxes split into)
        for b, f in zip(batches, asked):
            out = f.result()
            first.update({id(s): p for s, p in zip(b, out)})
            extra[id(b[0])] = out[len(b):]
    return [first[id(s)] for s in picked] + [p for s in picked for p in extra.get(id(s), [])]

def _wait(futures, queue, weight):
    """Until every task is done, its events given here as they come. Each task ends with a None on the queue, so none
    of its events is left behind"""
    import queue as Q
    from concurrent.futures import FIRST_EXCEPTION, wait
    if queue is None:
        wait(futures, return_when=FIRST_EXCEPTION)
        for f in futures:
            if f.done():
                f.result()
        return
    left, far = len(futures), [0.0]*len(weight)
    while left:
        try:
            item = queue.get(timeout=0.1)
        except Q.Empty:
            for f in futures: # (a worker that died sends no end)
                if f.done():
                    f.result()
            continue
        if item is None:
            left -= 1
        else:
            k, ev = item
            far[k] = ev.percent
            events.advance(sum(w*f for w, f in zip(weight, far))/sum(weight))
            events.forward(ev)
            events.check()

def _extract(source, sigs, read, cap):
    """{(mid, width): (Fs_out, D, [the channel's samples from each block of the capture, then from the flush])} of the signals
    with a channel, from one bank (on the GPU), over the stretch `profile` plans to read"""
    from ...signal import FFTBank
    live = [s for s in sigs if not getattr(s, "holds", 0)]
    if not live:
        return {}
    bank = FFTBank(source.Fs, [(s.mid, s.width) for s in live], gpu=True)
    n, total = read*cap, source._total() if hasattr(source, "_total") else None
    _memory.need(8*sum(bank.Fs_out)/source.Fs*(n if total is None else min(n, total)),
                 f"the channels of {len(live)} signals", "profile fewer signals or seconds at once, or gpu=False")
    cuts = [[] for _ in live]
    for i, blk in enumerate(source(read)):
        if i >= cap:
            break
        for j, o in enumerate(bank.step(blk.data)):
            cuts[j].append(o)
    for j, o in enumerate(bank.flush()):
        cuts[j].append(o)
    return {(s.mid, s.width): (bank.Fs_out[j], bank.D[j], cuts[j]) for j, s in enumerate(live)}

_MEMO = None # (the worker's search memo, kept open)
_QUEUE = None # (where its events go)

def _parallel_init(job, config, effort, queue):
    """In each of profile()'s processes: its job, and the parent's definitions and effort (a spawned one starts without)"""
    global _JOB, _MEMO, _QUEUE
    from ... import _config, _effort
    _JOB, _QUEUE = job, queue
    _config.restore(config)
    _effort.set_effort(effort)
    # (one search memo for the worker's life: what a search loads, the profiles and the block codes, is loaded once however
    # many signals it is given, one at a time)
    _MEMO = sharing()
    _MEMO.__enter__()

def _parallel_part(k, sigs, channels):
    """A batch of signals (already merged and fitted), and with `channels` their channel samples"""
    source, start, sv, kw = _JOB
    if start is not None and hasattr(source, "seek"):
        source.seek(start)
    try:
        with events.watching(None if _QUEUE is None else lambda ev: _QUEUE.put((k, ev)), SignalEvent):
            return _profile(source, sigs, survey=sv, channels=channels, **kw)
    finally:
        if _QUEUE is not None:
            _QUEUE.put(None)

def _reach(x):
    """How far a profile got: solved, a profile, steps found before the first unsolved one"""
    n = next((i for i, st in enumerate(x.steps) if st.status == UNSOLVED), len(x.steps))
    return (x.solved, bool(x.profile_name), n)

def _further(q, p):
    """Whether profile q got further than p (`_reach`)"""
    return _reach(q) > _reach(p)
