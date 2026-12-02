"""Profiling a capture: every signal through the chain, in parallel (rpps.analysis.signal_profile)"""
import functools

import numpy as np

from ...code import sharing
from .. import settings
from ._receive import receive_steps
from ._chain import _Chain
from ._result import FOUND, GUESS, SignalProfile, Step, UNSOLVED

@sharing() # (the profiles a search loads share their codes)
def profile(source, signals=None, freq=None, blocks=450, block=16384, blind=True, survey=None, symbols=2**18,
            max_blocks=None, progress=None, jobs=1, hint=None, paths=None, tags=None, device=False, channels=None, prepared=False):
    """Profiles of signals in a capture: [SignalProfile], in the order chosen

    source: an rp.source Source (File, Memory: a live device is best captured into Memory first, as the chains run slower
        than it does). It is read once, `blocks` blocks of `block` samples, every chosen signal processed along the way.
    symbols, max_blocks: a signal whose code is not decided yet and that has fewer than `symbols` symbols keeps reading
        past `blocks`, up to `max_blocks` (default 8 x blocks): a narrow signal gets symbols enough for the code scans
        (and the layers inside a code) instead of the few thousand a fixed stretch of a wide capture holds
    signals: which ones: None (every one the survey finds), an index or indices into the survey, or Signal objects
    freq: instead, the one nearest this frequency (Hz from the capture's centre)
    survey: the rp.analysis.survey of `source` already made (the indices refer to it; it isn't surveyed again)
    blind: run the blind tools where no definition fits (tens of seconds a signal)
    progress: called as progress(stage, done, total, left) as the work goes: stage "read" (blocks read of the stretch
        planned: `blocks`, then `max_blocks` once some chains read on; `left` the chains still reading), "build" (profiles
        built of the signals), and "again" / "build again" for a second pass at a rate the cyclic spectrum gives
    jobs: profile the signals in this many processes, each with its share of the signals and its own reading of the
        source from where this one starts (a File seeks back, Memory starts over). With jobs > 1 `progress` is called as
        ("parallel", groups done, jobs, groups left). The processes are forked where the platform can, else spawned
        (Windows): `source` and `hint` must then pickle (a hint defined at a module's top level, not a lambda), a script
        needs its `if __name__ == "__main__"` guard, and definitions made in code stay with the parent (the config paths,
        selected tags and effort level go along)
    hint: hint(signal) -> None or {"baud": the symbol rate, "codes": the convolutional definitions to try (names in
        config/fec/conv), "blind": False to skip the blind tools}: what an earlier look at the same signal (another
        capture of it) found, so it is not searched for again
    paths, tags: narrow what is tried to these config paths / tags, for this call (rp.selecting); None: as selected
    device: the channel bank (every signal's baseband from one FFT per hop) on the GPU of rpps._accel.device() (CuPy; the host
        without one): about ten times the host's speed, with blocks of settings.run.DEVICE_BLOCK samples (the limits above keep
        their sample counts). The first call in a process compiles the GPU's kernels, seconds. With `jobs` the bank runs once, in
        this process, and each worker is given its signals' channel samples (no worker reads the capture through a bank)
    channels, prepared: what a worker of that is given (`_parallel`): the channel samples each signal's box comes to, and the
        signals as `profile` made them (merged, refitted): not to be given by a caller"""
    if paths is not None or tags is not None:
        from ... import _config
        with _config.selecting(_config.KEEP if paths is None else paths, _config.KEEP if tags is None else tags):
            return profile(source, signals, freq, blocks, block, blind, survey, symbols, max_blocks, progress, jobs, hint,
                           device=device, channels=channels, prepared=prepared)
    from ..spectrum.signal import survey as _survey
    tell = progress or (lambda *a: None)
    sv = survey if survey is not None else None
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
    step = max(1, settings.run.DEVICE_BLOCK//block) if device else 1
    read, blocks_n, cap_n = block*step, -(-blocks//step), -(-cap//step)
    if jobs > 1 and len(picked) > 1 and channels is None:
        return _parallel(source, picked, sv, jobs, tell, dict(blocks=blocks, block=block, blind=blind, symbols=symbols,
                                                               max_blocks=max_blocks, hint=hint, device=device), index,
                         (read, blocks_n, cap_n))
    if prepared: # (made by the process that gave the channels: its names, its boxes)
        for s in picked:
            index.setdefault(id(s), getattr(s, "index_hint", None))
    else:
        picked = _prepare(source, picked, sv, index)

    blocks, cap = blocks_n, cap_n
    look = _Shipped(source)

    def chains_for(sigs, bauds, mods=None):
        """Chains for these signals, their channels from one rp.signal.FFTBank (one FFT of the capture a hop for all
        of them), and which bank channel each reads (an index; a worker's, a key of `channels`: its channels came with
        it); mods: the constellations each one's Acquire tries (None: all)"""
        from ...signal import FFTBank
        from ..spectrum.signal import Channel
        given = lambda s: channels is not None and (s.mid, s.width) in channels
        live = [s for s in sigs if not getattr(s, "holds", 0) and not given(s)]
        bank = FFTBank(source.Fs, [(s.mid, s.width) for s in live], device=device) if live else None
        slot, out, nbank = {}, [], 0
        for s, b, m in zip(sigs, bauds, mods or [None]*len(sigs)):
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
            if ch is not None:
                slot[id(c)] = key
            out.append(c)
        return out, bank, slot

    def run(chains, bank, slot, stage="read"):
        fed = [ch for ch in chains if not ch.dead and id(ch) in slot]
        if not fed:
            return
        def give(ch, y, last=False): # A chain's channel samples as the bank gives them (its stages don't mind the cut)
            if len(y) or last:
                ch.step(y, last=last)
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
                tell(stage, i + 1, blocks if i < blocks else cap, len(fed))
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
            tell(stage, i + 1, blocks if i < blocks else cap, len(fed))
        outs = bank.flush(active=[slot[id(ch)] for ch in fed]) # The end of the stream for those still reading
        for ch in fed:
            give(ch, outs[slot[id(ch)]], last=True)

    def build(ch):
        s = ch.sig
        j = index.get(id(s))
        name = f"signal {j if j is not None else '?'}: {s.mid/1e6:+.3f} MHz, {s.width/1e3:.0f} kHz wide"
        try:
            p = ch.profile(name)
        except Exception as e:
            p = SignalProfile(name, s)
            p.add("profile", "building the profile", UNSOLVED, note=f"{type(e).__name__}: {e}")
            return p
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

    chains, bank, slot = chains_for(picked, [None]*len(picked))
    run(chains, bank, slot)
    out = []
    for k, ch in enumerate(chains):
        out.append(build(ch))
        tell("build", k + 1, len(chains), len(chains) - k - 1)
    # Where the chain found no rate (or a doubtful one) and the cyclic spectrum sees one: a second pass at that rate
    again, parts, extra = {}, {}, []
    notched = set() # Boxes split at notches a fine spectrum shows: carriers, each listed
    for k, (ch, p) in enumerate(zip(chains, out)):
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
            elif not (ch.stream.det is not None and abs(baud - ch.stream.det.baud) < 0.01*baud): # (not the same again)
                again[k] = (ch.sig, baud)
    todo = list(again.values()) + [sb for v in parts.values() for sb in v]
    if todo:
        redo, bank2, slot2 = chains_for([sb[0] for sb in todo], [sb[1] for sb in todo])
        run(redo, bank2, slot2, stage="again")
        split_chains = redo[len(again):]
        again = dict(zip(again, redo[:len(again)]))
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
                q.name = f"{box}.{j + 1}: {q.signal.mid/1e6:+.3f} MHz, {q.signal.width/1e3:.0f} kHz wide"
            best = max(range(len(built)), key=lambda j: _reach(built[j]))
            first = out[k]
            # A box the notches split is not a signal itself, unless it solved as one and no piece did (a dip in one
            # carrier's spectrum)
            cut = k in notched and not (first.solved and not any(q.solved for q in built))
            if cut or _further(built[best], first):
                out[k] = built[best]
            # The rest, where they solved or went further than the box did (a piece that got nowhere is a lump of a
            # carrier's spectrum, or one the box's own profile already said as much of)
            # (carriers a notch separates are each a signal: all listed)
            extra += [q for j, q in enumerate(built) if out[k] is not q and (cut or q.solved or _further(q, first))]
        for j, (k, ch) in enumerate(again.items()):
            q = build(ch)
            tell("build again", j + 1, len(again), len(again) - j - 1)
            if _further(q, out[k]):
                q.steps.insert(1, Step("rate", f"{ch.baud/1e3:.6g} kBd from the cyclic spectrum (rpps.analysis.spectrum.cyclic)",
                                       GUESS, note="the first pass found " + (out[k].steps[1].what if len(out[k].steps) > 1
                                                                              else "nothing")))
                out[k] = q
    # A good lock no code fits: other readings of it (the runner-up constellation, 2x and 1/2 the rate), the one that
    # gets furthest kept (rpps._effort "retries")
    from ... import _effort
    tries = [(k, b, m) for k, ch in enumerate(chains) if k not in again and k not in parts
             for b, m in ch.retries(out[k], _effort.get("retries"))]
    if tries:
        # Another reading of the signal the chain already filtered: its channel samples again (`near`), not the capture through
        # the bank once more; no blind tools (a find on another reading is a guess of a guess) and no cyclic spectrum (the same samples')
        redo = []
        for k, b, m in tries:
            c = _Chain(chains[k].sig, source.Fs, False, baud=b, ch=chains[k].ch, mods=m,
                       named=functools.partial(look, chains[k].sig), cf=getattr(source, "cf", None) or None)
            c.retry = True
            for blk in chains[k].near:
                c.step(blk)
            c.step(np.zeros(0, np.complex64), last=True)
            redo.append(c)
        for j, ((k, b, m), c) in enumerate(zip(tries, redo)):
            q = build(c)
            tell("build retry", j + 1, len(tries), len(tries) - j - 1)
            if (q.solved or q.profile_name) and _further(q, out[k]): # (a code or a name: no more steps before the same end)
                what = f"{m[0].upper()} instead" if m else f"{b/1e3:.6g} kBd ({b/chains[k].stream.det.baud:g}x the rate first read)"
                q.steps.insert(1, Step("retry", what, GUESS, note="the first reading locked but no code fit: " +
                                       (out[k].unsolved.what if out[k].unsolved is not None else "")))
                out[k] = q
    out = _named(look, out + extra)
    return out

class _Shipped:
    """The shipped profiles of a fixed rate that verify on a signal of `source` (_framed.shipped), each signal's worked
    out once: the chains ask before their blind tools, `_named` at the end"""
    def __init__(self, source, samples=2**22):
        self.source, self.samples = source, samples
        self._x, self._found, self._spectra = None, {}, {} # (the spectra: shared by the signals, rpps _framed._centre)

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
            self._found[key] = shipped(self._x, float(self.source.Fs), sig.mid, sig.width, budget=self.samples,
                                       spectra=self._spectra, cf=getattr(self.source, "cf", None) or None)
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

def _parallel(source, picked, sv, jobs, tell, kw, index, eff):
    """profile() of `picked` in `jobs` processes (forked, else spawned): the signals dealt round robin, results in their
    order. With `device` the capture goes through the GPU bank once, here, after the workers are forked (a fork copies
    the GPU runtime's mappings, which is slow), and each worker is given its signals' channel samples; else each worker
    reads the capture through a bank of its own signals' channels"""
    import multiprocessing as mp
    from ... import _config, _effort
    jobs = min(jobs, len(picked))
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    if not (kw.get("device") and hasattr(source, "peek") and method == "fork"):
        return _parallel_banks(source, picked, sv, jobs, tell, kw, method)
    picked = _prepare(source, picked, sv, index)
    for s in picked:
        s.index_hint = index.get(id(s))
    start = getattr(source, "cur_samp", None)
    read, blocks, cap = eff
    own = {**kw, "blocks": blocks, "block": read, "max_blocks": cap, "device": False, "prepared": True}
    job = (source, start, None, sv, own) # (forked: inherited)
    with mp.get_context(method).Pool(jobs, initializer=_parallel_init, initargs=(job, _config.state(), _effort.level())) as pool:
        channels = _extract(source, picked, read, cap)
        if start is not None and hasattr(source, "seek"):
            source.seek(start)
        # One signal a task, the longest first (what a signal costs follows its channel's samples: a narrow one reads longest), so
        # the workers are never left with one slow group
        size = lambda s: sum(len(a) for a in channels[(s.mid, s.width)][2]) if (s.mid, s.width) in channels else 0
        order = sorted(picked, key=size, reverse=True)
        asked = [(s, pool.apply_async(_parallel_part_channels, ([s], {(s.mid, s.width): channels[(s.mid, s.width)]}
                                                                     if (s.mid, s.width) in channels else {}))) for s in order]
        out = {}
        for done, (s, a) in enumerate(asked, 1):
            out[id(s)] = a.get()[0]
            tell("parallel", done, len(asked), len(asked) - done)
    return [out[id(s)] for s in picked]

def _extract(source, sigs, read, cap):
    """{(mid, width): (Fs_out, D, [the channel's samples from each block of the capture, then from the flush])} of the signals
    with a channel, from one bank (on the GPU), over the stretch `profile` plans to read"""
    from ...signal import FFTBank
    live = [s for s in sigs if not getattr(s, "holds", 0)]
    if not live:
        return {}
    bank = FFTBank(source.Fs, [(s.mid, s.width) for s in live], device=True)
    cuts = [[] for _ in live]
    for i, blk in enumerate(source(read)):
        if i >= cap:
            break
        for j, o in enumerate(bank.step(blk.data)):
            cuts[j].append(o)
    for j, o in enumerate(bank.flush()):
        cuts[j].append(o)
    return {(s.mid, s.width): (bank.Fs_out[j], bank.D[j], cuts[j]) for j, s in enumerate(live)}

def _parallel_banks(source, picked, sv, jobs, tell, kw, method):
    """Each worker reads the capture through a bank of its own signals' channels"""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from ... import _config, _effort
    groups = [picked[k::jobs] for k in range(jobs)]
    job = (source, getattr(source, "cur_samp", None), groups, sv, kw) # (forked: inherited; spawned: pickled)
    out = {}
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context(method), initializer=_parallel_init,
                             initargs=(job, _config.state(), _effort.level())) as ex:
        futs = {ex.submit(_parallel_part, k): k for k in range(jobs)}
        for done, f in enumerate(as_completed(futs), 1):
            for s, p in zip(groups[futs[f]], f.result()):
                out[id(s)] = p
            tell("parallel", done, jobs, jobs - done)
    return [out[id(s)] for s in picked]

_MEMO = None # (the worker's search memo, kept open)

def _parallel_init(job, config, effort):
    """In each of profile()'s processes: its job, and the parent's definitions and effort (a spawned one starts without)"""
    global _JOB, _MEMO
    from ... import _config, _effort
    _JOB = job
    _config.restore(config)
    _effort.set_effort(effort)
    # (one search memo for the worker's life: what a search loads, the profiles and the block codes, is loaded once however
    # many signals it is given, one at a time)
    _MEMO = sharing()
    _MEMO.__enter__()

def _parallel_part(k):
    source, start, groups, sv, kw = _JOB
    if start is not None and hasattr(source, "seek"):
        source.seek(start)
    return profile(source, signals=groups[k], survey=sv, **kw)

def _parallel_part_channels(group, channels):
    """A worker given its signals (already merged and fitted) and their channel samples"""
    source, start, _, sv, kw = _JOB
    if start is not None and hasattr(source, "seek"):
        source.seek(start)
    return profile(source, signals=group, survey=sv, channels=channels, **kw)

def _reach(x):
    """How far a profile got: solved, a profile, steps found before the first unsolved one"""
    n = next((i for i, st in enumerate(x.steps) if st.status == UNSOLVED), len(x.steps))
    return (x.solved, bool(x.profile_name), n)

def _further(q, p):
    """Whether profile q got further than p (`_reach`)"""
    return _reach(q) > _reach(p)
