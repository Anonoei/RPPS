"""The code of locked symbols: what was found, what may be built on it, and the searches when nothing fits (rpps.analysis.identify.capture)"""
import numpy as np
from pysdrlib import units

from .... import events
from ....profile.steps import code_kind
from ....sync.rolloff import measured_rolloff
from ... import settings
from ._framed import _load, _run, _searches, _weak, deeper, evidence, framed, ties
from ._frames import frame_steps, framed_product, repeated_product, word_named, word_profile
from ._measures import _strong, esn0_gap
from ._result import FOUND, GUESS, UNSOLVED, SignalID, _code_steps, _guess_steps, weights


def could_check(steps, found):
    """Whether profile steps add, to those found, something that could have checked them (a block code, framing, a link
    layer): one that does and passed nothing is not "a profile with no check", its check just never passed here"""
    def all_of(ss):
        for s in ss:
            yield s
            for b in (s.get("branches") or {}).values():
                yield from all_of(b.get("steps", []) if isinstance(b, dict) else b if isinstance(b, list) else [])
    def checking(ss):
        return sum("link" in s or code_kind(s) in ("block", "fec") or s.get("sync") in ("find_word", "find_period", "burst")
                   or bool((s.get("message") or {}).get("check")) for s in all_of(ss))
    return checking(steps) > checking(found)

def too_short(fec, det):
    """Why the blind tools did not run"""
    need = settings.streams.MIN_SYMBOLS
    time = f" (about {need/det.baud:.2g} s of capture)" if det is not None and det.baud else ""
    return f"the blind tools did not run: {fec.blind_short} symbols, {need} needed{time}"

def linear_steps(chain, name):
    from .... import symbol
    sig = chain.sig
    p = SignalID(name, sig)
    p.symbols = chain.nsym
    ch = getattr(chain, "ch", None)
    snr = f", SNR {sig.snr:.1f} dB in band" if getattr(sig, "snr", None) is not None else ""
    if ch is None and getattr(sig, "holds", 0):
        p.add("band", f"{units.format(sig.mid, 'Hz', precision=3, prefix='M', sign=True)}, {units.format(sig.width, 'Hz', precision=0, prefix='k')} wide, holding {sig.holds} other signals")
        p.add("demodulate", "nothing: a raised noise floor (a satellite transponder's noise and intermodulation) under "
                            "the signals it holds, each profiled on its own")
        return p
    if ch is None:
        p.add("channel", f"{units.format(sig.mid, 'Hz', precision=3, prefix='M', sign=True)}, {units.format(sig.width, 'Hz', precision=0, prefix='k')} wide", UNSOLVED,
              note=f"{chain.errors[0][0]}: {chain.errors[0][1]}")
        return p
    p.add("channel", f"shift {units.format(-sig.mid, 'Hz', precision=4, prefix='M', sign=True)}, filter to {units.format(sig.width, 'Hz', precision=0, prefix='k')}{snr}, decimate /{ch.decimation} "
                     f"-> {ch.Fs/1e6:.4g} MS/s")
    det = chain.stream.det
    p.det = det
    failed = {stage: (e, tb) for stage, e, tb in chain.errors}
    if det is None:
        why = f"{type(failed['acquire / timing'][0]).__name__}: {failed['acquire / timing'][0]}" if "acquire / timing" in failed \
            else "no symbol-rate line stood out: noise, analog, a burst too short, or not a linear modulation"
        p.add("acquire", "symbol rate and modulation", UNSOLVED, note=why)
        return p
    scores = sorted((det.scores or {}).items(), key=lambda t: -t[1])
    doubt = det.margin < 0.1
    # The rate itself: Acquire takes one after max_wait even when no rate line stood out, and a signal can't be
    # narrower than its symbol rate (the survey's width runs a little under it at small roll-offs)
    rate_doubt = []
    if det.line is not None and det.line < chain.acq.lock:
        rate_doubt.append(f"no symbol-rate line stood out (the strongest {det.line:.1f}x its floor, {chain.acq.lock:g}x "
                          "needed): the rate was taken anyway")
    if sig.width < settings.measures.RATE_WIDTH*det.baud:
        rate_doubt.append(f"the signal is {units.format(sig.width, 'Hz', precision=0, prefix='k')} wide, narrower than this rate")
    # The fit: symbols far noisier than the band is strong weren't locked onto this constellation at this rate
    want, gap = esn0_gap(sig, det)
    fit_doubt = []
    if gap is not None and gap > settings.measures.ESN0_GAP:
        fit_doubt.append(f"Es/N0 {det.esn0:.1f} dB is {gap:.1f} dB under the {want:.1f} dB the band's SNR gives at this "
                         "rate: the symbols don't sit on this constellation (not linear, a wrong rate, one not tried "
                         "such as 64APSK or 64QAM, carriers on top of each other, bursts, or OFDM)")
    q = "" if det.esn0 is None else f", Es/N0 {det.esn0:.1f} dB"
    if getattr(det, "drift", None):
        q += f", carrier drifting {det.drift/1e3:+.3g} kHz/s"
    ro = "" if getattr(det, "rolloff", None) is None else f" (edges {det.rolloff:.2f})"
    p.add("acquire", f"{det.mod.upper()} at {det.baud/1e6:.6g} MBd (sps {det.sps:.4f}), roll-off {det.beta}{ro}, "
                     f"CFO {units.format(det.cfo, 'Hz', precision=2, prefix='k', sign=True)}{q}",
          detail={"mod": det.mod, "baud": det.baud, "sps": det.sps, "beta": det.beta, "rolloff": getattr(det, "rolloff", None),
                  "cfo": det.cfo, "esn0": det.esn0, "drift": getattr(det, "drift", None),
                  "esn0_expected": want, "esn0_gap": gap, "scores": dict(scores), "margin": det.margin},
          note="; ".join((["rate doubtful: " + ", ".join(rate_doubt)] if rate_doubt else []) +
                         (["fit doubtful: " + ", ".join(fit_doubt)] if fit_doubt else []) +
                         [("doubtful: " if doubt else "") + "log-likelihood per symbol " +
                          ", ".join(f"{m} {s:.3f}" for m, s in scores)]))
    rate_doubt = rate_doubt + fit_doubt # Either way a weak code fitting these symbols is no evidence
    chain.locked = gap is not None and not rate_doubt and not doubt # (rate_doubt holds the fit's doubts too)
    if chain.locked and chain.clean is not None:
        chain.clean(sig)
    for stage in ("carrier", "fec"):
        if stage in failed:
            p.add(stage, "failed", UNSOLVED, note=f"{type(failed[stage][0]).__name__}: {failed[stage][0]}")
            return p
    p.add("timing", f"matrix matched filter, RRC {det.beta}, symbol instants tracked block by block")
    nth = {1: "1st", 2: "2nd", 3: "3rd"}.get(det.M, f"{det.M}th")
    p.add("carrier", f"feed-forward: {units.format(det.cfo, 'Hz', precision=2, prefix='k', sign=True)} off, phase by the {nth} power over 64 symbols")
    fec = chain.stream.est.get("fec")
    p.fec = fec
    c = symbol.load_or_generate(det.mod)
    weak = fec is not None and fec.found and rate_doubt and not _strong(fec)
    # A code no profile has is a fit and no more (a short code fits much that is not it): a profile whose unique word
    # is in the frames and whose own checks pass goes first
    if fec is not None and fec.found and not fec.profile_name and chain.blind and chain.syms and word_named(chain, p, det):
        return p
    if fec is not None and fec.found and not weak:
        p.profile_name, p.profile_params = fec.profile_name, fec.profile_params
        _code_steps(p, fec, c)
        if fec.profile_name and chain.raw:
            deeper_profile(chain, p, fec, det)
        elif chain.syms:
            near_profile(chain, p, fec, det, c)
        # Inner finds the steps don't hold: blind ones, and a configured RS code with nothing to align it by
        extra = [h for h in fec.inner if h.kind != "rs" or "pattern" not in h.params]
        if extra:
            _guess_steps(p, extra)
        elif not fec.complete:
            p.add("payload", "what the code carries", UNSOLVED,
                  note=f"the capture ended before enough symbols to look inside the code ({fec.n} used)")
        elif not fec.inner and not fec.profile_name:
            v = getattr(fec, "payload", None)
            note = ("no RS code (configured or blind), binary block code, scrambler or HDLC framing found inside"
                    if chain.fec.blind and not fec.blind_short else
                    "nothing configured inside" + (f"; {too_short(fec, det)}" if fec.blind_short else
                                                   "; AcquireFEC(blind=True) looks further"))
            if v is not None and v.kind == "random-looking":
                note = f"nothing inside: the bits it carries are random-looking ({v.why})"
            p.add("payload", "what the code carries", UNSOLVED, note=note)
        return p
    if fec is None or (not fec.found and not fec.complete and fec.report is None):
        p.add("fec", "still acquiring", UNSOLVED, note=f"{fec.n if fec else chain.nsym} symbols: fewer than it needs")
        return p
    try:
        fr = framed(np.concatenate(chain.raw), det, measured=chain.seen(det)) if chain.raw else []
    except Exception as e:
        fr = []
        p.add("frame", "framed profiles", UNSOLVED, note=f"{type(e).__name__}: {e}")
    unverified = [t[0] for t in fr if not t[6]["verified"]]
    # Headers that only read are no evidence (a PLS code decodes any word); a check that keeps failing is evidence
    # against (DVB-S2's PLS read 11 of 12 times on 802.15.4 chips, its BBHEADER CRC never)
    fr = [t for t in fr if t[6]["verified"] and not t[6]["refuted"]]
    if fr:
        name, heads, n, inverted, params, ids, ev = fr[0]
        p.profile_name, p.profile_params, p.inverted = name, params, bool(inverted)
        p.add("spectrum", "inverted: the symbols conjugated before the profile" if inverted else "normal",
              note=f"the frame preamble turns {'backward' if inverted else 'forward'}, symbol to symbol")
        tied = [t[0] for t in ties(fr)[1:]]
        checked = ", ".join(f"{k} {ps}/{ps + fs}" for k, (ps, fs) in sorted(ev["checks"].items()))
        p.add("frame", f"{name}: {n} headers decoded",
              GUESS if tied else FOUND,
              candidates=[(t, 0.0, 0.0) for t in tied],
              note="; ".join(([f"checks passed: {checked}"] if checked else []) +
                             ([f"refuted: {', '.join(ev['refuted'])}"] if ev["refuted"] else []) +
                             ([f"nothing tells it from {', '.join(tied)}: the most general named"] if tied else [])) or None)
        for hid, (sets, total) in heads.items():
            if sets[0][1] == 1: # Every one different (a counter, a length): how many, and one of them
                p.add("header", f"{hid}: {total} decoded, all different, e.g. {sets[0][0]}")
            else:
                p.add("header", f"{hid}: " + "; ".join(f"{n}x {fields}" for fields, n in sets))
        if ids and not any(h in heads for h in ids[-1]): # The frames were found and read, what they carry wasn't decoded
            p.add("payload", f"{name}: no {' or '.join(ids[-1])} decoded", UNSOLVED,
                  note=f"the frames' {', '.join(h for g in ids for h in g if h in heads)} headers read, but not one frame's payload "
                       "decoded: a mode the profile doesn't cover (the headers say which), or symbols too poor for its code")
        return p
    if chain.blind and chain.syms and word_named(chain, p, det): # (before the blind tools: a short code they fit would end it)
        return p
    try:
        p.fec = fec = chain.look(fec)
    except Exception as e:
        p.add("fec", "the blind tools", UNSOLVED, note=f"{type(e).__name__}: {e}")
        return p
    if weak:
        # At a wrong rate (or off the constellation) the symbols repeat or smear, and a weak code (short constraint,
        # low rate) can still fit them. Framed profiles were tried first: their headers are evidence of their own
        what = "the symbol rate" if any("wide" in d or "line" in d for d in rate_doubt) else "the symbol fit"
        p.add("fec", f"a code fits, but {what} is doubtful", UNSOLVED,
              candidates=[(f"{fec.kind} {fec.name} on {fec.stream}" + (f" ({fec.mismatch*100:.2f}% mismatch, a wrong code "
                           f"{fec.baseline*100:.1f}%)" if fec.mismatch is not None else ""), float(fec.z or 0.0), 1.0)],
              note=f"re-encoding is not far enough below a wrong code's to confirm the symbols: {'; '.join(rate_doubt)}")
        return p
    if fec.inner:
        # A few short checks hold over much that isn't their code, most of all idle frames: a product code in the
        # frames, which checks itself row by row and column by column, goes before them
        if chain.blind and chain.syms and not rate_doubt[len(fit_doubt):] and not doubt and framed_product(chain, p, det):
            return p
        _guess_steps(p, fec.inner)
        if fec.repeat is not None and fec.inner[0].guess is not None:
            p.add("payload", "what the signal carries", UNSOLVED,
                  note=f"the symbols repeat every {fec.repeat} (idle, a test pattern or one frame sent again): a code or scrambler "
                       "that fits them is not shown to be theirs. A capture with data on it would tell")
        return p
    coded = False
    if not rate_doubt and not doubt and chain.syms:
        # Frames that are all the same first: idle data through a scrambler that starts again with each frame is so
        # clean a recurrence that it would be called a PRBS, with the code over it unseen
        if chain.blind and repeated_product(np.concatenate(chain.syms)[2000:], p, det):
            return p
        coded = frame_steps(chain, p, det)
        if det.mod == "8psk" and chain.blind and chain.syms and not coded: # (the search is for PSK points)
            tcm_steps(chain, p, det)
    elif fit_doubt and len(rate_doubt) == len(fit_doubt) and not doubt and chain.blind and chain.syms:
        coded = framed_product(chain, p, det) # (a product code checks itself, whatever the fit is called)
    if chain.blind and rate_doubt and chain.near and not chain.retry:
        cyclic_verdict(chain, p, det)
    more ="" if fec.complete else f"; the capture ended before the full window ({fec.n} symbols): more may still show it"
    cand = weights(fec.report.hyps if fec.report is not None else [])
    if not cand:
        why = "no hypothesis above chance"
    elif max(z for _, z, _ in cand) > fec.report.z_crit:
        why = (f"best of {fec.report.trials} hypotheses; none taken: below the threshold z>{fec.report.z_crit:.1f}, or "
               "holding at every alignment (constant or repeated bits, as a carrier or a symbol rate locked too high gives, "
               "are not a code)")
    else:
        why = f"best of {fec.report.trials} hypotheses, all below the threshold z>{fec.report.z_crit:.1f}"
    if fec.repeat is not None: # The same symbols again and again: more of them is no more evidence
        why = f"the symbols repeat every {fec.repeat} (fill, a test pattern or one frame sent again); {why}"
    if coded: # (the blind block code on the frames is the fec step: a guess, which the configured scans had none of)
        return p
    if chain.blind and chain.syms and not rate_doubt and not doubt and word_profile(chain, p, np.concatenate(chain.syms)[2000:], None, det):
        return p # (last: frames all the same show no period, and a profile with no check verifies nothing)
    p.add("fec", "no definition fits", UNSOLVED, candidates=cand,
          note=(f"{too_short(fec, det)}; " if fec.blind_short else "") + why + more + ("; the symbol rate is doubtful" if rate_doubt else "") +
               ("; the modulation itself is doubtful" if doubt else "") +
               (f"; {', '.join(unverified)}: frame headers read, but none of the profile's checks passed"
                if unverified else ""))
    return p

def cyclic_verdict(chain, p, det):
    """The rate is doubtful: the cyclic spectrum's own verdict (rpps.analysis.spectrum.cyclic), with a calibrated false-alarm
    probability, as a note: its rate when it differs, or that no rate line is there at all"""
    events.emit("trying", "the cyclic spectrum's rate")
    from ...spectrum import cyclic
    try:
        f = cyclic.features(np.concatenate(chain.near)[:2**18], chain.ch.Fs)
    except Exception as e:
        p.add("rate", "cyclic spectrum", UNSOLVED, note=f"{type(e).__name__}: {e}")
        return
    if f.baud is None:
        what, st = "no symbol-rate line at all: not a linear modulation at a rate in band (or too short)", UNSOLVED
    elif abs(f.baud - det.baud) > 0.01*det.baud:
        what, st = f"{f.baud/1e3:.6g} kBd from {f.baud_from}, not the {det.baud/1e3:.6g} kBd acquired", GUESS
    else:
        return
    p.add("rate", f"cyclic spectrum: {what}", st, detail={"baud": f.baud, "from": f.baud_from, "order": f.order,
                                                         "envelope": f.envelope}, note=str(f))

def tcm_steps(chain, p, det):
    """No code on the bits: a trellis code on the labels (rpps.analysis.code.conv.tcm: Ungerboeck, pragmatic), when one holds"""
    events.emit("trying", "a trellis code on the labels")
    from .... import symbol
    from ...code.conv import tcm
    y = np.concatenate(chain.syms)[2000:2000 + 30000]
    M = len(symbol.load_or_generate(det.mod).points)
    try:
        found = tcm.search(y, M, max_nu=5)
    except Exception as e:
        p.add("fec", "trellis-coded modulation", UNSOLVED, note=f"{type(e).__name__}: {e}")
        return
    # A check on z^0 alone (h^1.. all zero) ties no coded bit in: that bit's own recurrence (a period, a wrong rate),
    # not a trellis code
    found = [c for c in found if any(c.h[1:])]
    if found:
        c = found[0]
        p.add("fec", f"trellis code: {c}", GUESS, detail={"h": list(c.octal), "nu": c.nu, "labels": c.labels,
                                                          "rotation": c.rotation, "conj": c.conj, "z": c.z},
              note="blind (rpps.analysis.code.conv.tcm): parity checks on the labels; a Viterbi on this trellis decodes it")

def deeper_profile(chain, p, fec, det):
    """A profile built on the one the code named, whose own layers verify (a packet layer over its frames)"""
    events.emit("trying", f"profiles built on {fec.profile_name}")
    try:
        got = chain._deep if chain._deep is not None else deeper(
            fec.profile_name, fec.profile_params, np.concatenate(chain.raw), det, inverted=bool(fec.inverted), ties=fec.profile_ties,
            correct=fec.correct, symbols=np.concatenate(chain.syms) if chain.syms else None)
    except Exception as e:
        p.add("link", f"profiles built on {fec.profile_name}", UNSOLVED, note=f"{type(e).__name__}: {e}")
        return
    if got is None:
        return
    name, params, ev = got
    events.emit("found", f"{name}: its own layers verify")
    checked = ", ".join(f"{k} {ps}/{ps + fs}" for k, (ps, fs) in sorted(ev["checks"].items()))
    p.add("link", f"{name}: built on {fec.profile_name}, its own layers verified",
          note=f"checks passed: {checked}")
    p.profile_name, p.profile_params = name, params

def near_profile(chain, p, fec, det, c):
    """No profile has just the code found: those that have it and more (identify.near) are run on the symbols. One whose
    own checks pass names the signal; those with no check to pass are listed as possible, naming nothing"""
    from .._profiles import aimed, near
    z = np.concatenate(chain.syms)
    possible = []
    found = near(fec.steps, det.baud, {**chain.measured, "rolloff": measured_rolloff(det)})
    for name, steps, params in found[:settings.framed.NEAR_TRIES]:
        events.emit("trying", f"{name}: it holds the code found, and more")
        try:
            at = aimed(fec, c, name, steps, params)
            got = None if at is None else _run(_load(name, **(params or {})), at.correct(z), applied=("timing", "carrier"))
        except Exception: # A profile that can't run on these symbols isn't this signal
            continue
        if got is None:
            continue
        prof = _load(name, **(params or {}))
        ver, ref = evidence(got[1], _weak(prof), _searches(prof))
        if ver and not ref:
            events.emit("found", f"{name}: {', '.join(ver)} verify")
            checked = ", ".join(f"{k} {ps}/{ps + fs}" for k, (ps, fs) in sorted(got[1].items()))
            p.add("link", f"{name}: run on these symbols, its own checks pass", note=f"checks passed: {checked}")
            p.profile_name, p.profile_params = name, params
            return
        if not got[1] and not could_check(steps, fec.steps):
            possible.append(name)
    if possible:
        p.add("link", f"possible profiles: {', '.join(possible)}", GUESS,
              note="each holds the code found and more, and has no check that could show it is this signal")
