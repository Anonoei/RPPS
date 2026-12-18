"""Locked symbols no code fits: their frame structure (rpps.analysis.identify.capture)"""
import numpy as np

from .... import events
from ... import settings
from ...result import Guess, Hypothesis
from ._result import FOUND, GUESS, UNSOLVED


def frame_steps(chain, p, det):
    """Locked symbols no code fits: a frame structure (rpps.analysis.framing.frames) into p, and a block code on the
    frame-aligned payload: one codeword a frame when there are frames enough for one as long, else words laid end to
    end from each payload's start. True when a code was found (not framing, fill or a recurrence)"""
    events.emit("trying", "symbol framing, and a code on the frames")
    from ...code.block.linear import frame_units, solve_block
    from ...framing import frames
    y = np.concatenate(chain.syms)[2000:] # Past the carrier loop's start
    try:
        fr = frames.find(y, det.mod)
    except Exception as e:
        p.add("frame", "symbol framing", UNSOLVED, note=f"{type(e).__name__}: {e}")
        return
    if fr is None:
        return
    if word_profile(chain, p, y, fr, det):
        return True
    cut = frames.cut(y, fr, grid=det.mod)
    bits = frames.payload_bits(cut, fr, det.mod)
    rep, same = frames.repeats(bits, agree=0.95)
    frame = dict(detail={"period": fr.period, "uw_start": fr.uw_start, "uw_length": fr.uw_length,
                                           "coherence": fr.coherence, "payload_bits": int(bits.shape[1]),
                                           "repeats": rep},
          note=f"blind (rpps.analysis.framing.frames): {bits.shape[1]} payload bits a frame" +
               (f"; frames repeat every {rep} ({same*100:.0f}%): fill or a superframe" if rep else ""))
    configured = configured_on_frames(chain, fr, cut, det)
    if chain.blind and configured and not configured[0][0].params["product"]: # (the blind search may find the product
        configured = [] # this code is the rows of)
    if not chain.blind and not configured: # (nothing a definition says: no blind frame structure to report)
        return False
    p.add("frame", str(fr), GUESS, **frame)
    if configured:
        for h, where in configured:
            p.add("fec", h.name, FOUND, detail={"z": h.z, **{k: str(v) for k, v in h.params.items()}},
                  note=f"configured: {h.params['words_ok']*100:.0f}% of its checked words hold, {where}")
        return True
    # A product code first, however few the frames and however the carrier drifts: it checks itself row by row and column
    # by column, so it needs neither the rank's rows nor decisions trusted beforehand
    if chain.blind and len(cut) >= 3 and framed_code(p, cut, fr, det):
        return True
    n = bits.shape[1]
    # The rank method: a row per codeword, more rows than its length. A frame's payload as one codeword needs n + 48
    # frames; shorter words laid end to end from the payload's start (rows of a product code, a frame of several
    # codewords) need only enough of them across the frames (linear.frame_units)
    whole = len(bits) >= n + 48
    if not whole and len(bits) < 8:
        return
    pay = cut[:400, fr.uw_length:].ravel()
    # A unique word with next to nothing after it (a short period the comb found): no code
    if len(pay) < settings.result.MIN_PAYLOAD:
        p.add("fec", "block code on the frame-aligned payload: not tried", UNSOLVED,
              note=f"{len(pay)} payload symbols in the frames found: too few to judge the decisions by, or a code in")
        return
    from .... import symbol
    from ...modulation.quality import gate
    g = gate(pay, symbol.load_or_generate(det.mod).points)
    if not g.ok: # Bit errors the noise doesn't explain fill the rank: re-lock on the unique word, frame by frame
        why, relocked = g.why, relock_frames(chain, fr, cut, det)
        if relocked is not None:
            g2 = gate(relocked[:400, fr.uw_length:].ravel(), symbol.load_or_generate(det.mod).points)
            if g2.ok:
                cut, g = relocked, g2
                bits = frames.payload_bits(cut, fr, det.mod)
                whole = len(bits) >= n + 48
                p.add("timing", "re-locked on the unique word", GUESS,
                      note=f"the continuous lock's decisions couldn't be trusted ({why}); each "
                           "frame timed and phased from its own word (rpps.analysis.framing.frames.pilot_frames)")
    if not g.ok: # Bit errors the noise doesn't explain fill the rank: a full rank then says nothing
        p.add("fec", "block code on the frame-aligned payload: not tried", UNSOLVED,
              note=f"the hard decisions can't be trusted ({g.why}), re-locked on the unique word or not")
        return
    if whole:
        found, where = solve_block(bits.ravel(), n=n, offset=0), "the frame-aligned payload"
    else:
        # The length from the payload after the unique word, on the map payload_bits uses. Then the start and the map
        # (one rotation and IQ sense is common to all frames and unknown: the wrong one makes the code affine, a check
        # short) where words of that length are shortest of rank: the payload's start can be up to 3 symbols into
        # the word (a payload's first symbols the same in every frame, fixed bits or a code's offset, read as part
        # of it), and words off their start by a few bits are still short of rank, by less
        from .. import _distinct, bit_streams
        u, d = frame_units(list(bits), max_len=min(n, 1024))
        if u is None:
            return
        c = symbol.load_or_generate(det.mod)
        best = (d, 0, None, bits)
        for back in range(min(4, fr.uw_length)):
            pay = cut[:, fr.uw_length - back:]
            maps = _distinct(bit_streams(pay.ravel(), c, differential=False), c)
            for key, b in maps.items():
                r_ = np.asarray(b, np.uint8).reshape(len(pay), -1)
                _, d_ = frame_units(list(r_), min_len=u, max_len=u)
                if d_ > best[0]:
                    best = (d_, back, key, r_)
        _, back, key, rows = best
        m = rows.shape[1]
        units = np.concatenate([r[o:o + u] for r in rows for o in range(0, m - u + 1, u)])
        into = (f", {back} symbol{'s'*(back > 1)} into the unique word" if back else "") + (f", bit map {key}" if key else "")
        found, where = solve_block(units, n=u, offset=0), f"words of {u} bits laid end to end from each frame's payload start{into}"
    for h, g in found:
        p.add("fec", h.name, GUESS, detail={"z": h.z, **{k: str(v) for k, v in h.params.items()}},
              note=f"blind, on {where}: {g!r}" if g is not None else f"blind, on {where}")
    coded = any(h.params.get("kind") not in ("frame", "recurrence", "fill") for h, _ in found)
    if not coded: # No code on the channel bits: the frames' payloads may be the data itself, a CRC over them and a header
        payload_checks(chain, p, cut, fr, det) #   at their start (as bursts' are: _waveforms)
    return coded

def word_profile(chain, p, y, fr, det):
    """A profile that syncs on a unique word (`_framed.worded`), named into p: one whose frames are as long as those found
    (fr) and whose own checks verify on the symbols y, or with no frames (fr None) one whose long word is in them again
    and again. Whether there is one"""
    from ._framed import worded
    got = worded(y, det, None if fr is None else int(fr.period), measured=chain.seen(det))
    if got is None:
        return False
    name, params, inverted, ev = got
    p.profile_name, p.profile_params, p.inverted = name, params, inverted
    turned = "; the symbols conjugated (spectrum inverted)" if inverted else ""
    if fr is None:
        p.add("frame", f"{name}: its unique word, in {ev['syncs']} frames", GUESS,
              note="no code or frame period was found without it, and nothing the profile checks has passed" + turned)
        return True
    checked = ", ".join(f"{k} {ps}/{ps + fs}" for k, (ps, fs) in sorted(ev["checks"].items()))
    p.add("frame", f"{name}: its unique word, at the period found ({fr.period} symbols)", FOUND,
          note=f"checks passed: {checked}" + turned)
    return True

def word_named(chain, p, det):
    """`word_profile` on the chain's symbols, the frames looked for first. Whether a profile is named"""
    from ...framing import frames
    y = np.concatenate(chain.syms)[2000:]
    try:
        fr = frames.find(y, det.mod)
    except Exception: # (no frames to say which profiles are worth trying)
        return False
    return fr is not None and word_profile(chain, p, y, fr, det)

def framed_code(p, cut, fr, det):
    """A product code in frames' payloads (`product_steps`) into p, at the period found or, where none is, at half of it:
    two frames are a period as good as one. Whether there is one; the frame step is then the period the code is in"""
    from types import SimpleNamespace
    if product_steps(p, cut, fr, det):
        return True
    half = fr.period//2
    if fr.period % 2 or half < fr.uw_length + 64:
        return False
    one = SimpleNamespace(period=half, uw_length=fr.uw_length, coherence=getattr(fr, "coherence", None))
    if not product_steps(p, cut.reshape(-1, half), one, det):
        return False
    step = next((s for s in reversed(p.steps) if s.kind == "frame"), None)
    if step is not None:
        step.what = f"frames of {half} symbols, a {fr.uw_length}-symbol unique word (found as two together)"
        step.detail.update(period=half)
    return True

def framed_product(chain, p, det):
    """`product_steps` alone, on symbols `frame_steps` is not tried on (a doubtful fit): the frame and the code into p
    when there is one, nothing otherwise. True when there is"""
    from ...framing import frames
    y = np.concatenate(chain.syms)[2000:]
    if repeated_product(y, p, det): # (frames that are all the same: a word found in them is some stretch of the data)
        return True
    try:
        fr = frames.find(y, det.mod)
        if fr is None and det.mod == "qpsk":
            fr = frames.find_repeated(y)
    except Exception:
        return False
    if fr is None:
        return False
    before = len(p.steps)
    cut = frames.cut(y, fr, grid=det.mod)
    if not product_steps(p, cut, fr, det):
        half = fr.period//2
        if fr.period % 2 or half < fr.uw_length + 64:
            return False
        from types import SimpleNamespace
        fr = SimpleNamespace(period=half, uw_length=fr.uw_length, uw_start=fr.uw_start)
        if not product_steps(p, cut.reshape(-1, half), fr, det):
            return False
    code = p.steps.pop(before)
    exact = getattr(fr, "coherence", None) is None
    p.add("frame", f"frames of {fr.period} symbols, a {fr.uw_length}-symbol unique word at {fr.uw_start}" if exact else str(fr), GUESS,
          detail={"period": fr.period, "uw_start": fr.uw_start, "uw_length": fr.uw_length},
          note="blind (rpps.analysis.framing.frames" + (".find_repeated: the word again symbol for symbol)" if exact else ")"))
    p.steps.append(code)
    return True

def repeated_product(y, p, det):
    """A product code in frames that are all the same (idle), into p; whether there is one. The period is where the symbols
    come again, the unique word what the code leaves of it"""
    from types import SimpleNamespace

    from .... import symbol
    from ...code.block.product import find_repeated_product
    from .. import bit_streams
    if det.mod not in ("qpsk", "bpsk") or len(y) < 4096:
        return False
    n = min(len(y), 1 << 17)
    spec = np.fft.fft(y[:n], 2*n)
    acf = np.abs(np.fft.ifft(np.abs(spec)**2)[:n//3])/(n - np.arange(n//3))
    acf /= acf[0]
    acf[:256] = 0
    best = float(acf.max())
    if best < 0.7:
        return False
    P = int(np.nonzero(acf > 0.95*best)[0][0]) # (the first: its multiples come as high)
    frames_ = y[:len(y)//P*P].reshape(-1, P)[:128]
    turn = np.exp(-1j*np.angle(frames_ @ np.conj(frames_[len(frames_)//2]))) # (a slip between frames taken out)
    mean = (frames_*turn[:, None]).mean(axis=0)
    mean /= np.sqrt(np.mean(np.abs(mean)**2)) or 1.0
    events.emit("trying", "blind: a product code in frames that repeat")
    c = symbol.load_or_generate(det.mod)
    b = int(c.bits_per_symbol)
    for key, bits in bit_streams(mean, c, differential=False).items():
        if key[0] != "abs":
            continue
        found = find_repeated_product(bits)
        if found is None:
            continue
        h, g, start = found
        word = P - -(-h.params["n"]//b) if "n" in h.params else P - -(-g.evidence["n"]//b)
        if word < 1:
            continue
        ring = np.roll(mean, -(start//b - word))
        p.add("frame", f"frames of {P} symbols, all the same; {word} symbols outside the code, taken for the unique word", GUESS,
              detail={"period": P, "uw_length": word},
              note=f"blind: the symbols come again every {P} (correlation {best:.2f}): idle data, or one frame sent again")
        fr = SimpleNamespace(uw_length=word, period=P, coherence=best)
        cut = np.tile(np.concatenate((ring, ring[:1])), (4, 1)) # (a code that starts part way into a symbol ends in one more)
        if product_steps(p, cut, fr, det, repeated=(g, start % b)):
            return True
        p.steps.pop()
    return False

def product_steps(p, cut, fr, det, repeated=None):
    """A product code in the frames' payloads (rpps.analysis.code.block.product: too long for the rank) into p; whether
    one was found. On each of the constellation's bit maps, from the unique word's end and a few symbols to either side
    (the word found can take in payload symbols that seldom change, or stop short of its own end)"""
    from .... import symbol
    from ...code.block.product import find_product, holds_axis
    from .. import bit_streams
    events.emit("trying", "blind: a product code in the frames")
    c = symbol.load_or_generate(det.mod)
    holds = (None,) if repeated else (None, settings.product.NOISY) # (again, for frames with bit errors, where none is found)
    for hold, back in [(h_, b_) for h_ in holds for b_ in (0, 1, -1, 2, -2, 3)]:
        first = fr.uw_length - back
        if not 0 <= first < cut.shape[1]:
            continue
        pay = cut[:64, first:]
        maps = bit_streams(pay.ravel(), c, differential=False) # (every turn: a shortened code's inverse is not its word)
        for key, b in ((k, v) for k, v in maps.items() if k[0] == "abs"):
            rows_ = np.asarray(b, np.uint8).reshape(len(pay), -1)
            if repeated is None:
                found = find_product(rows_, hold=hold)
            else: # (frames all the same: the code is known from one, and this is the map it holds under)
                g0, lead = repeated
                ev = {**g0.evidence, "offset": int(lead)}
                sizes = [a["n"] + 1 - a["shorten"] for a in g0.definition["axes"]]
                word_ = np.concatenate((np.zeros(ev["shorten"], np.uint8), rows_[0, lead:lead + ev["n"]])).reshape(sizes[1], sizes[0])
                holds = all(holds_axis(w, axis) for w, axis in zip((word_, word_.T), g0.definition["axes"]))
                name = " x ".join(f"({n},{n - (a['n'] - a['k'] + 1)})" for n, a in zip(sizes, g0.definition["axes"]))
                found = (Hypothesis("block-blind", f"product {name}", float(np.sqrt(ev["n"])), ev), Guess("block", g0.definition, ev)) if holds else None
            if found:
                h, g = found
                m = c.blind_maps[key[1]]
                word = np.mean(cut[:, :fr.uw_length], axis=0)
                # (all a receiver needs: rpps.analysis.identify._save.save_product)
                receive = {"period": int(fr.period), "first": int(first), "word": [[round(float(v.real), 4), round(float(v.imag), 4)] for v in word],
                           "points": [[round(float(v.real), 6), round(float(v.imag), 6)] for v in np.asarray(c.unturned)],
                           "map": [int(v) for v in np.asarray(m.arr).ravel()], "bits": int(c.bits_per_symbol),
                           "coherence": None if getattr(fr, "coherence", None) is None else round(float(fr.coherence), 3)}
                p.add("fec", h.name, GUESS, detail={"z": h.z, **h.params, "map": str(key), "definition": g.definition, "receive": receive},
                      note="blind, on the frames' payloads" + (f" from {abs(back)} symbol{'s'*(abs(back) > 1)} "
                           f"{'before' if back > 0 else 'after'} the unique word's end" if back else "") + f": {g!r}")
                found_under = descrambler_under(g.definition, np.asarray(b, bool), len(pay), h.params)
                if found_under:
                    name, value, share = found_under
                    receive["descramble"] = name
                    p.add("descramble", f"feedthrough/{name}", GUESS,
                          note=f"the decoded bits through it are constant: {value} ({share*100:.1f}%)")
                return True
    return False

def descrambler_under(definition, bits, frames, found):
    """A self-synchronizing scrambler there is a definition of, under which what a product code decodes to is constant
    (idle data): (name, the constant, the share of bits that are it), or None. Over other data nothing shows one

    bits: the frames' bits end to end; found: find_product's evidence (n, blocks, offset)"""
    from .... import Data, _config, code
    size = found["n"]*found["blocks"]
    starts = np.arange(frames)*(len(bits)//frames) + found["offset"]
    first = np.nonzero((starts >= 0) & (starts + size <= len(bits)))[0][:16]
    if not len(first):
        return None
    words = bits[starts[first][:, None] + np.arange(size)].reshape(-1)
    op = _config.load_obj("fec", "block", dict(definition))
    data = np.asarray((Data(words, flush=True) / op).data).astype(bool)
    ones = data.mean()
    if len(data) < 1024 or max(ones, 1 - ones) > settings.product.IDLE: # (constant already: nothing to take off)
        return None
    best = None
    for names in _config.ls("scramble").get("feedthrough", ()):
        try:
            out = np.asarray((Data(data, flush=True) / code.scram.load(f"feedthrough/{names}")).data)[256:]
        except (ValueError, _config.ConfigError): # (one that needs arguments)
            continue
        if not len(out):
            continue
        share = float(out.mean())
        value, share = int(share > 0.5), max(share, 1 - share)
        if share > settings.product.IDLE and (best is None or share > best[2]):
            best = names, value, share
    return best

def payload_checks(chain, p, cut, fr, det, frames=64):
    """A CRC each frame's payload carries, and the fields at its start (rpps.analysis.framing.crc, .fields, as
    `_waveforms` looks at bursts'), on the first `frames` frames' payloads under each of the constellation's distinct bit
    maps (one rotation and sense for all frames, which is unknown). The payloads from up to 3 symbols into the unique word
    too, as `configured_on_frames` reads them: a header's first symbols that seldom change (a counter's high bits) read as
    part of the word, and a CRC over bits that vary out of sight fits nothing"""
    from .... import symbol
    from .. import _distinct, bit_streams
    from ._waveforms import frame_checks, header_fields
    c = symbol.load_or_generate(det.mod)
    def maps(back):
        pay = cut[:frames, fr.uw_length - back:]
        return [np.asarray(b, np.uint8).reshape(len(pay), -1)
                for b in _distinct(bit_streams(pay.ravel(), c, differential=False), c).values()]
    deepest = min(3, fr.uw_length)
    for back in range(deepest + 1):
        before = len(p.steps)
        frame_checks(p, "the frames' payloads" + (f" (from {back} symbols into the unique word)" if back else ""), maps(back))
        if len(p.steps) > before:
            break
    header_fields(chain, p, "the frames" + (f" (from {deepest} symbols into the unique word)" if deepest else ""),
                  maps(deepest))

def configured_on_frames(chain, fr, cut, det):
    """[(Hypothesis, where)] of the best configured block code whose words start where the frames' payloads do
    (identify's scan_frames), on any of the constellation's bit maps, up to 3 symbols into the unique word (a
    payload's first symbols the same in every frame read as part of it); [] when none"""
    from .... import symbol
    from .. import _distinct, bit_streams, scan_frames
    if len(cut) < 4:
        return []
    c = symbol.load_or_generate(det.mod)
    m = max(1, int(np.log2(len(c.points))))
    best = None
    for back in range(min(4, fr.uw_length + 1)):
        pay = cut[:64, fr.uw_length - back:]
        for key, b in _distinct(bit_streams(pay.ravel(), c, differential=False), c).items():
            rows = np.asarray(b, np.uint8).reshape(len(pay), -1)
            for h in scan_frames(rows, range(m)):
                rank = (h.params["words_ok"] >= 0.5, h.params["n"], h.z)
                if best is None or rank > best[0]:
                    into = f", {back} symbol{'s'*(back > 1)} into the unique word" if back else ""
                    best = (rank, h, f"{h.params['offset']} bits into each frame's payload{into}, bit map {key}")
    return [best[1:]] if best is not None else []

def relock_frames(chain, fr, cut, det, min_frames=8):
    """The frames again from the channel's samples, each timed and phased on its own unique word
    (rpps.analysis.framing.frames.pilot_frames), cut on the constellation's symmetry: frames x period, or None when
    too few were found (or the samples aren't kept)"""
    from ...framing import frames
    if not chain.near or det is None:
        return None
    try:
        uw = cut[:, :fr.uw_length].mean(axis=0) # (the word averaged over the frames: one frame's is as noisy as data)
        f, _ = frames.pilot_frames(np.concatenate(chain.near), chain.ch.Fs, uw, det.baud, fr.period,
                                   beta=det.beta or 0.35, M=det.M or 4)
    except Exception:
        return None
    if len(f) < min_frames:
        return None
    at0 = type(fr)(**{**{k: getattr(fr, k) for k in fr.__slots__}, "uw_start": 0}) # (each row starts at its word)
    relocked = frames.cut(np.asarray(f).ravel(), at0, grid=det.mod)
    return relocked
