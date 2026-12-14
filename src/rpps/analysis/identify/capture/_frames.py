"""Locked symbols no code fits: their frame structure (rpps.analysis.identify.capture)"""
import numpy as np
from ._result import FOUND, GUESS, UNSOLVED
from .... import events
from ... import settings

def frame_steps(chain, p, det):
    """Locked symbols no code fits: a frame structure (rpps.analysis.framing.frames) into p, and a block code on the
    frame-aligned payload: one codeword a frame when there are frames enough for one as long, else words laid end to
    end from each payload's start. True when a code was found (not framing, fill or a recurrence)"""
    events.emit("trying", "symbol framing, and a code on the frames")
    from ...framing import frames
    from ...code.block.linear import solve_block, frame_units
    y = np.concatenate(chain.syms)[2000:] # Past the carrier loop's start
    try:
        fr = frames.find(y, det.mod)
    except Exception as e:
        p.add("frame", "symbol framing", UNSOLVED, note=f"{type(e).__name__}: {e}")
        return
    if fr is None:
        return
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
        from .. import bit_streams, _distinct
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

def payload_checks(chain, p, cut, fr, det, frames=64):
    """A CRC each frame's payload carries, and the fields at its start (rpps.analysis.framing.crc, .fields, as
    `_waveforms` looks at bursts'), on the first `frames` frames' payloads under each of the constellation's distinct bit
    maps (one rotation and sense for all frames, which is unknown). The payloads from up to 3 symbols into the unique word
    too, as `configured_on_frames` reads them: a header's first symbols that seldom change (a counter's high bits) read as
    part of the word, and a CRC over bits that vary out of sight fits nothing"""
    from .. import bit_streams, _distinct
    from .... import symbol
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
    from .. import bit_streams, _distinct, scan_frames
    from .... import symbol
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
