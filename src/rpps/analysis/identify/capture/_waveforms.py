"""A residual carrier or a waveform the linear chain does not take: telemetry, bursts, FSK (rpps.analysis.identify.capture)"""
import numpy as np
from pysdrlib import units

from .... import events
from ... import settings
from ...spectrum.waveform import numerologies
from ._measures import _waveform_detail, carrier_share
from ._result import FOUND, GUESS, UNSOLVED, SignalID, Step


def telemetry_steps(chain, p):
    """A residual carrier under the signal: PM telemetry (rpps.analysis.framing.telemetry), its subcarriers demodulated; or
    None (no carrier line, or the analysis failed: the chain's profile stands)"""
    from ...framing import telemetry
    x = np.concatenate(chain.near)
    if carrier_share(x) < settings.measures.CARRIER_SHARE:
        return None
    events.emit("trying", "residual-carrier telemetry")
    try:
        t = telemetry.analyze(x, chain.ch.Fs)
    except Exception as e:
        p.add("telemetry", "residual-carrier PM", UNSOLVED, note=f"{type(e).__name__}: {e}")
        return None
    if t is None or t.pm.share > 0.95: # No carrier, or nothing but one (the waveform step names tones)
        return None
    m = t.pm
    width = getattr(chain.sig, "width", None) or chain.ch.Fs
    sym, side = telemetry.symmetry(x, chain.ch.Fs, m.carrier, band=width, snr_db=getattr(chain.sig, "snr", None))
    if not any(s.ok for s in t.subcarriers) and (sym < settings.telemetry.SYMMETRIC or side < settings.telemetry.SIDEBANDS
                                                 or abs(m.carrier) > settings.measures.PM_OFFSET*width):
        return None # Nothing demodulated, and the spectrum isn't phase modulation's about that line: a tone in noise or
                    # beside another signal (the waveform step names tones)
    q = SignalID(p.name, p.signal)
    q.symbols, q.det = p.symbols, p.det
    q.steps.append(p.steps[0])
    q.add("waveform", f"residual carrier {m.carrier:+.1f} Hz off with {100*m.share:.0f}% of the power: phase modulation, "
                      f"index {m.index:.2f} rad",
          detail={"carrier": m.carrier, "share": m.share, "index": m.index, "phase_rms": m.phase_rms, "symmetry": sym,
                  "sidebands": side},
          note=f"the linear chain's reading, not used: {p.steps[1].what}" if len(p.steps) > 1 else None)
    q.add("demodulate", "the phase around the carrier (a narrow loop), data on it and on subcarriers",
          detail={"subcarriers": [[f, h] for f, h in m.subcarriers], "tones": list(m.tones or [])},
          note=("tones in the phase: " + ", ".join(f"{units.format(f, 'Hz', precision=3, prefix='k')}" for f in m.tones)) if m.tones else None)
    if not t.subcarriers:
        q.add("subcarrier", "data in the phase", UNSOLVED, note="neither data on the carrier nor a subcarrier stood out")
    for s in t.subcarriers:
        d = {"freq": s.freq, "baud": s.baud, "quality": s.quality, "esn0": s.esn0, "manchester": s.manchester,
             "differential": s.differential, "rate": s.rate, "idle": s.idle}
        if not s.ok:
            q.add("subcarrier", f"{units.format(s.freq, 'Hz', precision=3, prefix='k')}", UNSOLVED, detail=d, note=s.why)
            continue
        q.add("subcarrier", s.head(), detail=d)
        if s.idle:
            q.add("frame", f"idle: {s.idle}")
        elif s.frame is not None:
            f = s.frame
            q.add("frame", str(f), GUESS, detail={"period": f.period, "fixed": f.fixed, "frames": f.frames,
                                                   "counters": [list(c) for c in f.counters]},
                  note="blind (rpps.analysis.framing.telemetry): no known frame sync; the fields are the frame format's")
        else:
            q.add("frame", f"{len(s.bits)} data bits", UNSOLVED,
                  note="no frame period in them: a longer capture may show one")
    return q

def waveform_steps(chain, p):
    """When the linear chain didn't solve it: the profile by what kind of waveform it is (tones, OFDM, a constant
    envelope, bursts: rpps.analysis.spectrum.waveform), or None when nothing there says more than the chain did"""
    events.emit("trying", "what kind of waveform it is")
    from ...spectrum.waveform import classify
    try:
        w = classify(np.concatenate(chain.near), chain.ch.Fs)
    except Exception as e: # The chain's own profile stands
        p.add("waveform", "classify", UNSOLVED, note=f"{type(e).__name__}: {e}")
        return None
    kind = w.kind
    det = chain.stream.det
    lost = det is None or p.steps[1].status == UNSOLVED or "doubtful" in (p.steps[1].note or "")
    if kind is None and w.bursts is None:
        return None
    if chain.blind and kind is None and w.bursts is not None and not p.solved and (w.bursts.duty or 1.0) < 0.9:
        # Bursts the continuous chain could not lock to: each demodulated on its own preamble, the code in its payload
        q = SignalID(p.name, p.signal)
        q.symbols, q.det = p.symbols, p.det
        q.steps.append(p.steps[0])
        q.add("waveform", str(w), FOUND, detail=_waveform_detail(w),
              note=f"the linear chain's reading, not used: {p.steps[1].what}" if len(p.steps) > 1 else None)
        if not _verifies(chain): # (a shipped profile that does names it: the blind search has nothing to add, and is slow)
            burst_steps(chain, q, np.concatenate(chain.near))
        return q
    if kind is None or kind == "constant envelope" and not lost:
        # Only bursts, or a constant envelope the PSK chain locked onto anyway (a carrier is one PSK point): noted
        p.steps.insert(2 if len(p.steps) > 1 else 1, Step("waveform", str(w), FOUND, detail=_waveform_detail(w)))
        return p
    q = SignalID(p.name, p.signal)
    q.symbols, q.det = p.symbols, p.det
    q.steps.append(p.steps[0])
    q.add("waveform", str(w), FOUND, detail=_waveform_detail(w),
          note=f"the linear chain's reading, not used: {p.steps[1].what}" if len(p.steps) > 1 else None)
    if kind == "tones":
        q.add("demodulate", "nothing: unmodulated carrier" + ("s" if len(w.tones.lines) > 1 else ""))
    elif kind == "ofdm":
        sy = w.ofdm.systems[0][0] if w.ofdm.systems else None
        if not w.ofdm.comb: # (a system's own symbol length where one fits: the lag measured is a whole sample)
            q.ofdm = next(((tu*1e-6, cp*1e-6) for name, tu, cp in numerologies() if name == sy), (w.ofdm.tu, w.ofdm.tcp))
        if w.ofdm.comb:
            note = (f"a pilot comb, every {w.ofdm.comb} subcarriers: FFT {w.ofdm.comb*w.ofdm.tu*chain.ch.Fs:.0f} at this "
                    "rate; the cell search tools name the cell" + (f"; {sy}" if sy else ""))
        else:
            note = (f"no OFDM chain in rp: FFT {w.ofdm.tu*chain.ch.Fs:.0f} at this rate, prefix "
                    f"{w.ofdm.tcp*chain.ch.Fs:.0f} samples" + (f"; {sy}" if sy else ""))
        prof = _ofdm_profile(sy)
        if prof:
            note += f"; the catalog's profile for it: {prof} (at that profile's own sample rate)"
            q.add("demodulate", f"OFDM: {sy}", GUESS, detail={"profile": prof}, note=note)
        else:
            q.add("demodulate", "OFDM receiver", UNSOLVED, note=note)
    else:
        fsk_steps(chain, q, np.concatenate(chain.near))
    return q

def _verifies(chain):
    """Whether a shipped profile of a fixed rate verifies on the chain's signal"""
    try:
        return chain.named is not None and bool(chain.named())
    except Exception: # (a try that fails proves nothing)
        return False

def burst_steps(chain, q, x):
    """TDMA bursts (rpps.analysis.burst.demodulate: each acquired on its kind's preamble) into q, and for each
    kind the code laid out from where its payload starts (linear.frame_units on every bit map: one rotation is
    common to all bursts and unknown), else what the payload bits are like"""
    q.bursts = True
    events.emit("trying", "bursts, each on its preamble")
    from .... import symbol
    from ... import burst
    from ...code.block.linear import frame_units, solve_block
    from ...framing.payload import verdict
    from .. import _distinct, bit_streams
    try:
        r = burst.demodulate(x, chain.ch.Fs)
    except Exception as e:
        q.add("demodulate", "bursts, each on its preamble", UNSOLVED, note=f"{type(e).__name__}: {e}")
        return
    ok = [b for b in r.bursts if b.ok and b.symbols is not None]
    q.add("demodulate", str(r), FOUND if ok else UNSOLVED, detail={"mod": r.mod, "baud": r.baud, "bursts": len(r.bursts),
          "demodulated": len(ok), "kinds": len(r.preambles or [r.preamble])},
          note="blind (rpps.analysis.burst): each burst acquired on its own preamble")
    c = symbol.load_or_generate(r.mod)
    kinds = r.preambles or [r.preamble]
    looked = False
    rows = None
    for kind, pre in enumerate(kinds):
        group = [b for b in ok if (b.kind or 0) == kind and len(b.payload)]
        if len(group) < 4:
            continue
        looked = True
        pays = [np.asarray(b.payload, dtype=np.complex64) for b in group] # (blind bursts: each its own rotation)
        label = f"kind {kind} ({len(pre)}-symbol preamble, {len(group)} bursts)" if len(kinds) > 1 else f"{len(group)} bursts"
        u = burst.units([len(y) for y in pays]) # code blocks a burst holds, from the bursts' lengths
        if u is not None:
            q.add("frame", f"{label}: {u.unit} (+-{u.err:.1f}) symbol units, {u.overhead} symbols besides; "
                  f"{', '.join(f'{c} of {n}' for n, c in sorted(u.counts.items()))} units", GUESS,
                  detail={"unit": u.unit, "err": u.err, "overhead": u.overhead, "counts": u.counts, "fit": u.fit},
                  note="rpps.analysis.burst.units: payload lengths as overhead + n units")
        best = None
        for key in _distinct(bit_streams(pays[0], c, differential=False), c):
            rows = [bit_streams(y, c, differential=False, keys=[key])[key] for y in pays]
            n, d = frame_units(rows)
            if n is not None and (best is None or (n, -d) < (best[0], -best[1])):
                best = (n, d, key, rows)
        if best is None: # no code laid out: the first map's bits
            key = next(iter(_distinct(bit_streams(pays[0], c, differential=False), c)))
            rows = [bit_streams(y, c, differential=False, keys=[key])[key] for y in pays]
        maps = [[bit_streams(y, c, differential=False, keys=[k])[k] for y in pays]
                for k in _distinct(bit_streams(pays[0], c, differential=False), c)]
        header_fields(chain, q, label, maps)
        frame_checks(q, label, maps + [[bit_streams(y, c, differential=True, keys=[k])[k] for y in pays]
                                       for k in _distinct(bit_streams(pays[0], c, differential=True), c)])
        if best is None:
            bits = np.concatenate(rows)
            v = verdict(bits)
            q.add("fec", f"the payload of {label}", UNSOLVED, note=f"no block code laid out from its start; the bits are {v.kind}: {v.why}")
            continue
        n, d, key, rows = best
        symbols_cut = np.concatenate([r_[o:o + n] for r_ in rows for o in range(0, len(r_) - n + 1, n)])
        found = solve_block(symbols_cut, n=n, offset=0)
        if found:
            for h, g in found:
                q.add("fec", f"{h.name} in the payload of {label}", GUESS, detail={"z": h.z, "map": str(key), "n": n},
                      note=f"blind, on the bursts' payloads laid end to end from their starts: {g!r}" if g is not None else None)
        else:
            q.add("fec", f"a length-{n} code in the payload of {label}", GUESS, detail={"n": n, "deficiency": d, "map": str(key)},
                  note=f"{d} checks a word on the bursts' payload words; not identified further")
    if ok and not looked: # Demodulated, but no kind with bursts enough to look for a code in: not solved
        q.add("fec", "the bursts' payload", UNSOLVED,
              note=f"{len(ok)} of {len(r.bursts)} bursts demodulated, under 4 of any one kind: too few to look for a code in")

def _ofdm_profile(name):
    """The profile of the catalog system whose name starts the OFDM table's `name` (or None)"""
    if not name:
        return None
    from ...catalogue import systems
    for d in systems():
        if d.get("profile") and str(name).startswith(d["name"]):
            return d["profile"]
    return None

def frame_checks(q, label, maps, min_frames=6):
    """A CRC the bursts' bits carry (framing.crc.search), and a burst that is another's bits through a filter
    (framing.replica.search: a repeat sent again), noted; the profile whose header checks that CRC is named. maps: the
    bit rows under each of the constellation's distinct bit maps"""
    from ...framing import crc, replica
    for rows in maps:
        rows = [np.asarray(r, dtype=np.uint8) for r in rows if len(r) >= 24]
        if len(rows) < min_frames:
            continue
        try:
            fit = crc.search(rows)
        except Exception:
            fit = None
        if fit is None or fit.hits < max(min_frames, fit.frames//2) or fit.log10_chance > -6:
            _checksum(q, label, rows, min_frames)
            continue
        named = _profiles_with_crc(fit.names)
        q.add("check", f"{fit.width}-bit CRC in {label}" + (f": {fit.name}" if fit.name else ""), GUESS,
              detail={"width": fit.width, "poly": fit.poly, "init": fit.init, "xorout": fit.xorout, "names": list(fit.names or []),
                      "hits": fit.hits, "frames": fit.frames, "profiles": named},
              note=f"rpps.analysis.framing.crc.search: {fit}" + (f"; headers using it are in {', '.join(named)}" if named else ""))
        _compression(q, label, rows, fit.width)
        longest = {}
        for r in rows:
            longest.setdefault(len(r), []).append(r)
        same = max(longest.values(), key=len)
        if len(same) >= 2:
            try:
                rep = replica.search(same[0], same[1])
            except ValueError:
                rep = None
            if rep is not None:
                q.add("replica", f"a burst of {label} is another's bits through a filter: {rep}", GUESS,
                      note="rpps.analysis.framing.replica.search")
        return

def _checksum(q, label, rows, min_frames):
    """A checksum the bursts' bits carry where no CRC does (framing.checksum.search), noted once"""
    from ...framing import checksum
    if any(s.kind == "check" for s in q.steps):
        return
    try:
        fit = checksum.search(rows, digests=False)
    except Exception:
        return
    if fit is None or fit.hits < max(min_frames, fit.frames//2) or fit.log10_chance > -6:
        return
    q.add("check", f"{fit.algorithm} checksum in {label}", GUESS,
          detail={"algorithm": fit.algorithm, "width": fit.width, "start": fit.start, "hits": fit.hits,
                  "frames": fit.frames}, note=f"rpps.analysis.framing.checksum.search: {fit}")

def _compression(q, label, rows, width):
    """Header compression the bursts' packets are under (framing.compression.search), noted: the bytes before the CRC, in
    either bit order, from the burst's start or past a short link header"""
    from ...framing import compression, segments
    for order in ("big", "little"):
        whole = [np.packbits(r[:len(r) - width], bitorder=order).tobytes() for r in rows if len(r) > width and (len(r) - width) % 8 == 0]
        if len(whole) < settings.compression.MIN_PACKETS:
            return
        cut = segments.search(whole)
        if cut is not None:
            q.add("payload", f"IP packets in fragments across {label}", GUESS,
                  detail={"header": cut.header, "bit": cut.bit, "last": cut.last, "joined": cut.joined},
                  note=f"rpps.analysis.framing.segments.search: {cut}")
            return
        for skip in range(settings.compression.MAX_HEADER + 1):
            fits = compression.search([p[skip:] for p in whole])
            if fits:
                after = f", after {skip} byte{'s'*(skip > 1)}" if skip else ""
                q.add("payload", f"header compression in {label}: {fits[0].name}{after}", GUESS,
                      detail={"compression": fits[0].name, "skip": skip, "rebuilt": fits[0].rebuilt, "packets": fits[0].packets},
                      note=f"rpps.analysis.framing.compression.search: {fits[0]}")
                return

def _profiles_with_crc(names):
    """The profiles whose headers check one of these crc definitions"""
    import json

    from .... import _config
    out = set()
    if not names:
        return []
    try:
        heads = [h for hs in _config.ls("header").values() for h in hs]
        used = {}
        for h in heads:
            obj = _config.read(_config.find("header", "link/" + h)) if _config.find("header", "link/" + h) else None
            if obj and any(f'"{n}"' in json.dumps(obj) for n in names):
                used[h] = True
        for fam, modes in _config.ls("profile").items():
            for m in modes:
                obj = _config.read(_config.find("profile", f"{fam}/{m}"))
                text = json.dumps(obj)
                if any(f'"{h}"' in text or f'/{h}"' in text for h in used):
                    out.add(f"{fam}/{m}")
    except Exception:
        return []
    return sorted(out)[:4]

def header_fields(chain, q, label, maps, bits=256, min_frames=8):
    """What the first `bits` of the bursts' payloads hold (rpps.analysis.framing.fields: constants, counters, enums,
    lengths), noted when something besides random bits is there. maps: the payloads' bit rows under each of the
    constellation's distinct bit maps (the bursts share one rotation, but which is unknown: a counter's bits read
    swapped and inverted under another): the map whose fields explain the most bits"""
    from ...framing import fields
    m = None
    for rows in maps:
        rows = [np.asarray(r, dtype=np.uint8) for r in rows if len(r) >= 16]
        if len(rows) < min_frames:
            continue
        try:
            mm = fields.map(rows, length=min(bits, min(len(r) for r in rows)))
        except ValueError:
            continue
        explained = sum(f.width*(2 if f.kind in ("counter", "length", "id") else 1) for f in mm.fields
                        if f.kind not in ("random", "varying"))
        if m is None or explained > m[0]:
            m = (explained, mm)
    if m is None:
        return
    m = m[1]
    found = [f for f in m.fields if f.kind not in ("random", "varying")]
    if not found or (len(found) == 1 and found[0].kind == "constant" and found[0].width < 8):
        return
    q.add("header", f"the start of {label}'s payloads: " + "; ".join(repr(f) for f in found[:6])
          + (f"; {len(found) - 6} more" if len(found) > 6 else ""), GUESS,
          detail={"fields": [{"start": f.start, "width": f.width, "kind": f.kind} for f in m.fields]},
          note="rpps.analysis.framing.fields.map on the bursts' first payload bits (one map, one rotation for all)")

def fsk_steps(chain, q, x):
    """A constant envelope: FSK / MSK / GMSK by the instantaneous frequency (rpps.analysis.modulation.fsk), else unsolved"""
    events.emit("trying", "FSK")
    q.fsk = True
    from ...modulation import fsk
    try:
        r = fsk.analyze(x, chain.ch.Fs)
    except Exception as e:
        r = None
        why = f"{type(e).__name__}: {e}"
    else:
        why = r.why
    if r is None or r.M is None:
        q.add("demodulate", "FM, FSK or CPM", UNSOLVED,
              note=f"a constant envelope: not a filtered PSK, which is all the linear chain tries; FSK: {why}")
        return
    q.add("demodulate", str(r), GUESS,
          detail={"M": r.M, "baud": r.baud, "h": r.h, "spacing": r.spacing, "deviation": r.deviation,
                  "center": r.center, "isi": r.isi, "name": r.name},
          note="blind (rpps.analysis.modulation.fsk): fsk.demodulate gives the symbols")
    q.add("fec", "the code on the FSK symbols", UNSOLVED, note="not searched: the FEC tools take PSK symbols or bits")
