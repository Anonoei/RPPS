"""A signal profile's steps and how sure each is (rpps.analysis.identify.capture)"""
import json
import textwrap
from fractions import Fraction

import numpy as np

from .... import _strings
from ....events import WIDTH
from ....profile.steps import code_kind
from ... import settings
from . import _tone

_s = _strings.of(__name__)

FOUND, GUESS, UNSOLVED = "found", "guess", "unsolved"

def _wrap(line, indent):
    """`line` within WIDTH columns, what runs over indented by `indent`"""
    return textwrap.fill(line, WIDTH, subsequent_indent=" "*indent, break_on_hyphens=False)

class Step:
    """One processing step. kind: what it does (channel, acquire, timing, carrier, map, fec, align, deinterleave,
    descramble, frame, ...). what: how, in words. candidates: [(name, z, weight)] for an unsolved step"""
    __slots__ = ("kind", "what", "status", "detail", "candidates", "note")

    def __init__(self, kind, what, status=FOUND, detail=None, candidates=None, note=None):
        self.kind, self.what, self.status = kind, what, status
        self.detail = detail or {}
        self.candidates = candidates or []
        self.note = note

    def to_dict(self):
        return {"kind": self.kind, "what": self.what, "status": self.status, "detail": self.detail,
                "candidates": [{"name": n, "z": z, "weight": w} for n, z, w in self.candidates], "note": self.note}

def _short(h):
    """A hypothesis in a line: what it is, then where and how well"""
    p = h.params
    bits = []
    if "g" in p:
        bits.append("generators " + " ".join(f"{int(''.join(map(str, g)), 2):o}" for g in p["g"].values()))
    for k in ("n", "k", "K", "offset", "mismatch", "baseline", "words_ok", "polarity", "interleaver"):
        if k in p and p[k] is not None and not (k == "n" and "K" in p):
            v = p[k]
            bits.append(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}")
    where = f" on {p['stream']}" if "stream" in p else ""
    return f"{h.kind} {h.name}{where}" + (f" ({', '.join(bits)})" if bits else "")

def weights(hyps, top=5):
    """[(name, z, weight)] of the best hypotheses, one per code (the same code on several bit maps is one candidate, at its
    best): weight is a softmax over their z"""
    best = {}
    for h in sorted(hyps, key=lambda h: -h.z):
        p = h.params
        key = (h.kind, h.name, str(p.get("g")), str(p.get("n")), str(h.coding))
        best.setdefault(key, h)
    hyps = list(best.values())[:top]
    if not hyps:
        return []
    z = np.array([h.z for h in hyps])
    w = np.exp(z - z.max())
    w = w/w.sum()
    return [(_short(h), float(h.z), float(x)) for h, x in zip(hyps, w)]

class SignalID:
    """The steps that process one signal (see the module). solved: every step found or guessed, none unsolved"""
    __slots__ = ("name", "signal", "steps", "fec", "det", "profile_name", "profile_params", "symbols", "seconds",
                 "inverted", "systems", "tone", "fsk", "bursts", "ofdm")

    def __init__(self, name="", signal=None):
        self.name, self.signal = name, signal
        self.steps, self.fec, self.det, self.profile_name, self.symbols = [], None, None, None, 0
        self.profile_params = None # The values of the profile's params that make it (a variant), {} for its defaults
        self.seconds = 0.0 # Time spent working it out
        self.tone = None # The frequency from the signal's center [Hz] of a tone canceled to read it (_tone)
        self.fsk = False # Its envelope is constant and it was read as FM or FSK: lines in it are its own
        self.bursts = False # It was read as bursts, each on its preamble
        self.ofdm = None # (tu, tcp) [s] of a signal read as plain OFDM (a pilot comb has none)
        self.systems = [] # Where no profile names it, the systems its measures fit (rpps.analysis.catalogue.Match)
        self.inverted = None # The named profile's spectrum sense where `fec` doesn't say it (framed profiles)

    def add(self, *a, **kw):
        self.steps.append(Step(*a, **kw))
        return self.steps[-1]

    @property
    def solved(self):
        return bool(self.steps) and all(s.status != UNSOLVED for s in self.steps)

    @property
    def carries_data(self):
        """Whether it is a signal with data to receive: not a raised noise floor, nor a carrier with nothing on it (both
        are `solved`: nothing about them is unknown)"""
        return not any(s.kind == "demodulate" and s.what.startswith("nothing") for s in self.steps)

    @property
    def analog(self):
        """What analog signal it is ("FM broadcast"), or None"""
        return next((s.detail["analog"] for s in self.steps if "analog" in (s.detail or {})), None)

    @property
    def station(self):
        """The center [Hz from the capture's] of the analog station it is all or part of, or None"""
        return next((s.detail["station"] for s in self.steps if "station" in (s.detail or {})), None)

    @property
    def unsolved(self):
        """The first unsolved step, or None"""
        return next((s for s in self.steps if s.status == UNSOLVED), None)

    def _ofdm_steps(self):
        """Plain OFDM: the capture brought to the rate at which a useful symbol is a power of two samples, symbol timing
        and the fraction of the frequency offset off the prefix, then the FFT: every carrier's value, symbol by symbol
        (rotated and scaled by the channel: no pilots are known)"""
        sig = self.signal
        tu, tcp = self.ofdm
        offset = float(sig.mid)
        n = 1 << int(np.ceil(np.log2(max(sig.width*tu*settings.result.OFDM_ROOM, settings.result.OFDM_SIZE))))
        ratio = Fraction(n/tu/sig.Fs).limit_denominator(settings.result.RATIO)
        steps = []
        if abs(offset) > settings.result.OFDM_OFFSET/tu:
            steps.append({"signal": "shift", "freq": round(-offset, 1)})
        if ratio != 1:
            steps.append({"signal": "resample", "up": ratio.numerator, "down": ratio.denominator})
        grid = {"n_fft": n, "n_cp": int(round(tcp/tu*n))}
        return steps + [{"sync": "ofdm", "method": "cp", **grid}, {"wave": "ofdm", **grid}]

    def symbol_steps(self):
        """Profile steps from the capture's samples to this signal's symbols, and the samples a symbol of the capture
        they take: (steps, sps, None), for a linear modulation whose rate was found, and for plain OFDM (sps None: its
        symbols are the carriers'). (None, None, why) otherwise. The symbols keep the modulation's own turns (and a
        mirrored spectrum's): rp.analysis.identify.symbols finds them"""
        from .... import _config
        if self.ofdm is not None and getattr(self.signal, "Fs", None) is not None:
            return self._ofdm_steps(), None, None
        acq = next((st for st in self.steps if st.kind == "acquire"), None)
        sig, det = self.signal, self.det
        if (det is None or not det.baud or acq is None or acq.status == UNSOLVED
                or getattr(sig, "Fs", None) is None or getattr(sig, "mid", None) is None):
            return None, None, "no linear modulation at a known rate was found"
        mod = det.mod
        if _config.find("constellation", mod) is None:
            return None, None, f"no constellation definition {mod!r}"
        sps = float(sig.Fs/det.baud)
        steps = []
        offset = float(sig.mid + det.cfo)
        if abs(offset) > settings.result.OFFSET*det.baud:
            steps.append({"signal": "shift", "freq": round(-offset, 1)})

        down = int(sps//settings.result.SPS)
        if down > 1:
            steps.append({"signal": "resample", "up": 1, "down": down})
        if self.tone is not None:
            steps += [dict(s) for s in _tone.STEPS]
        rolloffs = {float(n.replace("p", ".")): n for n in _config.ls("pulse").get("rrc", ()) if n.replace("p", "").isdigit()}
        if not rolloffs: # (the shipped definitions left out, and no pulse of one's own)
            return None, None, "no rrc pulse definition to filter it with (config/pulse/rrc)"
        pulse = rolloffs[min(rolloffs, key=lambda b: abs(b - (det.beta or 0.35)))]
        left = round(sps/max(down, 1), 4)
        steps += [{"wave": "shape", "pulse": f"rrc/{pulse}", "sps": left}, {"sync": "timing", "method": "mat", "sps": left},
                  {"sync": "carrier", "constellation": mod}]
        return steps, round(sps, 4), None

    def _reading(self):
        """(modulation in words, its pulse's definition, symbol rate, offset from the center [Hz]) by the reading that was
        used: the linear chain's where it was (an "acquire" step), else FSK's, the bursts' or OFDM's. What none says is None"""
        mid = getattr(self.signal, "mid", None)
        by = {s.kind: s for s in self.steps}
        acq, demod, det = by.get("acquire"), by.get("demodulate"), self.det
        if acq is not None and acq.status != UNSOLVED and det is not None and det.baud:
            pulse = f"rrc/{det.beta:.2f}".replace(".", "p") if det.beta else None
            return det.mod, pulse, det.baud, None if mid is None else mid + (det.cfo or 0.0)
        d = demod.detail if demod is not None else {}
        if "M" in d:
            return d["name"].replace("-", "").upper(), None, d.get("baud"), mid
        if d.get("demodulated"):
            return d["mod"], None, d.get("baud"), mid
        if self.ofdm is not None or (demod is not None and demod.what.startswith("OFDM")):
            return "OFDM", None, None, mid
        return None, None, None, mid

    @property
    def summary(self):
        """Its place, symbol rate and layers in one line, as far as they are known; None without layers"""
        from ....profile import describe as said
        _, _, baud, offset = self._reading()
        if not baud and self.profile_name:
            baud = said.baud_of(self.profile_name, self.profile_params)
        return said.placed(self.layers, offset, float(getattr(self.signal, "cf", None) or 0.0), baud)

    @property
    def layers(self):
        """Its layers in one line (rp.profile.summary): the named profile's, else what was found, ending in "?" where
        a step is unsolved. None where not even a modulation was found, and for a profile that can't be loaded here"""
        from ....profile import describe as said
        if self.profile_name:
            return said.of_profile(self.profile_name, self._inverted, self.profile_params)
        if not self.carries_data:
            return self.analog
        mod, pulse, _, _ = self._reading()
        if self.fec is not None and self.fec.found:
            line = self.fec.summary(pulse)
        elif mod:
            line = said.of_steps([], self._inverted, pulse=pulse, mod=mod)
        else:
            return None
        return line if self.solved else f"{line}:?"

    @property
    def _inverted(self):
        return bool(self.inverted if self.inverted is not None else self.fec is not None and self.fec.inverted)

    @property
    def demod(self):
        """What receives the signal from the capture's own samples, plain values (None without a profile, or where the
        signal has no place in a capture): rp.profile.Decoder.from_demod(q.demod, Fs) builds the receiver.
        profile, params; offset: the signal's center from the capture's [Hz]; baud, bw: its symbol rate and channel
        width, for a profile that leaves the rate open; inverted_spectrum"""
        sig = self.signal
        if not self.profile_name or getattr(sig, "mid", None) is None:
            return None
        from ....profile import info, load
        params = dict(self.profile_params or {})
        spec = load(self.profile_name, **params).detect
        if spec is not None and spec.lost is not None: # (what the stream may change is left for its receiver to find)
            params = {k: v for k, v in params.items() if k not in spec.params}
        out = {"profile": self.profile_name, "params": params, "offset": float(sig.mid)}
        if info(self.profile_name, **params).requires["baud"] is None:
            if self.det is not None and self.det.baud:
                out["baud"] = float(self.det.baud)
            if sig.width:
                out["bw"] = float(min(settings.result.CHANNEL*sig.width, sig.Fs or np.inf))
        out["inverted_spectrum"] = self._inverted
        return out

    def rx(self):
        """The receiver from the symbols rp.sync.AcquireFEC gives (a profile runner), when a definition decodes it"""
        if self.fec is None or not self.fec.found:
            raise ValueError(_s.no_definition_decodes_this_signal(unsolved_what_if=self.unsolved.what if self.unsolved else 'framed profile'))
        return self.fec.rx()

    def to_dict(self):
        return {"name": self.name, "solved": self.solved, "profile": self.profile_name, "params": self.profile_params,
                "summary": self.summary, "demod": self.demod,
                "systems": [{"name": m.name, "score": m.score} for m in self.systems],
                "symbols": self.symbols, "seconds": round(self.seconds, 3),
                "steps": [s.to_dict() for s in self.steps]}

    def __str__(self):
        return self.text()

    def text(self, short=False):
        """The profile in words, within 80 columns; short: the steps without their notes"""
        mark = {FOUND: " ", GUESS: "?", UNSOLVED: "!"}
        from .. import _named
        prof = _named(self.profile_name, self.profile_params) if self.profile_name else None
        head = self.name + (f"  -> {'profile ' + prof if prof else (self.analog or 'no data') if not self.carries_data else 'solved' if self.solved else 'UNSOLVED'}")
        out = [_wrap(head, 4)]
        if said := self.summary:
            out.append(_wrap(f"    {said}", 6))
        if self.systems:
            out.append(_wrap("    by its measures: " + ", ".join(f"{m.name} ({m.score:.2f})" for m in self.systems), 6))
        w = max([len(s.kind) for s in self.steps] + [4])
        for i, s in enumerate(self.steps, 1):
            at = w + 8 # (where a step's words start)
            out.append(_wrap(f"{i:3d}.{mark[s.status]} {s.kind:<{w}}  {s.what}", at))
            if s.note and not short:
                out.append(_wrap(f"      {'':<{w}}  ({s.note})", at))
            for name, z, wt in s.candidates:
                out.append(_wrap(f"      {'':<{w}}  {wt*100:5.1f}%  z={z:6.1f}  {name}", at + 8))
        return "\n".join(out)

    __repr__ = __str__

# --- Describing the found steps ---------------------------------------------------------------------------------------

def _describe(spec, fec, c):
    """(kind, words) for one profile step spec, past the timing and carrier"""
    if "symbol" in spec:
        if spec["symbol"] == "constellation":
            return "demap", f"{spec.get('name') or spec.get('shape')} map {spec.get('mapping') or c.maps[0].comment} -> LLRs"
        if spec["symbol"] == "differential":
            return "differential", "phase change from the symbol before"
        return spec["symbol"], json.dumps({k: v for k, v in spec.items() if k != "symbol"})
    if "sync" in spec:
        kind = spec["sync"]
        if kind == "puncture_phase":
            return "puncture", f"align on {spec['conv']}'s puncture period (found at bit {fec.offset} of {fec.period})"
        if kind == "find_period":
            pat = " ".join(f"{v:02X}" if isinstance(v, int) else str(v) for v in spec.get("pattern", spec.get("markers", [])))
            return "align", f"{spec.get('name', 'align')}: every {spec['period']} bytes starts with {pat}, polarity resolved"
        return kind, json.dumps({k: v for k, v in spec.items() if k != "sync"})
    if "code" in spec:
        if spec["code"] in ("fec", "interleave"):
            return {"interleave": "deinterleave"}.get(spec["code"], "fec"), f"{code_kind(spec)} {spec['name']}"
        if spec["code"] == "scramble":
            return "descramble", spec["name"]
        return spec["code"], json.dumps({k: v for k, v in spec.items() if k != "code"})
    if "link" in spec:
        return spec["link"], spec.get("name", "")
    if "wave" in spec:
        return "wave", spec["wave"]
    return "step", json.dumps(spec)

def _code_steps(p, fec, c):
    """The code's steps (bit map, demapping, decoding...) into p"""
    th, flip = fec.correction or (0.0, False)
    if fec.inverted is None:
        p.add("spectrum", "sense not observable", GUESS,
              note="no known symbols that turn, and no standard's labeling to read it by: a conjugate is just another map")
    else:
        p.add("spectrum", "inverted: the symbols conjugated" if fec.inverted else "normal",
              note=f"{fec.profile_name}'s map decodes them only {'conjugated' if fec.inverted else 'as received'}")
    p.add("map", f"turn {np.degrees(th):.0f} deg{', conjugate' if flip else ''} to {fec.target.comment}"
          + (f" (or {len(fec.equivalent)} equivalent: inverted bits, left to what follows)" if fec.equivalent else ""))
    for spec in fec.steps:
        if "sync" in spec and spec["sync"] in ("timing", "carrier"):
            continue
        if "wave" in spec:
            continue
        kind, what = _describe(spec, fec, c)
        detail = {}
        if code_kind(spec) == "conv" and fec.mismatch is not None:
            detail = {"mismatch": fec.mismatch, "baseline": fec.baseline, "z": fec.z}
            what += f"  (re-encodes with {fec.mismatch*100:.2f}% mismatch, a wrong code {fec.baseline*100:.1f}%)"
        p.add(kind, what, detail=detail)

def _guess_steps(p, hyps):
    """Finds the decoder doesn't hold into p: blind ones with their Guess (decodes once saved), and configured ones it
    could not place (an RS code with no bytes to align it by)"""
    for h in hyps:
        g = h.guess
        kind = {"conv": "fec", "conv-punctured": "fec", "block-blind": "fec", "rs-blind": "fec", "rs": "fec", "scrambler": "descramble",
                "scrambler-additive": "descramble", "hdlc": "frame", "frame-blind": "frame"}.get(h.kind, h.kind)
        p.add(kind, h.name, GUESS if g is not None or h.kind == "frame-blind" else FOUND,
              detail={"z": h.z, **{k: str(v) for k, v in h.params.items()}},
              note=f"blind: {g!r}" if g is not None else ("found, but nothing places it in the decoder" if h.kind == "rs" else None))

# --- Framed profiles (a preamble and headers: DVB-S2) ----------------------------------------------------------------
