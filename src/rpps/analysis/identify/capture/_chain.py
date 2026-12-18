"""One signal through the chain: channel, Acquire, timing and carrier, the code (rpps.analysis.identify.capture)"""
import traceback

import numpy as np

from .... import events
from ....sync.rolloff import measured_rolloff
from ... import settings
from ._codes import linear_steps
from ._framed import deeper
from ._result import UNSOLVED
from ._waveforms import telemetry_steps, waveform_steps


class _Chain:
    """A signal's chain over the blocks of its capture, and what it keeps for the profile"""
    blind = True # (False: only what definitions say is tried)

    def seen(self, det):
        """`measured` and the seconds of the signal seen so far (when its rate is known)"""
        return {**self.measured, **({"seen": self.nsym/det.baud} if getattr(det, "baud", None) else {})}

    def __init__(self, sig, Fs, blind, baud=None, ch=None, codes=None, mods=None, named=None, cf=None, betas=None):
        """ch: the channel an rp.signal.FFTBank brings this signal to baseband in (its samples are given to `step` at
        ch.Fs); None: the chain channelizes the capture's samples itself (sig.channel()). mods: the constellations
        Acquire tries (None: all it does), betas: the roll-offs, when known; named: gives the shipped profiles of a fixed rate that verify on this signal
        (_framed.shipped), which `look` asks. cf: the capture's center frequency [Hz], when known"""
        from .... import profile, sync
        from ....base import Stream
        self.sig, self.Fs, self.baud, self.banked, self.mods = sig, Fs, baud, ch is not None, mods
        self.blind = blind
        self.errors = []
        self.named, self.waiting = named, None # (waiting: the symbols the blind tools have yet to look at)
        # What is known of the signal beside what Acquire measures: it picks profiles' params that say "from"
        self.measured = {} if not getattr(sig, "width", None) else {"bw": sig.width}
        if cf is not None:
            self.measured["cf"] = cf + sig.mid
        if getattr(sig, "duty", None) is not None:
            self.measured["duty"] = float(sig.duty)
        self.acq = sync.Acquire(baud=baud, names=mods, betas=betas, pulses=profile.rolloffs()) # (none asks: nothing more fitted)
        self.mat, self.ff = sync.time.Mat(), sync.phase.FFCarrier()
        self.fec = sync.AcquireFEC(blind=self.hold if blind else False, names=codes, measured=self.measured)
        self.raw, self.nsym, self.dead = [], 0, False
        self.tag = (None, None) # (its survey index and center frequency, for events: profile sets them)
        self.seconds = 0.0 # Time spent on this signal
        self._acquired, self._told = None, None # (what has been said of it)
        self.clean = None # (told the signal when this chain holds it cleanly: _run._Shipped.clean)
        self.locked = False # The linear chain holds its signal cleanly: a rate line, a decided modulation, the expected Es/N0
        self.retry = False # (another reading of a signal the chain before it filtered: no cyclic spectrum, the same samples')
        self._deep = None # (what `hold` found a profile built on, or siblings of, the one the code named verifies as: `deeper`)
        self.near, self.nnear = [], 0 # The channel's first NEAR samples, for rpps.analysis.spectrum.waveform
        self.syms, self.nsyms = [], 0 # The first SYMS carrier-tracked symbols, for rpps.analysis.framing.frames
        if getattr(sig, "holds", 0): # A raised floor under other signals: they are profiled, it isn't one
            self.ch, self.dead = None, True
            return
        try:
            self.ch = ch if ch is not None else sig.channel()
            self.stream = Stream(self.ch.Fs if ch is not None else Fs)
        except Exception as e:
            self.errors.append(("channel", e, traceback.format_exc(limit=4)))
            self.dead = True

    def hold(self, found, window):
        """AcquireFEC asks, its configured codes having given `found` on `window`: whether the blind tools look now. A
        configured code has its inner layers searched at once; else the window waits for `look`, when every symbol has
        been tried by what can prove itself"""
        if found.found:
            if getattr(found, "profile_name", None) and self.raw: # A profile of the catalog whose own checks pass names it: the blind tools have nothing to add
                self._deep = self._verify_deeper(found)
                if self._deep is not None:
                    return False
            return True
        self.waiting = np.array(window)
        return False

    def _verify_deeper(self, fec):
        try:
            return deeper(fec.profile_name, fec.profile_params, np.concatenate(self.raw), self.stream.det,
                          inverted=bool(fec.inverted), ties=fec.profile_ties, correct=fec.correct,
                          symbols=np.concatenate(self.syms) if self.syms else None)
        except Exception:
            return None

    def look(self, fec):
        """The blind tools on the window that waited, no framed profile having verified: not where a profile of a fixed
        rate verifies either (its name is the signal's profile, and what the blind tools would guess is not kept). Gives
        the detection to report: the new one, else `fec`"""
        if self.waiting is None:
            return fec
        try:
            if self.named is not None and self.named():
                return fec
        except Exception: # A try that fails proves nothing
            pass
        from ... import identify
        det = self.stream.det
        measured = {**self.measured, "rolloff": measured_rolloff(det)}
        events.emit("trying", "the blind tools")
        new = identify.symbols(self.waiting, det.mod, self.fec.names, blind=True, baud=det.baud, prior=fec, measured=measured)
        new.complete, new.n, new.latency = True, len(self.waiting), fec.latency
        self.stream.est["fec"], self.waiting = new, None
        return new

    def samples(self):
        """The first of this chain's channel samples, those kept"""
        return np.concatenate(self.near) if self.near else np.zeros(0, np.complex64)

    def wants(self, symbols):
        """Whether more of the capture could still tell this chain something: its code not decided yet, and fewer than
        `symbols` symbols seen"""
        if self.dead:
            return False
        fec = self.stream.est.get("fec") if self.stream.det is not None else None
        return not (fec is not None and fec.complete) and self.nsym < symbols

    def step(self, samps, last=False):
        """One block of the capture through the chain; `last` ends the stream (the stages decide on what they hold)"""
        if self.dead:
            return
        from ....base import Data
        stage = "channel"
        try:
            if self.banked: # Already at baseband, at the channel's rate
                near = Data(samps, Fs=self.ch.Fs, stream=self.stream, flush=last)
            else:
                near = Data(samps, Fs=self.Fs, stream=self.stream, flush=last) + self.ch.front
            if self.nnear < settings.measures.NEAR and len(near):
                self.near.append(near.data[:settings.measures.NEAR - self.nnear].copy())
                self.nnear += len(self.near[-1])
            stage = "acquire / timing"
            mat = near + self.acq + self.mat
            if sum(len(r) for r in self.raw) < 6000 + 400000:
                self.raw.append(mat.data.copy())
            stage = "carrier"
            syms = mat + self.ff
            self.nsym += len(syms)
            if self.nsyms < settings.measures.SYMS and len(syms):
                self.syms.append(np.asarray(syms.data)[:settings.measures.SYMS - self.nsyms].copy())
                self.nsyms += len(self.syms[-1])
            stage = "fec"
            self._tell_acquired()
            syms + self.fec
            self._tell_code()
        except Exception as e:
            self.errors.append((stage, e, traceback.format_exc(limit=4)))
            self.dead = True

    def _tell_acquired(self):
        det = self.stream.det
        said = self._acquired
        if det is not None and (said is None or det.mod != said[0] or abs(det.baud/said[1] - 1) > 0.01):
            self._acquired = (det.mod, det.baud) # (again when a longer look changes it)
            q = "" if det.esn0 is None else f", Es/N0 {det.esn0:.1f} dB"
            events.emit("acquired", f"{det.mod.upper()} at {det.baud/1e3:.6g} kBd{q}")

    def _tell_code(self):
        fec = self.stream.est.get("fec")
        if fec is not None and fec is not self._told and (fec.found or fec.complete):
            self._told = fec
            if fec.found:
                events.emit("found", f"{fec.kind} {fec.name}" + (f" ({fec.profile_name})" if fec.profile_name else ""))
            else:
                events.emit("trying", "no configured code fits")

    def cyclic_rate(self, p):
        """When the chain found no rate, or a doubtful one: the symbol rate rpps.analysis.spectrum.cyclic sees in |x|^2 (a
        calibrated line, at any rate in band: Acquire's search starts at Fs/16), to run the chain again at; else None"""
        if not self.blind or self.baud or not self.near or p.solved or p.profile_name:
            return None
        acq = next((st for st in p.steps if st.kind == "acquire"), None)
        det = self.stream.det
        wide = det is not None and 1.35*det.baud < 0.6*self.sig.width # (a rate in a box well wider than it needs)
        if acq is None or not (acq.status == UNSOLVED or "rate doubtful" in (acq.note or "") or
                               "fit doubtful" in (acq.note or "") or wide):
            return None
        from ...spectrum import cyclic
        try:
            f = cyclic.features(np.concatenate(self.near)[:2**18], self.ch.Fs, orders=()) # (only the rate)
        except Exception:
            return None
        if not f.linear:
            return None
        if det is not None and abs(f.baud - det.baud) < 0.01*det.baud and 1.35*f.baud >= 0.6*self.sig.width:
            return None # (the rate the chain had, in a box it fills: nothing new; in a wider box, the carrier is narrower)
        if f.baud > 1.2*self.sig.width: # (not a symbol rate: wider than the band the signal takes up)
            return None
        return f.baud

    def retries(self, p, n):
        """Other readings of a good lock no code fits, at most `n` (rpps._effort "retries"): [(baud, constellations)],
        the runner-up constellation of the search first (by its score), then twice and half the rate (a rate locked an
        octave off still shows a line; the symbols then repeat or smear, and no code fits them). None when the lock is
        doubtful (its own steps say what else to try), named, a code was found past the chain's scan (a framed one), or a
        code was found (or the chain never ran)"""
        if not self.blind or self.dead or not hasattr(self, "stream"):
            return []
        det = self.stream.det
        fec = self.stream.est.get("fec") if det is not None else None
        acq = next((st for st in p.steps if st.kind == "acquire"), None)
        coded = any(st.kind == "fec" and st.status != UNSOLVED for st in p.steps) # (a code found past the chain's scan: a product code)
        if (n <= 0 or det is None or p.profile_name or coded or fec is None or fec.found or not fec.complete or acq is None
                or acq.status == UNSOLVED or "doubtful" in (acq.note or "")):
            return []
        out = []
        ranked = sorted((det.scores or {}).items(), key=lambda t: -t[1])
        if len(ranked) > 1:
            out.append((det.baud, [ranked[1][0]]))
        for f in (2.0, 0.5):
            b = f*det.baud
            if 1.35*b <= 1.3*self.sig.width and self.ch is not None and b < self.ch.Fs/2.5 and b > self.ch.Fs/64:
                out.append((b, None))
        return out[:n]

    def on_subset(self, smaller):
        """Whether the symbols of this reading sit on as few of its points as `smaller` (a constellation's name) has:
        that constellation read on a larger grid its points are part of (8QAM on 16QAM's), where a "code" found is
        only the rule that says which points are used"""
        det = self.stream.det
        if det is None or not self.syms or det.mod == smaller:
            return False
        from ....sync import acquire
        try:
            points, few = acquire.candidates([det.mod])[det.mod], len(acquire.candidates([smaller])[smaller])
        except (KeyError, ValueError): # (a name with no points: not a constellation of this kind)
            return False
        if few >= len(points):
            return False
        y = np.concatenate(self.syms)
        y = y/np.sqrt(np.mean(np.abs(y)**2))
        points = points/np.sqrt(np.mean(np.abs(points)**2))
        def held(turn): # Symbols on the `few` points most used (its points may sit at another angle to the grid)
            near = np.argmin(np.abs(y[:, None]*np.exp(1j*turn) - points[None]), axis=1)
            return np.sort(np.bincount(near, minlength=len(points)))[-few:].sum()
        return max(held(k*np.pi/8) for k in range(4)) > settings.measures.SUBSET*len(y)

    def profile(self, name):
        p = linear_steps(self, name)
        if p.solved or p.profile_name or not self.near:
            return p
        return telemetry_steps(self, p) or waveform_steps(self, p) or p

