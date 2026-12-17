"""What identify found: CodeDetection (rpps.analysis.identify)"""
from typing import Any

import numpy as np

from ... import _strings

_s = _strings.of(__name__)

class CodeDetection:
    """Result of `symbols`: the code a symbol stream carries, and how to decode it. Stored in stream.est["fec"]

    found: a code was identified (complete: and nothing more would come of more symbols)
    kind, name: the outer code ("conv", "block", "hdlc") and its config name; inner: hypotheses found inside it (RS: in
        `steps` when the bytes that start its codewords were found too, which Align needs)
    stream: the bit stream that decodes (`bit_streams` key); equivalent: others that decode as well (a code that can't
        tell inverted bits apart leaves that to what's inside it: Align's polarity)
    offset, period: where in the window the code's structure starts (bits) and how often it repeats
    steps: profile steps from the timed symbols on; profile_name: the shipped profile that has the same ones, and
        profile_params the values of its params that make them (a variant: rp.profile.variants)
    target: the map the decoder uses; correction: (angle, conj) that turns the symbols to it (rp.sync.AcquireFEC applies it)
    inverted: the spectrum's sense by the code, when a shipped profile names the map (a standard's labeling): True when
        its map decodes the symbols only conjugated, False only as received, None when that can't tell (no profile: the
        labeling is the blind tools' own, so a conjugate is just another map; or streams that decode either way)
    mismatch, baseline: re-encoding mismatch of a convolutional code, and what a wrong hypothesis gets
    slips: carrier turns and symbol slips rp.sync.AcquireFEC caught and put right; latency: seconds it held the symbols for
    report: the ranked hypotheses of the tier that decided (none did: of every tier)
    repeat: the period (symbols) the stream repeats with (`repeat_period`), when it does
    profile_ties: (name, params) of the other shipped profiles with the same steps as `profile_name` (siblings the code does not
        tell apart: what is past it does, identify.capture's `deeper`)
    short_frames: a sync marker repeats in the symbols, but too few times to hold frames: more symbols may show them
    blind_short: the symbols there were, when blind analysis was asked for and not run for having too few
        (settings.streams.MIN_SYMBOLS)
    guesses: with blind, the `Guess`es for what no definition covers (a code, an RS code or a scrambler inside a convolutional
        code, see `bits`), outermost first; they are in `inner` but never in `steps`: save one to decode with it
    """
    __slots__ = ("found", "complete", "mod", "kind", "name", "stream", "equivalent", "offset", "period", "inner",
                 "steps", "profile_name", "profile_params", "target", "correction", "z", "mismatch", "baseline", "report", "guesses", "n",
                 "slips", "latency", "payload", "repeat", "inverted", "profile_ties", "short_frames", "blind_short")
    found: Any; complete: Any; mod: Any; kind: Any; name: Any; stream: Any; equivalent: Any; offset: Any; period: Any
    inner: Any; steps: Any; profile_name: Any; profile_params: Any; target: Any; correction: Any; z: Any; mismatch: Any
    baseline: Any; report: Any; guesses: Any; n: Any; slips: Any; latency: Any; payload: Any; repeat: Any; inverted: Any
    profile_ties: Any; short_frames: Any; blind_short: Any

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))
        self.found = bool(self.found)
        self.complete = bool(self.complete)
        self.inner = self.inner or []
        self.equivalent = self.equivalent or []
        self.slips = self.slips or 0
        self.guesses = self.guesses or []
        self.profile_ties = self.profile_ties or []
        self.short_frames = bool(self.short_frames)

    def summary(self, pulse=None):
        """Its layers in one line (rp.profile.summary), a blind find no definition places marked "?"; None with nothing
        found. pulse: the pulse definition's name, where it was measured"""
        from ...profile import describe as said
        if not self.found:
            return None
        if self.profile_name:
            return said.of_profile(self.profile_name, self.inverted, self.profile_params)
        else:
            line = said.of_steps(self.steps, bool(self.inverted), pulse=pulse, mod=self.mod)
        loose = [f"{h.name}?" for h in self.inner if h.guess is not None]
        return ":".join([line, *loose] if line else loose) or None

    @property
    def differential(self):
        return self.stream is not None and self.stream[0] == "diff"

    def correct(self, y):
        """Symbols turned to the decoder's map"""
        if self.correction is None:
            return y
        th, flip = self.correction
        y = np.conj(y) if flip else y
        return y if th == 0 else (y*np.exp(1j*th)).astype(np.asarray(y).dtype, copy=False)

    def profile(self):
        """The profile that decodes it: the shipped one with the same steps, else one built from `steps`"""
        from ... import profile
        if not self.found:
            raise ValueError(_s.no_code_found(value=self))
        if self.profile_name:
            return profile.load(self.profile_name, **(self.profile_params or {}))
        return profile.Profile("detected", self.definition())

    def rx(self):
        """Receive runner from the timed, carrier-corrected symbols rp.sync.AcquireFEC gives"""
        from ...base.types import Rep
        return self.profile().rx(start=Rep.SYMBOLS, applied=("timing", "carrier"))

    def definition(self):
        return {"base": "profile", "comment": f"detected by rp.analysis.identify.symbols: {self}", "steps": self.steps}

    def save(self, name, dest=None, overwrite=False):
        """Write <dest>/profile/guess/<name>.json, a profile "guess/<name>" that decodes from the timed symbols, and return
        the file. dest: a config directory laid out like config/; default the first one added with
        `rp.add_config_path`, never the shipped one. Refuses to replace a file unless `overwrite`"""
        from ... import _config
        if not self.found:
            raise ValueError(_s.no_code_found(value=self))
        return _config.save("profile", "profile", f"guess/{name.lower()}", self.definition(), dest, overwrite)

    def __str__(self):
        if not self.found:
            g = f", blind guesses {self.guesses}" if self.guesses else ""
            return f"no known code ({self.n} symbols{g})"
        inner = "".join(f" + {h.params['interleaver'] + ' + ' if h.params.get('interleaver') else ''}{h.name}" for h in self.inner)
        prof = f" = profile {_named(self.profile_name, self.profile_params)}" if self.profile_name else ""
        mm = f", mismatch {self.mismatch:.4f}" if self.mismatch is not None else ""
        return f"{self.kind} {self.name}{inner} on {self.mod} {self.stream}{prof} (z={self.z:.1f}{mm})"

    __repr__ = __str__


def _named(name, params):
    """A profile and the params of its variant, as `rpps rx -p` takes them: "demo/variants (modulation=16qam)" """
    return name + (f" ({', '.join(f'{k}={v}' for k, v in params.items())})" if params else "")
