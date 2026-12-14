"""The steps of a chain (rpps.analysis.chain): the kinds of layer between them, and a step said, turned or measured"""
from enum import StrEnum

import numpy as np

from . import settings

CATEGORIES = ("signal", "sync", "wave", "symbol", "code", "link")

class Kind(StrEnum):
    """What a layer holds, in the order a chain goes (an input: all but messages)"""
    SAMPLES = "samples"
    SYMBOLS = "symbols"
    BITS = "bits"
    MESSAGES = "messages"

INPUTS = (Kind.SAMPLES, Kind.SYMBOLS, Kind.BITS)
VERBS = {("code", "block"): "Decode", ("code", "conv"): "Decode", ("code", "scramble"): "Descramble",
         ("code", "interleave"): "Deinterleave", ("code", "line"): "Line code", ("code", "marker"): "Strip marker",
         ("code", "take"): "Take bits", ("link", "frame"): "Deframe", ("link", "crc"): "Check CRC",
         ("link", "header"): "Read header", ("link", "delimited"): "Split packets", ("link", "encapsulation"): "Unpack",
         ("link", "compression"): "Decompress", ("sync", "skip"): "Skip", ("sync", "cancel_tones"): "Cancel tones", ("sync", "align"): "Align to markers",
         ("sync", "delimit"): "Find frames", ("sync", "timing"): "Recover timing", ("sync", "carrier"): "Recover carrier",
         ("sync", "agc"): "Level (AGC)", ("sync", "equalize"): "Equalize", ("sync", "burst"): "Find bursts",
         ("wave", "shape"): "Matched filter", ("wave", "fm"): "FM demodulate", ("wave", "am"): "AM demodulate",
         ("wave", "ssb"): "SSB demodulate", ("wave", "ofdm"): "OFDM demodulate", ("signal", "shift"): "Shift frequency",
         ("signal", "lowpass"): "Low-pass", ("signal", "highpass"): "High-pass", ("signal", "bandpass"): "Band-pass",
         ("signal", "resample"): "Resample", ("signal", "conjugate"): "Invert spectrum",
         ("symbol", "constellation"): "Demap", ("symbol", "turn"): "Turn symbols",
         ("symbol", "differential"): "Differential demap", ("signal", "dc_block"): "Remove DC",
         ("signal", "bandstop"): "Band-stop"} # what a step does, in words (else its kind)

def words(step):
    """A step in a few words"""
    category = next(c for c in CATEGORIES if c in step)
    verb = VERBS.get((category, step[category]), step[category])
    detail = ", ".join(str(v).split("/guess/")[0] + (" (guessed)" if "/guess/" in str(v) else "") if k == "name" else f"{k} {v}"
                       for k, v in step.items() if k not in (category, "id", "message"))
    return f"{verb} {detail}".strip()

def turned(step):
    """How far a step turns symbols counterclockwise [degrees], for a step that only does that (`turn_step`), else None"""
    if not isinstance(step, dict) or step.get("symbol") != "turn" or step.get("offset"):
        return None
    degrees = step.get("degrees")
    return (360 - degrees[0]) % 360 if isinstance(degrees, (list, tuple)) and len(degrees) == 1 else None

def turn_step(degrees):
    """The step that turns symbols `degrees` counterclockwise, or None for a whole turn (a `symbol turn` step takes its
    degrees back on receive)"""
    back = round(-float(degrees) % 360, 3) % 360
    return {"symbol": "turn", "degrees": [back]} if back else None

def passband(steps, Fs):
    """(low, high) [Hz from the centre] of what a filter among `steps` left of samples at Fs, in the layer they give, or
    None: no filter cut them. A low-pass or a channelize sets it, a shift or an inversion moves it, a lower rate clips it.
    What is outside holds no noise to measure against: a survey or a search of that layer looks inside (survey `band`)"""
    low = high = None
    rate = float(Fs)
    def clip(a, b):
        return (a if low is None else max(a, low)), (b if high is None else min(b, high))
    def lowpass(s):
        c = float(np.ravel(s["cutoff"])[0])
        return (*clip(-c, c), rate)
    def channelize(s):
        f, w = float(s.get("freq", 0.0)), float(s["width"])
        a, b = (None, None) if low is None else (low - f, high - f)
        return (-w/2 if a is None else max(a, -w/2)), (w/2 if b is None else min(b, w/2)), rate
    def shift(s):
        f = float(s.get("freq", 0.0))
        return (None, None, rate) if low is None else (low + f, high + f, rate)
    def conjugate(s):
        return (None, None, rate) if low is None else (-high, -low, rate)
    def resample(s):
        r = rate*float(s["up"])/float(s["down"])
        return (low, high, r) if low is None else (*clip(-min(r, rate)/2, min(r, rate)/2), r)
    moves = {"lowpass": lowpass, "channelize": channelize, "shift": shift, "conjugate": conjugate, "resample": resample}
    for s in steps:
        if (move := moves.get(s.get("signal"))) is not None:
            low, high, rate = move(s)
    if low is None:
        return None
    low, high = max(low, -rate/2), min(high, rate/2)
    return (low, high) if 0 < high - low < settings.chain.PASSBAND*rate else None
