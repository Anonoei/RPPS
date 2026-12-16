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
         ("signal", "bandstop"): "Band-stop",
         ("signal", "channelize"): "Channelize", ("signal", "decimate"): "Decimate", ("signal", "deemphasis"): "De-emphasis",
         ("signal", "erase"): "Erase spans", ("signal", "filter"): "Named filter", ("signal", "level"): "Offset and gain",
         ("signal", "subcarrier"): "Remove subcarrier",
         ("sync", "beacon"): "Follow beacon", ("sync", "cpm"): "CPM sync", ("sync", "follow"): "Follow spreading code",
         ("sync", "frame"): "Frame by preamble", ("sync", "inversion"): "Detect inversion", ("sync", "ofdm"): "OFDM sync",
         ("sync", "pilots"): "Channel from pilots", ("sync", "port_subset"): "Use first ports",
         ("sync", "port_training"): "Port training", ("sync", "ports"): "Multi-port estimate",
         ("sync", "preamble"): "Find preamble", ("sync", "puncture"): "Detect puncturing", ("sync", "quality"): "Measure quality",
         ("sync", "runs"): "On-off timing", ("sync", "search"): "Search for pattern", ("sync", "spatial"): "Combine antennas",
         ("sync", "spread"): "Align to spreading code", ("sync", "squelch"): "Squelch", ("sync", "startstop"): "Start-stop characters",
         ("sync", "tone"): "Lock pilot tone",
         ("wave", "cpm"): "CPM demodulate", ("wave", "stagger"): "Undo offset (staggered) QAM", ("wave", "vsb"): "VSB demodulate",
         ("symbol", "carriers"): "Pick carriers", ("symbol", "dft"): "DFT despread", ("symbol", "frame_order"): "Frame cell order",
         ("symbol", "header"): "Physical header", ("symbol", "interleave"): "Deinterleave symbols",
         ("symbol", "keying"): "Detect keying", ("symbol", "layers"): "Layer mapping", ("symbol", "marker"): "Strip marker symbols",
         ("symbol", "multilevel"): "Multilevel demap", ("symbol", "pilots"): "Strip pilots",
         ("symbol", "port_carriers"): "Port carriers", ("symbol", "puncture"): "Depuncture symbols",
         ("symbol", "qdelay"): "Undo Q delay", ("symbol", "scramble"): "Descramble symbols", ("symbol", "spacetime"): "Space-time decode",
         ("symbol", "spatial_demap"): "Spatial demap", ("symbol", "spread"): "Despread", ("symbol", "take"): "Take symbols",
         ("code", "commutator"): "Commutated decode", ("code", "diversity"): "Combine copies", ("code", "place"): "Place in word",
         ("code", "surround"): "Add lead and tail", ("code", "try"): "Try hypotheses", ("code", "uncoded"): "Uncoded",
         ("code", "words"): "Check words",
         ("link", "packets"): "Packets", ("link", "reassemble"): "Reassemble", ("link", "text"): "Text"} # what a step does, in words (else its kind)
VERBS[("code", "block")] = "Block decode"
VERBS[("code", "conv")] = "Convolutional decode"

ABOUT = {
    ("signal", "shift"): "Moves the signal up or down in frequency, to put it at zero.",
    ("signal", "resample"): "Changes the sample rate by a fraction, to give a set number of samples a symbol.",
    ("signal", "lowpass"): "Keeps what is below a cut-off frequency: cuts neighbours and noise.",
    ("signal", "highpass"): "Keeps what is above a cut-off frequency.",
    ("signal", "bandpass"): "Keeps one band of frequencies.",
    ("signal", "bandstop"): "Removes one band of frequencies.",
    ("signal", "channelize"): "Takes one channel out of a wider capture and brings it to zero.",
    ("signal", "decimate"): "Keeps every n-th sample: a lower sample rate, without a filter.",
    ("signal", "deemphasis"): "Undoes the pre-emphasis a transmitter applied to the audio or data.",
    ("signal", "erase"): "Mutes, or cuts out, spans of the samples.",
    ("signal", "filter"): "A filter from the library, picked by name.",
    ("signal", "level"): "Takes a level away and applies a gain: sets what a demodulated signal's zero is.",
    ("signal", "conjugate"): "Flips the spectrum (swaps I and Q), for a signal that arrives mirrored.",
    ("signal", "dc_block"): "Removes the constant offset (DC) a receiver leaves at the centre.",
    ("signal", "subcarrier"): "Removes a sine subcarrier that carries the data (PCM/PSK/PM).",
    ("sync", "agc"): "Evens out the signal level as it rises and falls.",
    ("sync", "align"): "Aligns bits to repeating markers, to find where each unit starts.",
    ("sync", "beacon"): "Finds and follows a known signal that repeats, and cuts the samples into its periods.",
    ("sync", "burst"): "Cuts the signal into bursts; the steps after this one are built again for each.",
    ("sync", "cancel_tones"): "Finds steady tones (a jammer, a leaking carrier, a spur) and subtracts them.",
    ("sync", "carrier"): "Finds the carrier's frequency and phase error and removes it.",
    ("sync", "cpm"): "Timing and carrier recovery for a continuous-phase (CPM) signal.",
    ("sync", "delimit"): "Finds where frames start in the bits, by the word that precedes them.",
    ("sync", "equalize"): "Undoes the channel's echoes and distortion.",
    ("sync", "follow"): "Finds a continuous spreading code and follows it.",
    ("sync", "frame"): "Finds frames in the symbols by a known preamble.",
    ("sync", "inversion"): "Detects a mirrored spectrum from known symbols, and turns them back.",
    ("sync", "ofdm"): "Finds an OFDM signal's symbol timing and frequency, and its guard intervals.",
    ("sync", "pilots"): "Estimates the channel from pilot cells and removes it.",
    ("sync", "port_subset"): "Uses the first few antenna ports of a multi-port estimate.",
    ("sync", "port_training"): "Channel training from the known symbols of each antenna port.",
    ("sync", "ports"): "Estimates the channel of several antenna ports from a resource map.",
    ("sync", "preamble"): "Finds a burst's start from its preamble: its repetition, or its known waveform.",
    ("sync", "puncture"): "Finds how a convolutional code was punctured, among the symbols.",
    ("sync", "quality"): "Measures Es/N0, Eb/N0 and EVM of the locked symbols; passes them on unchanged.",
    ("sync", "runs"): "Times on-off keying by the lengths of its on and off runs.",
    ("sync", "search"): "Looks for a known pattern anywhere in time and frequency.",
    ("sync", "skip"): "Leaves out the first bits, where a code's words start.",
    ("sync", "spatial"): "Combines the antennas' signals into one (MRC, ZF or MMSE).",
    ("sync", "spread"): "Aligns the chips to a spreading code's symbols.",
    ("sync", "squelch"): "Passes only the stretches where the signal is above a threshold.",
    ("sync", "startstop"): "Reads asynchronous start-stop characters (as in RTTY) from the levels.",
    ("sync", "timing"): "Finds when to sample each symbol, and gives one value per symbol.",
    ("sync", "tone"): "Locks to a pilot tone and moves it to zero.",
    ("wave", "am"): "Reads the amplitude: demodulates AM.",
    ("wave", "cpm"): "Demodulates a continuous-phase signal (GMSK, MSK, GFSK with a set pulse) to symbols.",
    ("wave", "fm"): "Reads the frequency: demodulates FM, FSK and GFSK.",
    ("wave", "ofdm"): "Demodulates OFDM: FFT of each symbol, to its carriers.",
    ("wave", "shape"): "Filters with the transmit pulse (RRC, Gaussian, ...) to get the best chance at each symbol.",
    ("wave", "ssb"): "Demodulates single sideband.",
    ("wave", "stagger"): "Delays the Q part by half a symbol: offset-QPSK and similar.",
    ("wave", "vsb"): "Demodulates vestigial sideband (ATSC).",
    ("symbol", "carriers"): "Takes the data cells out of OFDM carriers by a resource map.",
    ("symbol", "constellation"): "Turns each symbol into bits by the constellation's map (BPSK, QPSK, QAM...).",
    ("symbol", "dft"): "Undoes DFT spreading of OFDM data cells (SC-FDMA).",
    ("symbol", "differential"): "Reads the change from one symbol to the next, not the symbol (DBPSK, DQPSK).",
    ("symbol", "frame_order"): "Puts a frame's data cells in the order the map gives.",
    ("symbol", "header"): "Reads a physical-layer header from the symbols.",
    ("symbol", "interleave"): "Undoes an interleaver working on symbols.",
    ("symbol", "keying"): "Detects which waveform of a set was sent (keying), instead of a symbol.",
    ("symbol", "layers"): "Maps symbols to or from spatial layers.",
    ("symbol", "marker"): "Removes marker symbols before each frame.",
    ("symbol", "multilevel"): "Demaps a multilevel (coded modulation) definition.",
    ("symbol", "pilots"): "Removes known pilot symbols from among the data.",
    ("symbol", "port_carriers"): "Takes the data cells of several antennas' OFDM carriers.",
    ("symbol", "puncture"): "Puts back the symbols a transmitter dropped.",
    ("symbol", "qdelay"): "Undoes a cyclic delay of the Q part within blocks.",
    ("symbol", "scramble"): "Takes off a scrambling sequence applied to the symbols.",
    ("symbol", "spacetime"): "Decodes a space-time code (Alamouti).",
    ("symbol", "spatial_demap"): "Demaps symbols of several spatial layers together.",
    ("symbol", "spread"): "Takes off a spreading (chip) sequence.",
    ("symbol", "take"): "Keeps some of the symbols: every n-th, or a span.",
    ("symbol", "turn"): "Rotates the symbols by a fixed angle: fixes a phase ambiguity.",
    ("code", "block"): "Decodes a block code (Reed-Solomon, BCH, Hamming...) by its definition.",
    ("code", "commutator"): "Decodes a code whose output is shared among several trellis encoders in turn.",
    ("code", "conv"): "Decodes a convolutional code (Viterbi) by its definition.",
    ("code", "diversity"): "Combines repeated copies of the same bits.",
    ("code", "interleave"): "Undoes a bit interleaver.",
    ("code", "line"): "Undoes a line code on the bits (NRZI, Manchester, inversion...).",
    ("code", "marker"): "Removes marker words from among the bits.",
    ("code", "place"): "Puts the soft bits of part of a word in place among erasures.",
    ("code", "scramble"): "Takes off a scrambler (whitening) from the bits.",
    ("code", "surround"): "Adds a word before and after frames.",
    ("code", "take"): "Keeps some of the bits: every n-th, or a span.",
    ("code", "try"): "Tries several settings or hypotheses and keeps the one that checks.",
    ("code", "uncoded"): "Passes the bits on as they are: the signal carries no code.",
    ("code", "words"): "Checks the bits against a table of words.",
    ("link", "compression"): "Decompresses a packet's contents.",
    ("link", "crc"): "Checks a frame's CRC; failing frames are marked failed.",
    ("link", "delimited"): "Splits packets from bits by a delimiter flag or length.",
    ("link", "encapsulation"): "Takes the payload out of an encapsulating protocol.",
    ("link", "frame"): "Takes a frame's fields out of its link-layer definition (HDLC, AX.25, ...).",
    ("link", "header"): "Reads a link header's fields.",
    ("link", "packets"): "Cuts the bits into packets.",
    ("link", "reassemble"): "Joins message pieces into whole messages.",
    ("link", "text"): "Reads the bits as text by an alphabet.",
} # a step in a sentence (what the picker says under its name)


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
