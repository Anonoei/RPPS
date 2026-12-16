"""Identify what a signal is and how to receive it, one function an input

    identify.signals(source)           # every signal of a capture: each step that processes it (`capture`)
    identify.symbols(x, "qpsk")        # which code timed, carrier-corrected symbols carry
    identify.bits(x)                   # what layers a decoder's output (or any bits) still has

Blind FEC identification

Takes hard bits (what a demodulator produced, with an unknown bit mapping, rotation and alignment)
and asks which code they are most likely carrying. Every test is a parity relation that holds on
codewords but is a coin flip on anything else, so a hypothesis is scored by how far its relation
sits from 50% (a deviance z-score), then corrected for how many hypotheses were tried.

 conv: rate 1/n feed-forward convolutional codes. For generators g_a, g_b: (c_a * g_b) xor (c_b * g_a) = 0
 block: any linear block code / LDPC given its parity-check matrix H, at every word alignment
 scramblers: an additive scrambler of period T just adds a fixed pattern to the relation, so folding the relation
    by T (with `periods`) finds it. Self-synchronising scramblers are undone with `descramblers` first.

The tests are about structure, not about being right: a noisy channel weakens them, and the verdict
is None when nothing stands out.
"""
from ..framing.repeat import repeat_period
from ._streams import diff_alphabets, bit_streams
from ._scans import repeat_check, scan_frames, scan_block, config_blocks, whiteness, detect_fec, decode_tail, scan_rs, guess_block
from ._profiles import match_profile, window_symbols
from ._detection import CodeDetection, _named
from ._blind import bits, bits_framed, Framed, _distinct
from ._save import save, save_product
from ._core import symbols
from .capture._reading import nearest
from .capture import signals, SignalID, SignalEvent
