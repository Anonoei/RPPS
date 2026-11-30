"""Coherent continuous-phase modulation in the data path: M-ary, any rational modulation index (several in turn:
multi-h), full or partial response, with a precoder; transmit and a soft-output receiver

    tx = bits + rp.wave.CPM("soqpsk/irig106", sps=8)                                   # bits to samples
    llr = rx + rp.sync.CPMSync("soqpsk/irig106") + rp.wave.CPMDemod("soqpsk/irig106")   # samples to LLRs

A modulation is a definition, config/cpm/<group>/<name>.json (`rp.wave.cpm.load`, `rp.load("cpm/...")`): the alphabet,
the modulation index or indices, a frequency pulse (config/pulse: rect, gaussian, lrc, wsrc) and optionally a precoder
(config/cpm/precoder: `Precoder`). Shipped: `fsk/msk`, `fsk/pcmfm` (IRIG 106 PCM/FM without its premodulation filter),
`gmsk/bt0p25`, `bt0p3`, `bt0p5`, `gmsk/gsm`, `soqpsk/irig106` (SOQPSK-TG), `soqpsk/milstd188181`, `soqpsk/tg` and
`soqpsk/rect` (the ternary precoder alone), `multih/artm` (ARTM CPM).

## The signal

    s(t) = exp(j theta(t)),   theta(t) = 2 pi sum_k h_k a_k q(t - kT),   q(t) = integral of g, q(L T) = 1/2

a_k the frequency symbols: 2 u - (M - 1) of the input symbols u, or what the precoder makes of them. h_k = K_k / P
whole numbers over a common denominator, so the settled phase is a whole number of pi / P and the transmitter's output
does not depend on how its bits are cut.

## The receiver

1. `rp.sync.CPMSync` (sync): symbol timing and coarse frequency from blocks of samples, and the samples at a whole
   number a symbol, a symbol starting at the first.
2. `CPMDemod` (here): a correlator per waveform, a trellis (`trellis.Receiver`: the precoder's state, the older symbols
   of the pulse, the phase state; minimized, so full-response SOQPSK has 4 states), the carrier's phase from block
   estimates over its decisions, and the shared forward-backward algorithm (`rp.code.types.siso`) for LLRs.
3. A pulse longer than the receiver cares to follow is truncated (`reduce` symbols of L: pulse truncation, Perrins and
   Rice 2007): SOQPSK-TG spans 8 symbols and is received over 1 or 2.

The blind, offline GMSK / SOQPSK detector (per-survivor carrier loops, its own symbol rate and timing search) is
`rpps.analysis.modulation.cpm`.

**Limits:** the receiver trellis is built up to 2^14 states; the transmitter takes whole samples a symbol; there is no
carrier estimate better than decision directed, so a frequency offset beyond what `CPMSync` and the search's `fmax`
cover is not found, and a large P (ARTM, PCM/FM at h 0.7) tolerates less of it.
"""
from .modulation import Modulation, Precoder, Modulator, load
from .trellis import Receiver
from .stages import CPM, CPMDemod
