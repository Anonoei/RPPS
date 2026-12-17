"""The bursts of a capture: found, grouped into systems, tried; and TDMA bursts demodulated one by one

    inv = rp.analysis.burst.find(src, seconds=60)       # every burst, at every frequency, in one pass: t0, t1, freq, width, snr, level
    gs = inv.groups()                                   # systems: one width, one channel grid (hopping), one burst at a time
    t = rp.analysis.burst.trial(gs[0], src)             # what the first is: FSK / OOK / linear / chirp, its rate, a shipped profile
    print(t)        # "2-GFSK: 100009.9 Bd, tones 58825.7 Hz apart (h 0.59) ...; zwave/r3 {...}: 40 frames, 40 checks passed; named zwave/r3"

`rpps bursts <capture>` prints the same. The modules, in the order they work:
  inventory  `find`, `BurstFinder`, `Inventory`: a short-time spectrum (frames of about 25 us, a Hann window) at fixed stream
             positions, each bin's noise level a low percentile of its quiet frames, cells over two thresholds (a false-alarm
             rate), connected cells (union-find, no loop over frames) one burst; the same under any cut into blocks;
             the radio's own (LO, band edges) and a strong burst's keying are marked artifacts, not dropped
  keyed      `keyed`: the FSK and on-off keyed signals of a block, bursts or steady, each with the steps to its bits
  grouping   `group`, `Group`: bursts of one width, then one channel grid, then bursts that never overlap and move between
             channels (a hopper), its lengths, period and duty
  trials     `trial`, `Trial`: each burst of a group cut to baseband (an FFT cut, no filter design) and looked at: envelope
             (constant, on-off, linear, chirp), then the modulation tried: FSK (rate, tones, the shared leading bits, a CRC),
             on-off keying (unit and coding), linear (this package's `demodulate`), chirps (LoRa: bandwidth, spreading
             factor from the chirp's slope, the sync word dechirped off the frames, the profile of the matching row of
             config/table/analysis/chirp_systems run on them); the shipped profiles that fit the
             rate and bandwidth are run, and one that reads most of the bursts (a check passes, or a frame in most of
             them) names the group
This stands beside the survey's burst times, rp.sync.Burst, spectrum.waveform.on_off and spectrum.hopping.track, which
read one signal; `find` reads a whole capture, every frequency at once. A narrow signal (Sigfox's 100 Hz) needs frames
as long as 1/width: `find(..., nfft=4096)`, which identify picks itself (`inventory.frame_for`) and a box's group
names the box there when no shipped profile verifies on it (rpps.analysis.identify).

TDMA bursts demodulated one by one: each acquired on the preamble the bursts share, as a TDMA receiver must

    r = rp.analysis.burst.demodulate(x, Fs)                       # or mod=, baud=, preamble= (symbols) when known
    print(r)       # "12 bursts, qpsk at 100.0 kBd, a 48-symbol preamble; frame 4.615 ms, 8 slots; EVM 6.1% median"
    b = r.bursts[0]
    b.symbols, b.bits, b.cfo, b.evm, b.slot, b.frame   # carrier-, timing- and phase-corrected symbols, decided bits

Every burst comes from another transmitter (or the same one after a gap), with its own carrier offset, phase and symbol
timing, and is too short to train loops on: so each is acquired on its own, data-aided, from the preamble.

  1. rpps.analysis.framing.frames.bursts gates the bursts (bursts that touch cut apart at a guard time or a power step:
     frames.split) and acquires each blind (rate, modulation, offset); bursts too short
     for that keep only their span. The modulation is the bursts' majority, the rate their median (or `mod` / `baud`).
  2. The preamble: the leading run of symbols the bursts agree on, as phase steps (rpps.analysis.framing.frames.preamble, or
     `shared_preamble` for a short one, whichever is longer), or `preamble` given. A network's burst types each carry a
     unique word of their own: when the bursts share fewer than `min_shared` symbols, they are grouped by length and
     each group's own preamble found (`burst_kinds`); each burst is acquired on its kind's. Known symbols elsewhere (a
     mid-amble, a postamble: `shared_segments`) serve the same way, at their offset; with none at all, each burst is
     returned as acquired blind (`Bursts.blind`: its phase known only to the constellation's symmetry). Its symbols are rebuilt from the steps and turned onto the constellation (one rotation for all
     bursts: the M-fold phase ambiguity is the same for every burst, so their bits agree with each other).
  3. In each burst the preamble is found by correlating its shaped waveform in pieces (the pieces' magnitudes added: a
     carrier offset costs little), then the fractional timing that best matches the preamble's phase steps (blind to
     the carrier), then from z_k = y_k conj(p_k) over the preamble: the carrier offset (the mean turn of z_k z*_{k-1})
     and the phase and gain (sum z_k with the turn taken out).
  4. The burst's symbols, from the preamble to the end of the gate, are taken at that timing and corrected. A burst of
     several `window`s has its symbol clock followed (`retime`): the matched filter's energy peak in each window
     (rpps.sync.time.mat.best_tau), a line through them anchored on the preamble (the clock offset, `clock`). A second-
     phase from decisions on the constellation's points, tracked across 32-symbol windows (rpps.sync.phase.decided), follows what is left of the carrier
     through the data; decisions give bits, the soft demapper LLRs (`llr`, noise from the burst's own symbols), and the error vector magnitude.
  5. The TDMA structure: the period of the bursts' starts (rpps.analysis.spectrum.waveform.on_off, else `frame`) and the slots,
     clusters of the starts within a frame (to within `slot_tol` symbols): each burst's frame and slot.
Limits: the clock is followed as a straight line (a constant offset over the burst), from windows of a few hundred
symbols; a burst whose preamble is weaker than the data's noise floor allows is reported with `ok` False and no bits.

A network's burst time plan (rpps.plan) from the bursts rp.sync.Bursts detects: `learn_plan` (the BTU, the frame, each
carrier's slots and the kinds of burst in them), and whether a plan, learned or told, explains the bursts:
`check_plan` (each burst in a slot of its carrier and kind, the plan's origin and clock fitted to them; rp.viz.bursts
draws it, folded on the superframe or along the capture).

Modules: `preamble` (what the bursts share), `demod` (each burst acquired and demodulated; the frame and slots),
`plan` (units, learn_plan, check_plan), `inventory`, `grouping`, `trials` (above).

Burst code elsewhere: what a receiver runs is in the data path, which may not import this package.
  - rpps.sync.burst: `Burst` (bursts gated from a stream by energy), `BurstTx` (bursts placed in a stream)
  - rpps.sync.plan: `Bursts` (bursts cut where a burst time plan puts them), `PlanTx`
  - rpps.profile.burst: the runners for a profile's `burst` step (receive and transmit)
  - rpps.plan: burst time plans as definitions; rpps.viz.plots.bursts draws bursts against them
"""
from . import demod, grouping, inventory, plan, preamble, trials
from .demod import BurstResult, Bursts, acquire, demodulate, retime
from .grouping import Group, group
from .inventory import BurstFinder, Inventory, find
from .keyed import Keyed, keyed
from .plan import NoPlan, PlanCheck, Units, check_plan, learn_plan, units
from .preamble import Segment, burst_kinds, periodic_word, preamble_symbols, shared_preamble, shared_segments
from .trials import BurstLook, Trial, trial
