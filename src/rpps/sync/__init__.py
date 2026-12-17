"""Sync: estimate something unknown about the data and correct or align it, at whatever representation it can be separated

Its estimates go to `stream.est[name]`, never into the data. **Block estimation and block-rate tracking are first
class; per-sample loops are second class.**

## First class: block estimation, tracked across windows

Estimate from a window with block operations (FFTs, correlation, least squares), then a slow loop run **once per window**
(`track`: critically damped second order, wide while it pulls in, coasting through gated windows) carries each parameter
and its rate across windows and gates outliers; the correction is evaluated per item.

| Estimates | Operator | Profile method |
|---|---|---|
| symbol timing | `time.OerderMeyr`: square-law, cubic interpolation; follows a clock 200 ppm off | `timing: oerder_meyr` (default) |
| symbol timing, the matched filter fused in | `time.MatTrack`: the matched filter's energy maximum (MatRRC), read only at the instants; on a GPU too | `timing: mat` |
| symbol timing and segment alignment from a word every segment | `time.WordTiming` (a small roll-off, many levels, a vestigial sideband) | `timing: word` |
| symbol timing and framing of frames sent whenever there is one, each with a preamble (Mode S) | `time.PreambleTiming`: the grid placed anew where the preamble correlates, the frame's start published | `timing: preamble` |
| frames of a layout found and equalized to real levels | `equalize.FrameLS`: widely linear least squares on the known symbols and decisions (vestigial sideband) | `equalize: frame` |
| carrier frequency and phase | `phase.MPower`: M-th power of the phase, FFT acquisition | `carrier: mpower` (default) |
| channel | `equalize.BlockLS`: least squares per window against decisions; `blind=True`: constant modulus by least squares until the eye opens; `layout`: known symbols as targets, `feedback`: decision feedback | `equalize: ls` (default), `"blind": true`, `"layout"`, `"feedback"` |
| fading channel from known probes (a `rp.symbol.Layout`) | `equalize.ProbeDFE` (soft symbols), `equalize.ProbeDemap` (LLRs: maximum-likelihood sequence estimation, or the DFE): the channel solved on each probe and interpolated between them (`rpps.sync.equalize`) | `equalize: dfe`, `mlse` |
| OFDM timing and frequency | `CPSync`: from the cyclic prefix (`cp_modes`: which size and prefix) | `ofdm` |
| OFDM offset in whole subcarriers, pilot pattern phase; frames | `PilotAlign`: a resource map's pilot cells; `OFDMFrameSync`: a symbol known whole, frame by frame (`find_symbol`: in a capture, which identities, where: a cell search); `OFDMWordSync`: words sent differentially on some carriers | `ofdm: pilots`, `frame`, `word` |
| Frames behind a preamble of shifted repetitions | `RepeatedPreambleSync`: found by the repetitions, its signaling read | `ofdm: preamble` |
| OFDM channel, with each cell's reliability | `PilotEqualizer`: a map's preamble (training) and pilots, or scattered pilots interpolated in time and frequency; gives `Data.weights` | `pilots` |
| multi-antenna channels, port by port | `PortEstimator` (a resource map per port, orthogonal in time, frequency or by a cover over training symbols), `PortTraining` (a layout per port): `Data.csi`; `SpatialEqualizer` (MRC, ZF, MMSE) takes it off, giving the layers with weights | `ports`, `port_training`, `spatial` |
| CPM symbol timing and coarse frequency | `CPMSync`: the squared signal's lines (h a multiple of 1/2), else the cyclic mean of delayed products (timing only); its carrier phase is estimated in `wave.CPMDemod`, block by block over its decisions | `sync: cpm` |
| carrier of half-sine offset QPSK, before its rails are realigned | `phase.StaggeredCarrier`: the squares' chip-rate lines, the preamble tells the rails apart | `carrier: staggered` |
| carrier of offset QPSK with no preamble, before its rails are realigned | `phase.StaggeredWordCarrier`: the squares' symbol-rate lines, a unique word tells the rails apart | `carrier: staggered`, `word` |
| carrier phase per frame | `PilotPhase` (a layout's known symbols), `phase.FFCarrier` (Viterbi & Viterbi) | `carrier: pilots`, `carrier: ff` |
| spectral inversion | `Inversion`, `inversion.sense` (known symbols turning backwards) | `inversion` |
| frame starts | `FrameSync` (a preamble and the best word of a header code; or named alternatives, Zadoff-Chu sets, a word mid-burst, real levels, what the match says: word, scale, cfo, esn0, modulation; `period`: a grid of frames running on from each match, for a word that comes only every so many frames; a profile's `cpm`: the word modulated, found among oversampled samples), `Delimiter` (a word among bits) | `frame`, `delimit` |
| alignment on bits | `Align` (markers, patterns, polarity; or a check, `checks`: a code's parity and offset words, a CRC, a constant weight, repeated copies; `stride`: only at whole frames), `Puncture` (puncture phase), `Skip` (a known start) | `align`, `puncture`, `skip` |
| asynchronous characters; on-off keying by run lengths | `StartStop` (`StartStopTx`), `RunTiming` (`RunTimingTx`) | `startstop`, `runs` |
| modulation (PSK, QAM, APSK), rate, roll-off, offset | `Acquire` (`detect` once, at the standard roll-off the spectrum's stands for, `rate.ROLLOFFS`, scored by one likelihood fit, `math.prob.mixture_fit`; roll-off: `rate.find_rolloff`, `rolloff.fit_rolloff`), `Lock` (a snapshot: `Lock.find`, `lock.update`; contiguous blocks joined: `lock.follow`); `cumulants.classify` | |
| channel code, bit map, alignment | `AcquireFEC` | |
| known patterns anywhere in time and frequency (tone arrays, chirps, spreading codes, preambles) | `PatternSearch` (`search`: the detections alone): FFT correlation of a pattern definition's segments over delay, frequency and drift at a false-alarm-controlled threshold, one block per detection, moved to 0 Hz (rpps.sync.pattern_search) | `search` |
| where a spreading code's symbols start, among chips | `SpreadSync`: the offset despreading is strongest at, block by block | `spread` |
| a continuous spreading code | `PatternTrack`: found by the search, then delay and frequency tracked, so that despreading follows; transmitting, `FollowTx` spreads, a `Pilot` adding a code with no data (in quadrature, or in alternate chips; `PilotTx` beside a frame step's channel: cdma2000's PN) | `follow` (`pilot`), `frame` (`pilot`) |
| bursts | `Burst` splits a stream into bursts, `BurstTx` places them; `Bursts` on many carriers, placed in a burst time plan (rpps.plan) whose origin it acquires and tracks, `PlanTx` places them by one; `Preamble` finds each one's preamble (`attach_tx()`: its `PreambleTx`) | `burst`, `preamble` |
| whether an FM signal is there | `NoiseSquelch`: the discriminator's power above the signal's band, over a span centered on each sample; zeros while it is noise (a timing estimator then sees the signal's windows, not the noise around it). `Squelch`: the input's power over a threshold | `squelch: noise`, `squelch: power` |
| a pilot tone | `ToneLock` (FM stereo's 19 kHz, a vestigial sideband's carrier; `search`: found within a span first) | `tone` |
| tones on a signal (a jammer, carrier leakage, spurs) | `CancelTones`: each window's strongest lines estimated and subtracted (rpps.sync.cancel) | `cancel_tones` |
| a decoded signal's place, to take it out | `cancel`: delay, frequency and complex amplitude of a reference by least squares, subtracted; `successive`: decode and subtract until nothing is left | |

Rules for feedforward estimators:

1. **Windows sit at absolute stream positions** (`[k*W, k*W + L)`, history carried between blocks), so output does not
   depend on how the stream is cut.
2. **Drifting parameters are tracked across windows**, not held per window (a free-running SDR is 10-20 ppm off and
   wanders), and the correction is evaluated per sample.
3. **Windows are set in time, not symbols**: oscillator phase wanders in time (cycle slips at 8 ms windows, none at 2 ms).
4. **Latency is declared** in `stream.est[name]["latency"]` (seconds), not added to `meta.delay`, the group delay.

A profile's sync steps name **what** is estimated (`carrier`, `timing`, `equalize`, `frame`) and get the first-class
method; another is chosen by name in `defaults`: `{"timing": {"method": "mat"}}`. A new estimator is registered with
`rp.profile.steps.register_sync_method`.

## Second class: per-sample loops

`loops` (`rpps.sync.loops`) holds them, for signals and conditions block estimation does not suit, as references and for
comparison: `loops.MM` (Mueller & Muller, Gardner), `loops.TLL` (a timing locked loop around a detector from
`loops.ted`: `ted="zx"` zero crossing, `"el"` early-late), `loops.Costas` (M-PSK, or any constellation's points),
`loops.AGC`, `loops.PeakAGC`, `loops.Squelch`, the adaptive equalizers `loops.LMS` and `loops.CMA`. Profiles reach them
by name (`timing: mm`, `gardner`, `timing: {"method": "tll", "ted": "el"}`, `carrier: costas`, `agc: loop`,
`equalize: lms`, `cma`). Their loop filter is `loops.pll.PILoop` (gains from a bandwidth: `loops.pll.loop_gains`).

## Known, measured, detected

- `time.Known`: timing that is given, not estimated (a loopback, a source whose timing is known); fuses the matched
  filter before it (`timing: known`).
- On a GPU (`rpps._accel.gpu()`, WebGPU; the host without one), by `"gpu": true` in a step's sync settings:
  `time.MatTrack` (`timing: mat`: the held samples filtered and read at the instants on the device, windows measured a
- On a GPU (`rpps._accel.gpu()`, WebGPU; the host without one), by `"gpu": true` in a step's sync settings:
  `time.MatTrack` (`timing: mat`: the held samples filtered and read at the instants on the device, windows measured a
  group at a time), `FrameSync` (`frame`: the preamble metric) and `time.OerderMeyr` (the window sums and the symbols
  read). Each stays on the host for calls too small to pay (`rpps.sync.settings`: `matrack`, `om`, `frame`). They agree
  with their host paths to single-precision rounding. A `Parallel(gpu=True)` receiver switches them on in its front.
- `detect`, `Detection`, `rate.find_baud`: the feed-forward estimates `Acquire` runs (rate, timing, modulation, offset,
  phase); blind analysis uses them too.
- `quality`: Es/N0, Eb/N0 and EVM of locked symbols, once (`measure`), over a window (`Track`) or on the stream
  (`Monitor`, `{"sync": "quality"}`); each symbol's error (`errors`) and an analyzer's error summary (`summary`: EVM, MER,
  magnitude and phase error, IQ offset, gain imbalance, quadrature error).

**`AcquireFEC`** does for the code what `Acquire` does for the modulation: on timed, carrier-corrected symbols it finds
the configured code, bit map and alignment (`analysis.identify`: convolutional codes, RS behind a Forney interleaver,
HDLC, block codes), names the profile that decodes it, then tracks by re-encoding once per window and putting carrier
turns and symbol slips right; `est["fec"].rx()` decodes. With `blind=True` the blind tools (`rpps.analysis`) run when no
definition fits; what they find is a `Guess`, a definition that decodes once saved.
"""
from .. import _config


from .acquire import Acquire, Detection, Lock, detect, track_timing
from .time.mat import best_tau, matrix_mf, centers_in, centres_in
from . import rate, quality, cumulants
from .rate import find_baud, find_rate
from .acquire_fec import AcquireFEC
from .align import Align, AlignTx
from .skip import Skip
from .spread import SpreadSync
from .puncture import Puncture

from . import phase
from . import time

from . import agc
from .agc import AGC, PeakAGC
from . import equalize
from .squelch import NoiseSquelch, Squelch
from . import loops
from .pilots import PilotEqualizer, PilotPhase
from .spatial import PortEstimator, PortSubset, PortTraining, SpatialEqualizer
from .frame import FrameSync, Delimiter, word_errors
from .solve import solve_word, WordRule, WordSolution
from . import inversion
from .inversion import Inversion
from .ofdm import CPSync, PilotAlign, OFDMFrameSync, cp_modes, OFDMWordSync, find_symbol, SymbolHit
from .repeated import RepeatedPreambleSync
from .burst import Burst, BurstTx
from .tone import ToneLock
from .cancel import CancelTones
from .preamble import Preamble, PreambleTx
from .plan import Bursts, PlanTx
from .cpm import CPMSync
from .subtract import cancel, successive, Cancelled
from .pattern_search import PatternSearch, PatternHit, SearchTx, search
from .follow import PatternTrack, FollowTx, Pilot, PilotTx
from .beacon import Beacon, beacons, load_beacon
from . import checks
from .startstop import StartStop, StartStopTx
from .runs import RunTiming, RunTimingTx

from ..base.rpps import tag_stages as _tag_stages
from ..base.types import Category as _Category
_tag_stages("rpps.sync", _Category.SYNC)
