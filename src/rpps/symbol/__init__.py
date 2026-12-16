r"""Modulation: the symbol layer (channel bits <-> symbols, `*` and `/`); the waveform layer is rpps.wave

A signal is built from explicit pieces, and a new kind of signal is a new config or a new piece, not a new special case.

| Layer | Pieces | Operator | What flows |
|---|---|---|---|
| **Symbol** (`rp.symbol`; codes and waveform sets from `rp.sequence`) | `Constellation`, `Differential`, `Turn`, `Spread`, `Keying`, `Carriers` | `*` encodes, `/` decodes | bits, symbols, chips (a `Pipe` each; decoding ends in LLRs) |
| **Waveform** (`rp.wave`; pulses from `rp.signal.filters.load("pulse/...")`) | `Shape` / `Matched`, `Stagger`, `FM`, `FMDemod` | `+` | symbols and samples (a streaming `Stage` each; any block length) |

## Constellations

A constellation is a set of points and the ways of labelling them with bits. PSK, QAM, APSK and ASK are generators
(`rp.symbol.PSK(8)`, `rp.symbol.QAM(16)`, `rp.symbol.generate("64QAM")`); anything else is a config file
(config/constellation/<group>/<name>.json):

    {"points": [{"mag": 1, "pha": 45}, {"re": 0, "im": 2}, [-1.5, 0]],
     "maps": [{"map": [0, 1, 3, 2], "comment": "Grey"}]}

`maps[i].map[point]` is the value (bits, first bit most significant) the point carries. Points are scaled to unit mean
power unless `"normalize": false`. The first map is also turned by every rotation the points allow, with and without
spectral inversion (`rp.symbol.load("psk/qpsk", "R090 inverted")`): the maps a receiver has to try when it does not know
the carrier phase or the IQ sense. Shapes and definitions are separate: DVB-S2's 16APSK is
`rp.symbol.load("apsk/dvbs2_16apsk", rate="3/4")`, not `generate("16APSK")`.

## Differential coding

Explicit: `bits * rp.symbol.load("psk/bpsk") * rp.symbol.Differential()` is DBPSK; the constellation's points are then the
phase *changes*. 802.11b DQPSK is `psk/qpsk_axes` + `Differential()`; pi/4-DQPSK the ordinary 45 degree `psk/qpsk` +
`Differential()`. `Differential(lag=n)` takes the change from the symbol `n` before (n interleaved differential streams,
as the same carrier of consecutive OFDM symbols sent in turn); a profile says `{"symbol": "differential", "lag": n}`.
Bit-level differential coding (NRZ-M, NRZ-I) is `rp.code.Line`.

## Turned symbols

`Turn([45, 0])` turns symbol k by the k-th angle of a list that repeats: pi/4-QPSK as an absolute mapping (VDES: the points
on the axes, then those at 45 degrees, alternately) is `psk/pi4_qpsk` then `Turn`; a profile says
`{"symbol": "rotate", "degrees": [45, 0]}`. The count starts at the stream's first symbol (`offset` moves it).

## Waveform sets

`Keying` picks one waveform of a set (`rp.sequence`: M complex waveforms of N samples) per symbol, and demaps it to LLRs
by the best correlation of each bit value, with or without the carrier phase; optionally more bits ride on the symbol's
phase, as changes from the symbol before. M-ary FSK, chirp spread spectrum, Walsh and +-1 chip sets and complementary
code keying are the one operator with different sets:

    rp.symbol.Keying(rp.sequence.tones(16, 16))                                   # noncoherent 16-FSK
    rp.symbol.Keying(rp.sequence.cyclic(rp.sequence.chirp(128), map="gray"))      # chirp spread spectrum, 7 bits a symbol
    rp.symbol.Keying(rp.sequence.load("cck_64"), phase="qpsk_axes")               # 802.11b 11 Mb/s: 2 + 6 bits in 8 chips

## Frame structure

Known structure among the symbols of a frame (`rpps.symbol.frame`), restarted at each frame start a profile gives it:

- `Header`: known symbols then a short code carrying fields (`config/header/physical`,
  `rp.symbol.load_header("dvbs2_pl")`). Receiving it decodes the fields (every code word tried, soft) and publishes them
  for the profile; transmitting it builds them.
- `Layout`: which symbols of a frame are known, and their values: runs at positions, once or repeated, from constants,
  lists, phases or sequences, different from frame to frame if the system says so (`config/layout`,
  `rp.symbol.load_layout("dvbs2/pilots")`; `rpps.symbol.layout`). The one description pilot removal, the carrier phase
  from pilots (`rp.sync.PilotPhase`) and equalizer training (`rpps.sync.equalize`) read.
- `Pilots`: a layout's known symbols removed on receive, inserted on transmit (DVB-S2: 36 after every 16 slots of 90).
- `PhaseScramble`: each symbol turned by a multiple of 90 degrees from a binary sequence (DVB-S2 PL scrambling).

## OFDM resource maps

`Carriers` is the OFDM symbol transform: data symbols <-> carrier values. Which cell (carrier, OFDM symbol) is data, a
pilot, a preamble or empty, and what the known ones hold, is a definition, a resource map (config/ofdm,
`rp.symbol.load_map("dvbt/2k")`; `rpps.symbol.resource`): carrier sets, cells by lists or expressions, values from
sequences, boosts, differential cells. The same map drives the channel estimator, the pilot and preamble synchronizers
and the prefix transform.

## Several antennas

A block of several channels is (n, C), and what a channel estimator knows travels beside it as `Data.csi`
(rpps.base, Several channels).

- `SpaceTime`: space-time and space-frequency block codes, orthogonal designs as definitions (config/spacetime,
  `rp.symbol.load_spacetime("alamouti")`): symbols <-> the ports' symbols; receiving combines any number of antennas.
- `Layers`: layer mapping (config/layers, `rp.symbol.load_layers`): symbols <-> spatial layers.
- `SpatialDemap`: max-log maximum likelihood detection of spatially multiplexed layers, to LLRs. The linear detectors
  (MRC, ZF, MMSE) are `rp.sync.SpatialEqualizer`.

2 x 2 spatial multiplexing over OFDM, `maps` one resource map per transmit port and `h` the channel from the ports to
the antennas:

    layers = bits * qam * rp.symbol.Layers("round_robin", layers=2)                       # (n, 2)
    wave = layers * rp.PerChannel(*[rp.symbol.Carriers(m) for m in maps]) + rp.PerChannel(rp.wave.OFDMTx(**maps[0].timing()))
    rx = rp.Data(wave.data @ h.T, Fs=Fs)                                                  # (samples, 2 antennas)
    grid = rx + rp.PerChannel(rp.wave.OFDMRx(**maps[0].timing())) + rp.sync.PortEstimator(maps)
    layers = grid / rp.symbol.Carriers(maps[0]) + rp.sync.SpatialEqualizer("mmse", noise=n0)
    llr = layers / rp.symbol.Layers("round_robin") / qam

## Cells and coded modulation

- `Interleave`: an interleaver definition on symbols (cell and time interleavers): block, shifted block by block, or
  convolutional.
- `Take`: some cells of every block (a hierarchical layer's segments of each OFDM symbol).
- `DFTSpread`: transform precoding before `Carriers` (SC-FDMA, DFT-s-OFDM: the cellular uplinks).
- `QDelay`: the cyclic Q delay of a rotated constellation; decoding gives each dimension its own reliability.
- `Multilevel` (config/multilevel, `rp.symbol.load_multilevel`): a constellation's bit levels coded by different codes,
  decoded stage by stage with the decisions fed back (`rpps.symbol.multilevel`). Data bits <-> symbols.

The demapper takes each symbol's reliability, `Data.weights` (a channel's |H|^2; rpps.base, Reliability weights):

    c = rp.symbol.load("qam/dvbt2_16qam", rotated=True)
    tx = bits * c * rp.symbol.QDelay(4050) * rp.symbol.Interleave("block/dvbt2_cell", ncells=4050, blocks=2)
    y = rp.Data(((tx.data*h + noise)/h).astype(np.complex64), sps=1)    # a fading channel h (n,), zero forcing
    y.weights = np.abs(h)**2
    llr = y / rp.symbol.Interleave("block/dvbt2_cell", ncells=4050, blocks=2) / rp.symbol.QDelay(4050) / c

## Recipes

Each is exercised in `tests/unit/wave/test_recipes.py` and `tests/unit/wave/test_wave.py`. Shaping needs the symbols' rate, so the
bits say theirs: `bits = rp.Data(b, Fs=1e6, sps=1)`.

    # 802.11b 1 Mb/s: DBPSK, Barker-11, then 11 Mcps shaped as you like
    chips = bits * rp.symbol.load("psk/bpsk") * rp.symbol.Differential() * rp.symbol.Spread(rp.sequence.load("barker11"))

    # O-QPSK (half-sine pulses, Q half a symbol late; MSK when the symbols are unit QPSK)
    halfsine = rp.signal.filters.load("pulse/halfsine/halfsine")
    wave = bits * rp.symbol.load("psk/qpsk") + rp.wave.Shape(8, halfsine) + rp.wave.Stagger()

    # 802.15.4 2.4 GHz: 4 bits pick a 32-chip sequence, even chips on I, odd on Q
    wave = bits * rp.symbol.Keying(rp.sequence.load("ieee802154_2450"), pair=True) + rp.wave.Shape(4, halfsine) + rp.wave.Stagger()

    # GFSK (Bluetooth LE: BT 0.5, h 0.5): levels from an ASK constellation, a pulse, a frequency modulator
    c = rp.symbol.ASK(2)
    wave = bits * c + rp.wave.Shape(8, rp.signal.filters.load("pulse/gaussian/bt0p5")) + rp.wave.FM(0.5, c.min_distance)
    levels = wave + rp.wave.FMDemod(rp.wave.fm_gain(0.5, 8, c.min_distance))   # then integrate over each symbol and sample

## Notes

- BPSK: $P_b = Q(\sqrt{2E_b/N_0}) = \tfrac12 \text{erfc}(\sqrt{E_b/N_0})$; QPSK (Gray) has the same bit error rate per
  $E_b/N_0$, O-QPSK with matched filters too.
- O-QPSK delays Q by half a symbol, so I and Q never change together and the phase moves by at most 90 degrees at a time.
  With half-sine pulses $p(t) = \sin(\pi t/T)$ on both rails the envelope is constant: it is MSK.
"""
# Import helpers/globals
from .. import base
from .. import _config

# -----
from . import shapes
from .mapping import Mapping
from .constellation import Constellation, PSK, QAM, APSK, ASK
from .differential import Differential
from .turn import Turn
from .spread import Spread
from .despread import Despread, correlate
from .keying import Keying
from .resource import ResourceMap, load_map
from .ofdm import Carriers
from .precode import DFTSpread
from .layout import Layout, Run, Frame, load_layout
from .frame import Header, Pilots, PhaseScramble, Marker, Puncture, rotating
from .cells import FrameOrder, Interleave, QDelay, Take
from .multilevel import Multilevel
from .spacetime import SpaceTime, SpaceTimeCode, load_spacetime
from .layers import Layers, LayerMap, load_layers
from .spatial import SpatialDemap
from .serial import ls, load, load_header, load_multilevel, init, generate, load_or_generate

from .modulation import Modulation
