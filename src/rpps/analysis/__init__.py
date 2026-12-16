r"""Analysis: blind estimation and measurement at any representation, outside the data path. The tree follows what is
analysed, the way config/ and the implementation packages do:

 - spectrum: what is in a capture and at what rate. find (the signals' boxes at a false-alarm rate, the streaming
   Finder; the boxes are in `survey`), psd, cyclic (symbol rate and carrier lines with a calibrated
   false alarm, the SCF), scf (every cycle frequency, FRESH), pencil (matrix-pencil lines), waveform (tones, OFDM and
   which system, bursts, envelope), ofdm_pilots (an OFDM grid and its pilots), burst (TDMA bursts on a shared preamble),
   separate (two co-channel signals), hopping (frequency hopping)
 - survey: the signals of a capture as boxes: find, Finder, survey, Survey (the files and their order: its docstring)
 - modulation: what carries the symbols (rate, timing, modulation, offset and phase are rp.sync.detect). slicer (a demodulated signal read as bits by hand), fsk (FSK / MSK / GMSK), cpm (GMSK and SOQPSK offline, by a per-survivor detector; the stream receiver is rpps.wave.CPMDemod), pm (residual-carrier
   PM and its subcarriers), quality (a gate on hard decisions; Es/N0 is rp.sync.quality), impairments (compression, IQ imbalance,
   phase noise, neighbours), cancel (regenerate and subtract: what hides under a signal)
 - sequence: what was XOR'd in or spread with. recurrence (every recurrence to degree 24, LFSRs, keystreams), scrambler
   (self-synchronising and additive scramblers), spread (DSSS chip rate and code)
 - code: which code. conv (puncture: patterns on a known mother code; rsc: turbo constituents and interleaver; tcm:
   trellis-coded modulation), block (linear: length, alignment and checks by rank, BCH / cyclic, product; ldpc; rs;
   polar), interleave (block and Forney interleavers)
 - framing: how the stream is cut. frames (frame period and unique word on symbols), payload (what decoded bits carry),
   telemetry (PM telemetry end to end), crc (the CRC frames carry: generator, init, xorout, what it covers), checksum (a sum, XOR or digest instead), messages (frames by type), fields
   (what each bit of a header is), marked (frames behind a sync marker, their scrambler and RS code)
 - code/conv/mother, framing/bits: a convolutional mother code's generators; sync markers, frame length and HDLC on bits
 - identify: what a signal is and how to receive it, a function an input: `signals(source)`, every step that processes
   each signal in a capture and what is left unsolved (identify.capture); `symbols(x, mod)`, which code symbols carry
   (rp.sync.AcquireFEC runs it); `bits(x)`, the layers bits still have
 - signalfile: `SignalFile`, the JSON file `rpps survey -o` writes and `rpps identify` fills in: each signal's place and
   how to receive it
 - monitor: `Monitor`, a stream followed: signals surveyed, identified in the background and received as they come
 - result: what the searches return (Hypothesis, Report, Guess) and `pick`
 - catalogue: measured features to named systems (config/system), with the reasons
Results feed the configured stages (`Guess.save` writes a config/fec definition, a found punctured code as a child of
its mother code; rp.sync.Detection fills meta.stream.det; `identify.CodeDetection` names the profile that decodes a stream).

## Which tool answers which question

Tools for signals no definition covers. Each states its statistic and chance level, so "nothing found" is an answer; each
module's docstring has the method, reference and limits. Numpy only, outside the data path (nothing in the data path
imports it, except `AcquireFEC` inside the call). Most take baseband at a few times the signal's width (some noise floor
beside it), locked symbols, or bits. `identify.bits` peels layers off a decoder's output in turn; structure that holds
at every alignment (constant bits, idle words) is not taken for a code. Rank methods need about n + 48 clean words of n
bits; strong codes at low SNR are beyond them on channel bits.

**What is it, and at what rate**

| Question | Tool | How (and limits) |
|---|---|---|
| symbol rate, carrier order and offset | `spectrum.cyclic.features` | lines of `\|x\|^2`, `x^M` and the discriminator against a median floor, calibrated false alarms; rate by harmonic comb |
| every cycle frequency (signals sharing a band) | `spectrum.scf.cycle_frequencies`, `coherence` | FFT-accumulation spectral coherence, conjugate too |
| which constellation | `rpps.sync.cumulants.classify` | C40 ... C84 against each constellation's; orders within QAM / ASK need the SNR |
| FSK / MSK / GMSK, CPM index | `modulation.fsk.analyze`, `cpm_index` | instantaneous frequency; h from the phase lattice |
| GMSK / SOQPSK bits, which pulse | `modulation.cpm.demodulate`, `modulation.cpm.identify` | per-survivor Viterbi, each survivor its own carrier loop |
| OFDM pilot pattern | `spectrum.ofdm_pilots.discover`, `grid` | grid from CP peaks; period from coherent repetition; pilot lattice, boost, empty cells |
| every burst of a capture, at every frequency | `burst.find` | a short-time spectrum (25 us frames), each bin's floor from its quiet frames, cells over two false-alarm thresholds joined (union-find): time, frequency, width, SNR, level; the radio's own and a burst's keying marked; the same under any block cut |
| which bursts are one system | `burst.group`, `Inventory.groups` | one width, one channel grid, never two at once and moving between channels (hopping): channels, spacing, lengths, period, duty |
| what a group of bursts is | `burst.trial` | FSK (rate, tones, shared bits, CRC), on-off keying, linear (`burst.demodulate`), LoRa chirps (bandwidth, SF from the slope, sync word); the shipped profiles that fit run on them: named by a passed check or a frame in most bursts |
| TDMA bursts, frame and slots | `burst.demodulate` | each burst on its shared preamble, mid-amble or postamble (`shared_segments`), data-aided carrier and phase; its symbol clock followed; LLRs (`Bursts.llrs`); blind when nothing is shared |
| two co-channel signals of equal power | `spectrum.separate.estimate`, `separate` | each one's carrier, timing and phase; joint sequence estimate |
| which named system | `catalogue.match`, `features` | measured features against systems from their standards, weighted |
| which shipped profile | `identify.signals` | each fixed-rate one's receive on its channel; its checks verify |
| PM, residual carrier, subcarriers | `modulation.pm.analyze`, `subcarrier`, `nrz` | carrier tracked, phase around it |
| DSSS | `sequence.spread.period`, `chip_rate`, `code`, `despread` | windowed autocorrelation variance; code from eigenvectors |
| frequency hopping | `spectrum.hopping.track`, `dehop` | short-time spectrum clustered into channels and dwells |
| kind of waveform | `spectrum.waveform.classify` | tones, OFDM numerology against known systems, bursts, envelope kurtosis |
| tones in a short record, neighbours | `spectrum.pencil.lines`, `modulation.impairments.neighbours` | matrix pencil; bands split at valleys and level steps |

**Is the lock good, and what is left**

| Question | Tool | How |
|---|---|---|
| can hard decisions be trusted | `modulation.quality.gate` | rotation, drift, near-boundary decisions against the measured Es/N0 |
| how much is locked; what is underneath | `modulation.cancel.cancel`, `align` | regenerate, subtract, residual against the floor |
| amplifier, IQ, phase noise | `modulation.impairments.amplifier`, `iq`, `phase_noise` | ring gains and turns; image ratio; phase error from neighbours |
| separate an interferer | `spectrum.scf.fresh` | least-squares FRESH filter trained on a reference (not blind) |

**Which code, scrambler, interleaver**

| Question | Tool | How |
|---|---|---|
| convolutional code (rate 1/n, K) | `code.conv.mother.scan_conv`, `scan_defined_conv` | generator-pair parity relation against chance; the configured codes by their annihilators (`code.conv.checks`: syndrome checks, "destructive polynomials"), then re-encoding |
| puncture of a known mother code | `code.conv.puncture.search` | every rate P/(P+1) pattern screened by its annihilators, what shows through the Viterbi decoder |
| Reed-Solomon over GF(256) | `code.block.rs.search` | shared roots by Galois-field Fourier transform at every byte phase |
| binary block code | `code.block.linear.solve_block` | length from rank deficiency, checks from the null space; then cyclic / BCH, product or LDPC |
| block code from soft values (too noisy for the rank) | `code.block.linear.soft_dual`, `soft_find_length`, `solve_block(llr=, soft_length=)` | subsets of the likeliest clean words; checks kept on the tanh-product syndrome (BCH(63,51) named to 5 dB Eb/N0, hard bits above 6) |
| additive scrambler | `sequence.scrambler.additive_search`, `explain`, `search` | Berlekamp-Massey over windows; polynomials factored into known scramblers |
| additive scrambler from known bits | `sequence.scrambler.known_search` | bits known in every frame of 2^k bits: decimated, they keep the scrambler's recurrence |
| where overhead bits sit | `framing.bits.patterned` | positions of a frame that follow a given pattern from frame to frame |
| scrambler taps | `sequence.recurrence.search`, `lfsr`, `keystream` | every recurrence to degree 24 at once; any degree by Berlekamp-Massey |
| trellis code on PSK labels | `code.conv.tcm.search` | Walsh-Hadamard over label windows, every rotation and labelling |
| turbo constituent and interleaver | `code.conv.rsc.constituent`, `turbo_interleaver`, `turbo_interleaver_soft` | 2-bit-label check; permutation from clean or noisy frames |
| LDPC (IRA, QC, large) | `code.block.ldpc.staircase`, `qc_staircase`, `qc_dual`, `qc_size`, `progressive` | one GF(2) solve per structure (a DVB-S2 table from k/360 + 12 clean frames) |
| cyclic / BCH roots | `code.block.ldpc.roots` | zero counts at every beta^j against chance |
| polar frozen bits | `code.block.polar.frozen`, `recognize`, `search` | per-position likelihood over frames (rate 1/2 at -2 dB from 200 frames) |
| interleaver | `code.interleave.block_search`, `forney_search`, `column_delays` | rank deficiency for the size; candidates (row x column, rail fence, diagonal, stepped) scored by the code coming back |

**What the bits are**

| Question | Tool | How |
|---|---|---|
| frame period and unique word on symbols | `framing.frames.find`, `fold`, `cut`, `bursts` | coherence per position over candidate periods; a weak word's positions summed first (`fold`) |
| sync markers, frame length, HDLC | `framing.bits.find_sync`, `frame_length`, `scan_hdlc` | hits at a period, autocorrelation, flags and FCS against chance |
| all of it, layer after layer, into a profile | `chain.Chain` | each layer searched by what it is, the steps tried against each other; `rpps serve` shows it |
| the length and sync word of fixed-length frames | `framing.messages.cut` | a known word, else bits constant at a length the stream repeats at |
| frames behind a sync marker, their scrambler and code | `framing.marked.layer` | a marker at one period; scramblers restarted per frame; RS words decoding at each depth, against chance |
| PM telemetry end to end | `framing.telemetry.analyze` | BPSK per subcarrier, line code, frame period, counters |
| the types of message in a set of frames, their fields and check | `framing.messages.read` | types by length and a type field; `fields.map` a type, one CRC or checksum for all; a hex table showing what changes |
| what each header bit is | `framing.fields.map` | constants, counters (either bit order, per terminal), ids, length fields, enums, random; a link header definition |
| code blocks a burst is made of | `burst.units` | burst lengths as overhead + n units, the unit to a symbol or so |
| a burst time plan, and whether one explains the bursts | `burst.learn_plan`, `check_plan` | BTU, frame, slots from the starts; each burst in a slot of its carrier and kind, the plan's origin and clock fitted (`rp.viz.bursts`, `burst_timing`, `plan_evidence` draw them) |
| a burst's layout, and how many transmitters | `burst.demodulate` with `rp.viz.burst_stack`, `burst_terminals` | the bursts of a kind lined up on their known symbols (where they agree); a cluster per transmitter in offset and power |
| which CRC, over which bits | `framing.crc.search` | GCD of frame differences (RevEng's method on bit streams); init and xorout from two lengths; config/crc names |
| a checksum that is not a CRC | `framing.checksum.search` | sums, XOR, nibble sums, Fletcher, Internet, 8-bit LFSR digests: binary or written as hex digits; every start, bit order and tail, against chance |
| packets that are fragments of IP packets | `framing.segments.search` | each header length and bit as the "last fragment" flag, by whether the joins are IPv4 packets |
| header compression on packets | `framing.compression.search` | which definition rebuilds IPv4 packets whose lengths and checksums hold |
| a turbo product code behind a unique word (too long for the rank) | `code.block.product.find_product`, `framing.frames.find_repeated` | rows' parity gives the length, remainders the polynomial, then the columns and a third axis |
| one frame sent again in another form (a copy through a short filter) | `framing.replica.search` | GF(2) equations for the taps from each start; the earliest start and simplest filter that hold, in either direction, then a ratio of two filters; chance 2^-(equations - taps) |
| framing in decoded bits | `framing.payload.signatures` | E1/T1, ATM, GFP, HDLC, IPv4, sync words (CCSDS ASM, MPEG-TS), fixed bits, each against chance |
| structured, scrambled or random | `framing.payload.verdict` | signatures, bias, linear complexity, compressibility |
| encrypted, or only compressed | `framing.randomness.test` | NIST SP 800-22 frequency, block, runs, serial, approximate entropy, cusum; byte chi-square and entropy |
"""
from . import spectrum, modulation, sequence, code, framing, burst
from . import result, identify, chain
from . import catalogue
from .identify import SignalID, SignalEvent
from .signalfile import SignalFile
from .monitor import Monitor
from .survey import Signal, Burst, Survey, Channel, Region, measure_band, survey, welch
from .spectrum.psd import psd, vbw, vbw_calc
