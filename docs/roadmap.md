# Roadmap

What is in each part of RPPS, and what is not yet.

- [ ] [Source](https://github.com/Anonoei/RPPS/tree/main/src/rpps/source)
    - [X] File, memory, radios (pysdrlib), WAV out
    - [X] tun/tap (Linux), pcapng for Wireshark live (any OS), packets back out (`rp.profile.Encoder`)
    - [X] Socket (UDP, TCP)
    - [X] SigMF (capture metadata in and out), WAV in
    - [X] `rpps tx`: a profile's transmission to a file
    - [X] Transmit to a radio (`rp.source.DeviceSink`, `rpps tx --device`)
- [ ] [Filters](https://github.com/Anonoei/RPPS/tree/main/src/rpps/signal/filters)
    - [X] Pulse Shaping (rrc, rc, halfsine, gaussian, rect)
    - [X] Window functions
    - [X] Designed in a profile (lowpass, bandpass... in Hz), channelizer, resampler, spectral inversion
- [X] [Sample](https://github.com/Anonoei/RPPS/tree/main/src/rpps/signal/sample)
- [ ] [Sync](https://github.com/Anonoei/RPPS/tree/main/src/rpps/sync)
    - [X] Frequency
    - [X] Phase (M-th power, decision directed on any constellation, pilots), by block estimation tracked across windows
    - [X] Time (Oerder & Meyr; the matched filter and an energy-maximum timing in one, `timing: mat`), AGC by block estimation
    - [X] Per-sample loops, second class (`sync.loops`: Costas, Mueller & Muller, Gardner, timing locked loop, AGC, LMS, CMA)
    - [X] SNR before lock (`sync.quality`: from moments, a known sequence, the cyclic spectrum, the empty band)
    - [X] Frames: preambles among symbols, named words and Zadoff-Chu roots (any width, any rotation), delimiter words among bits (fixed or header-driven length, polarity), repeating markers
    - [X] Equalizers: block least squares (decision directed or blind), OFDM pilots and cyclic prefix; LMS and CMA as loops
    - [X] Per-burst acquisition (`sync.Burst`: each burst a stream of its own; `sync.Bursts`: many carriers, placed by a time plan), preambles (`sync.Preamble`: known waveform or Schmidl-Cox, carrier offset)
    - [X] Tone / pilot PLL (`sync.ToneLock`: FM stereo, ATSC pilot)
    - [X] LTE and NR cell search and tracking by a definition (`sync.Beacon`, `config/beacon`: PSS/SSS as sequences, their places a resource map; LTE half-frames, sample-clock tracking; NR SS/PBCH blocks through LEO Doppler and Doppler rate, the frame placed by a PBCH read)
    - [X] LTE and NR downlinks to SIB1 by generic steps (`lte/downlink`, `nr/downlink`: resource maps, a port estimator, scramblers, codes, headers, `try` over hypotheses, driven by controls)
    - [X] A snapshot lock for programs that seek and retune (`sync.Lock`: find once, follow any later block, say when stale)
    - [X] Known-symbol layouts: decision feedback and sequence estimation on probes, pilots, training
    - [X] Pattern search over delay, frequency and drift; delay and frequency tracking of continuous codes
    - [X] Definition-driven OFDM resource maps; per-antenna channel estimates, MIMO detection
- [ ] [Symbol and wave](https://github.com/Anonoei/RPPS/tree/main/src/rpps/symbol)
    - [X] PSK, QAM, APSK, ASK, any point set from a file; differential coding; spreading (Barker, Gold, 802.15.4)
    - [X] FSK, GFSK, MSK, C4FM (frequency pulses), O-QPSK, OFDM, AM, SSB, analog FM
    - [X] Coherent CPM with soft output (GMSK, SOQPSK, PCM/FM, ARTM)
    - [X] Vestigial sideband, waveform sets (tones, chirps, phase codes), space-time block codes, multilevel coding
- [ ] [Code](https://github.com/Anonoei/RPPS/tree/main/src/rpps/code)
    - [ ] Block
        - [X] Repetition
        - [X] Hamming (decoded on its syndrome trellis)
        - [X] Any code bit by bit: parity equations, expressions of the message bits, appended checks, layouts
        - [X] BCH
        - [X] Reed-Solomon
        - [X] LDPC (layered or flooding min-sum; DVB-S2 tables, quasi-cyclic matrices: IEEE 802.11n)
        - [X] Golay, cyclic codes by generator polynomial, product codes (DMR BPTC), turbo (LTE), rate matching (LTE)
        - [X] 5G NR polar (with its rate matching, CRC-aided list decoding) and NR LDPC (both base graphs, rate matching)
        - [X] Polar (successive cancellation, list, CRC-aided)
        - [X] Turbo product codes (Chase-Pyndiah)
        - [X] Reed-Muller
        - [X] Reed-Solomon dual basis (CCSDS)
        - [X] LDPC: CCSDS AR4JA, DVB-S2X (normal, short and medium frames, the VL-SNR codes); puncturing and shortening
        - [X] LDPC: IEEE 802.11n (648, 1296 and 1944 bits)
        - [ ] LDPC: CCSDS C2
        - [X] Soft Reed-Solomon, ordered statistics, sequential decoding
        - [X] Turbo: CCSDS (rates 1/2 to 1/6), its permutation a definition
        - [X] Turbo: DVB-RCS and RCS2 duo-binary
        - [X] Turbo: 3GPP2 at DVB-SH's block sizes and puncturing patterns
        - [ ] Turbo: UMTS definitions
    - [X] Convolutional
        - [X] Viterbi (hard and soft)
        - [X] BCJR / trellis (log-MAP, max-log-MAP)
        - [X] Trellis codes on levels (ATSC, P25)
        - [X] Trellis-coded modulation on constellation points
    - [X] Soft decisions (demodulator LLRs into the decoders)
- [ ] [Scramblers](https://github.com/Anonoei/RPPS/tree/main/src/rpps/code/scram)
    - [X] fibonacci
    - [X] galois
    - [X] V.35
    - [X] Line codes: NRZI, NRZ-M, Manchester, inversion; sync markers (CCSDS ASM, preambles) attached and stripped
    - [X] Line codes: Bi-phi-M/S and delay modulation (IRIG-106)
    - [ ] Line codes: 4B5B, 8b/10b
- [ ] [Link](https://github.com/Anonoei/RPPS/tree/main/src/rpps/link)
    - [X] CRC, checksums, composite checks
    - [X] HDLC (streaming, any block cut; either bit order)
    - [X] Headers: fields, a CRC over them or a frame check sequence over header and payload, header-driven lengths
    - [X] Byte-stuffed framing: SLIP, KISS, asynchronous PPP; checksums (sum, Internet, Fletcher, Adler, XOR); composite checks
    - [X] Fields as definitions: conditional, repeated, expression-sized, signed, scaled, enums, text (AX.25 addresses, BLE AD structures, TS adaptation fields)
    - [X] GSE (PDUs in DVB-S2 data fields)
    - [X] Packets that cross frames: MPEG-TS in DVB-S2 (null-packet deletion), MPE and ULE sections, CCSDS space packets
    - [X] Header compression by definition (Van Jacobson TCP/IP), payload compression (DEFLATE, LZS)
    - [ ] FX.25
- [ ] [Profiles](https://github.com/Anonoei/RPPS/tree/main/config/profile)
    - [X] DVB-S, DVB-S2 (normal and short frames, APSK), IEEE 802.11b, IEEE 802.15.4, Bluetooth LE advertising, Mode S / ADS-B, AX.25 AFSK, CCSDS telemetry (Reed-Solomon)
    - [X] CCSDS concatenated (convolutional + Reed-Solomon)
    - [X] LTE downlink to SIB1 (`lte/downlink`: FDD and TDD, MIB, CFI, DCI 1A / 1C, PDSCH, several cells on a carrier; branches driving one another)
    - [X] 5G NR downlink to SIB1 at 15 and 30 kHz, through LEO satellite Doppler (`nr/downlink`: SS/PBCH, MIB, CORESET 0, DCI 1_0, PDSCH)
    - [X] DVB-S2 multiple input streams (`dvbs2/mis`)
    - [X] Params found at acquisition (`"detect"`); DVB-T by its TPS (`dvbt/auto`); DRM and DRM+ to FAC, SDC and MSC multiplex frames (`drm/am`, `drm/plus`; synthetic tests only); ISDB-T's mode, guard and differential segments (`isdbt/auto`), DVB-T2's frame parameters (`dvbt2/auto`), DAB's mode (`dab/auto`)
    - [X] IEEE 802.11n HT mixed format, 20 and 40 MHz, and 802.11a/g: BCC and LDPC, short guard interval, up to four streams, STBC of one, A-MPDUs (`ieee80211n/ht_mixed`, `ht40_mixed`; synthetic tests only)
    - [X] Bursts (`{"sync": "burst"}`, preambles) received and transmitted (placed, ramped, hopping); branches driving one another
    - [X] P25 phase 1 control channel (`p25/tsdu`), DMR bursts (`dmr/burst`)
    - [X] MF-TDMA by burst time plan (`rpps.plan`: DVB-RCS2's model, from a definition, the forward link's tables, or learned); `dvbrcs2/forward`
    - [X] Params with choices, variants, `when` on steps, children patching single steps
    - [X] Decoded messages (`Message`), only the kinds wanted, what each profile needs (`requires`), `profile.Decoder` from a selected band
    - [X] Generic operators for amateur, land mobile, HF, satellite and broadcast signals (`python -m rpps ls profile`)
    - [ ] The rest: [Systems without a profile](#systems-without-a-profile)
- [X] [Parallel](https://github.com/Anonoei/RPPS/tree/main/src/rpps/parallel): a profile's per-frame work on threads or processes, batch kernels
    - [X] GPU (WebGPU through wgpu-py): LDPC, BCH, demapping, the front
    - [ ] CUDA / ROCm backend for compute hardware (the same operations, `rpps._gpu`; the CuPy kernels are in git history before
      the move to WebGPU)
    - [ ] FPGA backend
- [X] [Analysis](https://github.com/Anonoei/RPPS/tree/main/src/rpps/analysis): blind survey and identification of unknown signals
    - [X] Signals in a capture (`survey` read by level, a streaming `Finder`, `measure_band`), symbol rate, modulation (PSK/QAM/APSK, FSK index, CPM/SOQPSK offline), OFDM and its pilots, TDMA bursts, their kinds and their time plan
    - [X] Codes (hard or soft): convolutional (mother code, puncturing, RSC and turbo, TCM), linear block, Reed-Solomon, polar, quasi-cyclic LDPC (generator and sparse checks); scramblers, interleavers, frame markers
    - [X] CRCs: generator, init, xorout and coverage from frames (`framing.crc`); header fields (`framing.fields`); randomness (NIST SP 800-22)
    - [X] Step by step through a receive chain to a profile, or what is still unsolved (`analysis.profile`, `rpps identify`)
    - [X] Naming by evidence: a profile's own checks verify it, a deeper profile only when its layers do; one signal over
      the survey's pieces (spread spectrum, OFDM); FSK, pulse and OFDM signals by the shipped profile that decodes them;
      other readings of a lock no code fits; a drifting carrier (Doppler rate) measured and taken off
- [X] [Viz](https://github.com/Anonoei/RPPS/tree/main/src/rpps/viz): time, frequency, eye, constellation, spectrogram, survey, bursts and plans

## Not yet built

Reviewed 2026-11-19 against errorcorrectionzoo.org's realized codes, AFF3CT, liquid-dsp and gr-satellites.

- **Codes:** NR polar parity-check bits (an uplink message of 12-19 bits), LDPC limited-buffer rate matching from a
  transport block's TBS_LBRM, HARQ combining across redundancy versions; UMTS turbo; ATSC 3.0 LDPC tables; 4B5B,
  8b/10b; fountain codes;
  triangular, UMTS prime and random (S-random) interleaver rules.
- **Waves and sync:** a burst step in a parallel region; a preamble `offset` with known timing `anchor` (the grid lands
  off); transmitting
  the branch profiles whose branch step has no `"tx"` (OFDM training, difference words and shared symbols, branches
  after a burst step, GSM's bursts; `dmr/voice`'s link control parity row; `lte/downlink` and `nr/downlink`, for which
  `tests/support/gridref` holds the test transmitters); NR in FR2,
  several code blocks a transport block, multiple antenna ports; LTE beyond SIB1 (unicast DCI formats, multiple code
  blocks, TDD special subframes, extended prefix), cells of one N_ID2 and frame timing on a carrier; `lte/downlink` in
  real time at 15.36 MS/s in short blocks (pipelined, it keeps up from blocks of about 17 ms; the trunk and branches
  share the GIL, so two threads gain about 8% over one; `nr/downlink` keeps up at 7.68 MS/s); a first-class carrier
  estimator for staggered signals, fractionally spaced block equalization; joint synchronization of several antennas
  and multi-channel sources; the DVB-S sync bytes, 802.11b SFD and DVB-S2 SOF as `sequence/word`; matched filter
  fused with Oerder & Meyr.
- **Message positions:** what a bit alignment drops before its first lock is not counted, so such profiles'
  messages are early by that much (`gps/l1ca`, `dvbs/qpsk`).
- **Blind analysis:** a rate k/n and K > 7 convolutional scan; payload signatures (GSE, MPE/ULE, Ethernet, CCSDS TM
  / AOS, AX.25) in `framing.payload`; chirp / CSS; the analog and VSB kinds in `waveform.classify`; multipath and ISI
  diagnosis; a symbol map search for block and product codes in `identify`; a duo-binary turbo constituent; Reed-Muller;
  8b10b / 4B5B line codes; SC-FDMA and STBC tests on an OFDM grid. Known gaps on `tools/bench_ident.py`: NR is named only
  when its SS/PBCH block is within the cell search's +-60 kHz of the box (a partly loaded carrier's box is off it);
  `sequence.spread` reads 802.11b's code period as 4 us (the Barker code repeats every 1); 802.15.4, 802.11b and DMR
  carry no check a blind run can verify on random data (DMR's bursts give none even clean); an unknown FSK or pulse
  signal no shipped profile decodes gets no bits or framing (fsk.analyze, a line code and HDLC, per burst); OFDM
  carriers of one site, time aligned, a narrow gap apart, are taken for one.
- **Compression:** ROHC (RFC 5795, 3095: bit-packed formats chosen by leading bits, W-LSB encoded fields, several
  profiles' state machines and CRCs over header subsets); definitions for IPHC and compressed UDP/RTP (RFC 2507, 2508:
  the context operator has number codes and link sequence checks, but no walk of header chains of several kinds, and
  neither is written); the
  control protocols that negotiate and reset compression (a reset is a control); PPP's MPPC, BSD compress and Predictor;
  LZS checked against another implementation.
- **Links, sources, profiles:** HDLC frames that are not whole bytes (aborted now); MPEG-TS, CCSDS TM / AOS frames and
  space packets as sources, block-coded headers;
  audio devices; transmitting packets that cross frames with a pointer inside the data (CCSDS space packets, MPE/ULE
  sections), DVB-S2 with null-packet deletion or ISSY; `projects/` using the library's profiles; `dvbs2/normal` dummy
  frames (received, but reported as having no table row; none transmitted); positions and gaps in the parallel runner's
  output; an FPGA backend.

## Systems without a profile

Reviewed 2026-11-29. The shipped profiles are tested on synthetic signals; apart from those the guides and `projects/`
name, they have not been checked on air.

Rule for new work: generic operators and definitions, nothing named after a standard (code for a concept, such as a
code family, MIMO or CPM, is fine). Correct first, then measured.

### Operators are there, a profile is not

Not checked against the system's text; writing one may show something missing.

- **Land mobile, paging, maritime:** P25 phase 1 voice, phase 2 signalling and voice (`p25/phase2` reads the slots), VDL2, TETRA, MPT1327, DSC, FLEX, FX.25, DECT,
  Bluetooth BR and LE Coded.
- **HF:** MIL-STD-188-110 (the 2400 bit/s short-interleave data layout ships), STANAG 4285, HFDL, ALE 2G and 3G,
  Olivia.
- **Satellite and telemetry:** CCSDS USLP, Proximity-1, LDPC telemetry (the AR4JA codes ship) and C2, residual-carrier
  TT&C beyond `ccsds/tc_pm`, IESS-308/309, Iridium, Inmarsat C and Aero, Orbcomm, NOAA HRPT, Argos, Cospas-Sarsat,
  Meteor LRPT 80k, Galileo E1, GLONASS L1.

### Known to need more

| System | Missing |
|---|---|
| DVB-T2 (`dvbt2/base`, `dvbt2/auto`) | The bandwidth, PLP_ID and BBFRAME mode found from the signal, MISO, T2-Lite, time-frequency slicing, future extension frames between T2 frames, a common PLP joined to its data PLP, in-band signalling, GSE, auxiliary streams; channel estimates that follow a moving channel on the carriers only P2 pilots; tested synthetically only |
| DRM (`drm/am`, `drm/plus`) | Splitting a multiplex frame into its streams, audio decoding, packet mode, SDC entities beyond the multiplex description, reconfiguration and a change of occupancy, MSC mode or interleaver depth without acquiring again, mode E's AFS references; tested synthetically only |
| ISDB-T (`isdbt/native`, `isdbt/auto`) | Transport stream remultiplexing, switching at the announced frame (new parameters are followed a frame late), AC and emergency information, transmit; tested synthetically only |
| IEEE 802.11n | Beyond `ieee80211n/ht_mixed` and `ht40_mixed`: MCS 32, the convolutional code's two-encoder MCS (40 MHz above 300 Mb/s), 20 MHz PPDUs and 802.11a/g duplicates in a 40 MHz input, greenfield, STBC with two or more spatial streams, unequal modulation (MCS 33-76), extension training fields, MIMO detection better than zero forcing (its noise variance is not estimated), transmit; no real capture, and not checked against the published amendment |
| DVB-S2X (`dvbs2x/vlsnr`) | One profile for VL-SNR and other frames in a carrier, carrier offsets past 0.004 of the symbol rate, phase noise (one phase line a frame), timing after a long lead of noise; tested synthetically only |
| DVB-RCS2 return | CPM, other spreading sequences, custom 8PSK / 16QAM formats against a real network, layer 2 |
| DVB-SH (`dvbsh/tdm`, `dvbsh/ofdm`) | The low latency extension (a second time interleaver and its multiplexer; deferred), a physical service picked from the SHIP by itself (it is read, the service's EFRAMEs given as params), the TPS read beyond the frame start (its parity unchecked), SHIP's CRC-32 unchecked and its transmission |
| GSM, EDGE | Other traffic and control channels, uplink bursts, other coding schemes, the USF, TS 44.060's header fields, incremental redundancy |
| DAB | Packet mode (data sub-channels with their FEC), data services by 32-bit SId, reconfiguration at its announced instant, labels, audio decoding; tested synthetically only |

MIL-STD-188-182 / 183 are not assessed.

### Speed

Measured below real time, none with new kernels yet: `ieee80211a/ofdm` (0.02-0.07x), `dvbt/native` (0.1-0.3x),
`atsc/8vsb` (0.25x), `isdbt/native` (0.06x in mode 1), `lora/implicit` at SF9 (0.3x), IRIG 106 at its higher bit rates and ARTM CPM, per-antenna channel
estimation (about 2 MS/s an antenna). 802.11b CCK at 11 Mb/s is marginal.
