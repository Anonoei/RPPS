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
    - [X] LTE cell search and resource grid (`grid.lte`: PSS/SSS, sample-clock tracking, channel of each antenna port)
    - [X] NR cell search and SS/PBCH tracking through LEO Doppler and Doppler rate (`grid.nr`)
    - [X] A snapshot lock for programs that seek and retune (`sync.Lock`: find once, follow any later block, say when stale)
    - [ ] Decision-feedback equalizer
- [ ] [Symbol and wave](https://github.com/Anonoei/RPPS/tree/main/src/rpps/symbol)
    - [X] PSK, QAM, APSK, ASK, any point set from a file; differential coding; spreading (Barker, Gold, 802.15.4)
    - [X] FSK, GFSK, MSK, C4FM (frequency pulses), O-QPSK, OFDM, AM, SSB, analog FM
    - [ ] Coherent CPM (GMSK, SOQPSK by MLSE) in the data path
    - [ ] VSB / PAM (ATSC 8VSB), chirp spread spectrum, space-time coding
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
        - [ ] LDPC: CCSDS AR4JA, DVB-S2X
        - [X] Turbo: CCSDS (rates 1/2 to 1/6), its permutation a definition
        - [ ] Turbo: UMTS, DVB-RCS duo-binary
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
    - [X] HDLC (streaming, any block cut)
    - [X] Headers: fields, a CRC over them or a frame check sequence over header and payload, header-driven lengths
    - [X] Byte-stuffed framing: SLIP, KISS, asynchronous PPP; checksums (sum, Internet, Fletcher, Adler, XOR); composite checks
    - [X] Fields as definitions: conditional, repeated, expression-sized, signed, scaled, enums, text (AX.25 addresses, BLE AD structures, TS adaptation fields)
    - [X] GSE (PDUs in DVB-S2 data fields)
    - [X] Packets that cross frames: MPEG-TS in DVB-S2 (null-packet deletion), MPE and ULE sections, CCSDS space packets
    - [ ] FX.25
- [ ] [Profiles](https://github.com/Anonoei/RPPS/tree/main/config/profile)
    - [X] DVB-S, DVB-S2 (normal and short frames, APSK), IEEE 802.11b, IEEE 802.15.4, Bluetooth LE advertising, Mode S / ADS-B, AX.25 AFSK, CCSDS telemetry (Reed-Solomon)
    - [X] CCSDS concatenated (convolutional + Reed-Solomon)
    - [X] LTE downlink to SIB1 (`lte/downlink`: FDD and TDD, MIB, CFI, DCI 1A / 1C, PDSCH, several cells on a carrier; branches driving one another)
    - [X] 5G NR downlink to SIB1 at 15 and 30 kHz, through LEO satellite Doppler (`nr/downlink`: SS/PBCH, MIB, CORESET 0, DCI 1_0, PDSCH)
    - [X] DVB-S2 multiple input streams (`dvbs2/mis`)
    - [X] Bursts (`{"sync": "burst"}`, preambles) received and transmitted (placed, ramped, hopping); branches driving one another
    - [X] P25 phase 1 control channel (`p25/tsdu`), DMR bursts (`dmr/burst`)
    - [X] MF-TDMA by burst time plan (`rpps.plan`: DVB-RCS2's model, from a definition, the forward link's tables, or learned); `dvbrcs2/forward`
    - [X] Params with choices, variants, `when` on steps, children patching single steps
    - [X] Decoded messages (`Message`), only the kinds wanted, what each profile needs (`requires`), `profile.Decoder` from a selected band
    - [ ] From definitions already shipped: CCSDS turbo (others need code: [Systems without a profile](#systems-without-a-profile))
- [X] [Parallel](https://github.com/Anonoei/RPPS/tree/main/src/rpps/parallel): a profile's per-frame work on threads or processes, batch kernels
    - [X] GPU (CUDA or ROCm/HIP through CuPy): LDPC, BCH, demapping, the DVB-S2 region end to end
    - [ ] FPGA backend
- [X] [Analysis](https://github.com/Anonoei/RPPS/tree/main/src/rpps/analysis): blind survey and identification of unknown signals
    - [X] Signals in a capture (`survey`, `find_signals` read by level, a streaming `Finder`, `measure_band`), symbol rate, modulation (PSK/QAM/APSK, FSK index, CPM/SOQPSK offline), OFDM and its pilots, TDMA bursts, their kinds and their time plan
    - [X] Codes (hard or soft): convolutional (mother code, puncturing, RSC and turbo, TCM), linear block, Reed-Solomon, polar, quasi-cyclic LDPC (generator and sparse checks); scramblers, interleavers, frame markers
    - [X] CRCs: generator, init, xorout and coverage from frames (`framing.crc`); header fields (`framing.fields`); randomness (NIST SP 800-22)
    - [X] Step by step through a receive chain to a profile, or what is still unsolved (`analysis.profile`, `rpps solve`)
    - [X] Naming by evidence: a profile's own checks verify it, a deeper profile only when its layers do; one signal over
      the survey's pieces (spread spectrum, OFDM); FSK, pulse and OFDM signals by the shipped profile that decodes them;
      other readings of a lock no code fits; a drifting carrier (Doppler rate) measured and taken off
- [X] [Viz](https://github.com/Anonoei/RPPS/tree/main/src/rpps/viz): time, frequency, eye, constellation, spectrogram, survey, bursts and plans

## Not yet built

Reviewed 2026-11-19 against errorcorrectionzoo.org's realized codes, AFF3CT, liquid-dsp and gr-satellites.

- **Codes:** NR polar parity-check bits (an uplink message of 12-19 bits), LDPC limited-buffer rate matching from a
  transport block's TBS_LBRM, HARQ combining across redundancy versions; LDPC puncturing and shortening (CCSDS AR4JA,
  DVB-S2X medium frames, 802.11n); LDPC tables for CCSDS C2, DVB-S2X normal and short, DVB-T2 and ATSC 3.0
  (definitions: the loaders take them as they are); UMTS and DVB-RCS duo-binary turbo; 4B5B, 8b/10b; fountain codes.
- **Waves and sync:** coherent CPM (GMSK, SOQPSK) in the data path (offline only: `analysis.modulation.cpm`); VSB / PAM, chirp
  spread spectrum, space-time codes; a burst step in a parallel region; DVB-RCS (first generation) tables over MPEG-TS sections, DVB-RCS2's duo-binary turbo code and reference waveforms; a preamble `offset`
  with known timing `anchor` (the grid lands off); the transmit side of branches (and of `grid`:
  `grid.lte.tx`, `grid.nr.tx` are test transmitters); NR in FR2, several
  code blocks a transport block, multiple antenna ports; LTE beyond SIB1 (unicast DCI formats, multiple code blocks,
  TDD special subframes, extended prefix), cells of one N_ID2 and frame timing on a carrier; `lte/downlink` in
  real time at 15.36 MS/s in short blocks (pipelined, it keeps up from blocks of about 17 ms; the trunk and branches
  share the GIL, so two threads gain about 8% over one; `nr/downlink` keeps up at 7.68 MS/s); a first-class carrier estimator for
  staggered signals, fractionally spaced block equalization, DFE; the DVB-S sync bytes, 802.11b SFD and DVB-S2 SOF as
  `sequence/word`; matched filter fused with Oerder & Meyr.
- **Blind analysis:** a rate k/n and K > 7 convolutional scan; payload signatures (GSE, MPE/ULE, Ethernet, CCSDS TM
  / AOS, AX.25) in `framing.payload`; chirp / CSS; the analog and VSB kinds in `waveform.classify`; multipath and ISI
  diagnosis; a symbol map search for block and product codes in `identify`; a duo-binary turbo constituent; Reed-Muller;
  8b10b / 4B5B line codes; SC-FDMA and STBC tests on an OFDM grid. Known gaps on `tools/ident_bench.py`: NR is named only
  when its SS/PBCH block is within the cell search's +-60 kHz of the box (a partly loaded carrier's box is off it);
  `sequence.spread` reads 802.11b's code period as 4 us (the Barker code repeats every 1); 802.15.4, 802.11b and DMR
  carry no check a blind run can verify on random data (DMR's bursts give none even clean); an unknown FSK or pulse
  signal no shipped profile decodes gets no bits or framing (fsk.analyze, a line code and HDLC, per burst); OFDM
  carriers of one site, time aligned, a narrow gap apart, are taken for one.
- **Links, sources, profiles:** MPEG-TS, CCSDS TM / AOS frames and space packets, FX.25,
  block-coded headers; audio devices; transmitting packets that cross frames with a pointer inside the data (CCSDS space packets, MPE/ULE sections), DVB-S2 with null-packet deletion or ISSY; profiles for DMR voice, P25 phase 2 and voice, 802.11a/g/n, ATSC, GPS C/A,
  DAB, UMTS, CCSDS turbo (and `projects/` using the BLE, ADS-B and 802.11b profiles that exist); `dvbs2/normal` dummy frames (received, but reported as having no table row; none transmitted);
  positions and gaps in the parallel runner's output; MPower and Oerder & Meyr on a GPU a group of windows a launch (each window is a launch and a wait now: slower than the
  host); an FPGA backend.

## Systems without a profile

Reviewed 2026-11-28. Mostly from reading the code: a few chains were run on synthetic signals (AIS, G3RUH, ACARS,
CCSDS turbo, DVB-S2 dummy frames, residual-carrier PM, the CCSDS telecommand BCH, root-raised-cosine O-QPSK), and the
facts about each standard are not yet checked against its text.

### Plan

Generic operators and definitions only: no code named after a standard (code for a concept, such as a code family,
MIMO or CPM, is fine). Correct first, then measured. In order:

1. **Definitions and keys:** profiles from what ships, a checksum modulus; LDPC puncturing and shortening, several
   circulants a block, any interleaver branch delays, differential at a lag, any turbo tails.
2. **Control:** parameters restarted from header fields, scrambler offset and seed (from data too), branches selected by
   a branch's fields, syncs inside a frame; reassembly by begin / end / sequence fields.
3. **Equalization and turbo:** one layout of known symbols (pilots, training); one trellis with an M-ary soft-in
   soft-out decoder; decision feedback and sequence estimation.
4. **Search and sets:** a demapper over sets of complex waveforms (tones, chips, chirps); pattern search over delay and
   frequency; alignment by validity; start-stop characters, text code tables, run lengths.
5. **OFDM:** a pilot map definition, offset estimation, two-dimensional channel estimates, a weight per symbol into the
   demapper; permutation generators and rotated constellations; multilevel coding.
6. **Advanced:** general CPM with soft output, vestigial sideband, MIMO, weak-signal decoding (sequential,
   ordered statistics, algebraic soft Reed-Solomon, decode and subtract).

### Blocked: JSON alone cannot receive it

| Missing | Systems |
|---|---|
| DFE or MLSE trained on known symbols | EDGE, GSM (also a block-diagonal interleaver), MIL-STD-188-110, STANAG 4285, HFDL, ALE 3G data |
| OFDM steps: scattered pilots, integer carrier offset, pilot sequences, preamble channel estimate | DVB-T, DVB-T2, ISDB-T, DRM, 802.11a/g (also the scrambler seed from SERVICE), 802.11n |
| Differential at a lag, time interleaver with any branch delays | DAB, ISDB-T |
| Tone-bank M-FSK demodulator (LoRa also: dechirp) | LoRa, FT8, JT65, WSPR, Olivia |
| Time-frequency sync search, sequential decoder (a K=32 trellis does not fit in memory) | FT8, JT65, WSPR |
| Word alignment without a sync word, majority of three copies | ALE 2G |
| LDPC puncturing and shortening | CCSDS AR4JA (so Proximity-1 and IRIG-106 LDPC), DVB-S2X medium frames, 802.11n |
| Non-periodic or burst-distributed pilots | DVB-S2X VL-SNR, DVB-RCS2 return link |
| Duo-binary turbo, 3GPP2 turbo tails | DVB-RCS turbo, DVB-RCS2 return link, DVB-SH |
| Coherent CPM in the data path | IRIG-106 SOQPSK, MIL-STD-188-181 SOQPSK, DVB-RCS2 CPM |
| DSSS acquisition and tracking step (GPS also: parity chained across words) | GPS C/A, Galileo E1, GLONASS L1 |
| Complex chips | 802.11b CCK |
| Code and interleaver parameters from a header, scrambler offset | VDL2, P25 phase 2 |
| Start-stop characters, variable-length codes, shift states, run-length timing | RTTY, PSK31, CW (Morse) |
| Block sync by syndrome and offset word | FM RDS |
| VSB front end | ATSC 8VSB |
| Mod-256 checksum (not confirmed that the standards use it) | Inmarsat C, possibly Orbcomm |

MIL-STD-188-182 / 183 are not assessed. Second-generation Cospas-Sarsat is likely blocked on acquisition.

### Partial

- **TETRA:** signalling only; interleaving across blocks and multipath equalization are missing.
- **P25 phase 1 voice:** a branch cannot be selected by a header another branch decodes, and no descrambler is seeded
  from data.
- **DMR voice:** one slot; the other slot's syncs fall inside the frame window (untested).

### Definitions and a profile are enough, not yet written

- AIS, G3RUH 9600, ACARS.
- CCSDS turbo, AOS and short telecommand LDPC; GOES LRIT/HRIT; Meteor LRPT (QPSK 72k).
- DVB-S2X LDPC codes for normal and short frames.

### Writable with limits

- **No reassembly across frames:** POCSAG, FLEX (doubtful: its symbol rate changes within a frame), NXDN, dPMR,
  D-STAR, YSF, M17, MPT1327.
- **No check over the whole message:** SITOR / NAVTEX, DSC.
- **Narrower than the standard, or untried:** FX.25, UAT 978, DVB-S2X APSK modes, DVB-RCS (Reed-Solomon and
  convolutional), CCSDS C2, telecommand, USLP and Proximity-1 (convolutional), residual-carrier TT&C, IESS-308/309,
  IRIG-106 PCM/FM, MIL-STD-188-181 BPSK/FSK, Iridium, Inmarsat Aero, NOAA HRPT, Argos, first-generation
  Cospas-Sarsat, Meteor LRPT (O-QPSK, 80k), Bluetooth LE 2M and Coded, Bluetooth BR, DECT (A-field).
