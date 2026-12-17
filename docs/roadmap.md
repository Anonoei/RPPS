# Roadmap

What is in each part of RPPS, and what is not yet. One line an item; the detail is in the docstrings and the
[profile pages](profiles/index.md). `python tools/register.py` checks that every shipped profile is named here.

## Built

### [Source](https://github.com/Anonoei/RPPS/tree/main/src/rpps/source)

- Files, memory, radios (pysdrlib), SigMF, WAV, raw I/Q over UDP and TCP (`Device`)
- tun/tap (Linux) and pcapng for Wireshark (any OS); packets back out (`rp.profile.Encoder`)
- Transmit: `rpps tx` to a file, `rp.source.DeviceSink` and `rpps tx --device` to a radio

### [Filters and samples](https://github.com/Anonoei/RPPS/tree/main/src/rpps/signal)

- Pulse shaping (rrc, rc, halfsine, gaussian, rect) and window functions
- Filters designed in Hz in a profile, channelizer, spectral inversion
- Sample-rate changes as stages: decimation, interpolation, rational and fractional resampling

### [Sync](https://github.com/Anonoei/RPPS/tree/main/src/rpps/sync)

- Frequency, phase and time by block estimation (Oerder & Meyr, M-th power, decision directed, pilots), AGC
- Per-sample loops, second class (`sync.loops`: Costas, Mueller & Muller, Gardner, LMS, CMA)
- SNR before lock (`sync.quality`)
- Frames: preambles, named words, Zadoff-Chu roots, delimiter words among bits, repeating markers
- Equalizers: block least squares, OFDM pilots and cyclic prefix; known-symbol layouts
- Bursts (`sync.Burst`, `sync.Bursts`) and preambles (`sync.Preamble`: known waveform or Schmidl-Cox)
- Tone and pilot PLL (`sync.ToneLock`: FM stereo, ATSC)
- LTE and NR cell search and tracking by a definition (`sync.Beacon`)
- LTE and NR downlinks to SIB1 and a given C-RNTI's data, by generic steps (`lte/downlink`, `nr/downlink`)
- A snapshot lock for programs that seek and retune (`sync.Lock`)
- Pattern search over delay, frequency and drift; tracking of continuous codes
- OFDM resource maps from a definition; per-antenna channel estimates and MIMO detection

### [Symbol and wave](https://github.com/Anonoei/RPPS/tree/main/src/rpps/symbol)

- PSK, QAM, APSK, ASK, point sets from a file; differential coding; spreading (Barker, Gold, 802.15.4)
- FSK, GFSK, MSK, C4FM, O-QPSK, OFDM, AM, SSB, analog FM, vestigial sideband
- Coherent CPM with soft output (GMSK, SOQPSK, PCM/FM, ARTM)
- Waveform sets (tones, chirps, phase codes), space-time block codes, multilevel coding

### [Code](https://github.com/Anonoei/RPPS/tree/main/src/rpps/code)

- Block: repetition, Hamming, BCH, Reed-Solomon (hard, soft, dual basis), Golay, Reed-Muller, cyclic, product, any code bit by bit
- LDPC: min-sum (DVB-S2, DVB-S2X, CCSDS AR4JA and C2, IEEE 802.11n, 5G NR with limited-buffer rate matching and HARQ combining, ATSC 3.0 tables), puncturing and shortening
- Polar (successive cancellation, list, CRC-aided) and 5G NR polar with rate matching and parity-check bits
- Turbo: LTE, UMTS, CCSDS, DVB-RCS and RCS2 duo-binary, 3GPP2 at DVB-SH's sizes; turbo product codes
- Convolutional: Viterbi, BCJR (log-MAP, max-log-MAP), trellis codes on levels (ATSC, P25), TCM
- Soft decisions from the demodulator into the decoders; ordered statistics, sequential decoding

### [Scramblers and line codes](https://github.com/Anonoei/RPPS/tree/main/src/rpps/code/scram)

- Fibonacci, Galois, V.35 scramblers
- Line codes: NRZI, NRZ-M, Manchester, Bi-phi, delay modulation, pulse width and distance, inversion, 4B5B, 8b/10b data characters
- Sync markers (CCSDS ASM, preambles) attached and stripped

### [Link](https://github.com/Anonoei/RPPS/tree/main/src/rpps/link)

- CRCs, checksums and composite checks
- HDLC (streaming, either bit order) and byte-stuffed framing (SLIP, KISS, asynchronous PPP)
- Headers and fields as definitions (conditional, repeated, scaled, enums, text), header-driven lengths
- GSE, MPE and ULE sections, MPEG-TS in DVB-S2, CCSDS space packets: packets that cross frames
- Header compression by definition (Van Jacobson TCP/IP); payload compression (DEFLATE, LZS)

### [Profiles](https://github.com/Anonoei/RPPS/tree/main/config/profile)

All are tested on synthetic signals; "on air" marks those also seen on real ones.

- DVB-S, DVB-S2 (normal and short frames, APSK, `dvbs2/mis`), CCSDS telemetry, concatenated CCSDS
- IEEE 802.11a/b/g, 802.15.4, Bluetooth LE advertising (`ble/adv`), Mode S / ADS-B, AX.25 AFSK
- Vaisala RS41 radiosondes (`rs41/frame`, on air)
- Honeywell 5800 security sensors (`honeywell/5800`, on air)
- Schrader tyre pressure sensors (`tpms/schrader`, on air)
- Ford and Toyota tyre pressure sensors (`tpms/ford`, `tpms/toyota`, on air)
- X10 security sensors (`x10/security`, on air)
- Efergy e2 electricity transmitters (`efergy/e2`, on air)
- Interlogix / GE / UTC security sensors (`interlogix/sensor`, on air)
- Iridium ring alerts (`iridium/ring_alert`, on air)
- Oregon Scientific weather sensors, protocols 1 and 2.1 (`oregon/v1`, `oregon/v2`, on air)
- Chamberlain Security+ 1.0 and 2.0 remotes (`secplus/v1`, `secplus/v2`, on air)
- Somfy RTS remotes (`somfy/rts`, on air)
- Neptune R900 water meters (`neptune/r900`, on air)
- FLEX paging at 6400 bit/s (`flex/6400`, on air; pages not parsed out of the codewords)
- Itron ERT utility meters (`ert/scm`, `ert/scm_plus`, `ert/idm`, on air)
- NB-IoT downlink to the MIB (`nbiot/downlink`, receive only)
- LTE downlink to SIB1 (`lte/downlink`: FDD and TDD, DCI 1A / 1C, a given C-RNTI's data)
- 5G NR downlink to SIB1 at 15 and 30 kHz, through LEO Doppler (`nr/downlink`)
- Params found at acquisition (`"detect"`): `dvbt/auto`, `isdbt/auto`, `dvbt2/auto`, `dab/auto`
- DRM and DRM+ to FAC, SDC and MSC frames (`drm/am`, `drm/plus`)
- Bluetooth EDR payloads (`btbr/edr`)
- Bluetooth BR packets (`btbr/header`, `btbr/acl`, `aux1`, `btbr/fhs`, `btbr/sco`, `btbr/ev`, `btbr/dv`)
- cdma2000 Sync Channel (`cdma2000/sync`); UMTS primary CCPCH to the BCH block (`umts/pccpch`)
- 802.11ah SIG at 1 MHz (`ieee80211ah/sig_1m`, received on air), 1 MHz MCS 0 with data (`ieee80211ah/mcs0_1m`, received on air, transmits as recorded)
- 802.11be U-SIG (`ieee80211be/u_sig`); 802.11ax HE-SIG-A (`ieee80211ax/he_sig`, on air); 802.11ac VHT-SIG-A (`ieee80211ac/vht_sig`, on air)
- 802.11n HT mixed, 20 and 40 MHz, BCC and LDPC (`ieee80211n/ht_mixed`, `ht40_mixed`)
- LoRa (`lora/implicit`, `lora/explicit`); Z-Wave (`zwave/r1`, `zwave/r2`, `zwave/r3`); Sigfox uplink and downlink (`sigfox/uplink`, `sigfox/downlink`)
- DECT S- and A-field (`dect/rfp`, `dect/pp`); TETRA downlink sync and normal bursts (`tetra/downlink_sync`; `tetra/downlink_f`, `tetra/downlink_hd`)
- 802.15.4g MR-FSK, plain and with its FEC (`ieee802154g/fsk`, `ieee802154g/fsk_coded`)
- GPS L2C and L5 (`gps/l2c`, `gps/l5`, `gps/cnav`, `gps/cnav_l5`)
- GPS L1C (`gps/l1c`, `gps/cnav2`)
- GLONASS L1OF (`glonass/l1of`, `glonass/gnav`)
- Bluetooth LE data channels (`ble/data`) and Coded advertising (`ble/coded`)
- DME pulse pairs (`dme/x`, `dme/y_reply`), HFDL (`hfdl/aircraft`), Inmarsat Aero 10500 P channel (`inmarsat/aero_10500`), VDL Mode 2, 3 and 4 (`vdl2/avlc`, `vdl3/burst`, `vdl4/gfsk`), GBAS (`gbas/vdb`), VDES (`vdes/ter`)
- Wireless M-Bus (`wmbus/t1`, `wmbus/s1`, `wmbus/c1_a`, `wmbus/c1_b`, `wmbus/n_a`, `wmbus/n_b`), 802.15.4 sub-GHz (`ieee802154/oqpsk_915`, `ieee802154/bpsk_868`), 802.11b short preamble (`ieee80211b/short`)
- TETRA uplink (`tetra/uplink`), DVB-RCS return (`dvbrcs/return`), DECT-2020 (`dect2020/type1`, receive only), Link 16 pulses (`link16/pulse`, structure assumed)
- Bursts received and transmitted (placed, ramped, hopping); branches driving one another
- P25 phase 1 control channel (`p25/tsdu`), DMR bursts and full link control (`dmr/burst`, `dmr/lc`), dPMR (`dpmr/fdma`)
- MF-TDMA by burst time plan (`rpps.plan`, `dvbrcs2/forward`)
- Params with choices, variants, `when` on steps, children patching single steps
- Decoded messages (`Message`), `requires`, `profile.Decoder` from a selected band
- Generic operators for amateur, land mobile, HF, satellite and broadcast signals (`python -m rpps ls profile`)
- Starting points for a new profile (`rpps new --template`): `template/gfsk_burst`, `template/psk_burst`, `template/ofdm_burst`, `template/ook_burst`

### [Parallel](https://github.com/Anonoei/RPPS/tree/main/src/rpps/parallel)

- A profile's per-frame work on threads or processes; batch kernels
- GPU (WebGPU through wgpu-py): LDPC, BCH, demapping, the front

### [Analysis](https://github.com/Anonoei/RPPS/tree/main/src/rpps/analysis)

- Signals in a capture: `survey`, a streaming `Finder`, `measure_band`; symbol rate, modulation, OFDM, TDMA bursts
- Codes (hard or soft): convolutional, linear block, Reed-Solomon, polar, quasi-cyclic LDPC; scramblers, interleavers, frame markers
- CRCs, header fields, checksums and message types (`framing.crc`, `framing.fields`, `framing.checksum`, `framing.messages`); randomness (NIST SP 800-22)
- A receive chain to a profile, or what is unsolved (`rpps identify`)
- Naming by evidence: a profile's own checks verify it; Doppler rate measured and taken off

### [Viz](https://github.com/Anonoei/RPPS/tree/main/src/rpps/viz)

- Time, frequency, eye, constellation, spectrogram, survey, bursts and plans

## Not yet built

Checked against errorcorrectionzoo.org's realized codes, AFF3CT, liquid-dsp and gr-satellites, and the shipped profiles.

### Codes and links

- ATSC 3.0's BCH outer code, interleavers and rate matching; fountain codes
- 8b/10b K characters (comma K28.5), 4B5B control symbols, a table decoder for 8b/10b
- FX.25
- HDLC frames that are not whole bytes (aborted now)
- MPEG-TS, CCSDS TM / AOS frames and space packets as sources; block-coded headers
- DVB-S2 null-packet deletion and ISSY are `rp.link.Trailer`, not a profile step (frames are counted in the first step's items); ISSY is a counter, no BUFS
- ROHC (RFC 5795, 3095); IPHC and compressed UDP/RTP (RFC 2507, 2508); PPP's MPPC, BSD compress, Predictor
- LZS checked against another implementation

### Waves and sync

- Transmit for branch profiles with no `"tx"` (OFDM training, GSM traffic and EDGE bursts: `gsm/tch_fs`, `edge_mcs5`)
- NR in FR2, several antenna ports, UE-specific search spaces, DCI formats past 1_0
- LTE beyond SIB1: other unicast formats, TDD special subframes, extended prefix, cells of one N_ID2
- `lte/downlink` real time at 15.36 MS/s in short blocks (keeps up from blocks of about 17 ms)
- A first-class carrier estimator for staggered signals
- Joint synchronization of several antennas and multi-channel sources
- Timing over a keyed transmitter's bursts with noise between them at 20 dB and below (`dmr/voice` from a mobile; a relative power squelch reads 30 dB and up)
- Message positions: what a bit alignment drops before its first lock is not counted (`gps/l1ca`, `dvbs/qpsk`)

### Blind analysis

- A rate k/n and K > 7 convolutional scan; a duo-binary turbo constituent; Reed-Muller; 8b10b / 4B5B line codes
- Payload signatures (GSE, ULE, CCSDS TM / AOS) in `framing.payload`
- The analog and VSB kinds in `waveform.classify`, SC-FDMA and STBC on an OFDM grid
- Multipath and ISI diagnosis; a symbol map search for block and product codes in `identify`
- NR named only when its SS/PBCH block is within +-60 kHz of the box (`tools/bench_ident.py`)
- `sequence.spread` reads 802.11b's code period as 4 us
- 802.11b and DMR carry no check a blind run can verify on random data; `ieee802154/2450` has no framing (its frames profile does, and checks its FCS)
- The sub-GHz O-QPSK frames (`oqpsk_868`, `oqpsk_915`) take no `lock` and no `carrier: staggered` yet: their 16-chip set numbers its symbols differently, and `carrier: staggered` there decodes a clean signal at every phase but loses 8 of 36 pieces over the air at 30 dB (the 2.4 GHz profile loses none)
- The survey finds no box for a short weak FSK burst (Z-Wave R2 at 8 dB Es/N0 in 0.18 s: 3 of 12 draws)
- An unknown FSK or pulse signal no shipped profile decodes gets no bits or framing
- OFDM carriers of one site, time aligned and a narrow gap apart, are taken for one

### Backends and runners

- CUDA / ROCm backend (the same operations as the WebGPU one, `rpps._gpu`; the CuPy kernels are in git history)
- FPGA backend
- Positions and gaps in the parallel runner's output; audio devices; `projects/` using the library's profiles
- `dvbs2/normal` dummy frames (received, reported as having no table row; none transmitted)

## Systems without a profile

The shipped profiles are tested on synthetic signals; apart from those the guides and `projects/` name, they have not
been checked on air.

Rule for new work: generic operators and definitions, nothing named after a standard (code for a concept, such as a
code family, MIMO or CPM, is fine). Correct first, then measured.

### Operators are there, a profile is not

Not checked against the system's text; writing one may show something missing.

- **Land mobile, paging, maritime:** P25 phase 1 voice and phase 2 voice (`p25/phase2` reads the slots), TETRA's other bursts and channels, MPT1327, EDACS, Motorola Type II, Tetrapol, DSC, FLEX's other rates, FX.25
- **HF:** MIL-STD-188-110 (the 2400 bit/s short-interleave data layout ships), STANAG 4285, ALE 2G and 3G, Olivia
- **Satellite and telemetry:** CCSDS USLP, Proximity-1, LDPC telemetry and C2, TT&C beyond `ccsds/tc_pm`, IESS-308/309
- **Satellite systems:** Iridium beyond its ring alerts, Inmarsat C, BGAN and the other Aero channels, Orbcomm, NOAA HRPT, Argos, Cospas-Sarsat, Meteor LRPT 80k, Galileo E1, SiriusXM
- **Weather satellites:** GK-2A LRIT (close to `goes/lrit`), GOES GRB (on DVB-S2), GOES DCS
- **Aviation navigation and calling:** VOR, ILS, NDB, SELCAL
- MIL-STD-188-182 / 183 are not assessed

### Known to need more

Each is tested on synthetic signals only unless it says otherwise.

| System | Missing |
|---|---|
| DVB-T2 (`dvbt2/base`, `dvbt2/auto`) | Bandwidth, PLP_ID and BBFRAME mode found from the signal, MISO, T2-Lite, TFS, FEF, common PLP, in-band signalling, GSE |
| DRM (`drm/am`, `drm/plus`) | Splitting a multiplex into streams, audio, packet mode, reconfiguration, mode E's AFS references |
| ISDB-T (`isdbt/native`, `isdbt/auto`) | Remultiplexing, switching at the announced frame, AC and emergency information, transmit |
| IEEE 802.11n | MCS 32 and 33-76, greenfield, STBC with 2+ streams, better than zero-forcing MIMO, LDPC / STBC / multi-stream transmit, A-MPDUs of several MPDUs |
| DVB-S2X (`dvbs2x/vlsnr`) | VL-SNR and other frames in one carrier, offsets past 0.004 of the symbol rate, phase noise |
| DVB-RCS2 return | CPM, other spreading sequences, custom 8PSK / 16QAM against a real network, layer 2 |
| DVB-SH (`dvbsh/tdm`, `dvbsh/ofdm`) | The low latency extension, the service picked from the SHIP, SHIP's CRC-32, TPS parity |
| GSM, EDGE | Traffic and control channels beyond C0, uplink bursts, other coding schemes, USF, incremental redundancy |
| BLE Coded (`ble/coded`) | Transmit at S=2, following a connection's hops (channel selection #1 and #2 are plan hop expressions; BIS/CIS subevents are not) |
| DECT (`dect/rfp`, `dect/pp`) | The B-field in the profiles (2-level B-field headers exist for full, half, long and double slots), 4+-level X-CRCs, protected subfields, B-CRC, tail message fields, multi-carrier and multi-slot, other modulations |
| TETRA (`tetra/downlink_sync`, `tetra/downlink_f`, `tetra/downlink_hd`, `tetra/uplink`) | Traffic channels, pi/8-D8PSK and QAM, DMO, voice codec, encryption |
| IEEE 802.15.4g (`ieee802154g/fsk`, `fsk_coded`) | Whitened coded bits, 4-FSK, mode switch, O-QPSK and OFDM PHYs |
| GPS L2C, L5, L1C (`gps/l2c`, `gps/l5`) | Following L1C's TMBOC pilot (`pattern/gps_l1cp` exists; needs 12 MS/s), message fields beyond the first, L5 search from samples, L2 CL and Q5 pilots receiving, GPS III L2 codes past PRN 37 |
| Z-Wave (`zwave/r1`..`r3`) | Beam frames, config 3's own MPDU layout, R1 EOF violations, short preambles, R1's 20 kHz offsets |
| LoRa (`lora/explicit`) | Transmit, payloads past `max_length`, SF 5 and 6 (implicit only, not the SX126x form), 250 and 500 kHz beyond the defaults, LoRaWAN |
| DAB | Packet mode's data groups and profile wiring (packet and FEC headers and the RS FEC frame exist), data services by 32-bit SId, reconfiguration, labels, audio |

### Speed

Below real time, none measured with new kernels yet: `ieee80211a/ofdm` (0.02-0.07x), `dvbt/native` (0.1-0.3x),
`atsc/8vsb` (0.25x), `isdbt/native` (0.06x in mode 1), `lora/implicit` at SF9 (0.3x), IRIG 106 at its higher bit
rates, ARTM CPM, per-antenna channel estimation (about 2 MS/s an antenna). 802.11b CCK at 11 Mb/s is marginal.
