# Changelog

RPPS is 0.x: a minor version may rename or remove things, and old names are not kept as aliases (except the stable API
in the Building on RPPS guide, which warns for one release). Every release lists what breaks under **Breaking**, with
what to use instead.

## Unreleased

### Breaking
Profile steps have fewer kinds, clearer names and arguments that say their unit. Old names are not read; a profile of
your own needs these changes (the Python operators and their arguments are unchanged).

| Was | Now |
|---|---|
| `sync frame`, `sync delimit` | `sync find_word`: among symbols or among bits, by what the step is given |
| `sync delimit` with `"keep": true`, then `code marker` with the same word | `sync find_word` alone: the word is taken off, and inserted on transmit |
| `sync delimit` without `keep` | `sync find_word` with `"insert": false` (without it the word is transmitted too) |
| `sync align` | `sync find_period` |
| `sync search`, `sync follow` | `sync find_pattern`, `sync track_code` |
| `sync puncture` | `sync puncture_phase` |
| `sync pilots` | `sync equalize` with `"method": "pilots"` |
| `sync runs` | `sync timing` with `"method": "runs"` |
| `sync skip` | `code drop` |
| `code marker`, `symbol marker`, `code surround`, `code place` | `code insert` |
| `symbol take`, `symbol interleave`, `symbol scramble` | `code take`, `code interleave`, `code scramble`, which take symbols too |
| `symbol turn` | `symbol rotate` |
| `link frame`, `link delimited` | `link framing`, `link split` |

A step's id is its kind unless it has an `id`, so controls, patches and message kinds that used an old kind as the id need
the new one, or an `"id"` with the old name.

| Argument was | Now |
|---|---|
| `window` in seconds (timing, carrier, equalize ls, agc, ofdm cp, `wave cpm`) | `window_s` |
| `window` in symbols, samples, periods, bits, words | `window_symbols`, `window_samples`, `window_periods`, `window_bits`, `window_words` |
| `win` (burst, cancel_tones, tone) | `window_samples` |
| `relock`, `lose` | `misses` |
| `acquire` | `acquire_s`, `acquire_symbols`, `acquire_periods`, `acquire_samples` or `acquire_words` |
| `hold` | `hold_symbols`, `hold_samples` or `hold_windows` |
| `history` | `history_samples`, `history_symbols` or `history_runs` |
| `track` (ofdm) | `track_samples` |
| `bw` of the `costas` and `tll` loops | `loop_bw` |
| `bw` of `wave ssb` | `bw_hz` |

### Changed
- `rpps identify` tries the profiles that sync on a unique word: where the frames found are a whole number of a profile's own
  frame length, the profile is run on the symbols and names the signal when its checks pass. Only profiles whose frame sync
  has a header were tried before. Where nothing else is found, one whose long unique word is in the symbols again and again
  is named as a guess (frames that are all the same show no period, and a product code alone has no check to pass).
- A step's tuning settings (gates, windows, iterations: how it works, not what the signal is) can be grouped under
  `"tune": {...}`. `rpps steps` and the Workbench list them apart, and the shipped profiles write them there.
- Every step kind and sync method says what it does in `rpps steps` and the reference page.
- A profile step `{"profile": name, "args": {...}}` puts another profile's steps and controls there, so a deframer can
  follow any profile that decodes its bits.
- A profile step `{"framed": {...}}` is a sync word every so many symbols said once (word, symbols a frame, constellation):
  the two word searches and the constellation, with their lengths worked out.
- The timing step takes `"out"`: samples given a symbol on the tracked clock. With `"out": 2` a block equalizer's
  `"sps": 2` (T/2 taps) runs in a profile on a continuous carrier; its fractionally spaced solve is loaded, so it holds
  where the roll-off leaves most of the band empty.
- A feedthrough scrambler takes `"invert"` and `"adverse"`, and `feedthrough/v35_itu` is V.35 as the Recommendation's
  Appendix I has it, odd parity and adverse-state detector included. `feedthrough/v35` is the polynomial alone.
- A context compression's `"tx"` takes `"refresh"`: a context's full packet sent again every so many packets, or once a
  given clock value has moved on so far.
- `rp.analysis.code.block.linear.solve_block` solves a long systematic code (an LDPC code of hundreds of bits) from error-free words
  at a known block length, where the rank search found no code or a wrong dimension.
- New constellation `qam/8qam` (8QAM on every other point of a 16QAM grid). `identify` reads a signal as it where a 16QAM
  reading's symbols sit on half the points, and no longer takes the rule that says which points are used for a code.
- `identify` no longer names a profile on check passes its own search would give on noise (a `try` step's hypotheses
  against a short CRC: Bluetooth EDR eSCO tries 3904 a frame against a CRC-16).
- `rp.sync.solve_word` and `rpps syncword`: how many bits of a sync word to require, over the whole word, in a row, or both (a `find_word` step's new `run`),
  from the chance noise matches against the chance the word is missed at a bit error rate (independent or in bursts).
- `rpps identify` looks for a product code in framed symbols before it judges the decisions or counts frames for a rank search,
  again at a lower share of checking rows when the frames have bit errors, and at half the period when two frames were
  taken for one
- `rp.analysis.framing.segments.search` finds IP packets sent in fragments: the header's length and which of its bits marks the
  last fragment. `rpps identify` notes them on bursts that carry a CRC
- The blind product code search finds axes of extended double-error BCH codes, and tells them from the Hamming code their words
  are also words of
- `rpps identify` names the header compression bursts' packets are under, where the bursts carry a CRC
- `rpps identify` finds a product code in frames that are all the same (idle data, or a scrambler that starts again with each
  frame), where no unique word stands out: the period is where the symbols come again, and one frame's rows are words enough
  (`analysis.code.block.product.find_repeated_product`)
- `rpps identify` on a product code whose decoded bits are idle data through a self-synchronizing scrambler names the
  scrambler (of those with a definition), and `--save` puts it in the profile. The saved profile's frame sync takes its
  threshold from how well the unique word was seen to correlate, so it no longer gives frames from before the loops settle
- A raw capture's file name can give its sample rate, centre frequency and format, so `rpps identify x_915000000_2000000.cs16`
  needs no `--fs` or `--cf`, and `rp.source.File(path)` alone takes them. Shipped: gqrx's and rtl_433's names, a rate or frequency
  with its unit (`x_2.4Msps_915MHz.cs16`) and `<cf>_<Fs>` last. New resource `filename`: a naming format of your own is a JSON
  file in the `filename/` folder of a config directory (a regular expression with groups `Fs`, `cf`, `fmt`). Flags and arguments
  given still win
- Right-click opens a menu in the Monitor's signal table (open in the Workbench, try again, copy the frequency), on the Workbench's chain steps (edit, move, remove) and on a box (cut out, cut out and search, measure, delete); the scrollbars are thin and in the page's colours. **Cut out and search** searches once the cut is done, and not when it fails; the samples a symbol are called assumed only until something sets or finds them; the box menu closes on Esc or a click elsewhere; the search that is running is called **Search and add**; the Generator's Make stays off while it is making; a phone's plots-first order waits for a file.
- The Monitor opens a signal of a run of one of the server's files in the Workbench even when no samples were kept: the file, cut to the signal's band and time. A drawn or found box has a menu (**Cut out**, **Cut out and search**, **Measure**, **Delete**), and the box list shows only where boxes are drawn. The Monitor and the Workbench say frequencies and rates alike (37.2 kHz), and a signal's box on the waterfall no longer reaches above the newest row.
- The workbench's **Search and add** says where it stopped and what to try ("Got as far as bits. No code, scrambler or framing was found. …"); older steps' Edit and Remove buttons show on hover so their settings are not cut off; the Generator's Make waits, and says why, until there is a profile or a step.
- The Monitor says what it read of a signal it could not finish ("modulation read at 1.00 MBd, code not known"), no longer says a Workbench search is possible when no samples are kept, and says what keeps them (`--keep`, or a run started from the page). The workbench marks its source's samples a symbol as assumed when it is the default, closes the next-step panel after a **Search and add** (the chain and Save stay in view), and on a narrow window puts its plots before the chain.
- The workbench's chain is in a band for each stage (Samples, Symbols, Bits, Messages), one colour each, with the stages still to come dimmed; steps are badged **auto**, **picked**, **profile** or **edited**; the picker lists **Not for this layer** and leaves out steps only a transmitter takes; the Generator's step list names steps in words with their sentence.
- The workbench's next-step panel is three blocks by who does the work: **✦ Automatic** (**Search and add**, was Search all), **☰ Options** (**Look for options**: one name for the search of each layer, with what it looks for beneath, and results that are added only when chosen) and **✎ Pick a step**, which opens with **Usually next** (what the shipped profiles most often put after the last step), a Samples → Symbols → Bits → Messages strip showing where the chain is, and a sentence for every step. Steps a search added carry an **auto** badge and a `comment` ("found by search: …") that a saved profile keeps.
- The Monitor's signal table numbers signals as their boxes are, sorts by any column, filters by text and by identified, and dims what nothing was read from; a chosen signal's panel says in words what became of it and what to try; the page says what to do before a run is shown; **Open in Workbench** opens with a note of what the Monitor made of the signal and a way back.
- The workbench's next-step panel stays in view under the chain (the chain scrolls above it), stays open after a step is added with its filter cleared, and older steps shrink to one line.
- The workbench says what each step is: all 96 kinds have a name of their own (62 were their kind capitalised, as "Qdelay" or "Startstop"; no two share one, so "Decode" is "Block decode" and "Convolutional decode") and a sentence the picker shows under it and the filter reads. A step's card puts its settings on their own line with frequencies and times in units (782.25 kHz, 128 µs), and has Edit and Remove in words. A step with settings opens its form from its Preview too, not an error.
- The Monitor cuts the quiet out of a signal's channel before identify reads it (the stretches between its bursts, a couple of milliseconds kept each side): a signal that comes and goes is named from its bursts alone, in a fraction of the time. `tools/bench_gaps.py` measures it on burst profiles at several duty cycles.
- A radio's monitor identifies one signal at a time unless `--jobs` says more (it was two): on a fast stream the second
  process made the radio overflow more often.
- `rpps serve`'s Workbench opens no radio: it takes files, recordings and signals the Monitor kept. **Record** is in the
  Monitor, under **Source**, **Stream**, and a recording has **Open in workbench** there. The Workbench's **Watch live**,
  **Again** and **Pause** are gone.
- `rpps serve --allow-tx` is taken with any `--host`, not only the loopback address. The page has no password: with
  `--host 0.0.0.0` anyone who reaches it can then transmit.

### Added
- Honeywell 5800 security sensors (`honeywell/5800`), receive and transmit: the same on-off keyed Manchester chain under a CRC-16, checked on recordings against rtl_433
- Schrader tyre pressure sensors (`tpms/schrader`), receive and transmit, checked on recordings against rtl_433
- FLEX paging at 6400 bit/s (`flex/6400`), receive and transmit: the frame information word and the frame's 352 codewords, checked on a recording against multimon-ng. Link headers take `"failed": "keep"`: a payload the code under it could not decode all of comes out as a failed message.
- Itron ERT meter messages, receive and transmit: `ert/scm`, `ert/scm_plus` and `ert/idm` (on-off keying at 32768 chips a second, Manchester coded, timed from the runs the chips make), checked on recordings against rtl_433. CRC `crc16_ert_scm`
- Wireless M-Bus mode S1 (`wmbus/s1`: Manchester chips, long or short preamble) and mode N at 2400 or 4800 bit/s in frame formats A and B (`wmbus/n_a`, `wmbus/n_b`), received and transmitted.
- Sigfox downlink (`sigfox/downlink`), received and transmitted: descrambled with the device id and sequence number given as params, Hamming (15,11) over the interleaved words, CRC-8 checked.
- DMR voice LC header and terminator with LC (`dmr/lc`), received and transmitted: BPTC (196,96), RS (12,9) under the burst type's mask.
- IEEE 802.11ah (HaLow) SIG of the 1 MHz short format, received (CRC-4 checked) and transmitted with its training fields (`ieee80211ah/sig_1m`), with `crc4_ieee80211ah` in the CRC catalogue.
- Ford and Toyota tyre pressure sensors, received and transmitted (`tpms/ford`, `tpms/toyota`), with `sum8` and `crc8_tpms_toyota` checks.
- X10 security sensors, received and transmitted (`x10/security`), with the parity check `crc1_parity`.
- Efergy e2 electricity transmitters, received and transmitted (`efergy/e2`).
- Somfy RTS blind and awning remotes, received and transmitted (`somfy/rts`).
- Neptune R900 water meter radios with their Reed-Solomon code, received and transmitted (`neptune/r900`). `sync timing` `method: runs` takes `skew`: how far a transmitter holds its marks on past their end; `hold` transmits them so.
- Chamberlain / LiftMaster Security+ 1.0 and 2.0 garage door remotes, received and transmitted (`secplus/v1`, `secplus/v2`). A header field may be `value`: an expression worked out from the fields before it, with no bits of its own. `sync timing` `method: runs` takes `lead`: silence given before the first mark.
- VDL Mode 2, received and transmitted (`vdl2/avlc`): AVLC frames out of the air bursts. An HDLC frame definition takes `burst`: the frames in a burst that gives its length in a coded header and sends them over interleaved Reed-Solomon codewords. Pulse `rc/0p60`.
- HF Data Link, received and transmitted at every rate and slot (`hfdl/aircraft`): squitters and MPDUs with their header FCS checked. A framed header may have fields that set its own size, and a `compose` sequence takes words as its parts.
- Inmarsat Aero 10500 bit/s P channel, received and transmitted (`inmarsat/aero_10500`): signal units with their CRC checked. `sync carrier` method `staggered` takes a `word` for offset QPSK with no preamble, and `code insert` takes `words` in turn, from a `compose` sequence that gives bits.
- Oregon Scientific weather sensors, received and transmitted: protocol 1 (`oregon/v1`) and protocol 2.1, for the BTHGN129, BTHR918, BHTR968 and RTGN318 (`oregon/v2`).
- Iridium ring alerts, received and transmitted (`iridium/ring_alert`).
- Interlogix / GE / UTC security sensors, received and transmitted (`interlogix/sensor`). `code line` `prefix` takes `marks`: chips a transmitter puts before one bit of every frame.
- IEEE 802.11ah (HaLow) 1 MHz PPDUs with their data field at MCS 0, received and transmitted (`ieee80211ah/mcs0_1m`): travelling pilots, A-MPDU delimiters, each MPDU's FCS checked. `link split` takes `pad_last`: transmitting, the last record too is padded to the alignment.
- TETRA normal downlink bursts, with one full slot (`tetra/downlink_f`) or two half slots (`tetra/downlink_hd`): AACH through the Reed-Muller (30,14) code and SCH/F or SCH/HD under the cell's scrambling, received and transmitted (phase adjustment bits worked out).
- A branch's `known` region takes `"balance"`: bits a transmitter works out from the rest of the frame, so that words of them sum to a given value (TETRA's phase adjustment bits).
- Vaisala RS41 radiosonde frames (`rs41/frame`), received and transmitted: Reed-Solomon corrected, the six sub-blocks each CRC checked, serial, frame number, GPS time and position read.
- NB-IoT downlink to the master information block (`nbiot/downlink`, receive only): cell search on the NPSS and NSSS (`beacon/nbiot`), NPBCH with and without the symbol rotation of later Release 13 versions.
- A beacon definition's primary and secondary can each be a run of OFDM symbols, and its subcarriers can be off the grid with each symbol starting at phase zero (`"carrier"`).
- `lora/implicit` at spreading factors 5 and 6, in the form gr-lora_sdr sends.
- A link header's `"blocks"` take `"header": true`: the first block's CRC is over the header's fields too.
- `rpps identify --save` writes a profile for a turbo product code it found in framed symbols: the frame, the bit map and the code, which `rpps rx` decodes with.
- `rpps.analysis.framing.bits.patterned`: which bit positions of a frame follow a known pattern from frame to frame, for overhead bits whose values a standard gives and whose places it does not.
- `rpps.analysis.sequence.scrambler.known_search`: an additive LFSR scrambler's taps, seed and restart from bits that are known before scrambling in every frame (idle signalling bits).
- `code take` `"flag": {"at": 8, "is": 1}`: only the blocks whose flag bit says they carry something give their bits (a side channel's slots with a "data present" bit, a justification bit).
- `sync delimit` `"stride": 8`: the word starts only on every 8th bit of the stream, so a delimiter that is a byte is not found across two bytes.
- A command that processes samples says so when the compiled kernels are not built, and how to build them.
- `wave stagger` takes a sample rate at which its delay is not quite a whole number of samples (within 0.02 symbol: `rp.wave.settings.stagger.ERROR`).
- `rpps rx --freq` and `--baud`: a signal off the capture's centre, or at a rate that is not the capture's, is shifted and resampled to the profile's rate (through `rp.profile.Decoder`): `rpps rx x/profile wide.npy --fs 2M --freq 250k --baud 64k`.
- A block code type `check`: `{"type": "check", "crc": "crc16_ccitt_false", "k": 1000}` is a fixed number of message bits and their CRC or checksum. Unlike `{"link": "crc"}` it gives a bit stream, so a descrambler or another code can follow; blocks that fail are marked failed.
- `sync frame` `"unaligned": 2`: a unique word of bits that may start on either bit of a symbol (or any of `n`), looked for from each.
- `rpps trace` says why the first step that gave nothing gave nothing, where the step knows: the best symbol-rate line against the timing gate, how close a delimiter's word came. A step whose output is partly marked failed says how much.
- A checksum definition takes `"digits": "hex"`: the value is sent as upper-case ASCII hex digits (NMEA 0183's `*47`, Modbus ASCII's LRC), and either case is read.
- Header compression definitions (`"type": "context"`): a full packet can start with fields of its own before the header (`"prefix"`, such as a type and a sequence number), and the context id can be one a layer before gives (`"cid": {"value": "flow"}`, `"cid": "flow"` in `tx`) where the packet does not carry it.
- Header compression definitions whose headers take their shape from the full packet (tags, an L2 type): `"layout"` keeps what its prefix says for field positions, `"hold"` keeps the header past a full packet without all of it, `"emit"` gives out part of the context's header, a `{"bytes": ...}` item replaces header bytes that change length (options, a source list), an `update` takes an `"if"`, and `"lost": "keep"` is for formats that catch up by their own sequence number.
- ROHC header compression, both ways: `link/compression/rohc` (RFC 3095 and RFC 3843, unidirectional mode: the uncompressed, RTP, UDP and IP-only profiles over IPv4), with the ROHC CRC-3, -7 and -8 in the CRC catalogue (`crc3_rohc`, `crc7_rohc`, `crc8_rohc`).
- Header compression definitions whose packet is picked and checked by computation: `"lead"` reads bytes before the type is known (padding, a context id), a full type can `"build"` its header from `"items"`, a `"verify"` entry takes `"equals"` and `{"received": ...}` parts (a CRC over the rebuilt header), and `tx` takes a list of compressed types tried in order, with `"checks"` filled in.
- Product codes of three or more axes (`"axes"`, a code each, the contiguous one first) and shortened product codes (`"shorten"`: zero bits at the start of the array that are not sent), decoded hard or soft like the two-dimensional ones.
- `rpps identify` finds a turbo product code in framed symbols: each axis's length and generator polynomial, a shortened start, a parity axis and the blocks a frame holds (`rpps.analysis.code.block.product.find_product`). A unique word too short for its frame's length to show in the coherence is found by coming again symbol for symbol (`rpps.analysis.framing.frames.find_repeated`).
- The blind checksum search (`rpps.analysis.framing.checksum.search`) finds a checksum written as hex digits, last in the frame or before a line end.
- `rpps.analysis.framing.compression.search`: which header compression (or other compression) definition a stream of packets is under, by the IPv4 packets it rebuilds from them.
- `link reassemble` `"resync"`: after a gap in the count, fragments are passed over through the next `last`, so the tail of a message whose start was lost is not given out as one.
- `link reassemble` transmitting: a fragment's `"tx"` fields see `k`, the running count of its channel; `"tx"` takes `"tail"` (a short last fragment goes with the one before) and `"frames"` (each fragment starts a frame of the header after it).
- Idle, one definition for every signal: a profile's `"idle"` is what it feeds into its own chain when it has nothing to send, given as `unit`, `payload`, `zeros` or `random` (and `fields` for an idle frame with a header), or `fill: "flag"`; a profile that ends in branches gives `{"branches": {branch: feed}}`, one per branch that draws items, used between frames and for the end's drain. Whether a transmitter is continuous follows from the signal (`Profile.stream()`: no burst step; branches: frames of a plan or counters) and `continuous()` needs the idle too: a stream without one is refused by `Encoder(..., continuous=True)`, naming the missing fact. Every transmitter has `fill(n)`, `pace(seconds, rate)`, `queue()` and `flush()`; a branch transmitter sends packets in the next frame that has room for them. `gsm/tch_fs` has a filler for every branch that draws items (speech frames of zeros with `class1a` 0, the CCCH fill frame of TS 44.006 8.4.2.3, the SACCH's L1 header with no timing advance value (TS 44.004 6.1) and the DCCH fill frame), so it sends speech frames as a stream the receiver reads whole; a feed's `fields` are the header fields its units carry. `dvbsh/tdm` (frames given) and `dab/*` (no transmitter) are not streams.
- `rpps check --loopback` sends the loopback's frames as one stream that never stops where its `"loopback"` says `"continuous": seconds` of idle between them (the two `ax25` profiles do).
- `"idle": {"carrier": true}`: a signal whose idle is the bare carrier (`CarrierTxRunner`): each call a transmission, `fill(n)` the unmodulated carrier at the chain's level and last phase.
- `rpps tx` with a packet source refuses a stream profile that has no `"idle"` instead of sending bursts per packet, saying the fact is missing; `--no-continuous` or `--gap` is the explicit choice.
- Continuous transmit: a transmitter that never stops. A profile with an `"idle"` block (`profile.continuous()`) sends the packets of `rpps tx --from-tap`, `--from-tun` and `--from-pcap` as one stream, and any other keys up a burst for each: `--no-continuous` and `--continuous` (`--in`, `--random`) override (`rp.profile.ContinuousTx`, `Encoder(..., continuous=True)`). It sends the profile's idle (flags) whenever no packet is waiting and puts each packet into that stream where the flag being sent ends: no key-up, no silence, no restart of the line coding, shaping or carrier between packets. Packets from a TAP/TUN interface, a pcap, or `--in`/`--random` data; `--idle --duration` sends the idle alone. It holds `settings.continuous.AHEAD_S` ahead of the radio and wakes at a packet, and `--report` says how long each waited (`latency_s`), what was dropped or left out, and any underrun. The Generator's TAP does the same, and says so.
- A profile's `"idle": {"fill": "flag", "at": "<frame step>"}` is the flags of its HDLC or byte-stuffed framing as filler (`ax25/afsk1200` and `ax25/g3ruh9600` have it): flags go in at whatever bit a stuffed frame ends, the framing's start (training, TXDELAY) and end are sent once per transmission, and `tx()` is unchanged (`tx(continuous=True)` is the stream). Framing definitions give `flags(n)`, `bare(frames)`, `start(lead)` and `end()`.
- The Monitor's **Try again** (a signal it read nothing of is identified once more now; `{"retry": id}` to `rpps monitor --control`, `Identifier.retry`) and the spectrum round a chosen signal on its panel.
- The Monitor's **Runs** have a box each (shift-click: a range; **all**), and one **Delete** takes all that are ticked, after one question.
- The Monitor's **Runs** say what each came to (frequency, length, signals found), and that each is saved by itself. One stopped or failed before it read
  anything is listed too.
- `rpps serve`'s Monitor: **Pause** and **Resume** (the radio stays open), and the radio's own controls (gain and its
  stages, tracking, filter, antenna, reference error, clock, bias tee, DC correction) changed as a run goes.
  `rpps monitor --control` takes the same from stdin, and `rpps.source.Device.between_blocks` runs a call on the
  thread that reads.
- The Monitor page is laid out by what comes first: the run's state with its buttons, the radio, the source, then the
  runs; a setting changed under a run going offers to restart it.
- The Monitor page shows the source's state as a run goes: samples read, the rate they come at, peak level, gain,
  samples lost, overload and an unlocked radio. `rpps monitor` writes it to `status.jsonl` each second (`"health"`).
- The Monitor's runs are picked from their list, then loaded, renamed or deleted, or the settings they read with
  (radio, file or recording) copied back into **Source**.
- The Monitor's **File** source takes a file: sent from the browser, or picked from a folder of the server's named with
  `rpps serve --files DIR`. Start monitors I/Q samples, and searches symbols or bits for codes and frames.
- The web Generator builds the transmit chain: a profile's steps changed, moved, taken out or added to, or a chain of
  your own.
- The web Generator sends what the system puts on a TAP interface as frames through the chain (RF out only, with
  `--allow-tx`). `rpps tx` takes `--raw-packets` and `--report` for it.
- The web Generator makes a profile's test data (the transmission `rpps check --loopback` receives): profiles whose
  frames take more than one message (DMR, D-STAR, M17, P25, TETRA, ADS-B and others) make a recording too.

### Fixed
- A profile ending in branches applied controls marked `"on": "rx"` to its branches when transmitting.
- `rpps trace` failed with an IndexError on a profile whose `find_word` puts its word back on transmit (one step in the definition, two loaded).
- Wireless M-Bus frame format B (`wmbus/c1_b`): the first CRC is over the frame from its length octet, and the first block holds 116 octets of data; frames from real meters failed their check.
- dPMR headers (`dpmr/fdma`): their CRC-8 is checked on receive and put in on transmit; `crc8` is no longer a field to give.
- TETRA transmitters (`tetra/uplink`, `tetra/uplink_f`): the four tail bits after the block code were not sent, so every coded block was short.
- A header inside a `code try` can be given its fields when transmitting; they were handed to the codes of the chain too, which refused them.
- A recurrence sequence with a seed wider than 64 bits no longer overflows.
- `rp.sync.time.OerderMeyr` gave slightly different symbols depending on where the input was cut into blocks: the last
  symbols of a window that ended with a block were read with the next window's timing.
- `rpps identify`: a frequency picks the signal that holds it, not the first one near it (`--table` too); a signal that carries no data is said to carry none; symbols that only repeat (idle data) under a candidate inner code are reported as not solved, with what would settle it, and a product code in frames is tried before other blind codes.
- `rpps identify`: idle data through a scrambler and then differentially encoded is reported as a recurrence after differential decoding, not as a sparse (LDPC) code.
- `rpps.analysis.framing.frames.find`: the period of a scrambler over idle data, broken here and there, is not a frame with a unique word nearly the length of it.
- The blind block code search no longer names a code from parity checks that hold only on the words they were solved from: a signal with a stretch of repeating frames could come out as solved with a code whose checks held half the time.
- A header compression definition with a variable or prefix field named like one the decoder keeps (`size`, `first`) is refused when it loads; the variable was silently read as the other value.
- A frame definition that does its own NRZI (`hdlc_nrzi`) goes on from the line level it ended a call at, as a stream of calls should (each call started again from level 0).
- The monitor identifies a signal that comes and goes, from a whole burst of it: in too few looks to count as there, it
  was never asked about, and a band of short bursts had nothing identified however long it ran.
- The monitor's bursts and spectrum rows are stamped where their samples are: each was a block early (26 ms at 10 MS/s
  in blocks of 2^18).
- The monitor takes a strong burst's side lines into its box, where they came out as signals of their own.
- The Monitor's waterfall boxes a signal that comes and goes burst by burst, over the time and band each was on: a box
  started when the signal was noticed and ran on for seconds past it. `rpps monitor`'s `status.jsonl` has a `"burst"`
  line for each.
- The Workbench's address no longer carries the layout of its views unless it was changed.
- Searching a file of bits (`rpps identify --as bits`, the workbench's Search all) reads HDLC frames as they are, where
  it guessed a scrambler from their flags, and finds the shipped convolutional codes on coded bits, where it named a block
  code.
- `rpps tx --from-tun/--from-tap` into a radio sends each packet as it comes, as a burst of its own; one the profile
  can't send is left out and said, instead of ending the run, and Ctrl-C ends it in order.

- `rpps serve`: settings changed while the Monitor ran did nothing, and the source card went missing from the Monitor
  when the Workbench changed.
- `rpps serve`: a run started on the Monitor is shown at once, with how long it has been starting and what it last said,
  in place of the run shown before (which stayed until the new one had written something: tens of seconds where a radio
  is slow to open, and for good where it failed to). A run that fails, or gives nothing new for 8 s, says so on the page.
  `rpps monitor` says when it opens its radio and when it has.

## 0.11.0 (2026-12-13)

### Highlights

- `rpps serve` (experimental): monitor runs in a browser, and a workbench to take samples, symbols or bits apart.
- `rpps monitor`: one id a signal, long runs on wide bands without running out of memory, known channels tried at once.
- Bursts: `rpps bursts` finds, groups and tries every burst of a capture; the Workbench's burst map and **Find bursts**
  learn time plans.
- Transmitters that mimic real ones for many more profiles (DMR, GSM, 802.11n, D-STAR, M17, NXDN, YSF and more).
- New profiles: DME, VDL Mode 3 and 4, GBAS, VDES, TETRA uplink, DVB-RCS, DECT-2020, Wireless M-Bus, 802.15.4 sub-GHz.
- Faster receiving: Viterbi, a polyphase filter bank for wide streams, DVB-S, 802.11b, identify.
- Needs pysdrlib 0.11 or later. Docker images and compose files in `docker/`; each release's image is published to
  `ghcr.io/anonoei/rpps` and Docker Hub (`anonoei/rpps`).

### Breaking

#### Definitions
- Small shipped definitions of one kind are rows (`"variants"`) of one file in their folder (CRCs, sync words,
  recurrences, additive scramblers, pulses, RS and cyclic codes, link types, space-time designs). Names and contents are
  the same and `rp.load`, `rpps show` and `rpps new --from` take them as before, but they have no file of their own: a
  program that read `config/crc/crc32_ieee.json` asks for the definition instead.

#### Radios, sources and commands
- RPPS needs pysdrlib 0.11 (`>=0.11,<1`; a server too: its protocol is 9). A radio refuses a frequency or transmit rate
  it can't do (`err.InvalidValue`) instead of moving to the nearest, and transmitting through a server needs it started
  with `--allow-tx`.
- `--device` without `--cf` keeps the radio's own frequency instead of tuning to 0 Hz.
- `--device` takes pysdrlib's options (`--remote`, `--serial`, `--label`, `--init`, `--arg`, `host/`, `udpiq://`).
- `rp.source.Device` and `DeviceSink` open their radio when made; it closes by `close()` or when lost.
- `rp.source.Socket` is gone: `rp.source.Device("udpiq://:5004", sample_format=...)`.
- Format names are pysdrlib's: `ci8`, `ci16`, `ci32`, `cu8` (not `ci8t`, `ci16t`, `ci32t`, `cui8`).
- `--gain auto` (`rx_gain="auto"`) is now the least gain with about the best SNR. For the highest that doesn't clip,
  what `auto` was, use `auto-clip`.
- RX-888 sample scale changed (pysdrlib 0.9.1): redo level calibrations with `projects/reference/power.py`.
- projects/: `RPPS_RADIO`, `PYSDRLIB_REMOTE`, `RPPS_CHANNELS`, `RPPS_ANTENNA` are gone: `--radio`, pysdrlib's options,
  `PYSDRLIB_RADIO` or `PYSDRLIB_SERVERS`, and `--rx-channels 2`.

#### Library and config
- `rpps.analysis.spectrum.boxes` is `rpps.analysis.survey` (the box finder and survey are not a spectrum tool). The one
  spectrogram, which the burst inventory and `hopping.track` share, is `rpps.math.spectral.spectrogram` (still
  `rp.analysis.survey.spectrogram`); `rpps.math.mask` has `held_runs`, `runs_2d` and `clusters`, and
  `rpps.math.rolling.box_mean` is the one centred box mean (three copies are gone). `rp.analysis.noise_floor`,
  which nothing used, is gone.
- `rp.sync.equalize.symmetry` is `phase_moment`: it gives the moment the phase is read from, which is not the rotational
  symmetry (`rp.sync.acquire.symmetry`) for some APSK sets.
- One copy where there were two or three: `rpps.profile.branch.select_holds`, `rpps.profile.batch.alone` (search's
  `_piece`), `rpps.profile.changes` outside changes, `rpps.profile._check.hard_bits` (trace's `_hard`),
  `rpps.base.control.cut_short` (multilevel and coding frame starts), `rpps.code.serial.permutation` (turbo and
  duobinary interleavers), `rpps.link._flagged` (`decode_stream` of byte stuffing and HDLC), `rpps._config.load_given`
  (layers, layout, space-time loaders) and `--param` of the commands (`cli.common._param_arg`); `rp.viz.eye.I` and `Q`
  share one body.
- `rpps.math.fft.SHORTEST` is gone: `rpps.math.fft.kernel_takes(n)`.
- `out=` of `rpps.math.fft.fft`, `ifft` and `rfft` must be a writable C-order array (a strided one raises).
- `settings.receive.BANK_D`, `BANK_WIDTH`, `BANK_N` are gone: `SPACING`.
- `rp.profile.settings.runner.LOG`, `ANCHORS` and `KEYS` default to 8192 (were 65536, 65536, 16384): a receiver of
  many short frames holds far less on a long run.
- The root `Dockerfile` and its `gpu` and `nvidia` targets are gone: see `docker/`.
- Tags are a tree. `bluetooth` is `bluetooth-classic`, `dect` is `dect-classic`, `p25` is `p25-phase1` (`p25` now covers
  both phases). Gone: `3gpp-umts` (`umts`), `3gpp2` (`cdma2000`), `imbe` (`p25-phase1`), `tcp-ip` (`ppp`), `v.35`,
  `milstd188110`.

#### Survey
- The spectrum is read at a fixed bin width (`settings.capture.BIN_HZ`, or `bin_hz=`), so boxes don't depend on the
  sample rate. Things 12 kHz wide or less are lines, not boxes. `settings.capture.SAMPLES` is now a minimum.
- `survey(more=)` (`rpps survey --more`) defaults to 0.
- Boxes are read from the top down, with new `settings.read` thresholds; identify no longer runs `refit_boxes`,
  `carriers_in` or `split_at_rate`.

#### Profiles and headers
- `adsb/mode_s` defaults to `sps` 4 (give `sps=1` to transmit at 2 MS/s); its `delimit` and `agc` steps are gone.
- `ieee80211b/long` and `short` run at 22 MS/s, not 44.
- `header/ieee80211b_plcp`: the payload is the PSDU without its FCS, which is added and checked.
- `meteor/lrpt_oqpsk` has no `quadrature` parameter.
- `header/acars`: the text is the payload, not fields `t0` to `t221`.
- `header/uat_basic`, `uat_long`, `uat_uplink`: application data is the payload; `uat_uplink`'s header has fields.
- `header/gps_lnav_subframe`: payload is 190 bits. `gps/lnav` and `l1ca` set words 2 and 10's last parity bits to zero.
- `dmr/voice`: vocoder bits are the `voice` message's payload; the embedded LC is one BPTC (step `bptc`, not `rows`).
- `gsm/downlink`: a control block's 23 octets are the message's payload, not `l2`. `gsm/tch_fs` now extends it.

#### Transmit
- `dvbs/qpsk` (and profiles extending it) and `dvbt/native` take whole transport packets and run as a continuous
  transmitter (null-packet warm-up and drain). `atsc/8vsb` warms up and ends on a field of nulls.
- `ccsds/tc` and `tc_clear` transmit PLOP-2.
- `fields` no header takes, or a `"tx"` field too large for its bits, is now an error.
- Branch steps describe the whole frame: a branch's `"tx"` `"fill"` is the step's `"known"`, and branches only sent are
  named by `"transmit_only"`.

### Added

#### Radios and sources
- `--device a,b/` (or `--device DRIVER --remote a --remote b`) picks the radio nearest the frequency and rate among
  those servers' (the `rpps serve` page does this when several are named and Device is left empty).
- `projects/reference/frequency.py --save FILE` and `power.py floor|tone --save FILE` write what they measured into a
  pysdrlib frontends file; `polarization.py --record` names its recordings `PREFIX-H.sigmf` (pysdrlib's names), not
  `PREFIX.H.sigmf`.
- `rpps reply --delay SECONDS` sends the reply at a time (pysdrlib timed transmit); `DeviceSink(bursts=True).write(x,
  at=)` sends one burst at a time. `rpps monitor --device` writes the radio's `status()` (tuning, lock, temperature)
  into `status.jsonl` when it changes.
- `notch=` (`--notch`), `lo_offset=` (`--lo-offset`), and gain modes `track`, `track-clip`, `agc` on `rp.source.Device`.
- `rp.source.Device.record`, `rp.source.Latest`, `rp.source.Blocks.close`, `rp.source.read_bits`.
- `rpps rx` reads a file of symbols or bits (`--as`, `--format`) for a profile that starts after demodulation.
- A radio's own reports (pysdrlib's `Device.on_event`) reach `rp.events` as `stalled`, `unlocked`, `relocked` and
  `reconnected` `StreamEvent`s, placed at the sample they happened; `rpps monitor` says them. `stream.unlocked` keeps
  where a reference or oscillator was unlocked; a recording (`Device.record`, `Sink`) annotates it (`unlocked`,
  `locked`), and `dropped` events say where the lost samples began.
- `rp.source.DeviceSink` says a transmitting radio's `underrun` (silence sent for want of samples) and `stalled` events.

#### Monitor
- `rpps monitor --keep` (each signal's samples) and `--spectrum` (the stream's spectrum as it goes).
- `rpps monitor --band LOW HIGH` (`Monitor(band=(low, high))`) keeps the signals centred between two frequencies.
  `status.jsonl` has a `clock` line every `settings.monitor.CLOCK` seconds of the stream, so the page's clock moves when
  nothing else changed.
- `requires` `channels` and `rp.profile.channels(cf, Fs)`: known carriers are tried directly (BLE, ADS-B, AIS).
- `rpps monitor` writes an `end` line in `status.jsonl` when it ends.

#### `rpps serve` (experimental; new package `rpps.ui`, extra `rpps[ui]`)
- `rpps serve <folder>`: a monitor's signals on a frequency-time map, a table, messages and a live spectrum.
- `rpps serve <file>`: the workbench. See each layer, search it, apply and reorder steps, save the chain as a profile.
- Workbench: streams and recordings as sources, boxes drawn or surveyed and cut out, preview, undo, packet analysis.
- Runs and stops `rpps monitor`, and opens a signal it found. The page's address keeps its view and settings.
- A **Bursts** tab: systems, channels and time plans, with **Demodulate** to put a system's steps in the chain.
- By hand, as URH does: a **slicer** view reads a demodulated signal as bits (threshold, bit length and first instant
  estimated, then yours, with a draggable threshold), spans dragged on a trace are muted, deleted or all that is kept,
  and a **table** view shows bits, hex and text side by side, compares every row with one, and names fields on them.
  Each is a step of the chain, so it is saved with the profile. **Suggest fields** names a table's fields from what
  changes between its rows (counters, ids, lengths, flags, the CRC or checksum); named fields show their values per row.
  **Is it a check?** tries the CRCs and sums on picked bits. Slicing complex samples adds the demodulator first (or
  reads DPSK as each symbol against the one before). Erased spans follow their material when the part looked at moves.
- `rpps serve --install-service [--user] [--memory-max SIZE]` installs it as a systemd service, and `--config FILE`
  takes its options from a TOML file, as pysdrlib's server does (`rpps.cli.service`).
- A **Generator** tab composes a message for a profile's transmitter (header fields, a sweep or random frames, repeated)
  into a recording to open in the workbench. It transmits only if `rpps serve --allow-tx` (on its own address) says so.
- The stream form has a **Server** field above **Device**: with a server named and Device left empty, the server chooses
  the radio nearest the frequency and sample rate (`HOST/`). The list of radios follows those plugged in and out.
- The Monitor and the Workbench share one **Source** card (File, Stream, Recording), so what is set in one view is set
  in the other. A live run's clock in the page reads the stream's time.
- `rpps serve` logs as it goes (`--log LEVEL`, `--log-file FILE`).
- Downloads. Packets (pcapng) and messages of a run or of one signal, a signal's samples, `signals.json`;
  in the workbench a layer's bits, messages, packets or samples (or those selected), the profile, a recording.
- A span selected in one view (samples, bits, a message) is shown where it is in every layer
  (`rp.analysis.chain.Chain.trace`, `trace_message`).
- Zoom and pan on spectra and waterfalls, a readout under the pointer, time cursors on traces that give a symbol rate,
  filtering and pausing of messages, keyboard use of the signal table and step list, a narrow-window layout.
- No password: it listens on this machine only.

#### Analysis
- `tools/bench_boxes.py`: the survey's boxes on scenes with known bands. `--set read.NAME=value` shows what a setting
  would do.
- `tools/bench_work.py`: counts the library's work and memory exactly, so repeated work shows on a busy machine.
- `rpps bursts` and `rp.analysis.burst` (`find`, `BurstFinder`, `Inventory`, `group`, `trial`, `keyed`): every burst of
  a capture, grouped into systems and identified. `rpps identify` uses it where no profile verifies.
- `analysis.burst.Trial.cut_steps`, `Group.records`, `Group.index`; `analysis.spectrum.hopping.spacing`.
- `analysis.chain.Chain` (the workbench from a script) and `analysis.Region` (a band and time of a capture); its `erase`
  (spans muted or deleted, as a step) and `label` (fields of frames named, read by a header made of them).
- `analysis.modulation.slicer`: a demodulated signal read as bits by hand (`slice`, `threshold`, `eye`, `edges`,
  `trace`, `index`) and the steps that give the same bits (`steps`). `framing.messages.suggest`, `check_at` and
  `Chain.suggest`, `check`: the fields of frames as `label` takes them, and whether bits are a check.
- `rp.analysis.survey(band=)` (`rpps survey --band`) looks inside one band. `Survey.lines` keeps tones and spurs.
- `SignalID.symbol_steps()` and `SignalID.systems`; `rp.sync.find_symbol` (LTE and NR cell search).
- `framing.checksum.search`, `framing.messages.read` and `cut`, `Messages.header` (`rpps bursts --messages`).
- Umbrella tags (`wifi`, `dvb`, `cellular`, `aviation` and more) to list by or narrow a blind search.

#### Profiles
- `gps/l1c` and the L1CP/L1CD ranging codes take PRN 64 to 210 (IS-GPS-800J table 6.3-1), each checked against the
  table's first and last 24 chips.
- Steps `signal level` (a level taken away, a gain) and `signal erase` (spans muted or deleted); `sync timing` method
  `fixed` takes a `sps` that is not whole (it reads between the samples) and an `offset` that is not.
- Aviation and maritime: `dme/pair`, `dme/x`, `dme/y_reply`, `dme/y_interrogation`, `vdl3/burst`, `vdl4/gfsk`,
  `gbas/vdb`, `vdes/ter`, `vdes/ter_11`, `vdes/ter_14`, `vdes/ter_17`, `link16/pulse`.
- Land mobile and short range: `tetra/uplink`, `tetra/uplink_f`, `tetra/uplink_hd`, `wmbus/t1`, `wmbus/c1_a`,
  `wmbus/c1_b`, `ieee80211b/short`, `dect2020/type1`, `dect2020/type2` (the last two receive only).
- 802.15.4 sub-GHz: `ieee802154/oqpsk_915`, `ieee802154/oqpsk_868`, `ieee802154/bpsk_915`, `ieee802154/bpsk_868`, and
  their `ieee802154/frames_oqpsk_915`, `ieee802154/frames_oqpsk_868`, `ieee802154/frames_bpsk_915`,
  `ieee802154/frames_bpsk_868`.
- Satellite: `dvbrcs/return`, `dvbrcs/csc`.
- **Not validated** against real signals: `link16/pulse` (structure assumed), `vdl3`, `vdl4`, TETRA uplink, DVB-RCS,
  DECT-2020, VDES.
- `config/system`: Link 16, DME, VDL, GBAS, VDES and more entries.
- `template/ook_burst` (`rpps new --template ook_burst`).

#### Transmit
- `ieee80211a/ofdm`, `ieee80211n/ht_mixed` and `ht40_mixed` (one stream).
- `gsm/downlink` (a whole broadcast carrier) and `gsm/tch_fs`.
- `dmr/voice`, `dpmr/fdma`, `dstar/dv`, `m17/rf`, `nxdn/traffic`, `ysf/dn`, `pocsag/paging`, `acars/vhf`.
- `gps/l1ca`, `l2c`, `l5`, `cnav2`; `uat/adsb` and `uplink`; `cdma2000/sync`; `ccsds/tc_pm`.
- Space packets and sections: `ccsds/tm_packets`, `aos_packets`, GOES, Meteor, `dvbs2/si`, `dvbs/si`, `dvbs2/mpe`,
  `ule`.
- `rpps tx --sweep` / `--fuzz` (`rp.profile.fuzz`) and `rpps reply` (`rp.profile.Responder`).
- `rpps check --air` (with `--snr`, `--offset`, `--drift`, `--delay`, `--clock`).

#### Profile and operator features
- `sync timing` method `preamble`; `sync puncture` `rails`; `sync cancel_tones`; `sync frame` `pilot`; `code line`
  `check` and the `prefix` code; `symbol turn` and `symbol dft`; `signal subcarrier` and `signal shift` `phase`.
- `link header` `blocks`, `until` payloads, `pad_to`, `trailer`; `link reassemble`, `packets`, `delimited` and `frame`
  transmit; `code take` `start`, `code marker` `tail`, `code surround`, block-code `frame` and `fill`.
- `wave shape` `filter`, `tx_pulse`, `held`; `wave cpm` `laurent`; pulses `rect/sample`, `inverse_sinc`.
- Branch transmitters: plans and `counters`, `unit`, `points`, `keyed`, `combine`, `fields` and `frame`; bursts.
- OFDM maps: `covers`, `scale`, `copy`. FEC `codebook`; checksum `lfsr`; scrambler `clear`; words `solve`.
- `"receive_only"`, `"idle"` and `"loopback"` on profiles; `squelch` methods (`rp.sync.NoiseSquelch`).

#### Codes, sequences and links
- Shift registers (`rpps.sequence.lfsr`) run a block at a time: `scramble`, `descramble` and `get_bits`, for all three
  register forms, and many registers at once (a register of shape `(rows, length)`). Scrambling copies and steps less.
- Codes: UMTS turbo (`block/turbo/umts`, prime-matrix interleaver; not checked against another implementation), CCSDS C2
  LDPC (`block/ldpc/ccsds_c2`, all 28 rows of annex C), ATSC 3.0 LDPC tables (24 codes, `atsc3`), 4B5B and 8b/10b data
  characters (an fsm trellis with more than 255 branches into a state decodes in Python).
- NR polar parity-check bits (`pc`, `pcwm`: numpy list decoder only), limited-buffer rate matching (`lbrm`, `blocks`)
  and `lifted_ldpc.harq` for redundancy versions; permutation kinds `triangular` and `s_random`.
- `rp.link.Trailer`: ISSY and DNP after each packet and null packets deleted (EN 302 307-1 annex D).
- Sequence words `dvbs_sync`, `dvbs2_sof`, `ieee80211b_sfd`, `ieee80211b_short_sfd`; align `pattern`, headers'
  `preamble` and physical headers' `known` take `{"sequence": name}`.
- `BlockLS` `sps`/step key: half-symbol taps; `Squelch(relative=True)` (thresholds under the signal's peak, a centred
  window) used first in `dmr/voice`; `pattern/gps_l1cp` (TMBOC through a segment's time-multiplexed `subcarrier`).
- DECT: `recurrence/dect_scramble`, `crc/crc4_dect_x` and 2-level B-field headers `dect_b_full`, `dect_b_half`,
  `dect_b_long640`, `dect_b_long672`, `dect_b_double`; header `fcs` takes `select` (payload bits covered) and `sent`
  (over the whitened payload).
- Z-Wave multicast MPDUs (offset, mask bytes, node mask) in `zwave/r2` and `r3`.
- Expression function `prn16(x, key, rounds)`: BLE channel selection #2 as a plan hop (checked against the core spec's
  sample data).
- DAB packet mode: `header/link/dab_packet`, `dab_fec_packet` and `block/chain/dab_fec` (the RS (204,188) FEC frame).
- **Not validated** against real signals: all of the above (written out from the standards' text and tables, and for BLE
  channel selection the core spec's sample data).
- Docs site: a Reference section (command line and environment variables generated from the code, definition keys,
  profile steps). The Profiles and Definitions guides are split: framing and signalling, resources, config directories
  and GNU Radio have pages of their own. A Transmitting guide sits beside Receiving, and one for the
  command line under "Running it".

#### Library
- The WebGPU backend transforms rows (`fft_rows`), and large FFT batches of the internal batcher use it.
- Operators take many streams at once on the host (`rpps.base.rows`): every stage a row at a time, `FIR` and the
  constellations' demapper, `FMDemod`, `Differential` and `Preamble`'s search all rows together. With a GPU
  (`Chain(..., gpu=)`) the rows stay on it from one operator to the next (`FMDemod` and `Differential` among them).
  With a burst detector among the operators, the bursts of all the streams are the rows of what follows it: searched
  together, then up to the GPU once.
- `rp.parallel.Channels` takes every profile: the steps before any header, branch or burst run on the GPU where they can
  (DVB-S2's matched filter, timing and carrier: the inversion search, which only conjugates, waits for the carrier step;
  `AMDemod(alpha=None)` and `Stagger` have GPU forms), each channel's own receiver runs the rest, and frame positions
  are brought back to samples. `rx()` / `tx()` may be called from several threads at once.
- With `RPPS_GPU=wgpu` the GPU's kernels are compiled in the background as soon as it is opened, none at first use.
- `rp.parallel.Channels` with a GPU decodes the channels' LDPC words (codewords of 8192 bits or more, min-sum) as
  one batch there.
- Ordered statistics decoding searches order 3 of large codes (`osd`, k of about 116 or more) on a GPU: 4 to 20 times
  faster from (384, 192) up, the same word chosen but for near-ties. Channels' words are searched together.
- Every code takes words in batches: `encode_batch` and `decode_batch(words, soft, status)`, a row at a time unless
  the code has a way to do them together. Rows of several words work for segmented and laid-out codes.
- `sync.SpreadSync(lock=[...])` aligns each frame on its own offset and carrier, and `sync.phase.StaggeredCarrier`
  (`carrier: staggered`) takes a half-sine offset QPSK's carrier off before its rails are realigned. `ieee802154/frames`
  uses both (tested on synthetic signals).
- `ieee802154_phr` checks the FCS (`fcs_failed`): a call's data is the PSDU without it.
- `framing.payload.signatures` also finds AX.25 frames, MPEG-2 sections and Ethernet frames, and `waveform.classify`
  reads linear chirps (`Waveform.chirps`, kind `chirps`); tested on synthetic signals.
- Identify tries the shipped profiles on a signal the survey reports as holding others.
- A profile with a burst step takes `rx(parallel=...)`: each burst on a worker, with the serial runner's output.
- `rp.parallel.Channels` runs `ccsds/tm_rs` wholly on a GPU and `ccsds/aos` up to its header.
- GPU: `gpu.profile()` counts submissions, waits and the time in each shader; `tools/bench_wgpu.py` and
  `tools/bench_parallel.py` print it with `--profile`.
- `rp.signal.PFBank`, `rp.signal.filters.CorrelationBank`, `rpps.math.fft.rfft` and `fast_length`.
- `rp.profile.packets(messages)`: decoded messages (or `messages.jsonl` lines) as capture packets; `Message.from_dict`.

#### Project
- An icon and wordmark (the letters RPPS as four pulse-shaped symbols): the documentation site, the README and
  `rpps serve`'s tab and toolbar.
- A new description of what RPPS is for, on PyPI, the documentation site and the README.
- This changelog is on the documentation site.
- `RPPS_SKIP_NATIVE=1` installs without building the C++ kernels.

### Changed

- `projects/common/gain_search.py`, `lte_scan` and `voice_scan` pick a band's gain with pysdrlib's
  `find_gain(signal=, empty=)`, in place of their own search.
- `projects/spectrum/sweep_monitor.py` leaves each tile's gain to pysdrlib's `sweep(gain="auto-clip")` and reads its
  dwell through `sweep(reduce=)`, in place of its own gain ladder.

#### Radios
- A radio without a clock of its own (all but a USRP) dates its blocks by the computer's clock (`time.time()`), not
  `time.monotonic()`: `meta.time_of`, a message's `time`, and what `write(at=)` takes.
- A gain search looks long enough to see bursts. `rpps serve` starts on `auto`.
- Overload is reported even where the samples can't show it, and a rate likely to lose samples is warned of.

#### Monitor and survey
- One id a signal for the run; clicks, noise bursts, sidelobes and split boxes are left out or joined.
- Identify is faster and wastes less: unnamed signals aren't retried without a stronger look.
- The monitor identifies and tries demods from at most `settings.monitor.IDENTIFY_SAMPLES` (the newest) of a wide
  signal's channel: on a very wide stream it ran out of memory.
- Identify reads the heads of unknown linear bursts, not every burst whole, and the 802.15.4 carrier estimator no longer
  slows with the block's length.
- Bursts no shipped profile names are described: the sync word they share or repeat, and their time plan.
- A receiver is removed only while it keeps losing samples, and the monitor stops within a second (also on SIGTERM).
- `requires` `band` keeps profiles off carriers outside their bands (`rp.profile.settings.catalogue.BANDS`).
- The survey finds more weak, wide, bursty and flush carriers, and reads 2**19 samples by default.

#### Speed
- Identify's OFDM test computes only the bins of the symbol-rate line it reads (`math.fft.zoom`, a chirp-z).
- `np.asarray(block)` gives a block's array at once (numpy read it one item at a time); like `block.data`, it is not a
  copy.
- A file's monitor cuts, in the same pass, the channels of signals it will ask identify about later.
- MPower's carrier acquisition has a C++ kernel.
- Identify holds less memory: a long filtered or FM-demodulated block is worked in pieces, and channels and inverted
  copies are held only while they are used.
- GPU chains (`rp.parallel.Channels`) are up to twice as fast, with about a third less host CPU a block.
- Identify is faster on bursty captures: variants that can't find a sync word are skipped, and replica search and
  product codes no longer repeat work.
- Burst and `try`-step receivers copy less (Bluetooth BR's `check --loopback` is about 5x faster).
- Viterbi about 5x; a polyphase bank replaces `FFTBank` in `rp.profile.Receiver` for wide streams.
- DVB-S (now `timing: mat`), 802.11b, BPSK/QPSK demapping, alignment search and FFTs are faster.
- Many-frame profiles (`adsb/mode_s`, `dme`, `acars/vhf`, `p25/tsdu`) and burst branch profiles are faster.
- A pattern search over a large grid holds a block of frequencies at a time: LoRa SF12's explicit-header search takes
  1 GB (it took 5), and more time.
- Branch profiles whose first steps hand many frames to their branches at once are faster: an LTE downlink capture
  is received in half the time (it is still slower than real time).
- Identify and survey are several times faster in places (CRC search, `FrameSync`, DVB-S2, symbol rates).
- Identify is about 10% faster with the same answers: frame markers of any length are searched by the kernel, and
  carrier acquisition and autocorrelation do less per transform.
- A transmitter can give its output a block at a time (`Runner.blocks(data, limit=)`), so long loopbacks take far less
  memory (GPS L5: 0.7 GB, was 5.7). `rp.sync.Pilot.add(inplace=True)` adds a pilot without a copy.
- GPS and CDMA code tracking (`PatternTrack`) is about 4x faster, and `PatternSearch` needs less memory.
- `rpps.math.fft` calls `pysdrlib.fft` (more lengths), with its threads bounded at `RPPS_THREADS` and its vector level
  at `RPPS_SIMD`; pysdrlib is now needed to build.

#### Receivers and profiles
- `ieee80211b` checks the PSDU's CRC-32: only frames that pass are given out. The monitor tries Wi-Fi's channels.
- `ais/vhf` and `vdl4/gfsk` transmit their training sequence; DVB-SH starts its interleaver as a running transmitter.
- `identify` reads signals under a strong tone, names NR from a fragment, and checks CRCs in continuous frames.
- `identify.signals` finds weak unique words and joins LTE's reference-signal boxes into the carrier.

### Fixed

- A spectral peak or prefix fitted where the three points have no maximum is left on its bin, where the CPM, carrier
  separation, waveform and spreading analyses moved it the wrong way.
- `analysis.framing`'s occupied bandwidth and centroid leave a channelizer's empty stopband out of the noise floor.
- A radio that can't be opened (none there, busy, a server of another pysdrlib version) is said in a line, not a
  traceback.
- With the shipped definitions left out (`use_shipped(False)`), the blind tools no longer stop on a table, a pulse or a
  definition that is not there: they try what you have. A `$RPPS_CONFIG` folder that does not exist is warned of.
- Worker processes (the monitor, `rp.profile.Receiver`, a pipeline, a process executor) search as the process that
  started them does: `use_shipped`, `select_paths` and `select_tags` set in code reach them.
- A matched filter step that says its `sps` works on samples that carry none (bursts cut with no symbol rate), so
  **Search all** goes on after **Demodulate**.

#### Survey
- A weak FSK signal's tones are one box, not several (`join.join_tones`).

#### Blind analysis
- `rp.sync.detect` names 32QAM from 5.5 dB again, not 15, and no longer finds false carrier drift on dense QAM.

#### Profiles
- A profile step key given as null leaves the operator's default, as the step reference says (some passed it on).
- A step that fails says every mistake of it at once: what each wrong value's key is for, the keys it does not take with
  the one meant and the ones it takes. A param with a setting that is not one (`deafult`) is warned about, with the one
  meant.
- `rpps schema` rejected `atsc/8vsb` (a `sync timing` `word` as a list): a key that the methods of one step kind take as
  different types now takes them all.
- `nxdn/traffic` at 4800 symbols a second (9600 bit/s) sent and read a deviation of 700 Hz between symbols instead of
  the standard's 1600 Hz (TS 1-A table 3.3-1); the test signal had it wrong the same way.
- A profile of bits with no frame (`ieee802154/bpsk_868`, `bpsk_915`) says `"loopback": {"unframed": true}`, so
  `rpps check --loopback` doesn't fail it for data that comes back misaligned.

#### Monitor and long runs
- Ran out of memory within minutes on a wide live band.
- Kept threads, queues and pcap files of ended receivers; `status.jsonl` grew by gigabytes a day.
- A wide signal's receiver could fall 40 s behind in gigabytes of shared memory.
- Stopped on `OutOfMemory`, or with a traceback while starting, or called a working receiver stalled.

#### Receiving
- A receiver that starts before its signal (a monitor's of a signal that comes and goes) receives it: `timing: mat`
  starts again where the signal is far clearer than what it locked to (noise gave a clock rate it could not leave),
  and `sync.Puncture` checks its choice as the stream goes and searches anew after a slip.
- `rpps check --loopback` reported ok a profile that got back none of its data, or whose loopback raised.
- `ieee80211a/ofdm` and `ieee80211n/ht40_mixed` read little or nothing from a signal a thousand times weaker than the
  transmitter's: the demapper's noise floor was of the channel's gain, not of unit symbols.
- `adsb/mode_s` read nothing half a sample off its 2 MS/s grid.
- `ieee80211b` read almost nothing of real packets (carrier, timing, CCK alignment).
- `meteor/lrpt_oqpsk` failed depending on where the signal started or on its data.
- A parallel runner's output started at position 0 when the stream began later (a seek); it starts where the serial
  runner's does.
- `vdes/ter_*` and the Bluetooth BR profiles read nothing or little with noise on the signal.
- `dmr/voice` after quiet; `lora/*` frames read early at high SNR; `acars/vhf` through `rp.profile.Decoder`.
- HE-SIG-A and U-SIG's CRC-4 had the wrong polynomial.
- Frames lost at the start or end of a stream or after quiet (`Matched`, timing, `sync align`, `FrameSync`, `MPower`,
  `CPMSync`, `CPMDemod`, `PilotAlign`, burst gating, the FM voice profiles).
- A frame dropped when its header and an undecodable payload arrived together; `code marker` positions drifting.
- `gps/cnav*` and `sigfox/uplink` carrier tracking; `sync.SpreadSync` never locking on short codes.

#### Transmitting
- `rp.source.DeviceSink` could cut off the end of a transmission.
- Lost or cut data: bytes given to framing profiles (`dvbs2/normal`), block codes across frames, plan frames' last
  blocks, link headers on empty blocks, padded payloads.
- `rpps check` on `gps/l2c` and `l5` asked for 126 GiB; `--air` lost the start of long transmissions.

#### Analysis, survey and commands
- The blind CRC and checksum searches counted copies of one frame as separate evidence, so a beacon's repeated packet
  could pass as carrying a check it does not have.
- `rpps build` kept stale C++ kernels when only pysdrlib's headers had changed.
- Survey: repeated short bursts split into boxes, wrong burst SNR, the floor following wide carriers, long reads
  merging the band.
- `identify` results depending on `jobs`; missed scramblers, constant words and frame lengths.
- `rpps identify --out` on SigMF stems; `rpps trace` assuming 1 sample a symbol.
- `rpps trace` reads a capture as `rpps rx` does: `--fs 2.4M`, every sample format and SigMF recordings (it took
  cf32, ci16 or f32, and a rate in plain Hz).
- `BlockLS` blind with dense APSK sets turned its taps by a phase read from noise.
- A chain layer a step left empty says so (timing recovery with no symbol-rate line gave no symbols in silence).
- The PSD of a silent block is -300 dB, not -inf.
- `--tun NAME:ieee802_15_4_nofcs` on a kernel patched for CVE-2026-143197, which refuses it, says so (it was a bare
  "Invalid argument").
- `rp.source.Pcap` (`rpps tx --from-pcap`) ends at the last whole packet of a capture cut short, and raises ValueError
  on a damaged one (both were `struct.error`, `TypeError` or `IndexError`).
- `rp.sync.CPSync` crashed (a broadcast ValueError) when its timing moved a sample earlier between two blocks, as a
  fast transmitter clock makes it.
- `projects/reference/polarization.py` failed to measure (it imported a function that had moved).
- `rp.viz.plots.freq.psd_minmax` without a `cache` carried one call's lowest and highest levels into the next.
- `python -m rpps build` on Windows; TypeErrors from steps with no `sps` and from `Profile.rx` with no steps.
- `rpps info` no longer says a fresh kernel build is stale (it left out pysdrlib's headers when it compared).

## 0.10.1 (2026-12-07)

### Breaking
- `sequence/word/ieee802154g_fsk_start` is gone: `ieee802154g/fsk` builds the frame start from its `sfd` parameter.
- `cyclic/lora_ldro` and `interleave/block/lora_ldro` are `cyclic/lora` and `interleave/block/lora` with `reduced`, `sf` and
  (the interleaver) `cr` arguments: `{"args": {"sf": 7, "reduced": 1}}` is the old pair.

### Added
- `gps/l1c` and `gps/cnav2`: GPS L1C civil navigation (CNAV-2) from samples or prompts: the data component's BOC(1,1) code followed (`pattern/gps_l1cd`),
  the 1800-symbol frame found by its own code and read as the standard's chain (`concat/gps_l1c_frame`: TOI as BCH (51, 8) `linear/gps_l1c_toi`, the LDPC
  subframes `ldpc/gps_l1c_sf2`, `gps_l1c_sf3`, the 38 x 46 block interleaver as the block's layout), then TOI, subframe 2 and subframe 3
  (`header/gps_l1c_toi`, `gps_l1c_sf2`, `gps_l1c_sf3`, CRC-24Q). The ranging codes `weil/gps_l1cp`, `gps_l1cd` (PRN 1 to 63) and the overlay
  `recurrence/gps_l1co` (PRN 1 to 210) are tested against IS-GPS-800J's first and last chips.
- Sequences: the `weil` type (a Legendre sequence of a prime length added to a shifted copy, an expansion inserted: `rp.sequence.code.weil`);
  a pattern segment's `subcarrier` (a square wave of c cycles a chip on a spread code: BOC).
- Align checks: `{"block": name, "errors": n}`, a codeword of a block code (its decoder converges with at most n bits changed): a frame found by the code
  that spans it.
- Bluetooth BR: `btbr/dv` (data and voice packets) and AUX1 in `btbr/acl`; `btbr/edr` takes `packet: ev` (2-EV3 to 3-EV5) and a clock not given.
- Link headers: `payload_valid` (an expression over the header's and the payload's fields: a frame it fails is failed) and an FCS's
  `skip` (payload bits the check leaves out).
- `btbr/edr`: Bluetooth EDR ACL payloads (pi/4-DQPSK and 8DPSK after the GFSK header) from the synchronization sequence; `rrc/0p40`,
  the 8PSK `bluetooth` map and the `bt_edr_acl` payload header.
- `rpps.math.aes`: AES, CTR, CMAC and CCM for a key the caller supplies (the base of BLE, 802.15.4, CCMP and LoRaWAN security),
  tested against the FIPS 197, RFC 4493 and RFC 3610 vectors.
- `ieee802154g/fsk_coded`: IEEE 802.15.4g MR-FSK with its FEC (RSC and NRNSC, `conv/ieee802154g_rsc`, `ieee802154g_nrnsc`, the
  interleaver `interleave/block/ieee802154g_fec`, the coded SFDs); `ieee802154g/fsk` takes `sfd` (both uncoded sets).
- Convolutional codes: `feedback` (a recursive systematic code: the number of the generator that is the input itself) and
  `pad` (after the tail, the first bits of a pattern that make the frame's input a multiple of N).
- Block codes (LDPC included): `"shorten"` and `"puncture"` take `{"head": n}` or `{"tail": n}`, the first or the last n message
  bits (shorten) or codeword bits (puncture).
- `sigfox/uplink` reads the replicas (the second and third transmissions: the frame after its type through the rate-one codes X^2 + 1 and X^2 + X + 1, `conv/sigfox_replica_N`); a convolutional code's `lead` (bits sent as they are before it starts).
- `template/psk_burst` and `template/ofdm_burst` (`rpps new --template psk_burst`, `ofdm_burst`): a working QPSK burst profile and an OFDM burst profile (with its resource map `ofdm/template/ofdm_burst`) to change step by step.
- `btbr/ev`: Bluetooth BR extended synchronous packets EV3, EV4 (2/3 FEC) and EV5, the length found by the CRC; header `bt_br_ev`. `rpps trace --set/--sweep` name a step by its kind (`burst.factor`) where it has no id.
- `btbr/sco`: Bluetooth BR voice packets HV1 (1/3 FEC), HV2 (2/3 FEC) and HV3 (`bytes` 10, 20, 30); header `bt_br_hv`, code `concat/bt_br_hv1`.
- `btbr/fhs`: Bluetooth BR FHS packets (the sender's address, class of device and clock), rate 2/3 FEC, whitened, CRC-16; header `bt_br_fhs`.
- `rpps trace --set STEP.KEY=VALUE` (a step key for one run, the profile untouched), `--sweep NAME=A,B,C` (one run per value of a param or step key) and `--messages N` (the first messages' fields); `tools/capture.py` (a test transmitter's samples to a file) and `tools/spec_table.py` (a table out of a standard's .docx).
- Bluetooth BR multi-slot and FEC packets: `btbr/acl` (it replaces `btbr/dh1`, which is its `packet=dh1`), `header/link/bt_br_acl_long`, `fec/block/concat/bt_br_dm`, `fec/block/hamming/bt_15_10` (the (15,10) shortened Hamming code); a `concat` coded part takes `"fill"`, zero tail bits that complete its last word. The test builder `support.bluetooth.acl` writes the packets from the standard's text, the FEC by its LFSR.
- NR blind C-RNTI: `block/polar/nr_dci` (`polar_rm`) takes `free` (the best path is the word, its CRC's mask comes out as 16 more bits), a link header takes `valid` (an expression over its fields) and `with`; `header/link/nr_dci_1_0_c_any` and `nr/downlink` param `blind` use them.
- A DCI to an RNTI nobody gave: a link header's `fcs` takes `"free": "rnti"` (the mask is read from the CRC as that field) with `"valid"` (an expression over the fields, and `"with"` numbers) saying when the frame counts; `header/link/lte_dci_1a_any` and `lte/downlink` param `blind` use them, the PDSCH's CRC confirming each RNTI.
- `rpps trace` runs a profile's branches step by step (`pdsch/order_d`; `--until` takes that or a unique id), and says how many messages a step that gives no bits (a header) gave.
- NR user data: `nr/downlink` takes `rnti`, a C-RNTI, TC-RNTI or RA-RNTI to follow as well as the system information: its DCI 1_0 in CORESET 0 (`header/link/nr_dci_1_0_c`, any slot) and the PDSCH it schedules in QPSK, 16QAM or 64QAM by MCS table 1, over one or several code blocks. 64QAM maps by 3GPP's labelling (an ambiguous mapping name had stopped it).
- LTE user data: `lte/downlink` takes `rnti`, a C-RNTI to follow as well as the system information: its DCI 1A (common search space) and the PDSCH it allocates, in QPSK, 16QAM or 64QAM by the MCS, of the size 36.213's full transport block table gives (`config/table/lte/tbs` now holds N_PRB 1-110) over one or several code blocks. A resource map's `frame_order` step takes `say`, names of the map's params published with each frame (`lte/pdsch`'s `qm`); expressions have `row(table, key)`.
- Guides for writing a profile: `docs/guide/profiles.md` gains "Where a profile loses the signal" (`rpps trace`) and "From a standard to a profile" (templates, sample data, `derive`, `try` hypotheses, `tools/register.py`); `docs/guide/definitions.md` names `--template`, `concat` `times` and `register.py`.
- More for writing a profile: `rpps trace --expect BITS` matches a step's output against a standard's sample bits and names a shift, an inversion
    or a bit order that is wrong; `rpps new profile/<family>/<mode> --template gfsk_burst` starts from a working GFSK packet profile
    (`template/gfsk_burst`, `header/link/template_pdu`); a `try` step's `"each"` takes `{"range": [first, end, step]}` and `"calc"` works out more values
    for each hypothesis; `rpps check --loopback` says it shows a profile agrees with itself; `tools/register.py` says when a profile's tests have no
    transmitter of their own. Test helpers: `radio_tx.psk`, `linear`, `spread`, `ofdm`, `impair`.
- `btbr/acl`: Bluetooth BR ACL packets, `packet` DH1, DM1, DH3, DM3, DH5 or DM5 (DM: the rate 2/3 FEC; DH3/5 and DM3/5: the 2-byte payload header, 10-bit length); a packet of another TYPE is not read. Of one slot with an unprotected payload (DH1): the access code and header as `btbr/header`, then the payload
    header, data (0 to 27 bytes, each length tried) and the CRC-16 over them, whitened with the master clock's CLK6-1 as one run, from the clock
    and the UAP; checked against the standard's sample packet, HEC and CRC, with a transmitter written from the text. New: `crc/crc16_bt`,
    `header/link/bt_br_dh1`, `fec/block/concat/bt_br_acl`. `concat` parts take `"times"`; a link header's `crc` takes `{"crc": ..., "args": ...}`
    as `fcs` does; `code try` takes `"partial"`: a stream's last frame, shorter than `frame`, is read when the stream ends (packets of any length).
- Tools for writing a profile: `python -m rpps trace <profile> [capture] [--loopback] [--until STEP]` (`rp.profile.trace`) runs a profile up to
    each step and says how much each gave, and where nothing came out; `rpps fmt` takes one file; `tools/register.py` lists what a new profile still
    needs (tags, CHANGELOG, roadmap, test) and `--fix` formats and writes the docs; `tools/gen_docs.py` writes the nav's lists when a family is new;
    a `code try` step transmits by its first hypothesis (`"tx"` picks another), so a profile with unknown parameters tried on receive loops back;
    the log says when hypotheses of one `all` read share a place and kind (one message each is kept). Test helpers: `radio_tx.lsb`, `whitener`,
    `gfsk`; `rpps.profile._check.send` is `send`. The guide "A standard, start to finish" is in docs/contributing.md.
- `btbr/header`: Bluetooth BR (classic, 1 Mb/s) access code and packet header: GFSK (index 0.32); the sync word is worked out from the piconet's
    LAP (the (64,30) block code and PN overlay, checked against the standard's sample access codes), found among the bits, then the header's
    three-fold repetition, whitening (CLK6-1, or all 64 tried: a header checks under the clock and its complement, both come out as messages
    `clk0` to `clk63`), LT_ADDR, TYPE, FLOW, ARQN, SEQN and the HEC from the UAP. Receive only, headers only (no payloads); synthetic tests from
    the standard (HEC, whitening and access code vectors). New: `crc/crc8_bt_hec`, `sequence/bt_whiten`, `scramble/additive/bt_whiten`,
    `header/link/bt_br_header`. Expressions gain `gf2mod(x, g)` (a polynomial's remainder over GF(2)) and `bitrev(x, n)`. A `try` hypothesis may
    name its message `kind`, so that several hypotheses reading one place each give a message.
- `rpps identify` on bursts looks for a CRC in their bits (every bit map, differential too) and a replica between two, and names the profiles whose header
    checks that CRC; an OFDM waveform whose system the catalogue gives a profile names it.
- `analysis.framing.replica.search`: one burst's bits as another's through a short filter over GF(2) (a repeat as sent, a copy through taps, a ratio of
    two filters for a copy of a copy), with where the relation starts and its chance: finds the replica coding of repeated transmissions blind.
- Systems for the identifier: `wireless/sigfox`; `wifi_ofdm`, `wifi_ax`, `lora`, `dect`, `tetra` and `gps_l1ca` now name the profiles that receive them.
- `cdma2000/sync`: cdma2000 1x forward Sync Channel: found by the pilot PN sequence (32768 chips, the carrier offset searched to +-7 kHz),
    descrambled, Walsh 32, BPSK, de-interleaved, the K=9 rate 1/2 code decoded as one running stream, the capsule's CRC-30 checked: the
    Sync Channel Message (protocol revision, SID, NID, PILOT_PN, system time; the later fields are left raw). One path; synthetic tests only (no
    cdma2000 carrier on air here). New: `sequence/cdma2000_pn`, `cdma2000_sync_walsh`, `fec/conv/k9_753_561`, `crc/crc30_cdma2000`,
    `interleave/block/cdma2000_sync`, `header/cdma2000_sync`, `filter/fir/taps/cdma2000_baseband`, `system/cellular/cdma2000`. The comment of
    `k9_561_753/1_2` no longer says it is IS-95's (its generators come in the other order).
- `umts/pccpch`: UMTS (WCDMA) FDD downlink, the primary CCPCH of a cell given its primary scrambling code: found by the primary CPICH (the known
    scrambling code times the pilot, a frame long, the carrier offset searched to +-7.6 kHz), descrambled, despread (SF 256), QPSK, 2nd and 1st
    interleaved, the BCH's K=9 code decoded in either TTI alignment, CRC-16 checked: the 246-bit MIB block (not parsed). One path (a second path
    is not combined), no transmit diversity; synthetic tests only (no cell on air here). New definitions: `sequence/umts_scramble`, `umts_cpich`
    (complex scrambling codes, `compose` gains `imag`), `umts_ovsf` (a `chips` kind: `ovsf`, the code tree), `interleave/block/umts_1st`,
    `umts_2nd`, `header/umts_bch`, `pulse/rrc/0p22`, `system/cellular/umts`. `symbol scramble` turns by a complex sequence's phases; `sync frame`
    passes `args` to a `sequence`.
- `ieee80211be/u_sig`: IEEE 802.11be EHT PPDU headers: L-SIG and U-SIG (PHY version, bandwidth to 320 MHz, BSS colour, TXOP, PPDU type, punctured channels,
    EHT-SIG size), read from one 20 MHz channel; the EHT-SIG and data are not read. Synthetic tests only (no EHT AP on air here; the same scan on HE
    captures finds only the CRC-4's chance passes, none repeating).
- `ieee80211ax/he_sig`: IEEE 802.11ax HE PPDU headers: L-SIG and HE-SIG-A (format, MCS, bandwidth, guard interval and HE-LTF, coding, BSS colour, TXOP),
    read from one 20 MHz channel of a PPDU of any bandwidth; the data is not read yet. Checked on air (80 MHz HE PPDUs at 5 GHz pass the CRC-4 with
    a steady BSS colour) and on bursts built from the field layout (`header/ieee80211ax_hesiga`, `crc/crc4_ieee80211ax`, `ofdm/ieee80211ax/he_sig_a`).
- `ieee80211ac/vht_sig`: IEEE 802.11ac VHT PPDU headers: L-SIG and VHT-SIG-A (bandwidth, streams, guard interval, coding, MCS), read from one 20 MHz
    channel of a PPDU of any bandwidth; the data is not read yet. Checked on air (80 MHz PPDUs at 5 GHz pass the CRC-8) and on bursts built from
    the field layout (`header/ieee80211ac_vhtsiga`).
- `sigfox/uplink`: Sigfox uplink frames (DBPSK at 100 or 600 baud): the 20-bit preamble, frame type, packet (flags, sequence number, device ID, payload, MAC tag)
    and the CRC-16, each frame a message; the first transmission of each (not the replicas), the MAC shown but not checked. Written from the
    reverse-engineered radio protocol (`renard-spec`), tested on frames built from it; no real capture yet.
- `ble/data`: Bluetooth LE data channel packets of a connection whose access address and CRCInit are known (`aa`, `crc_init`, `channel` params; LL
    data PDU header, length, CRC-24 from `crc24_ble_conn`), and a CONNECT_IND's LLData parsed in `ble/adv` (access address, CRCInit, window, interval,
    latency, timeout, channel map, hop, SCA). A field takes `"endian": "little"` (whole bytes); a header's `fcs` takes `args` (CRC params).
- `gps/cnav`, `gps/l2c`, `gps/cnav_l5`, `gps/l5`: GPS civil navigation messages (CNAV): from the prompt correlations of L2C's CM-code (one a 20 ms symbol) or
  L5's I5-code (a millisecond, the Neuman-Hofman code taken off), the rate 1/2 code with G2 inverted decoded, messages found by preamble and CRC-24Q
  (`header/gps_cnav`); `gps/l2c` and `gps/l5` find and follow the code in samples. The L2 CM and CL codes, the I5 and Q5 codes and the Neuman-Hofman
  codes (`sequence/gold/gps_l2cm`, `gps_l2cl`, `gps_l5i`, `gps_l5q`, `chips/gps_nh10`, `gps_nh20`) are checked against the specification's
  tables. A gold sequence's component takes `"cycle"` (a short cycled register).
- `ieee802154g/fsk`: IEEE 802.15.4g MR-FSK (Wi-SUN FAN's FSK PHY), received and transmitted: filtered 2-FSK at any rate and modulation index, the preamble
  and SFD, the PHR (`header/ieee802154g_phr`, whitened with PN9; `_plain` not) and the PSDU, each a message captured for Wireshark. Tested against
  frames written from the standard. No FEC, mode switch, 4-FSK or the other SFDs yet.
- A recurrence sequence's `"group"` turns its outputs round within each group of that many (a byte the register makes least significant bit first, sent
  most significant first: `sequence/ieee802154g_pn9`).
- `tetra/downlink_sync`: TETRA downlink synchronization bursts (pi/4-DQPSK, 18 ksym/s), received: the training sequence places the symbols, the
  frequency correction field the BSCH, which is descrambled, deinterleaved, decoded (rate 2/3 punctured K=5 code `fec/conv/tetra_rcpc/2_3`) and checked
  (`header/tetra_sync`: the SYNC PDU's fields; `crc/crc16_genibus`). Tested against a burst written from EN 300 392-2.
- A preamble's template counts its symbols, not its bits, in a profile whose symbols carry more than one bit (a `span` shorter than the template raised).
- `dect/rfp`, `dect/pp`: DECT packets (GFSK 1.152 Mbit/s), received and transmitted: the S-field finds the packet, the A-field (header, 40-bit tail, R-CRC)
  is read (`header/dect_a`, `crc/crc16_dect`). Tested against packets written from EN 300 175.
- `zwave/r1`, `zwave/r2`, `zwave/r3`: Z-Wave (ITU-T G.9959) frames, received and transmitted: R1's Manchester FSK at 9.6 kbit/s, R2's FSK at 40 kbit/s,
  R3's GFSK at 100 kbit/s; the MPDU with its XOR checksum or CRC-16 (`header/zwave_r2`, `zwave_r3`; `crc/crc16_aug_ccitt`,
  `crc/xor8_zwave`). Tested against frames written from the Recommendation, with noise and a carrier offset.
- A link header's `"preamble"` takes a `"sequence"` (a word definition of any length).
- A burst preamble's negative `"offset"` keeps the symbols before the template: the known-timing grid goes back to the stream's start.
- `ble/coded`: Bluetooth LE Coded advertising packets (receive S=8 and S=2, transmit S=8): the rate 1/2 K=4 code (`fec/conv/k4_17_13`), the
  pattern mapper as a spread step, FEC block 1 as a header (`header/link/ble_coded`) whose coding indicator switches the
  despreading where block 2 starts. Tested against an encoder written from the Core spec.
- `sync burst` takes `"lead"` (samples kept before a burst's first window above the threshold): a known preamble's
  correlation needs the pulse's start, which the window's edge can cut.
- `lora/explicit`: LoRa frames with the explicit header (receive): the payload length, coding rate 4/5 to 4/8 and CRC flag read from
  the header, the rest of the frame decoded at that rate (and with `ldro`), the payload dewhitened and its CRC checked.
  Tested against an encoder written from gr-lora_sdr.
- A controls entry's `"delay"` (the change reaches the steps around a header a number of items after its frame's start, not at
  its payload's: a header that shares a block with the payload) and `"hold"` (no change at the end of the payload).
- LoRa explicit header and payload (`header/lora_phdr`): the five header nibbles with their checksum, the payload
  whitened as sent, and its CRC (`crc/lora_payload`), checked against gr-lora_sdr's arithmetic. Coding rates 4/5 to 4/7
  (`fec/block/hamming/lora_5_4`, `lora_6_4`, `lora_7_4`).
- A link header's `"whiten"`: a sequence XORed onto the payload alone, so the header and the FCS stay plain.
- The checksum algorithm `parity` (`"taps"`: the message bits each check bit is the XOR of, any message length); the
  composite check transform `tail` (the last n bytes).

## 0.10.0 (2026-12-06)

### Breaking
- `signal.FFTBank(gpu=)`, and `analysis.identify.signals(gpu=)` with `rpps identify --gpu`, are gone: the host's bank
  is now faster than the GPU's.
- pysdrlib 0.8.0 or newer is required, with its changes: a USRP B2xx is the `b210` driver, shared-memory channels
  (`ShmSink`) and pysdrlib servers need the same release on both ends, and a gain in decibels is `units.dB(30)`.
- `radio_io.capture_clean` (projects) has one clipping limit, `limit`, for the search and the capture; `final_limit`
  is gone.
- `radio_io.blocks` (projects) has no `timeout`: it is pysdrlib's `stream(stop=)`.
- `rp.source.SigMFSink` is gone: `rp.source.Sink(fmt, "name.sigmf", Fs=..., cf=..., context=...)`, with
  `sink.annotate(...)` for annotations. The name needs a `.sigmf` suffix.
- `rp.source.SigMF` reads with pysdrlib: `.meta` is pysdrlib's `Meta`, `.captures` are (first sample, frequency) pairs,
  there is no `.data` memmap, and `scale=False` no longer centres unsigned formats.
- The `projects/` scripts take frequencies, rates, widths and durations in Hz and seconds, with prefixes
  (`--cf 409M --fs 4M --span 150k --seconds 500ms`; were MHz and kHz). Centre frequencies and rates under 1 kHz are
  refused. `nr_cell --centres` / `--scs` and `voice_scan --bands` likewise (`118M-174M`).
- `projects/common/record.py` is `python -m rpps record`.
- `rp.source.Socket` is UDP only. Raw I/Q over TCP is `rp.source.Device("tcpiq://host:port", Fs=...,
  sample_format=...)`, which takes pysdrlib's tcpiq layouts, and drops the oldest samples (reported) when read too
  slowly rather than holding the sender back.
- The project scripts write captures as `.cf32` (they were named `.cf64`, which means complex128): rename your own.
- `rpps.link.gse` (`GSE`, `pack`) and the step `{"link": "gse", "protocols": [...]}` are the encapsulation operator and
  its definition: `{"link": "encapsulation", "name": "gse", "keep": {"protocol": [...]}}`, `rp.link.Encapsulation("gse")`,
  whose `pack(pdus, size)` takes `(payload, {"protocol": p, "label": b""})` pairs.
- The code type `ratematch` is `circular_buffer` (a definition says its streams, sub-block orders, buffer and start;
  `block/ratematch/lte_conv` and `lte_turbo` give the same bits; `lte_turbo` takes `ncb`).
- An `nr_ldpc` definition gives `k0`, `sets`, `columns`, `systematic` and `kb` (and no `bg`).
  `rpps.code.types.nr_ldpc.segment` and `base_graph` are gone: `block/segmented/nr_transport` segments a transport block.
- A plan hop's `algorithm` (`ble_csa1`) and `rpps.plan.hop_algorithm` are gone: say it in `carrier`, an expression.
- The code types `nr_ldpc` and `nr_polar` are `lifted_ldpc` and `polar_rm` (`rpps.code.types.lifted_ldpc`, `polar_rm`);
  definitions say the same keys. A `polar_rm` definition names its `"tables"` (`sequence`, `interleaver`, `subblock`),
  which were NR's, built in.
- A `turbo` definition (three streams) says where its 12 tail bits go in `"tail"` (three lists of four
  `"<output>:<step>"`, as the multiplexed form names them; `block/turbo/lte` has LTE's) and may take its interleaver
  from `"interleave"`, a definition, as the others do. It has no default tail.
- A text field's `"encoding": "dvb"` is `"prefixed"` (a first byte names the character set), and `link.fields.dvb_text`
  and `dvb_bytes` are `prefixed_text` and `prefixed_bytes`.
- `rp.analysis.framing.payload.ccsds` and `mpeg_ts` are one test, `sync_words`, over the table
  `config/table/analysis/sync_words`; `catalogue.ALIASES` is the table `config/table/analysis/modulation_names`
  (`catalogue.aliases()`).
- `rpps gen-ldpc` is `python tools/gen_ldpc.py` (a source checkout).
- `rpps.analysis.spectrum.waveform.SYSTEMS`, `scrambler.KNOWN_LFSR` and `code.interleave.FORNEY` are tables
  (`config/table/analysis/`), read by `numerologies()`, `known_lfsr()` and `forney()`.
- A beacon tracked in slots (`config/beacon/nr`) takes its frame timing (`"frame"`) and how a profile's `confirm`
  read is run and read (`"confirm"`) from its definition, and the names that were NR's are gone: a `confirm` function
  returns `block`, `half` and `scs` (were `i_ssb`, `hrf`, `scs_common`); the published fields `ssb_first`, `ssb_end`,
  `ssb_low`, `ssb_high` are `block_first`, `block_end`, `block_low`, `block_high`; `stream.est`'s `i_ssb`, `n_hf`,
  `scs_common` are `block`, `half`, `scs_frame`; `$nfft` in a beacon step's `confirm` steps is `$n_fft`.
- The definition key `"blind": false` (a profile, param or chosen branch identify does not try) is now
  `"identify": false`. An equalizer step's `"blind"` is unchanged.
- `ieee80211b/long` starts with a `burst` step: `rx` returns a block per packet (each its own stream, its `control`
  and estimates on it), and `tx` takes a block or a list per call, a packet each, 20 us apart, ending the output with
  `flush=True` on the call. Packets are found by their energy: Es/N0 of 12 dB or more, and noise alone for about 1% of the
  stream, which sets the floor.
- Identification is one name, a function per input, with no warning release (the old names are gone):
  `rp.analysis.profile(source)` is `rp.analysis.identify.signals(source)`, `identify.identify(symbols)` is
  `identify.symbols(x)`, `identify.solve(bits)` is `identify.bits(x)`, `solve_framed` is `bits_framed`.
  `SignalProfile` is `SignalID` (`rp.analysis.SignalID`), and `rpps.analysis.signal_profile` is
  `rpps.analysis.identify.capture`.
- `rpps profile`, `rpps solve` and `rpps identify <symbols>` are `rpps identify`: a capture (a radio, `--fs` or a SigMF
  recording), symbols (a complex `.npy`, or any sample format with `--fmt`), or bits (`--format`, a real `.npy`); `--as signals|symbols|bits` says it.
  A raw file of bits now needs `--as bits` or `--format`, and an option its input does not take is an error.
- `rp.analysis.find_signals` is gone: `rp.analysis.survey(x, Fs, baud=False)` gives the same signals (`nested=False`
  is now `survey`'s).
- The names that warned are gone: `rp.analysis.spectrum.burst.demodulate` (`rp.analysis.burst.demodulate`),
  `rp.analysis.modulation.cumulants.classify` (`rp.sync.cumulants.classify`), and `rp.analysis.profile`'s `blocks`,
  `block` and `max_blocks` (`seconds`, `max_seconds`).
- The finder is one package, `rpps.analysis.spectrum.boxes`: `rpps.analysis.spectrum.find`, `.signal` and `.levels`
  are gone. Take `find`, `Finder`, `fit_floor`, `spectrogram`, `Signal`, `Survey` and the survey functions from
  `rpps.analysis.spectrum.boxes`; the `rp.analysis` names are unchanged. Its settings classes are
  `settings.capture` (was `survey`) and `settings.read` (was `find` and `levels`).
- `rp.analysis.settings.streams.REPEAT_AGREE` is `settings.repeat.AGREE`.

### Added
- `p25/tsdu` and `p25/channel` read voice units too: an LDU1's link control (`lc`), an LDU2's encryption sync (`ess`, checked by
  its Reed-Solomon code, published failed when it does not check) and the nine IMBE voice frames of either (`voice`), beside
  `nid` and `tsbk`; `kinds` chooses which are read. No vocoder is in the library: `projects/p25_dmr/p25_calls.py` decides per
  call whether it is in the clear (encrypted calls are never decoded) and decodes the rest to a WAV a call and RTP for
  Wireshark (`--pcap`).
- `rpps monitor --pcaps` (and `rpps rx signals.json --out DIR --pcaps`): a `packets.pcapng` in each signal's folder, its
  own frames as packets. `--pcap -` still streams all of them, an interface a signal, to Wireshark
  (`rpps monitor ... --pcap - | wireshark -k -i -`).
- `rpps extcap`: RPPS as a Wireshark capture interface. `rpps extcap --install` puts the program in Wireshark's
  extcap folder; its dialog, in tabs, takes a profile (or, for the interface `rpps-monitor`, `rpps monitor` on every signal), a
  capture (a file chooser) or a radio (a list of those found here and on the servers you name, refreshable), rate, frequency and gain, and runs `rpps rx --pcap` into Wireshark's FIFO. The spectrum of what is
  received is recorded as the interface `rpps:sweep` (a packet four times a second: 4096 levels and, for `rpps-monitor`, the signals found), shown live in Wireshark's Tools > RPPS live spectrum, with the signals RPPS is processing marked under it; the monitor's log (a signal appeared, was identified or not and why, is received, is gone) is recorded as `rpps:status`, one packet a line.
  `rpps wireshark --install` also writes a Wireshark profile `RPPS` (`wireshark -C RPPS`) that dims the spectrum packets and has buttons that hide them (Hide Spectrum) and show only the log (Signal log). `PcapSink.raw` writes any link type.
- `python -m rpps build`: builds the C++ kernels in place for the Python that runs it (a source checkout), then shows
  `rpps info`; the stale-kernel warning names it. `tools/builder.py -c` runs it.
- `python -m rpps info [--json]`: the version and where it is, the C++ kernels (loaded or why not, stale, vector level)
  and the CPU extensions they use, CPU and memory, GPU adapters, numpy and pysdrlib and the radio drivers, the config
  and its snapshot, the effort level and the `RPPS_*` variables set. Nothing is measured: `rpps bench` does that.
- The wheel carries the guides and examples: `rpps docs` lists, prints or copies them.
- `rpps new <resource>/<name>` starts a definition in your own directory: a child of one there is (`--from`), or the
  required keys of its kind to fill in (`--type`).
- `rp.profile.Supervisor` keeps a `Receiver` running what is wanted within the memory free (what `rx signals.json` does).
- `rp.base.Pipe` declares what runners ask of an operator (`control`, `controllable`, `mark_frame`, `pos_rate`,
  `EMITS`, `BATCH`, `params_snapshot`...), with defaults: a custom operator overrides what applies.
- `rp.code.CodeType`: what a code type of your own subclasses (was the private `rpps.code.types._code._code`).
- `rpps record <radio> --freq <Hz> --rate <S/s> -t <s> -o <out>`: `pysdrlib record`, with its options: a radio here or a
  pysdrlib server's into a file or SigMF; with no `-n`, `-t` or `--size`, until Ctrl-C or SIGTERM.
- The command line takes values with units (`--fs 2.4M`, `--seconds 500ms`), and `--gain` also `30dB` or `auto`.
- `rp.source.Device` and `DeviceSink` take a `pysdrlib.Radio` or `DeviceInfo`; `rx_gain` also decibels or `"auto"`.
  `Sink` takes `Fs`, `cf`, `context`, `digital_gain`, `description` and `extra`, and its format from the extension;
  `annotate` takes frequency edges.
- The project scripts read their captures through `rp.source`, so any format an extension names, and SigMF, works.
- The scripts' `--gain` (adsb, channel_watch, fm_rx, p25_monitor) also takes `30dB` or `auto`, and `--serial` /
  `--label` pick a local radio too.
- `rp.source.Device(rx_gain=)` and `DeviceSink(tx_gain=)` take `pysdrlib.units.dB(30)`.
- The project scripts' `--remote` is pysdrlib's: a host, `host:port` or an endpoint.
- `--gain` of the reference tools, wide_survey and `examples/live_profile.py` also takes `30dB` or `auto`;
  p25_monitor takes `--radio`, `--serial` and `--label`.
- A `code_blocks` code type: a message segmented into code blocks, each with its own check and arguments.
- An `encapsulation` resource: PDUs in packets that fill frames, fragmented where they do not fit.

- `p.rx(batch=n)` for `lte/downlink` and `nr/downlink`: the same messages as `p.rx()`, read `n` subframes (NR: slots)
  at a time in less time, `n` of them later (LTE: up to `2n`, its front end running a batch ahead in a thread).
  Other profiles are refused.
- `code try` rejects hypotheses in batch past leading steps they share (LTE's PBCH: about a quarter of its time), and
  checks of a header with a fixed payload.
- Signals of one profile received together on a GPU: `rpps rx signals.json --gpu`, `rpps monitor --gpu`,
  `rp.profile.Receiver(gpu=True)` (`rp.profile.group`). One front end on the device gives each signal its channel and
  every step of the profile runs there for all of them: 4.6 to 13 times as fast as a receiver a signal on the CPU for 8
  DVB-S or CCSDS signals, measured on AMD only. `--gpu require` refuses what can't be grouped; `rx --explain` says
  where each signal would run. A grouped signal starts where it joins, without the samples from before.
- `rp.parallel.Channels.restart(channel)`, and rows already on the device as its input.
- `tools/bench_wgpu.py --only groups`.
- Identification says what receives each signal: `SignalID.demod` (also in `to_dict`), which
  `rp.profile.Decoder.from_demod(demod, Fs)` builds a receiver from. `rp.profile.Decoder(..., inverted_spectrum=True)`
  reads a signal whose spectrum is turned over. A param a `detect` with
  `"lost"` searches is not in `demod`: the receiver finds it, and follows it. FSK profiles (BLE, P25) are named on such a signal too: their sync
  word is found with it turned over.
- `dmr/burst` reads CSBKs (`csbk` messages) and checks their CRC, so identification can verify DMR. Where nothing a
  profile carries can be checked, a sync word found frame after frame names it as a guess. A branch step's `"tx"` takes `receive_only` (branches that read again
  what another sends). `tools/bench_ident.py` scores it (`receives`).
- `p25/channel`: a P25 channel of either phase, following it from call to call (`detect` runs only the phase on the
  air). `identify` answers it for P25: `p25/tsdu` and `p25/phase2` are no longer tried.
- `detect`: `"lost": {"rewind": true}` goes back so a change loses nothing; `"unchecked"`; a candidate with another
  `requires` baud gets its own samples a symbol. A profile's `controls` entry may say `"when"`, and `requires` may
  give `sps`. A `Decoder` leaves the params `detect` finds to it.
- `rpps keys profile` lists a profile's top-level keys, what each is and where it is documented.
- The signals file: `rpps survey X -o signals.json`, then `rpps identify signals.json` fills in how to receive each
  signal, written after each one; a later survey keeps ids and what was filled in. `rp.analysis.SignalFile` reads it,
  and `.demod(signal)` gives what `rp.profile.Decoder.from_demod` takes.
- `rpps rx signals.json --out out/ --pcap all.pcapng` receives every signal at once, a process each
  (`rp.profile.Receiver`), following the file as it is edited. `rp.profile.Decoder(data=)` gives the data bits, and
  `PcapSink.write(interface=)` names the interfaces.
- `rpps monitor` (`rp.analysis.Monitor`) follows a capture or radio: signals surveyed as it goes, identified in the
  background, received as they come, change and go; at the end, what came of each channel (kept in `signals.json`). A profile
  already received is tried on a new signal before it is identified. A radio's host that can't keep up receives fewer;
  a signal's `"priority"` in `signals.json` says which it keeps.
- `p25/phase2`: a P25 phase 2 traffic channel's slots and their burst types (signalling and voice not read yet).
  `identify` now counts sync words written in a profile's step, as it does named ones.
- A profile's `requires` takes `min_bw`, the narrowest a signal of it measures (broadcast and 802.11 OFDM, GSM, LoRa, BLE advertising,
  `dvbrcs2/return_spread`: a quarter of the channel): `identify` runs no wide mode search on a narrow carrier (a
  9 kHz channel given up in 3-4 s, from 11-13 s).
- Raw I/Q over TCP as a radio: `rp.source.Device("tcpiq://host:port")` connects to a sender, `tcpiq://:port` listens
  for one, `sample_format=` says its layout; `--device` takes the same in `rpps survey`, `identify` and `rx`, with
  `--fmt`. `--fmt` with any other device is now an error (it was ignored), and a device that can't be opened is one
  line, not a traceback.
- `rp.parallel.Channels(profile, channels, Fs)`: one profile on many streams at once, its steps on a GPU from the
  first for as far as they have a form there, each channel on the host from there on; `describe()` says which;
  `reset()` before new streams once `flush=True` has ended them. All of
  `dvbs/qpsk` (every code rate) and `ccsds/tm_concat` run on the device, their messages cut from what comes back.
- Viterbi on a GPU for batches of words: `decode_batch(words, soft, gpu=...)` of a `viterbi` code of up to 256 states, the
  host's decisions.
- Block timing (`timing: oerder_meyr`) on a GPU: `"gpu": true` on the step, and by itself in a `Parallel(gpu=True)`
  receiver. Calls under
  `rpps.sync.settings.om.GPU_MIN` samples stay on the host.
- `mat` timing's GPU route stays on the host for calls too small to pay (`rpps.sync.settings.matrack.GPU_MIN`);
  frame sync's for preambles the host correlates directly (up to 256 symbols with the C++ kernels).
- `mat` timing on the host no longer slows with large blocks.
- `carrier: mpower` takes `group`, the windows measured together.

### Changed
- `rpps monitor` works up to 100 MS/s, one way at every rate. The stream is read in a thread of its own, apart from the
  processing (`--block` is 0.02 s of the stream unless given; a radio's blocks are dropped and counted only when the
  processing is `settings.monitor.QUEUE` seconds behind, and the end says how many samples were lost). The survey runs in
  a thread and reads the newest `SURVEY_SAMPLES` samples of each look (FFT size follows `BIN_HZ`, up to 32768 points).
  Identify and trials are given each signal's own channel (`monitor.channels`), not the stream: it was 800 MB a second of a
  100 MS/s stream to each process. A receiver is given at most `BACKLOG_SAMPLES` of what came before. The receiver's shared
  filter bank (`profile.shared`) serves every signal whose channel is `BANK_D` times narrower (no `BANK_RATE`), runs in a
  thread of its own, and is sized for channels down to `settings.receive.BANK_WIDTH` (8 kHz; `BANK_N` is the old fixed
  length, now optional): signals narrower than 244 kHz were not cut at 100 MS/s before and each took the whole stream.
- A P25 phase 1 data unit is read to the next frame sync up to 864 symbols (was 360), so voice units fit: the last unit of a
  call runs on into what follows it, so `p25/channel` spends the first phase 2 third after a phase 1 call on it.
- The identify `level` step gives dBm at the antenna when the receive context has a chain of known gain
  (`RxContext.antenna_level_offset`, pysdrlib 0.8), at the radio's connector when the chain's gain is unknown, and at the
  port with no chain. `projects/reference` says where pysdrlib 0.8 keeps what it measures: a radio's `ppm`,
  `ppm_accuracy` and `level` table and a chain's `lo`, `lo_accuracy` in the frontends file.
- A radio RPPS opens on a target (`rp.source.Device`, `DeviceSink`, `rpps rx --device`, the projects) is named to a
  pysdrlib server by what runs: `rpps rx`, `rpps atsc_monitor` (`rp.source.source.program_name()`), not by the script's
  name. `program=` in the open arguments says another.
- `block/segmented/nr_transport` is how `nr/downlink` decodes a PDSCH: several code blocks work in the profile.
- `block/segmented/lte_transport` segments an LTE transport block into turbo code blocks of two sizes with the filler
  at the first block's start, and `lte/downlink` decodes through it (several code blocks, filler). It is built from two
  new generic parts: the code type `chain` (codes in series, with `"filler"`: known zeros before the message), and the
  circular buffer's `"known"` (the first bits of some streams are known zeros: skipped, and certain on decode).
- `math.fft.fft` and `ifft`: `np.fft`'s, `out=` included, with a kernel behind them for a power of two points (64 or
  more), single and double precision, several times numpy's rate. rpps uses them throughout.
- `signal.FFTBank` is 4 to 12 times faster at 100 MS/s (1 to 32 channels), on kernels that use several threads.
- `signal.filters.convolve` of complex samples is about 3 times faster (5 on Windows).
- `profile.Receiver` (and `rpps rx`, `rpps monitor`) cuts the channels of a stream of 40 MS/s or more once, in one filter
  bank all signals share (8 signals at 100 MS/s: 0.51 to 0.98 times real time on an 8-thread machine). A status says
  `decimated`; such a signal's message samples are on a grid of that many, and its filtering differs a little from a
  `Decoder`'s own. `signal.FFTBank` takes channels while it runs (`n=`, `add`, `remove`, `tail`).
- `signal.sample.resample_poly` of complex64 is 2 to 70 times faster (on the FIR kernel).
- Wideband receiving costs less: `signal.channelize` shifts and decimates in cache-sized pieces
  (`signal.filters.ShiftDecimate`), and each of `Receiver`'s processes gathers samples after the front end, not before
  (`Decoder(gather=)`). At 100 MS/s on 8 threads, 4 signals went from 0.6x to 1.1x real time, and a signal's process
  from about 190 to 70 MB.
- A profile loads each code once for receive and transmit (`dvbs2/normal` loads in 22 ms, was 35 ms).
- `with rp.effort(...)` holds for its own thread (and the threads RPPS starts from it), no longer the whole process;
  `rp.set_effort` is still process wide. A thread of your own started inside the block has the process's level.
- `rp.signal.channelize` filters only the samples its decimation keeps (`rp.signal.filters.FIRDecimate`, a stage in
  its pipeline for each filter and decimation): the same output, up to about 3 times as fast for a narrow channel of a
  wide capture.
- `rp.analysis.Finder.step` takes about 0.7 of the time (`find`'s spectrogram about half), for the same boxes.
- Identify (`jobs`, `rpps identify`, `rpps monitor`) starts no more processes than the free memory (or a control
  group's limit, or `RPPS_MAX_MEMORY`) holds, where the system would kill them.
- `rp.profile.Receiver` (`rpps monitor`, `rpps rx signals.json`) starts no process memory doesn't hold: `holds(demod)`
  says, `add` raises `rp.errors.OutOfMemory`, and the monitor and `rx` leave the signal waiting (`rx` reads a capture
  again for those). `short` says when memory is nearly gone all the same: they then stop the least by priority.
- `rp.parallel.ProcessExecutor` starts no more workers than memory holds.
- `sync.Beacon`: the cell search takes about 0.4 of the time it did (the primary's templates, not the samples, are turned to each offset); `rp.signal.filters.correlate_bank` correlates many templates of one length
- Loading a profile is faster: a frame sync's many words are compared directly, and a config cache that was never
  built (`rpps cache`) is looked for once a process; one built while a process runs is used from its next start.
- Building a receiver whose frame sync has many words is much faster (the steps its templates are made with are
  built once, not once a word), which speeds `detect` and `identify`.
- `sync.Burst` is much faster on noisy input with short windows: bursts too short or long to keep are dropped
  together, which shortens `identify`.
- `MPower` measures settled windows in groups against the line held at the group's start (results differ slightly), and
  `OerderMeyr` sums and interpolates all of a call's windows in one pass.
- The GPU LDPC decoder keeps one record a check instead of a message an edge (codes of check degree up to 32): up to 1.4x
  faster, the same bits.
- A parallel region on a GPU keeps a batch on the device from the PL descrambler through LDPC (`dvbs2/normal`,
  `dvbs2x/normal`): scrambler rotation, pilot phase, pilot removal, demapping and deinterleaving run there, in one
  submission, with no readback between them.
- A parallel receiver's front runs each of its first stages (those no header drives) on a thread of its own, a block
  apart: it goes at the pace of the slowest stage, not of their sum. With a GPU, the frames of one call also fill
  batches instead of running block by block.

### Fixed
- `rpps monitor` (and `rp.analysis.Monitor`) at a wide capture rate (16 MS/s): the survey's 4096-point FFT had 3.9 kHz bins, a 9 kHz signal's
  box came out about 20 kHz wide and identification said `fec: no definition fits` for signals it names at 4 MS/s. The survey's bins are
  now no wider than `settings.monitor.BIN_HZ` (2 kHz) up to `MAX_NFFT` (8192 points): the same boxes read 12 kHz and 11 of 14 signals
  were named live. Rates up to 8 MS/s are unchanged.
- A raw file named for its format (`.ci8t`, `.ci16t`, as a recorder writes it) is read as that format: pysdrlib's extension table has only
  the common names, and `rpps rx/monitor/survey` read such a file as `cf32`.
- The GPU noise kernel (`demap_rows.wgsl`) has no early return and no lane-varying loop before its barriers: the Windows shader
  compiler (FXC) refused it.
- A signal's folder name takes no character a Windows file name can't have (`<>:"/\|?*` become `-`).
- An old or missing pysdrlib is refused when `rpps` is imported, naming what to install (it was `cannot import name
  'units'` from the first module that wanted it).
- `projects/reference/power.py tone` measures its tone from an averaged spectrum: the survey leaves bare tones out.
- `survey` and the finder reported a bare tone that fell between two bins as a signal a few bins wide, and not one on
  a bin: neither is reported (lines are not signals).
- `rp.sync.SpreadSync` (the chip alignment in the 802.11b and 802.15.4 profiles) is 3 to 6 times as fast: it correlates
  many windows at once, with a kernel. It had halved those profiles' receive rate.
- `identify` did not name `lte/downlink` since it became a profile of generic steps: a blind search's misses (no
  control message in a subframe) counted as failed checks.
- `rp.profile.variants` raised `TypeError`, not `ConfigError`, for a "from" param whose choices give no number.
- The blind frame search mistook the length of a Reed-Solomon code with an arranged word (`xor`, `layout`...).
- Packets Reed-Solomon (or another block code) could not correct were reported as passing their check when an
  alignment followed the decoder, as in `dvbs/qpsk`: `sync.Align` and `sync.Skip` now keep the failed mask.
- `rpps monitor` on a radio lost samples while handing a new signal's backlog (hundreds of MB) to its process, which
  stopped every thread for up to a second; large arrays are now sent in pieces.
- A definition file that can't be read (broken JSON, not an object) no longer stops other definitions of its resource from
  loading. `rpps check <dir>` reports a folder that is no resource's; a misspelt required key and a pulse without a
  "type" say so.
- `rp.profile.Decoder` (and so `rpps rx signals.json`) takes a profile whose `requires` leaves out `Fs`, `bw` or
  `min_samples`, instead of failing with a `TypeError`. `rpps check` warns of a profile that says no `Fs` or `bw`.
- `rp.source.Device` on a recording played back (pysdrlib's `file` driver) ends with a flushing block, so what the
  stages hold comes out.
- SigMF recordings with a `pysdrlib:gain` read at the wrong level.
- `rp.source.Socket(scale=True)` did not centre unsigned formats (`cui8`).
- The command line read `.cs16` and `.cu8` files as cf32 without `--fmt`.
- The reference tools read a `--file` as cf32 whatever its extension said.
- `projects/reference/polarization.py --record` did not record lost samples.
- `close()` of a `p.rx(workers=...)` receiver ends every process: all but the first were killed after 2 s each.
- Message positions (and so times) came early by what a receiver skipped before locking: symbol timing's gated
  windows and the LTE and NR cell searches now report where their first output starts.
- Symbol timing (Oerder & Meyr) could read nothing for a whole stream when a signal began part way into its first
  window: the clock rate taken from a half of noise locked the loop a symbol a window off (`ccsds/tm_rs`,
  `ccsds/tm_concat`, `dvbs2` after some lengths of noise).
- `rpps rx` and a `Decoder` with `data` raised on a profile that detects and branches (`drm/am`, `drm/plus`, `dvbt/auto`).
- A receiver `reset()` and used again raised in a `link header` step (`p25/tsdu`, `dmr/burst`): an operator's
  "a frame starts" flags are now put back (`Pipe.STREAM_FLAGS`).
- `rpps profile`: its limit of one BLAS thread a process never took effect (numpy was already loaded), so signals
  profiled at once got in each other's way. About 20% less wall time on a capture of many signals.
- `OerderMeyr` and `MatTrack`: how many symbols came out before the first lock depended on how the input was cut (now
  the window before the first that passes, as documented).
- A parallel region with a frame sync that tracks the carrier (`cfo: "track"`, the DVB-S2 profiles' default) gave every
  frame its own residual frequency as a plan parameter: no two frames shared a batch, and a plan was built and kept for
  every frame. The frequency now goes with the frame (an operator's `PER_ROW` parameters).
- `p25/tsdu`, `dmr/burst`, `dmr/voice` and `nxdn/traffic` transmitted 45 % of their deviation (receive was not
  affected: it scales on the sync word).
- `p25/tsdu` read TSBKs out of every data unit, so a channel's terminators and packet data counted as CRC failures.
  It now reads them from TSDUs (DUID 7) alone.
- `p25/tsdu` decodes weaker signals: its channel filter is 3.5 kHz (from 5.5).
- `spectrum.boxes.Finder` (a survey followed: `survey --watch`, `monitor`) grew by about 20 bytes a sample on
  NumPy 2.3, 24 GB over 5 minutes at 4 MS/s.
- A SigMF recording from `rp.source.Sink` had no sample rate or frequency (read back at 1 Hz), and
  `rp.source.SigMFSink` took no note of a retune or of lost samples. Both now say the rate, frequency, start time,
  retunes and gaps (a second sample rate is refused).
- `ieee80211b/1m` and `2m` despread from wherever the stream started, a sidelobe of the Barker code 21 dB down at ten
  offsets in eleven: errors from 20 dB. They now find the symbols first (`rp.sync.SpreadSync`, step
  `{"sync": "spread", "sequence": ...}`).
- `ieee802154/2450` did not recover its own clean signal without known timing: its codewords were read a chip pair off.
  It aligns to them first (`SpreadSync(..., pair=True)`, step key `pair`). Without the PHY framing, which half of an
  octet comes first still depends on where the stream starts.
- `ieee80211b/long` read little but the first packet of several (headers decoded, payloads not): it now splits the
  stream into its packets first (see Breaking).
- `rp.profile.Decoder` filters the channel before demodulating FM for a profile that takes audio (AX.25): noise
  beside the channel took most frames near the FM threshold.

## 0.9.0 (2026-12-03)

### Breaking
- `rp.analysis.find_signals` is gone: `rp.analysis.survey(x, Fs, baud=False)` gives the same signals (`nested=False`
  is now `survey`'s).
- The names that warned are gone: `rp.analysis.spectrum.burst.demodulate` (`rp.analysis.burst.demodulate`),
  `rp.analysis.modulation.cumulants.classify` (`rp.sync.cumulants.classify`), and `rp.analysis.profile`'s `blocks`,
  `block` and `max_blocks` (`seconds`, `max_seconds`).
- `RPPS_SIMD=generic|avx2|avx512` caps the vector paths of every C++ kernel; it replaces `RPPS_SIMD=0`,
  `RPPS_VITERBI_ISA` and `RPPS_NO_GFNI`. `rpps._native.simd()` returns one of those three names.
- `rpps._native` functions renamed: `mm` is `symbol_timing`, `om_sums` is `oerder_meyr_sums`, `cpm_psp` is
  `cpm_mlse`, `find_detect` is `occupied_bins`, `mpower_sum` is `mth_power_sum`, `frame_metric` is
  `header_word_metric`, `rs_count_zeros` is `rs_zero_counts` and `rs_count_decodes` is `rs_decode_counts`.
- A long-running receiver keeps only the newest of its history: 65536 entries of `stream.control.log` and
  `reports` (`log.dropped` counts the rest) and 262144 untaken messages (`rpps.profile.settings.runner`).
- GPU acceleration is WebGPU (`pip install rpps[gpu]`), not CuPy: no CUDA or ROCm toolkit. The CuPy kernels are
  removed. `Parallel(xp=...)` is `Parallel(gpu=True)` and a kernel is `run(batch, gpu=None)`, not
  `run(xp, batch)`.
- `device` is `gpu` where it meant the GPU: `rp.analysis.profile(gpu=)`, `FFTBank(gpu=)`, a step's `"gpu": true`,
  and `RPPS_GPU` (`none` or `wgpu`) for `RPPS_DEVICE`, which is no longer read. A radio's `device`
  (`rp.source.Device`, `--device`) is as it was.
- `tools/bench_device.py` is `tools/bench_wgpu.py`, which also times whole receivers on every GPU of a machine
  (`--check` against its baseline), and `bench_parallel.py --device` and `--front-device` are `--gpu` and `--front-gpu`.
- `OerderMeyr` and `MPower` have no `device` (nor their profile steps): on a GPU they were slower than the host.
- `rp.analysis.profile(progress=)` is called with one `SignalEvent`, not `(stage, done, total, left)`; one that raises
  ends the run. Its arguments after `freq` are keyword-only, `channels` and `prepared` are gone, and `blocks`, `block`
  and `max_blocks` are deprecated for `seconds` and `max_seconds`.
- `rpps profile --blocks` is `--seconds`.
- `rpps cache --status`, `--clear` are `rpps cache status`, `clear`; `--rebuild` is `rpps cache build`.
- `rpps solve` prints what it finds as a table (`--json` for a program to read).
- `rpps rx` without `--effort` follows `$RPPS_EFFORT` (it set `balanced`).
- `$RPPS_CONFIG_BLIND` is `$RPPS_SELECT_PATHS` and `$RPPS_CONFIG_TAGS` is `$RPPS_SELECT_TAGS`, named after
  `rp.select_paths` and `rp.select_tags`. They narrow what every search tries, `blind=False` too. The old names are not
  read.
- `rpps.grid` (and the `grid` profile steps `lte_cell`, `lte_grid`, `lte_pbch`, `lte_pcfich`, `lte_pdcch`, `lte_pdsch`, `nr_cell`, `nr_grid`,
  `nr_pbch`, `nr_pdcch`, `nr_pdsch`, `rp.grid.lte.search` and the `tx` modules) are gone. The profiles `lte/downlink` and `nr/downlink`
  are made of generic steps: a `sync` `beacon` step (`rp.sync.Beacon`, `rp.sync.beacons`; definitions `config/beacon/lte` and `nr`) for
  the cell search and tracking, `wave ofdm` demodulators, `sync ports`, `symbol port_carriers` over resource maps, scramblers, codes,
  headers and `try` steps. Their messages changed: LTE's `pcfich` is `cfi`; the PDCCH of a TDD cell's PHICH-size multiplier is `pdcch`,
  `pdcch_0` or `pdcch_2`; a message's fields are those of the generic step (the MIB's under `payload` for LTE, flat for NR; `dci` for
  `format`); the channels no longer keep `stream.est[...]` (frames, decoded, failed, last): the messages say it. `est["cell"]` of the
  search has `ident`, `variant`, `periods` (LTE) or `slots` (NR) for `pci`, `duplex`, `half_frames`. The messages' sample positions are
  where the samples were received (the old stage left the dropped ones behind).
  After samples a radio dropped they start over and acquire again.
  They are slower than the stages they replace, about two to three times the processing: `p.rx(batch=n)` (below) takes about
  a third to two thirds of that, and `p.rx(workers=...)` spreads one over cores.
  Instead: `rp.sync.beacons(x, fs, "lte")` lists the cells of a carrier; `rp.profile.load("lte/downlink", paging=True)` also searches
  the P-RNTI. The synthetic LTE and NR downlinks the tests receive come from the reference transmitters in `tests/support/gridref`; a
  transmit side of the profiles is not built.
- A `try` step's hypotheses are conditioned by `only` (the definition format's `when` drops list entries at load).

### Added

Receivers over several cores:
- `profile.rx(workers=...)`: a branching receiver's branches in processes of their own, samples through shared memory
  (`rpps.profile.pipeline`).

GPU and machine measurement:
- GPU acceleration on consumer hardware (`pip install rpps[gpu]`): WebGPU on the graphics driver (Vulkan, else Metal or
  DirectX 12). Measured on AMD GPUs only, on Linux and Windows.
- `python -m rpps bench`: reports what each GPU does against the CPU, what `complex128` costs against `complex64`,
  how fast each I/Q file format converts and what a drive reads and writes. It changes nothing.

Memory:
- Reading, capturing or collecting more than the free physical memory holds (swap not counted) raises
  `rpps.errors.OutOfMemory` before allocating, instead of the process being killed. `RPPS_MAX_MEMORY=4G` sets a
  budget, `0` turns the check off.

Progress and events:
- A receiver's `reset()` readies it for a new stream without building its operators and codes again (receivers
  of every kind: serial, parallel, burst, branch, detect).
- The data path reports as it works, as `rp.events.StreamEvent`: `p.rx(progress=)` (frames, failed checks, sync lock,
  loss and slips, codes found, bursts), `source(count, progress=)` (samples read and dropped), sinks (samples written)
  and the first build of a code or GPU kernel.
- `rp.analysis.profile` reports as it goes: `progress=` gets an `rp.analysis.SignalEvent` (an `rp.Event`) for what is
  found and tried, with percent done and time left, and each signal's profile once it is final.

Analysis:
- `rp.analysis.profile(seconds=, max_seconds=, budget=)`; `paths=` takes directories of your own definitions.
- A profile that holds the code found and more is named when its own checks pass, or listed as possible when it has
  none. `rp.profile.unreachable(name)` says why a search can never name one.
- `SignalProfile.seconds`, `.carries_data`, `.text(short=True)`.

Command line:
- `rpps profile`: live progress, a summary table or `--table` (a line a signal, redrawn in place), `.npy` and SigMF
  files, a radio (`--device`, `--capture`), `--out` (resumable), `--jobs`, `--freq`, `--seconds`, `--max-seconds`,
  `--symbols`, `--budget`, `--gpu`, `--timing`, `-v`.
- `rpps survey`: `--watch` (the signals as they come and go), `--device`, SigMF and `.npy`, `--json`, `--more`,
  `--no-baud`, `--pfa`.
- `rpps rx`: SigMF and `.npy`, and `--status` (samples read, messages, failed checks, drops, the last sync change);
  `rpps tx --status`.
- `rpps solve`: says what it is trying; `--rs-lengths`, `--exhaustive`, `--max-taps`, `--no-block`, `--frame`, `--json`.
- `rpps identify`: which code a `.npy` of symbols carries.
- `rpps check <config directory>` checks every definition in it.
- Shared options: `--config` and `--effort` on `rx`, `tx`, `survey`, `profile`, `solve` and `identify`; `--only` and
  `--tags` on the four that search; `--quiet`.

- `python -m rpps graph --html` draws the flow chart (branches, data types, which header drives which step) with each
  step's details on selection, and lists the steps, detection, capture and the tree of definitions used. `graph` also
  says how much memory the receiver's arrays take, step by step.

Documentation:
- A Speed guide: measuring, tuning definitions, speed arguments, environment variables, GPU support and tuning to the
  machine.

LTE, NR and generic channels:
- Periodic plans (`"base": "periodic"`, `rpps.plan.PeriodicPlan`): rules over a frame count saying each frame's branches,
  fields and data, for a profile that ends in branches: `p.tx(plan=...)` or the branch step's `"tx": {"plan"}`, then
  `tx({name: bits}, frames=n)`.
- `rp.sync.Beacon` and `rp.sync.beacons`: a repeating known signal found and followed by a definition (`config/beacon`: the
  OFDM map the primary and secondary synchronization signals are in, their hypotheses, the layouts they can be in, the period).
  LTE's cell search and tracking (FDD and TDD, several cells on one carrier) is `beacon/lte`; NR's cell search and
  slot tracking through a LEO pass (the PBCH read places the frame, the slots carry their fields) is `beacon/nr`. A `{"sync": "beacon", "name": "lte"}` profile step cuts the samples into periods from the first frame of the cell
  and publishes each subframe's number (`sf`), the cell's identity (`pci`) and the layout (`variant`), so the channels after it take
  them through `controls`. LTE's and NR's PSS and SSS are sequences (`lte_pss`, `lte_sss`, `nr_pss`, `nr_sss`), their places the maps
  `ofdm/lte/sync` and `ofdm/nr/sync`.
- A `compose` sequence type: a complex sequence from binary ones (m-sequences) by an expression; a `zc` sequence may leave an
  element out (`drop`).
- `wave ofdm` can turn each symbol by the carrier's phase at its start (`carrier`, `carrier_period`: NR's upconversion, 38.211 5.4), a
  control sets it; a controls entry's constants count for its tables' `only`; CORESET 0's tables are picked by the spacings. A `try`
  names its check (`check_name`), skips a chain that needs a live value no control has given, and a `port_subset` and a
  `spacetime` step take their port count and code from controls. `ofdm/nr/slot` is an NR slot's timing, `ofdm/nr/ssb` takes its FFT.

- `rp.sync.PortEstimator` / `{"sync": "ports"}` take `interpolate=False`: each window of pilots holds for its own symbols (a frame
  that follows one with no pilots in it, TDD's downlink after its uplink).
- `{"code": "try"}` takes `"accept": "unfailed"` (a chain whose check is a code's own). `scramble/additive/nr_pbch`.
- An additive scrambler takes `"pass"` (positions of its period it leaves as they are and does not advance over) and `"offset"`
  as definition keys. NR's PBCH: `ofdm/nr/ssb` (the block's DM-RS and data cells), `scramble/additive/nr_pbch_payload`,
  `interleave/block/nr_pbch_payload`, `header/link/nr_pbch_payload`.
- `{"code": "try"}` also takes `"params"` (live parameters controls give; a hypothesis's `"when"` and `{"hcalc"}` read them, its
  chains are made when a frame needs them) and `"span"`. `rp.symbol.FrameOrder` leaves a map's cells as they are when it has no
  `frame_rank`, still counting them. `ofdm/lte/pdsch` (an allocation's resource blocks; distributed ones through
  `table/lte/dvrb`), `header/lte_transport_block`.
- `{"code": "try"}` also takes `"all"` (every hypothesis that passes gives its frame), a hypothesis's `"slice"` of the frame, and a
  `frame` a control sets; `{"symbol": "frame_order"}` is `rp.symbol.FrameOrder` as a step.
- `{"code": "try"}`: a step that reads each frame under several hypotheses (a cell's antenna ports, which quarter of a
  code word a frame holds), each a chain of ordinary steps, and takes the first whose check passes; it publishes the
  hypothesis's values for `controls` (`rpps.profile.search`).
- `rp.code.Place` (`{"code": "place"}`): soft bits of part of a longer code word among erasures. `rp.sync.PortSubset`
  (`{"sync": "port_subset"}`): the first ports of a channel estimate.
- A header's FCS takes a `"mask"` (bits XORed onto the check as sent); `header/lte_mib` is LTE's MIB with its port mask.
- Definitions for LTE's control format indicator: `block/linear/lte_cfi` (the PCFICH's code words, soft decoded),
  `header/lte_cfi`, and `spacetime/single` (one port: the symbol taken off its channel).
- Resource maps for an LTE downlink subframe: `ofdm/lte/subframe` (the numerology and a port's cell-specific reference
  signals), `ofdm/lte/pcfich`, `pbch`, `phich` and `control` (the cells of those channels; the PDCCH's and the PHICH's
  are resource element groups chosen among those the others leave).
- `rp.symbol.FrameOrder`: a frame's data cells in a map's `frame_rank` order, publishing how many there are. Permutation rules
  `cyclic` and `rowcol`; `interleave/block/lte_pdcch_regs` (LTE's REG interleaver and cell shift); `header/lte_dci_1a` and
  `lte_dci_1c` with their widths from `table/lte/dci`.
- Definition expressions have `arange`, `isin` and `choose` (numpy's `where`) for arrays.
- A resource map's sequence group takes `"bits"`: items of that many bits pick a cell's value from `"map"` (a QPSK value
  from a Gold sequence's bit pair), and `{"calc": ...}` in its `"args"` is worked out for each symbol (a reference signal
  seeded by its slot and symbol).
- A resource map's group takes `"units"` (cells counted as units, the units other maps' data cells are in dropped with
  `except`, a choice among the rest with `keep`) and `"frame_rank"` (the data cells' order across the frame's symbols).
- A resource map's data group takes `"rank"`, an expression that orders its cells (a standard counting a channel's cells
  from inside the band and wrapping round).

### Changed

Kernels (the same results unless said; rebuild them):
- LDPC min-sum and max-log SISO run four words side by side on AVX2 (2-5x on one thread); square and rectangular QAM
  demap an axis at a time (2-21x, 16QAM to 256QAM); binary BCH words with errors in long frames are 7-27x faster.
- Polar list decoding is much faster: box-plus without `tanh`, and all-frozen and repetition nodes decided without
  their subtrees. Batch Viterbi of up to four sequences runs four side by side.
- Also faster: the mixture fit of modulation detection on square and rectangular QAM (1.3-5x), blind CPM detection
  (2-3x), `matrix_mf` and `despread` (several threads), complex `agc` and `squelch` (up to 7x), LMS equalizer decisions
  (1.2-1.6x), Reed-Solomon and BCH decoding (most for uncorrectable words), frame sync's preamble correlation
  (single precision, 1.2-1.8x).
- The hot loops are built plain and with AVX2 on every compiler. On Windows, which had none of that AVX2, FIR filters,
  resampling, preamble and header-word correlation and soft demapping are 1.5 to 3 times faster.
- The sources are laid out like the packages (`csrc/rpps_native/<package>/`) and compiled in a few units: a clean
  build takes less than half as long. A built `rpps._native` that fails to load warns with the reason instead of
  silently running the Python loops.
- `python -m rpps bench` says which CPU extensions the kernels use are available and what each speeds up;
  `tools/bench_kernels.py` times every kernel and hashes what it gives.

Receiving and decoding:
- A parallel runner's messages are the serial runner's (kinds, fields, payloads, frames), so `kinds=` and capture
  rules work with `parallel=`; its region gave one `"frame"` message a frame, without the header's fields (still so for
  a region with no link step). Its thread executor's workers report their events too.
- A parallel runner cuts a long call into blocks (`Parallel(block=)`), so its front and region overlap, and runs the
  front's stages that no header drives on a thread of their own: DVB-S2 up to 50% faster from one call. Its thread and
  process executors start one worker a core (half the CPU count), not one a thread.
- A snapshot built by `python -m rpps cache` is used by itself from then on: checked against the files at a process's
  first look and built again if they changed (`RPPS_CONFIG_CACHE=0`: not used).

Analysis:
- `rp.analysis.identify` and `profile` try only the selected definitions (`rp.selecting`) in the convolutional, block,
  Reed-Solomon, interleaver and HDLC scans, and no longer those tagged `example`.
- `rp.analysis.profile(blind=False)` also leaves out the blind framing, block-code and burst searches, the cyclic
  spectrum and its second pass, and other readings of a signal.
- `rp.analysis.profile` tries configured block and product codes on the frames it finds, with `blind=False` too
  (`rp.analysis.identify.scan_frames`).
- `rp.analysis.profile(jobs=)` gives each process a batch of the signals, read through one channel bank (its profiles
  are done a batch at a time).
- A profile prints within 80 columns, and names its signal by the frequency the survey lists.
- Faster blind convolutional detection: configured codes and unknown puncture patterns are first screened by syndrome
  checks (`rpps.analysis.code.conv.checks`), and only what shows goes to the Viterbi decoder. With kernels the punctured
  search is about 4x faster and the configured scan about 2x, more without them.
- The blind Reed-Solomon scan is over 2.4x faster with kernels and is not repeated on the same bits.
- `rp.analysis.identify.solve_framed` is about twice as fast on a payload nothing is found in.
- Faster `rp.analysis.survey` and `profile` generally: less work repeated across inverted or half-turned streams,
  signals and lookups; symbol rates estimated in threads; no needless QC-LDPC or fixed-rate profile attempts; DVB-S2
  style LDPC codes build faster.

Definitions and steps:
- Looking up a definition by name is about four times faster once the folders are scanned (a header that changes a
  scrambler or code each frame loads it again each frame).
- A scrambler or code step no longer builds its debug log line (the block's text) on every call: a small block through one
  takes about 10 us less.

### Fixed
- Kernels built where the compiler targets AVX2 or FMA by default (Ubuntu 26.04's `x86-64-v3`, `-march=native`)
  gave different last bits on different paths: they are built without fused multiply-adds, but for the resampler's.
- Long-running receivers, branches, transmit schedules and plan builders no longer grow without limit, and
  `rp.code.cached` no longer keeps every code for ever: one unused for 120 s goes, 256 at most are kept
  (`rpps.code.settings.coding`), and the freed memory is handed back (Linux).
- Polar decoding clipped LLRs to +-30 inside the code tree, so a strong signal could decode far worse than a weak one
  (a (512, 64) code at LLRs around 200: a third of frames lost). Nothing is clipped now.
- Threaded kernels asked the system for the core count on every call: 77 us a call in a Linux container (`lxcfs` serves
  `/sys`), which slowed an LTE receive there by a third. It is asked once. Rebuild the kernels.
- A branch whose `select` never holds (LTE's TDD control branches behind an FDD cell) no longer keeps every change made
  to its steps: they piled up without limit, slowing the receiver the longer it ran.
- `rp.analysis.profile` ran the PSK trellis-code search on 16QAM and 16APSK, where it cannot hold and could take
  minutes a signal; it now runs on 8PSK only, and not with `blind=False`.
- `analysis.framing.frames.find` no longer reports a shorter frame on a stream that repeats (it saw 494 symbols in one
  repeating every 1482), nor a frame with no payload, and no longer warns on empty, silent or very long input.
- `sync.detect` on a short input no longer trusts the spectrum's roll-off alone, which reads far high there (0.8.2 took
  0.5 for 0.35, and read 32QAM as 16APSK more often the cleaner it was).
- A profile no longer loses a clean lock to notches that repeating data makes in its spectrum.
- A profile says when the blind tools did not run for too few symbols, and how much capture they need.
- A product code with an `"offset"` loads.
- `rpps rx --out` writes the bits as they are received, and Ctrl-C keeps them: from a radio (`--device`) nothing was
  ever written.
- An additive scrambler with a `period` and an `offset` started each period at the offset's remainder in the period's own
  mask, not at that place in the sequence: its `offset` is where in the sequence each period starts.
- A stage a runner fed blocks that were not all timed (a runner cuts a block where a change falls) read the next timed one as
  coming after a gap of everything since, and its output positions ran ahead: controls from one branch to another came a
  block late where a block ended inside a frame.
- The LTE and NR channel steps count their time in the stream's load figures (`stream.busy`).

## 0.8.2 (2026-12-02)

### Added
- A config cache for slow storage ([Definitions](docs/guide/config.md#reading-the-config-once)):
  `rp.config_cache(True)` reads the config once, `disk=True` also keeps it as one local file for later processes.
  `RPPS_CONFIG_CACHE=1` or `disk`, `RPPS_CACHE_DIR`, `python -m rpps cache`. A first profile load from a network share:
  50 s -> 0.3 s.
- `rp.analysis.profile(device=True)` and `rp.signal.FFTBank(device=True)` run the channel bank on a GPU (CuPy, CUDA or
  ROCm/HIP; the host without one): 3.0 s -> 0.26 s for many channels over 17 MS.
- `rpps.math.gf2.matmul`: an exact matrix product over GF(2), computed in floats.
- `tools/bench_catalogue.py`: blind identification against a closed catalogue of a user's own profiles.

### Changed
- `sync.rate.nearest_rolloff` is `sync.rate.standard_rolloff`, which gives the largest standard roll-off not above the
  measured one (within `settings.rate.ROLLOFF_MARGIN`), not the nearest: a spectrum's edges read a roll-off high.
- `sync.detect` (and so `Lock.find` and `sync.Acquire`) tries that one roll-off. `settings.acquire.BETAS` is now only the
  fallback when the spectrum gives none; `betas=` still names the ones to try.
- Blind analysis starts on at least 65536 symbols (`analysis.settings.streams.MIN_SYMBOLS`): `identify` runs no blind
  tool on fewer. `sync.AcquireFEC`'s first window is what the usable profiles ask (`analysis.identify.window_symbols`),
  not 16384; `sync.settings.acquire_fec.FROM_CONFIGS = False` makes it always 65536.
- `import rpps` no longer loads `rpps.analysis`, `rpps.profile` or `rpps.parallel`; `rp.analysis` and the others load on
  first use.

#### Faster kernels and codes
Rebuild the kernels (`python tools/builder.py -c`) in a source checkout.
- Viterbi over a batch runs 8 sequences a vector (AVX2, AVX-512 or plain loops): 8x on one thread.
- The blind Reed-Solomon count uses GFNI where the CPU has it (20x on one thread); algebraic decoding of short RS and BCH
  words is up to 2.8x faster.
- BCH encoding is about 100x faster, convolutional batch encoding about 2x. IRA and LDPC codes build faster, and the
  blind convolutional scan is one product over its windows.

#### Faster search and identification
- The modulation search is faster: one roll-off, not up to four (2.4x), the likelihood fit in a C++ kernel (about 40%),
  and nothing about the winner computed twice. `sync.Acquire` fits the pulse's roll-off once.
- Profiling an unknown signal on a long capture: 31 s -> 14 s for one QPSK carrier at 100 MS/s. A signal that nothing
  decodes takes about 40% less.
- Loading every shipped profile in a search takes about a seventh of the time. A first load from a network share without
  the cache: 36 s -> 7 s.

#### Better naming of unknown signals
- Profiles that read a code alike are told apart by their own frame checks, not by name order
  (`CodeDetection.profile_ties` lists them). A catalogue of four such profiles: 15 of 24 named right -> 24 of 24.
- A long sync marker that repeats too few times for a frame search makes the window grow until it holds frames.
- A physical header that decodes almost any word (DVB-S2's PLS) no longer verifies a profile that has a real check behind
  it, so other signals are no longer named after it.

## 0.8.1 (2026-12-01)

### Breaking
- `rp.analysis.find_signals` is gone: `rp.analysis.survey(x, Fs, baud=False)` gives the same signals (`nested=False`
  is now `survey`'s).
- The names that warned are gone: `rp.analysis.spectrum.burst.demodulate` (`rp.analysis.burst.demodulate`),
  `rp.analysis.modulation.cumulants.classify` (`rp.sync.cumulants.classify`), and `rp.analysis.profile`'s `blocks`,
  `block` and `max_blocks` (`seconds`, `max_seconds`).
- Module-level tuning constants moved to a `settings.py` in each package (`analysis`, `code`, `grid`, `math`,
  `profile`, `sequence`, `signal`, `symbol`, `sync`, `wave`), one class a module: `rpps.analysis.modulation.fsk.ENVELOPE`
  is `rpps.analysis.settings.fsk.ENVELOPE`. A leading underscore is dropped, and `_measures`, `_scans` and the like
  are `measures`, `scans`. A value changed while running holds at the next call, in that process.
- `analysis.spectrum.cyclic.lines` and `Line` moved to `rpps.math.spectral`.
- `analysis.modulation.cumulants` moved to `rpps.sync.cumulants`; only `classify` (stable API) stays under the old name,
  with a `DeprecationWarning`, until the next release.
- An unknown key in a composite check's part is a `ConfigError` (it was ignored).
- `sync.cumulants.classify` compares by default with config's constellations (as `sync.detect`, following
  `rp.select_paths` and tags) plus 16PSK, 64QAM, 256QAM, 4ASK and 8ASK. 16APSK and 32APSK have config's ring radii;
  results and thresholds differ (`tools/bench_modclass.py`).
- `analysis.modulation.cancel.decide` removed: `rpps.sync.quality.decide`.

### Added
- A composite check's part may cover the earlier parts' fields (`"previous": true`).
- Permutation rules for block interleavers: `zigzag` (rail fence), `diagonal` (helical scan), `stepped`, `compose`,
  `arp`, `welch_costas` and `takeshita_costello`.
- `analysis.code.interleave.block_search` also finds rail fence, diagonal and stepped block interleavers; the `Shape`'s
  `rule` is the definition's "perm".
- `rp.code.sharing()` (the profiles loaded within build each code once and share it) and `rp.code.shared`;
  `AcquireFEC(blind=)` also takes a function, asked whether to look further than the configured codes.
- A profile param's `"from"` (`mod`, `rolloff`, `baud`, `bw`, `cf`) picks its choice from the measured signal: a blind
  search tries that one, and `rp.profile.Decoder` takes what it is told and measures the rest before it builds the
  receiver. A choice may say its value as profiles do (`"constellation"`, `"pulse"`). `rp.profile.matched` and
  `rp.profile.rolloffs`; `variants` and `candidates` take `measured=`, `analysis.identify.identify` and
  `sync.AcquireFEC` `measured=`.
- A profile branch step with `"from"` is a param of its name: the chosen branch's steps stand in its place.
- `sync.rolloff.fit_rolloff`: the roll-off among those a signal may have, by the pulse's shape (2048 symbols, through
  echoes and a filter at the signal's edge). `sync.Acquire(pulses=)` fits it with each detection (`det.pulse`).

### Changed
- `rpps fmt` writes a param's `"choices"` bundles one a line; the shipped definitions are reformatted (their content is
  unchanged).
- A blind search tries a profile that detects its own parameters once: `rp.profile.variants` leaves out the params its
  "detect" searches or learns (`detected=True` gives them too), and `rp.profile.candidates` leaves out profiles marked
  `"blind": false`, those another covers (`dvbt/native`, `isdbt/native`, `dvbt2/base`, `dvbsh/tdm`, `dab/mode1` to
  `mode4`). A child of such a profile that is to be searched says `"blind": true`.
- `analysis.profile` runs the blind tools on a signal only where no shipped profile (framed, or of a fixed rate) has
  verified itself by its own checks. Such a signal's `fec` carries no blind guesses.
- `analysis.profile` is faster: codes and shipped definitions are built once a search, the Reed-Solomon scan
  deinterleaves only for codes it tries and scans the same bits once, a frame-sync profile is built only where its
  preamble is found, and fixed-rate profiles take their channels from one `rp.signal.FFTBank` and the capture's
  spectrum once. A preamble several profiles read is searched once.
  `sync.detect` and `Lock` estimate a carrier once a roll-off and symmetry, for every candidate that shares it (the same
  results).
- `sync.detect` scores only the constellations the symbols' powers leave possible: the first of the 2nd, 4th, 8th, 12th
  and 16th with a spectral line (`sync.acquire.first_line`, `worth_scoring`). With no such line, or one in the symbols
  themselves (a spur, DC, a repeating pattern), all are scored. `Detection.scores` holds those scored.
- `Lock.update` rechecks the one modulation the block's cumulants look most like, where that isn't the kept one, instead
  of the search's two runners-up: it notices more changes and usually scores nothing.

### Fixed
- `analysis.burst.demodulate` no longer raises `IndexError` (losing every burst) when a burst's clock, read over a
  stretch with no signal, put its end past the samples.
- `sync.detect` raises `NoLock` for samples with nothing to lock to (empty, silent, not finite, too short), not
  `ValueError` or `ZeroDivisionError`.
- `analysis.find_signals` refuses samples that are not finite with a `ValueError` saying so (it raised a `TypeError`).
- The burst preamble search (`analysis.framing.frames.preamble`) takes bursts under 80 symbols (it raised on them).
- `math.spectral.lines` no longer places a line at the edge of the band searched far outside it, which made
  `spectrum.cyclic.features` raise.
- `analysis.find_signals` no longer raises when a very short capture leaves two blocks to fit the noise floor in.
- A blind search names a profile that writes its constellation with its folder (`"psk/8psk"`): it compared the names as
  text, and a find says `"8psk"`.
- `analysis.framing.marked.layer` looks behind every sync marker that repeats, not only the commonest: a short one
  matching by chance (the ADS-B preamble) hid CCSDS frames, so `ccsds/tm_concat` often went unnamed after a slow
  Reed-Solomon search.
- `rp.profile.Decoder` measuring a symbol rate gives the same result however the stream is cut (it locks on the oldest
  window that locks), and `close()` measures a stream that ended too soon instead of giving nothing.

## 0.8.0 (2026-11-30)

### Breaking
- `rp.analysis.find_signals` is gone: `rp.analysis.survey(x, Fs, baud=False)` gives the same signals (`nested=False`
  is now `survey`'s).
- The names that warned are gone: `rp.analysis.spectrum.burst.demodulate` (`rp.analysis.burst.demodulate`),
  `rp.analysis.modulation.cumulants.classify` (`rp.sync.cumulants.classify`), and `rp.analysis.profile`'s `blocks`,
  `block` and `max_blocks` (`seconds`, `max_seconds`).
- Wireshark's dissector is part of the package: `tools/wireshark/rpps.lua` is `rpps/source/rpps.lua`, found with
  `rpps wireshark` (`--install` copies it to Wireshark's plugins folder; `rp.source.pcap.DISSECTOR` its path).
- Definitions are checked against the keys their kind declares when they load: a value of the wrong type, or a missing
  required key, is a `ConfigError` naming the definition.
- Profile steps are checked against the keys they declare when a profile loads: a missing key, or a value of the wrong
  type (a number written as a string, a word out of the ones a key takes), is a `ConfigError`.
- A profile whose steps cannot follow each other (a step given a representation an earlier step does not produce) is
  refused at load, not at the first block. Put the steps in receive order.
- `save` of a blind find (`Guess.save`, `identify`'s result) takes `(name, dest, overwrite)`: `dest` is a config
  directory laid out like `config/` (it was the resource's folder, `path`). With none and no directory added it is an
  error (it wrote into the shipped `config/`), and an existing file is replaced only with `overwrite=True`.
- The benchmarks are `tools/bench_<name>.py`: `ident_bench.py` is `bench_ident.py`, and likewise `blind`, `cpm`, `device`,
  `effort`, `finder`, `lte`, `modclass`, `parallel`, `profile` and `resample`; `tpc_ber.py` is `bench_fec.py`. Kept
  results move with them: `.benchmarks/blind_bench` is `blind`, `cpm_bench` is `cpm`.
- Definitions named after one standard's folder or a common name are flat, with the standard's number: `uep/gsm/*` is
  `uep/gsm_*`, `uep/m17/*` is `uep/m17_*`, `concat/gsm/tch_fs` is `concat/gsm_tch_fs`, `concat/dvbrcs2/burst` is
  `concat/dvbrcs2_burst`, `interleave/block/gsm/*` is `block/gsm_*`, `forney/gsm/tch_fs` is `forney/gsm_tch_fs`;
  `block/wifi_ofdm`, `additive/wifi_ofdm` and `sequence/wifi_ofdm` are `ieee80211a_ofdm`, `block/wifi_ht` and
  `wifi_ht_parser` are `ieee80211n_ht` and `ieee80211n_parser`. (`ofdm`, `layout`, `table`, `plan` and `profile` stay
  grouped by family.)
- Duplicate definitions merged: `sequence/isdbt_pilot` is `dvbt_pilot`; `scramble/additive/drm` and `dab_energy` are
  `additive/drm_energy`.
- `rp.symbol.Carriers(map)` and `rp.sync.PilotEqualizer(map, ...)` take an OFDM resource map (`config/ofdm`), with no
  default layout; profile steps `symbol carriers` and `sync pilots` take `map`.
- `rp.symbol.Spread` takes one sequence and no `pair`; a set (and `pair`) is `rp.symbol.Keying`, and a profile's
  `spread` step with a set is `{"symbol": "keying", "name": ...}`. Your own `set` definition now sends the most
  significant bit first unless it says `"bit_order": "lsb"`.
- `ieee80211b/long`: `spread`, `differential` and `constellation` are one `keying` step (id `map`).
- `symbol.Pilots` and `sync.PilotPhase` take a known-symbol `layout` and `data` (control `slots` is `data`);
  `rp.symbol.pilot_layout` is gone; profile steps `symbol pilots` and `carrier pilots` require `layout`.
- `rp.sync.acquire_code` is gone: `rp.sync.search` with `rp.sequence.Pattern.code`, `PatternSearch` or `PatternTrack`.
- `crc/crc14_ft8` fails an all-zero frame.
- `rp.analysis.modulation.cpm` scheme names are definition names (`msk` is `fsk/msk`, `gmsk_0.3` is `gmsk/bt0p3`,
  `gmsk_diff_0.3` is `gmsk/gsm`, `soqpsk_mil` is `soqpsk/rect`, `soqpsk_tg` is `soqpsk/tg`); `modulate`, `alphas` and
  `frequency_pulse` are gone (use `rp.wave.cpm.load(name)`).
- `rp.code.types.bcjr` is removed: use `siso(trellis, llr, trellis.llr_table, ...).llr()`.
- `Trellis(next_state, label)` takes a label index per branch (coded bits: `Trellis.from_words`); `Trellis.sign`,
  `.pred_bit`, `.L`, `fsm.pred_s` / `pred_u` and `viterbi.next_state` / `out_bits` / `out_pat` are gone (use `.trellis`).
- A Reed-Solomon code arranged with `layout`, `xor`, `append` or `extend` counts `num` / `den` in bits.
- A block code given `puncture`, `shorten`, `layout`, `append`, `extend` or `xor` no longer exposes its inner code's
  matrices and checks (`H`, `G`, `check`, `syndrome`, `dense`, ...): use `.inner`.
- **pysdrlib 0.6.0 or newer is required** (was 0.5.1). A source or sink refuses an older one by name. Its own
  breaking changes reach code that uses a radio directly: see pysdrlib's changelog (what a server accepts from a client, a
  remote client that lost control, a bladeRF's one sample rate, a B210's transmit rate while receiving).

- `gsm/tch_fs` and `gsm/edge_mcs5` take no `phase26`: the frame number comes from the SCH.
- `dab/mode*` take `subch` (a SubChId) or `service` (a SId) and read the sub-channel's place and protection from the
  FIC: their parameters `start`, `size`, `n`, `level` and `audio` are gone.

### Added
- Every kind of definition declares its keys. `rpps keys <resource> [<type>]` prints them, the documentation has a
  Definition keys reference, and `rpps schema <resource>` (`--all DIR`) writes JSON Schemas for an editor.
- Named config paths: `rp.add_config_path(dir, name=)` and `$RPPS_CONFIG="my-hf=/cfg/hf"` (the shipped one is
  `builtin`); `rp.select_paths` / `$RPPS_CONFIG_BLIND` narrows the blind tools to some directories and what their
  definitions use; `rp.config_paths()`, `rpps ls --path`; `save` and `--dest` take a path's name. One program can
  narrow finders apart: `with rp.selecting(paths=..., tags=...)`, `rp.analysis.profile(paths=)`,
  `rp.sync.AcquireFEC(paths=)`.
- Every step kind and sync method declares its keys. `rpps steps <category> [kind [method]]` prints them, the
  documentation has a Profile steps reference, `rpps schema` (`rp.profile.schema()`) writes a JSON Schema of profile
  files for an editor, and your own `register_step` / `register_sync_method` may declare theirs (`keys=`).
- `rpps check` (`rp.profile.check`): every error and unused key of a definition at once, a profile in every variant its
  choices make, its steps and their representations, and with `--loopback` what a transmission gives back step by step,
  sent as the profile's own `"loopback"` says (params, data, frames, fields, branches). `rpps show --param NAME=VALUE` shows a definition with its params filled in.
- `rpps solve --save NAME [--dest DIR]`: what was found as definitions `guess/NAME` and, where every layer can be
  run, a profile `guess/NAME` that starts where each layer's words do and finds framed symbols' unique word
  (`rp.analysis.identify.save`); `rp.sync.Skip` (`{"sync": "skip", "count": n}`) leaves out a stream's first bits.
  `rpps profile --save NAME` saves the profile of each signal decoded with no shipped one.
- The documentation site has a page per profile family with each shipped profile's needs, params and flow chart
  (and a full-size HTML one), generated by `tools/gen_docs.py`.
- Profiles that end in branches transmit where their branch step has `"tx"` (`rp.profile.branch_tx`): frames of
  {branch: bits} with {step id: fields}, placed by `take` and `select`, driven by the controls, `"fill"`ed where no
  branch reads. `p25/tsdu`, `dmr/burst`, `dvbs2/mis`, `dvbsh/tdm` and `dvbsh/ofdm`; `rpps tx` (`--field STEP.NAME=VALUE`)
  and `rp.profile.Encoder` send through them.
- `rp.analysis.identify.solve_framed(symbols, frame, constellation)`: `solve` on framed symbols' payload, turned onto
  the constellation the way that decodes. `solve(bits, frame=)` takes the bits a frame.
- A scrambler definition's `sequence` may be the sequence's definition itself.
- Fixed: `solve` found nothing on framed symbols whose payload came out of the unique word turned.
- Fixed: `rp.analysis.framing.frames.cut` turned 8PSK payloads 22.5 degrees off their points. Its `grid` may name the
  constellation.
- Fixed: a guessed additive scrambler was saved as a feedthrough definition that did not load. It is saved as
  `scramble/additive/guess/<name>`, with a profile where its start is known.
- Fixed: a profile `solve` saved for HDLC found in inverted bits did not invert them.
- Fixed: a definition short of a key its loader needs failed with the loader's own `KeyError`, `IndexError` or
  `ValueError`. It is a `ConfigError` naming the definition (a loader's `ValueError` stays a `ValueError` too). A BCH or
  Reed-Solomon field polynomial that is not of degree `m` is refused.
- Fixed: a profile receiving in blocks dropped its symbols' reliability weights (`Data.weights`, an OFDM channel's)
  from its second call on, so the demappers and decoders after it ran without them.
- Fixed: the blind Reed-Solomon scan had slowed several times over as definitions were added. It deinterleaves each
  stream once for all codes, skips a trimmed copy of an interleaver it has, and tries one of more than 16 branches
  only with the codes a shipped profile has behind it or whose codewords they divide.
- Fixed: a framed link header whose frame leaves a payload no room looped forever transmitting; a payload too long for
  its frame now says so.
- `tools/bench_fec.py`: BER and FER of the main codes (convolutional, LDPC, turbo, TPC, polar, short block, algebraic),
  a chart a family, and the Eb/N0 each needs compared with a baseline to catch decoder regressions.
- `rp.profile.chart(name)` and `python -m rpps graph`: what a definition needs and does as a tree, a Mermaid flowchart,
  an HTML page or JSON: params, requirements, steps and branches with the definitions each reads, controls, messages,
  parents, children and who names it.
- Every shipped definition that a standard uses names its reference (`ref`), and a test requires it.
- Definitions: `"define"` and `{"$use": name, "$with": {...}}` write a value once and use it in several places
  (merged into objects, spliced into lists). The ISDB-T, 802.11n, DVB-T2, GSM and DVB-RCS2 profiles use it; what
  they load as is unchanged.
- Profile key `"detect"` (`rp.profile.DetectRunner`): params found at acquisition by probing every combination of
  their choices on the first samples (ranked by the cyclic prefix), accepted by messages that check out or an estimate,
  further params learned from the signalling, detected again only when asked to. A `"controls"` entry with
  `"on_change"` now drives its first change only when it differs from what the step was built with.
- DRM (ETSI ES 201 980): profiles `drm/am` (robustness modes A to D, every spectrum occupancy, 48 kHz) and
  `drm/plus` (mode E, 192 kHz), receive only: mode, occupancy, QAM modes and interleaver depth found, the FAC driving
  the SDC and the SDC's multiplex description the MSC; FAC and SDC blocks, SDC data entities and MSC multiplex frames
  out. Resource maps `drm/a` to `drm/e`, FAC and SDC headers and CRCs; `forney/drm_cell_long` takes depth 1. Synthetic
  tests only.
- Profiles `isdbt/auto` (ISDB-T mode and guard found, partial reception and the differential segments learned from
  the TMCC), `dvbt2/auto` (DVB-T2 FFT size and guard found; guard, pilot pattern, frame length, extended carrier mode
  and tone reservation learned from L1-pre) and `dab/auto` (the DAB transmission mode found). Synthetic tests only.
- `"detect"` takes `"try"` (further params searched with the values given) and `"unchecked"` under `"accept"`
  (messages without a check count).
- A branch `select` takes `"latch"` (every frame from the first that holds), a signalled `take`'s calcs the frames
  `read` so far, and a `"controls"` entry `"values"`: constants its calcs may name.
- Fixed: a link header's `"crc"` ignored its definition's `"pad"` on receive.
- Profile `dvbt/auto`: DVB-T mode and guard found, constellation and code rate selected by the TPS, which a branch
  reads and drives the data branch by (maps `dvbt/tps_2k`, `tps_8k`, header `dvbt_tps`, `crc/crc14_dvbt_tps`,
  sequence `chips/ones`). Synthetic tests only.
- Resource maps (`config/ofdm`): `"phases"` may be an expression giving each cell's phase (DRM's gain references), and
  `"boost"` one over the carriers.
- Block codes: `"repeat"`, codeword bits sent once more, combined by the decoder.
- Permutation rule `concat` takes `"count"` and `"first"` (parts in turn); DVB-T2 frequency interleavers
  (`block/dvbt2_frequency`, `dvbt2_frequency_32k`), checked against the text's algorithm only.
- Profile steps `symbol qdelay` and `symbol multilevel`; a header may set a `symbol carriers` step's `map` and
  `args.<key>`.
- Code type `segmented`: one payload over several codewords of a block code, each shortened, punctured and repeated
  by orders the definition lists; DVB-T2 L1 signalling rate matching (`block/segmented/dvbt2_l1_*`).
- DVB-SH (EN 302 583): profiles `dvbsh/tdm` and `dvbsh/ofdm` (OFDM input from a SH frame's first symbol), the 3GPP2
  turbo code by puncturing pattern (`block/turbo/dvbsh`), its interleaver (permutation rule `row_multiply`), the time
  interleaver (`forney/dvbsh`), 1K and 4K maps and symbol interleavers (`dvbt/1k`, `dvbt/4k`). The TDM receiver takes
  the puncturing pattern, the data part and the time interleaver from its signalling field (table `dvbsh/patterns`).
  Synthetic tests only.
- `dvbsh/ofdm` `start: "tps"`: an input that begins anywhere, the SH frame found from the TPS (maps `dvbt/tps_1k`,
  `tps_4k`); `{"sync": "ofdm", "method": "word"}` takes `where`, `span` and `values`, a condition on the bits of the
  frame it starts at.
- `dvbsh/tdm` takes the physical layer scrambling code (`code`); `sequence/dvbs2_pl` takes the Gold code `n`;
  recurrence sequence components take `"advance"`.
- Profile `dvbsh/tdm_auto`: DVB-SH TDM's modulation found at acquisition, the SH frame length from its signalling.
- Resource maps take a `"word"` cell group: a signalling word sent differentially along a frame's symbols, its bits a
  header definition's (the CRC made). `dvbsh/ofdm` transmits its TPS with it (header `dvbsh_tps`, param `cell_id`);
  maps `dvbt/1k` to `8k` take `signalling` and `frames`.
- DVB-SH hierarchical modulation (`dvbsh/ofdm` `hierarchy`, `pattern_lp`: branches `hp` and `lp`; constellations
  `qam/dvbt_16qam_alpha1`, `2`, `4`), receive and transmit. `rp.code.Take` / `{"code": "take"}`: some items of every
  block, its padding put back on transmit; a branch `take` may repeat its ranges (`"every"`).
- DVB-SH physical services: `service_first`, `service_count`, `multiplex` and `multiplex_start` keep one service's
  EFRAMEs (link header steps take `where` and `values`), and the `packet` messages of PID 21 give the SHIP (`ship`),
  its service synchronization function parsed.
- Block codes: `"send"`, the codeword positions sent, in order. Forney interleavers take symbols of any width.
- ISDB-T (ARIB STD-B31): profile `isdbt/native` (modes 1-3, coherent and DQPSK segments, receive only): each frame's
  TMCC sets the three layers' segments, modulation, code rate and time interleaving; each layer's transport packets are
  messages (no TS remultiplexing). Synthetic tests only.
- `{"sync": "ofdm", "method": "word"}` (`rp.sync.OFDMWordSync`): OFDM frames found by words sent differentially in time
  on some carriers. `{"symbol": "take"}` (`rp.symbol.Take`): some cells of every block, controllable. `symbol
  differential` takes `on` (controllable). A resource map cell group's `"raw"`: carriers the pilot equalizer leaves as
  received. A Forney interleaver's `"trim"` may be a number of symbols.
- IEEE 802.11n: profiles `ieee80211n/ht_mixed` (receive only: HT mixed format and 802.11a/g bursts, 20 MHz) and
  `ht40_mixed` (HT at 40 MHz): MCS 0-31, BCC or LDPC, both guard intervals, one to four streams on that many receive
  antennas (`antennas`), STBC of one stream, A-MPDUs split at their delimiters; with the HT resource maps, stream
  parser and interleaver
  (`block/ieee80211n_ht`, `block/ieee80211n_parser`), LDPC PPDU encoding (`block/segmented/ieee80211n_ht`), MCS table, HT-SIG header,
  `crc/crc8_ieee80211n` and `psk/bpsk_q`; LDPC codes of 1296 and 1944 bits. From the TGn joint proposal
  (IEEE 802.11-05/1102r4, whose LDPC matrices the shipped ones match), not checked against the published amendment;
  synthetic tests only.
- Resource maps take `"turn"`: degrees each carrier is sent turned by (a channel's upper half), which the
  channel estimators smooth without.
- Link step `delimited` (`rpps.link.delimited`): a frame's records, each behind a delimiter with its length and check,
  found again after a damaged one.
- Definitions take `"derive"`: values worked out from the parameters, in order, for expressions to share.
- A branch `select` takes `"missing"` (frames its step published nothing for), `"values"` (constants) and `"and"`
  (another rule that must hold). Profile `wave ofdm`, `sync ports` and `symbol port_carriers` take their map's `args`
  from a header (`"args.ports"` is the number of ports).
- Several receive antennas: `rp.sync.Burst`, `rp.sync.Preamble` (one start and carrier offset for all) and
  `rp.wave.OFDMRx` take blocks (n, antennas); a profile's branches keep the channel estimates (`Data.csi`).
- `rp.wave.OFDMRx` and `rp.symbol.Carriers` report where symbols of other sizes begin, so a profile's header-driven
  changes land exactly after prefixes and training symbols.
- DVB-S2X 128APSK (`apsk/dvbs2x_128apsk`, its bit interleavers and padding), which `dvbs2x/normal` now reads (PLS
  200, 202).
- DVB-S2X VL-SNR frames: profile `dvbs2x/vlsnr` (both ways), with medium frame LDPC and BCH codes, the shortened,
  punctured and spread codes (`ldpc/dvbs2x_vlsnr_*`), the 900-symbol header (`physical/dvbs2x_vlsnr`), pilot layouts
  (`dvbs2x/vlsnr_set1`, `set2`) and table `dvbs2x/vlsnr`. Synthetic tests only (additive noise, a carrier and a clock
  offset; no phase noise).
- Long preambles far under the noise: `sync.FrameSync` `search` (the carrier offset searched, alternatives told apart
  whole; `confirm`), `segments` as cut points; a frame step's alternative as `parts` (physical headers and sequences).
- `symbol.PhaseScramble`: `phases` (turns listed, repeating), `layout` with `known_step` (known symbols turned
  differently), controls `step`, `phases`, `layout`, `data`; `sync.PilotPhase` `search` (the line by maximum
  likelihood); `layout` controlled on `PilotPhase` and `symbol.Pilots`; a symbol header step's `"read": false`.
- DVB-RCS2 spread spectrum return bursts: profile `dvbrcs2/return_spread` (table `dvbrcs2/ss_waveforms`, table A-2;
  sequences `chips/dvbrcs2_ss`, `chips/repetition`). A frame step's layout may be the preamble whole (`"template":
  "frame"`, with `scramble`); `symbol scramble` takes a chip sequence; a `sync burst` step on carriers passes `pad`.
  Synthetic tests only.
- A branch `select` takes `"start"` (where reading begins); a step's fields in `select` and signalled `take` come with
  their `age` in frames.
- Block interleaver definitions take `pad`: bits sent after each block, dropped on receive.
- HDLC frame definitions take `"order": "msb"`: bytes (payload and FCS) sent most significant bit first.
- Packet compression, both ways (`config/compression`, `{"link": "compression", "name": ...}`): context header
  compression by definition (`rp.link.HeaderCompression`; `vj_ppp`, `vj_slip`: RFC 1144 TCP/IP) and payload
  compression (`rp.link.PayloadCompression`: DEFLATE / zlib / gzip and LZS, per packet or with a history;
  `deflate_raw`, `deflate_zlib`, `deflate_gzip`, `deflate_ppp`, `lzs_raw`, `lzs_ppp`, `lzs_ppp_dcp`);
  `rp.link.lzs`; `crc/lcb`.
- DAB transmission modes II-IV (`dab/mode2` to `mode4`), equal protection set B and 8 kbit/s 2-A, and the unequal
  protection profiles of audio sub-channels (`fec/block/uep/dab_audio_*`); the FIC's FIG 0/1 and 0/2 read, the MSC
  sub-channel chosen from them, and DAB+ super frames to checked access units (`"au"` messages). Synthetic tests only.
- Signalling that shapes the receiver: a branch's `take` can name a step and work its ranges out frame by frame
  (`delay`, `fresh`, `table`); a controls entry keyed by the branch step gives frame lengths to its branches;
  `"on_change"` controls; a link header step's `"publish": ["failed", "payload"]`; `link packets` `"cuts"` and
  `"check"`; `sync align` checks a CRC (`{"crc", "over", "field"}`), takes `stride` and controlled `period`, and
  publishes each period's `bits`; `link packets` takes `"standing"` params, which start no frame; a
  message's `"bits"` can be a `{"calc"}` over the step's controlled parameters.
- Block codes: `"pad"`, zero bits sent after the word and dropped on decoding.
- DVB-T2: profile `dvbt2/base` (receive only: SISO, one PLP to transport stream, L1-pre and L1-post decoded and
  driving the PLP's slices, interleaving and codes frame by frame; FFT size, guard and pilot pattern given), its
  T2-frame resource map (`dvbt2/frame`), P1 preamble (`preamble/dvbt2_p1`), L1 and HEM headers, bit, parity, column
  twist, demultiplexing and frame-wide cell and time interleavers, and the two LDPC codes that differ from DVB-S2's
  (`ldpc/dvbt2_16200_3_5`, `dvbt2_64800_2_3`). Synthetic tests only.
- Preambles of frequency-shifted repetitions that carry signalling (sequence type `"repeated"`), found with
  `rp.sync.RepeatedPreambleSync` (`sync ofdm`, method `preamble`); resource maps take `"gap"`, samples of another
  structure before each frame, which `rp.wave.OFDMTx` / `OFDMRx` send and pass over.
- A branch's signalled `take` takes `"within"` (an address space the ranges count in) and a list of steps; a controls
  entry takes `"at": "frame"` (later branches read the whole frame with it); link header fields take `"pick"` (one
  element of a repeated group by name); `link packets` `"prefix"`; permutation rule `rotated`; `symbol interleave` and
  `qdelay` steps take a controlled `frame`, `qdelay` a controlled `length` and `delay`.
- GSM downlink: `gsm/downlink` (SCH, and the BCCH/CCCH blocks with the training sequence the SCH gives), `gsm/tch_fs`
  (a full rate speech channel on its timeslot) and `gsm/edge_mcs5` (EGPRS MCS-5 header and data). Synthetic tests only.
  Block type `uep` takes `"termination": "tailbiting"`; constellation maps "GSM" (8PSK) and "DVB-RCS2" (8PSK, 16QAM).
- `sync.FrameSync` `period`, `slack`, `first` (a grid of frames running on from each match, published with `since`);
  a profile's frame step on a modulated word among samples (`cpm`, `sps`, `trim`); `equalize` `alone` (each burst from
  its own probes) and load arguments of its layout (`args`, controllable); block type `concat` (codes side by side).
- DVB-RCS2 return link: `dvbrcs2/return`, the linear modulation bursts of the reference waveforms of table A-1 (pi/2-BPSK
  to 16QAM; `table/dvbrcs2/waveforms`), one waveform given or each burst's from a plan; `plan/builder/dvbrcs2/forward`
  carries reference tx types (waveform ids) and spelled-out burst formats (every field the profile needs, content type
  included). Synthetic tests only; spread spectrum and CPM bursts are not read.
- Profile controls: a burst step's entry may load each burst's steps (`"params"`). A definition param with `"table"` fills
  the others from that table's row; expressions have `popcount`. `sync.FrameSync` `best` (a stream's strongest match);
  profile steps take a layout's `args` (equalize, carrier pilots, symbol pilots) and a frame step a `layout` as its
  preamble; `signal shift` takes `cycles` (per sample); a link crc step `scramble` (scrambled before the check); plan
  builder sections take `optional`.
- OFDM from resource maps (`config/ofdm`, `rp.symbol.load_map`): scattered and continual pilots, preambles,
  differential cells; `sync.PilotAlign`, `OFDMFrameSync`, `cp_modes`; channel estimates over time and frequency giving
  each cell's weight; additive scramblers read a seed from known zeros (`recover`); profiles `ieee80211a/ofdm`,
  `dvbt/native`, `dab/mode1`.
- Vestigial sideband (`rp.wave.VSB`, `VSBMatched`), `sync.time.WordTiming`, `equalize.FrameLS`, `rp.code.Commutator`
  (interleaved trellis codes), Forney `trim`; profile `atsc/8vsb`.
- Several channels (blocks of items by channels, `rp.PerChannel`, `Data.csi`), space-time block codes
  (`config/spacetime`), layer mapping (`config/layers`), `sync.PortEstimator`, `SpatialEqualizer`,
  `symbol.SpatialDemap`.
- Profiles `m17/rf`, `dstar/dv`, `ysf/dn`, `nxdn/traffic`, `dpmr/fdma`, `dmr/voice`, `uat/adsb`, `uat/uplink`,
  `ble/adv_2m`; `ble/adv` takes `rate`; reassembly conditions read `held`; fields take `"order": "lsb"` a field.
- Coherent CPM in the data path (M-ary, multi-h, partial response, precoders; soft output): `rp.wave.CPM`,
  `rp.sync.CPMSync`, `rp.wave.CPMDemod`, `config/cpm`, steps `sync cpm` / `wave cpm`, profiles `irig106/*` and
  `milstd188181/soqpsk`; pulse types `lrc`, `wsrc`, `rect` with `span`.
- Waveform sets (tones, chirps, cyclic shifts, Walsh, phase codes) and `rp.symbol.Keying`, their soft demapper;
  `ieee80211b/long` carries 5.5 and 11 Mb/s CCK.
- Known-symbol layouts (`config/layout`, `rp.symbol.Layout`) for pilots and training; `equalize.BlockLS` training and
  decision feedback; `equalize.ProbeDFE` and `ProbeDemap` (MLSE or DFE) with steps `dfe` and `mlse`; `lms` takes
  `training`; `signal.channel.Watterson`.
- Pattern search over delay, frequency and drift (`rp.sync.PatternSearch`, step `sync search`) and tracking of
  continuous codes (`PatternTrack`, step `sync follow`); `pattern` sequence definitions; profiles `ft8/standard`,
  `jt65/a`, `wspr/wspr2`, `lora/implicit`, `gps/l1ca`.
- Decoders for weak signals: `sequential` (long constraint lengths), ordered statistics (`osd`, also after LDPC),
  soft-decision Reed-Solomon (`rs_soft`); `rp.sync.cancel` and `successive` (decode and subtract).
- Alignment by a check (`sync.Align(check=...)`), check words with offsets or chained parity (`fec/words`), diversity
  copies, start-stop characters, run-length timing, character codes (`config/alphabet`, `link.Text`); profiles
  `rtty/ita2`, `sitor/b`, `psk31/bpsk`, `morse/ook`, `rds/groups`, `gps/lnav`.
- Permutations by rule in interleaver definitions, `rp.symbol.Interleave` for cells, `rp.symbol.QDelay` for rotated
  constellations, reliability weights to the demapper (`Data.weights`, `Stage.WEIGHTS`), multilevel coding
  (`rp.symbol.Multilevel`) and the `uep` block code; DVB-T2 and DRM building-block definitions.
- `{"link": "reassemble"}`: messages split across frames joined by first / last flags, segment number and count,
  address words or length, per channel, with loss accounting and a check over the whole message; profile `pocsag/paging`.
- Profile controls set any load argument of a step that loads a definition (`args.<key>`, a constellation's
  `params.<key>`); the step is rebuilt only when a value changes. Link steps take `args`.
- Additive scramblers take `offset` and `seed` controls (`seed_component` for multi-component sequences).
- A branch `select` may read a step of an earlier branch (`fresh`: this frame only).
- Frame sync `overlap`: sync words inside a frame start frames of their own.
- `rp.code.types.siso`: M-ary soft-in soft-out decoding (max-log, log-MAP) over a `Trellis`, with priors, state metrics
  in and out, circular blocks and labelled-bit posteriors.
- Duo-binary circular turbo codes: `block/turbo/dvbrcs`, `block/turbo/dvbrcs2`.
- Profiles from definitions: `ais/vhf`, `ax25/g3ruh9600`, `acars/vhf`; `ccsds/tm_turbo`, `ccsds/aos`,
  `ccsds/aos_packets`, telecommand (`ccsds/tc`, `tc_clear`, `tc_pm`); `goes/hrit`, `goes/lrit`; `meteor/lrpt`,
  `meteor/lrpt_oqpsk`; `dvbs2x/normal` (DVB-S2X normal and short frames; not 128APSK, medium or VL-SNR frames).
- Checksums: `modulus` for `sum` and `fletcher`, `negate` on `fletcher` (check bytes bringing both sums to 0);
  `crc/fletcher16_mod256` (Orbcomm, Inmarsat-C).
- Block codes take `"puncture"` and `"shorten"`; arranged codes have batch methods and keep the LDPC device kernel.
- Large LDPC codes encode from their sparse checks, without a dense generator.
- Quasi-cyclic LDPC `shifts` allow several circulants a block.
- Forney interleaver: `"delays"`, any delay a branch.
- `rp.symbol.Differential(lag=n)`, and `lag` on the profile step.
- Multiplexed turbo codes: a `"0b"` output and `"tail"`, for other tail arrangements.
- CCSDS AR4JA LDPC codes: `fec/block/ldpc/ccsds_ar4ja_<k>_<rate>`.

### Changed
- Errors in definitions and profiles say where they are: a broken JSON file names its file, line and column; a step that
  fails to build names the profile, branch, step number, id and kind, and every failed step is listed at once (a wrong
  value type is a `ConfigError` too). A misspelt definition, profile, step kind, sync method or param gets a "did you
  mean"; long listings of definitions give way to it.
- Definitions load several times faster (expressions are compiled once, resolved definitions and resource maps are
  kept until their files change): `isdbt/native` loads and builds in under a second, from about eight.
- Blind profile naming (`rp.analysis.profile`) no longer tries a profile that needs a longer signal for one message
  than the recording holds.
- Turbo decoders decode a call's words together (LTE turbo about 1.5x faster a thread, more for short blocks).

### Fixed
- `rpps show` names the loader in its `#` line instead of printing a `base` key, which made the printed definition
  invalid as a file.
- Blind detection with no constellation to try (a narrow tag or path selection) says so, instead of failing on an empty
  list.
- Burst analysis: the TDMA frame and plan frame are fitted to the bursts' starts. They kept the error of the time unit
  they were found on (5000.52 samples reported for bursts exactly 5000 apart).
- A branch that read ranges out of order (`take`) placed controls and messages at wrong positions.
- A header with no payload no longer reverts its fields' controls at once; a change from a step after `link packets`
  reaches other branches within the frame it was read in.
- A trellis code on amplitudes without `length` blocked its decoder input wrongly.
- `projects/atsc`: bytes crossing segment boundaries were taken from another encoder.
- Profile branches keep symbol weights; large branch frames are no longer slow.
- Blind identification no longer names a profile whose codes the stream has not shown (words, start-stop, branch codes).
- A header's change for an earlier step could be lost with small blocks, so output depended on the block cut.
- Headers with list or group fields work as profile steps; controls from a `take` branch reach the rest of the frame;
  `kinds=` with `take` / `select` branches no longer raises.
- The `rs` operator took blocks in symbols while given bits: a stream cut short of whole codewords lost data.
- The `bcjr` decoder ignored a convolutional code's `invert`.
- `rp.source.DeviceSink.count` counts the samples the device queued: a `write` that another thread's `close` or
  `stop_tx` ends early queues fewer than it was given.
- `rp.source.SigMF` takes `core:offset` off the sample numbers of captures and annotations: a part of a recording split
  over files was read from the wrong sample.
- `rp.source.SigMFSink` declares the `pysdrlib` SigMF extension at the version of the pysdrlib that wrote it (was always
  1.0.0).
- A header's change for a branch that reads some frames could skip a frame's first item where one block held several
  frames (ISDB-T with many differential segments decoded nothing from a large block).
- A profile received only up to a step (`rx(kinds=...)`, a `"detect"` probe) was refused where a pruned branch's
  header had `"at": "frame"` controls.
- Message positions after a punctured convolutional code (`conv/...` at rates other than the mother code's) were
  placed by the mother code's rate.
- A message after `sync align` had lost its lock and found it again was placed early by what was dropped
  (`rp.base.control.anchor` takes `back=True`, an anchor for placing only).
- `sync align`'s output depended on the block cut where it lost its lock: a period that does not start as expected now
  waits for the next that does.

## 0.7.0 (2026-11-27)

### Breaking
- `rp.analysis.find_signals` is gone: `rp.analysis.survey(x, Fs, baud=False)` gives the same signals (`nested=False`
  is now `survey`'s).
- The names that warned are gone: `rp.analysis.spectrum.burst.demodulate` (`rp.analysis.burst.demodulate`),
  `rp.analysis.modulation.cumulants.classify` (`rp.sync.cumulants.classify`), and `rp.analysis.profile`'s `blocks`,
  `block` and `max_blocks` (`seconds`, `max_seconds`).
- **pysdrlib 0.5.1 or newer is required** (was 0.5).
- **`rpps.grid.nr` takes either subcarrier spacing** (15 or 30 kHz), so its pieces changed shape:
  - `NrGrid` gives one frame a subframe (was a slot): `16 + 960 + 14 x Fs / 15 kHz` items, and `nr.unpack(frame)` is
    `(head, G, B)`: the grid of every slot `(2^mu, 14, nfft)` and the SS/PBCH block's own `(4, 240)`. The PDCCH publishes
    `slot`, which the PDSCH needs (in `nr/downlink`'s controls).
  - In `nr.phy`, `cp_lengths`, `symbol_starts`, `grid`, `modulate` and `symbol_phase` take the numerology `mu`,
    `slot_len(nfft)` is a slot of either, `ssb_place(pattern, i_ssb)` replaces `ssb_place(pci, i_ssb)` and `SSB_SYMBOLS`,
    `pbch_scramble` takes the scrambling's `v` (0-7), `pdsch_res(c0bin, prbs, s, l, mapping, dmrs_pos, blocks)` takes
    the resource blocks and the SS/PBCH blocks' footprints, and `SCS` is `SPACINGS`.
  - The sample rate is the block's spacing x a multiple of 256 (128 was accepted and could not hold the block).
- **`rpps.grid.lte`**: `phy.pdsch_res(blocks, symbols, pci, sf, n_rb, ports, duplex)` takes each slot's resource blocks;
  `tbs_table` is in `phy` (was in `channels`); grid frames carry the duplex mode in their header.
- **A constellation file lists only labellings, not their turns**: `psk/qpsk`'s R090 / R180 / R270 maps and `psk/bpsk`'s
  R180 are gone from the files, and first maps drop their "R000" prefix. The code makes every turn and conjugate of the
  first map as before (`rpps.symbol.mapping.expand_maps`), with the same names, so `load("psk/qpsk", "R090")` is unchanged.
- **`rp.analysis.signal_profile.rotation` is `rp.sync.inversion.sense`**, returning the same (True inverted, False, None).
- **The DVB-S2 constellations are four, not fifteen.** `psk/dvbs2_qpsk` is `rp.symbol.load("psk/qpsk", "dvb-s2")` and
  `psk/dvbs2_8psk` is `rp.symbol.load("psk/8psk", "dvb-s2")`: named maps on QPSK and 8PSK (a map's `"rotate"` turns the
  points while it is used: DVB-S2 8PSK sits at k*45 degrees; a map's own `"tags"` list it in `rp.tagged`, as
  `psk/qpsk (DVB-S2)`). The rate names `apsk/dvbs2_16apsk_2_3` ...
  `dvbs2_32apsk_9_10` are `rp.symbol.load("apsk/dvbs2_16apsk", rate="2/3")`: a `rate` choice sets the radii (no more
  `gamma`, `gamma1`, `gamma2` params). The `dvbs2/modcod` table has `mapping` and `params` columns, the constellation
  step and `Constellation.control` take `params`, and the turned maps are in `Constellation.turned`, not `maps`.
- **The scramblers `feedthrough/fib` and `feedthrough/galois` are removed**: generic registers no standard or system
  uses. `v35`, `g3ruh` and `ieee80211b` are the shipped feedthrough scramblers; write a definition of your own for
  another polynomial.
- **A definition file no longer says its `"base"`: the folder it is in does** (`fec/block/`, `filter/fir/`,
  `plan/builder/`..., else the resource: `crc/`, `profile/<family>/`). A file that writes `"base"` is refused:
  `python -m rpps fmt <your config dir>` takes out every `"base"` its folder says (and names a file in the wrong one). Definitions made in code still give `"base"`, and `rp.save`, the importers
  and `Guess.save` leave it out of the files they write. The plan builder moved to
  `config/plan/builder/dvbrcs2/forward.json` (`rp.plan.builder("dvbrcs2/forward")` as before).
- **`hdlc.frames_at` and `bytestuff.frames_at` give `(start, payload, ok, fcs)`**: the FCS bytes as received are the
  fourth (b"" without one), for a message's whole frame. `deframe` still gives `(payload, ok)`.
- **`rpps.profile.steps`, `rpps.analysis.identify` and `rpps.analysis.signal_profile` are packages** (each split into
  private modules); every name they defined is where it was. Names they only imported are gone from them:
  `rpps.analysis.identify.Guess` (and `Hypothesis`, `Report`, `pick`) is `rpps.analysis.result.Guess`.
- **The per-sample sync loops are second class, in `rp.sync.loops`; the first-class stages estimate in blocks.**
  - `rp.sync.Costas` is `rp.sync.loops.Costas` (now with `points=`: decision directed on any constellation, and
    `from_bandwidth`). The first-class carrier follower is the new `rp.sync.phase.DDCarrier` (below). A profile's
    `carrier: costas` still builds the loop.
  - `rp.sync.time.MM`, `time.TLL`, `time.ted` and `rp.sync.pll` (`PILoop`, `loop_gains`) are `rp.sync.loops.MM`
    (Mueller & Muller, Gardner), `loops.TLL`, `loops.ted` and `loops.pll`. A profile's `timing: mm`, `gardner` and `tll`
    still build them. The shipped profiles and examples time with `rp.sync.time.OerderMeyr`: `ax25/afsk1200`, `p25/tsdu`
    and `dmr/burst` over 256-symbol windows, ungated, and they decode more than Gardner did at every noise level but the
    cleanest (P25 TSBKs 287/295, 214/266, 89/178, 15/58 of 300; DMR slot types 317/320, 294/316, 249/298, 204/256 of
    320; AX.25 packets 56/60, 53/59, 22/33 of 60; Gardner / Oerder & Meyr, 20 seeds each). The RDS examples and
    `projects/fm_radio` use `OerderMeyr` and `MPower(order=2)`. `viz.eye.sync_phase` takes OerderMeyr's state.
  - **`rp.sync.AGC` is block estimation**: `AGC(target, *, window=1e-4, min_samples, log, min_gain, max_gain, init)`,
    keywords only after `target`. Each window's level sets the gain at its centre, a line between centres: a level
    step settles within a window, with no tail. `mu` is gone (a profile's `{"sync": "agc"}` refuses it and takes
    `window`). The loop is `rp.sync.loops.AGC(target, mu)` (`{"sync": "agc", "method": "loop", "mu": ...}`).
  - The adaptive equalizers `rp.sync.equalize.LMS` and `equalize.CMA` are `rp.sync.loops.LMS` and `loops.CMA` (with
    the `equalize` kernel). A profile's `equalize: lms` and `cma` still build them; the first class is
    `rp.sync.equalize.BlockLS` (`blind=True` where decisions cannot open the eye).
  - The per-sample loops that `DCBlock`, `Deemphasis`, `AMDemod`, `Squelch` and `PeakAGC` replaced (below) are
    `rp.signal.loops.DCBlock`, `rp.signal.loops.Deemphasis`, `rp.wave.loops.AMDemod`, `rp.sync.loops.Squelch` and
    `rp.sync.loops.PeakAGC`, with their kernels; the same output to rounding.
- **`rp.analysis.find_signals` is a new detector** (`rp.analysis.spectrum.find`): thresholds set by a false-alarm rate
  (`pfa`: expected false boxes in a capture of noise), a noise floor fitted per bin, and each signal read by level
  (`rp.analysis.spectrum.levels`): a line raised from the floor in steps of a few noise deviations; a signal is what
  comes up and holds its sides, and one coming up out of a wider one stands on it (`over`; the wider `holds` it). Lines
  (tones, spurs) and anything under 3 dB SNR are not signals. Signals get time extents (`t0`, `t1`, `bursts`; one with
  bursts is a `Burst`) and `score`. Its arguments after `nfft` are `cf, pfa, edge, drop_db, min_bins, min_across,
  nested`: pass them by name. `min_snr_db`, `gap`, `occupied`, `min_band_snr_db`, `edges`, `edge_db` and `split_db` do
  nothing and warn for this release, then go. `edge` defaults to 0.005 (was 0.02), also in `measure_band`.
- **Burst analysis is `rp.analysis.burst`** (was `rp.analysis.spectrum.burst`), a package: `preamble` (what the bursts
  share), `demod` (each burst demodulated), `plan` (`units`, `learn_plan`, `check_plan`); every public name is also at
  the package level. `rp.analysis.spectrum.burst.demodulate` (stable API) warns for this release, then goes; the rest
  of the old module is gone, its `track` loop too (each burst's carrier is followed by block estimation).
- **`rp.analysis.catalogue.SYSTEMS` is gone**: the systems are `config/system` definitions, one file each (`extends`,
  `abstract`, tags and user layers work as for any definition); `catalogue.systems()` loads them. `match` reports
  systems the features can't tell apart as `tied` instead of ordering them by name, and gives no positive score on weak
  evidence: it needs two agreeing features, or one strong one (baud, chip_rate, scs, code_length, profile, subcarrier,
  or an unmodulated carrier).
- **`{"signal": "stage"}` is `{"signal": "class"}`**, and every category takes a `class` step: your own operator by module
  path (`"class"`, `"args"`), a Stage for signal, sync and wave (`"tx_class"` for transmit), a Pipe for symbol, code and
  link. A class whose CATEGORY is another category's is refused.
- **BLE, IEEE 802.11b and 802.15.4 payload bytes are in the standards' bit order** (each octet least significant bit
  first). `ble/adv` and `ieee80211b/long` sent and read payloads most significant bit first, so a real packet's payload
  came out bit-reversed per byte (its CRC still passed), and `ieee802154/2450` sent each octet's high nibble first. A
  link header's new `"payload_order": "lsb"` does it for `ble_adv` and `ieee80211b_plcp`; `interleave/block/lsb_first`
  is the last step of `ieee802154/2450`, whose receive output is now data bits (Rep.DATA), not channel bits.
- **`fec/block/trellis/p25_1_2` is one codeword per 96 bits** (its new `length`): encode and decode take whole
  codewords, each started and flushed on its own, so it works as a profile's block step. A whole stream decoded as one
  trellis sequence is `decode_batch` on a row.
- **Keys nothing reads are reported** (`rp.errors.ConfigWarning`): a definition's when it loads; a profile's own, every
  step's, its `defaults` and the `sync` given to `load`, once built. A misspelling or a setting the method doesn't take
  no longer passes silently; a user definition that relied on that now warns.
- **`rp.math.interp.doubled` is `rp.math.interp.upsampled(x, a, b, base, u)`**: any factor u dividing 32, `u=2` as before.
- **`rp.analysis.signal_profile.framed` gives a seventh item**, the evidence (`{"verified", "refuted", "checks"}`), and
  ranks by it.


### Added
- **`lte/downlink` receives far more cells** (`rpps.grid.lte`):
  - TDD as well as FDD: the SSS's place says which; TDD's DCI 1A, PHICH size (tried until a DCI checks) and
    synchronization signals. PDSCH in the special subframe 1 is not received.
  - DCI 1C, distributed virtual resource blocks (both gaps) and the extended PHICH duration; table `lte/tbs_1c`.
  - Several cells on a carrier: `rpps.grid.lte.search` lists them, each found one's synchronization signals taken out
    before the next is looked for, and the profile's `pci` (and `duplex`, `span`) says which to receive.
  - `projects/lte/lte_sib.py` is a front end to these: every cell on the carrier through SIB1 and the SI messages (it
    took 4-port FDD cells with a localized 1A); `lte_scan.py` reports TDD cells and the other PCIs on a carrier.
- **`nr/downlink` at 15 and 30 kHz** (`rpps.grid.nr`): the SS/PBCH block at `scs` (patterns A, B, C; 4 or 8 candidate
  blocks, told by the PBCH), control and SIB1 at the spacing the MIB names, so the four FR1 combinations; CORESET 0 of
  TS 38.213 Tables 13-1 to 13-6 (`min_bw` for the 40 MHz ones) and interleaved VRB-to-PRB mapping. A block whose k_SSB
  says it has no SIB1 is counted (`no_sib1`).

- **DVB service information: the NIT, the time (TDT/TOT) and the rest of SI, with the PSI.** `header/link/dvb_si`
  reads (and builds) a section of every PSI/SI table: PAT, CAT, PMT, NIT, SDT, BAT, EIT, TDT, TOT, RST, ST, the CRC-32
  checked where there is one (not the TDT; the TOT too), descriptors by tag (network and bouquet names, satellite,
  cable and terrestrial delivery systems, service list, service, short event, local time offset, CA, language, stream
  identifier), others as bytes. New profiles `dvbs2/si` and `dvbs/si` give a message per section on the PSI/SI PIDs
  (and the PMTs' in `pids`), its table in `table_id.name`; `dvbs2/sections` (abstract) is what `dvbs2/mpe` and
  `dvbs2/si` share. Example: `examples/dvb_si.py`, in the Wireshark guide.
  - Field schemas (`rpps.link.fields`) read `"type": "bcd"`, `"mjd"` (an ISO date) and `"time"` (`"hh:mm:ss"`), DVB
    strings (`"encoding": "dvb"`, by their table byte), `"bytes": "*"` (the rest of the group), a list filling a byte
    count (`"bytes"` with `"repeat": "*"`), and shared `"groups"` a field names (`"group"`); `Schema.build` takes a
    `scope`.
  - A link header's `fcs` can be `{"crc": ..., "if": <expression>}`: only frames whose fields say so carry it.
  - `rp.sync.Align(publish=True)` (an align step's `"publish"`) publishes each period as a frame start, so a header can
    follow DVB-S's transport packets; `dvbs/qpsk`'s align steps have ids, `packets` and `frames`.
  - A packets step's `defaults` take a list of numbers (`pid in more`).
- **What a carrier's frequency is worth.** The signal profile's `frequency` step gives each carrier and symbol rate
  with its standard error from the receive context (pysdrlib's `ppm_accuracy` and a chain's `lo_accuracy`), and says
  which is not known when one isn't. Measuring them is `projects/reference` (LTE cells: the radio's reference error and an
  LNB's LO, and the pysdrlib calls that keep them), not the library's.
- **A carrier's level.** `Signal.carrier` (its power without the band's noise, dBFS) and `Signal.cn0` (dB-Hz), in the
  survey's listing. The signal profile's `level` step gives C/N0 (from Es/N0 and the symbol rate once demodulated, and
  names a gap to the spectrum's), dBFS, the gains, and dBm at the antenna port when the receive context holds a level
  calibration (pysdrlib's `level_offset` / `level_accuracy`). Calibrating (the radio's floor and noise figure, a tone, a
  noise source) is `projects/reference/power.py`. Which feed each carrier of a two-feed capture is on (leakage,
  frequency reuse) is `projects/reference/polarization.py`; `projects/reference/reference.py` is now `frequency.py`.
- **Sources know how their samples were received.** A pysdrlib `RxContext` (pysdrlib 0.5.1: the chain in front of the
  radio and its LO, whether it inverts the spectrum, the reference correction and clock source, gains, antenna) is
  `stream.rx`: `Device` asks the radio, `SigMF` reads `pysdrlib:rx`, and `File` / `Memory` take `context=`. A chain
  whose LO is above the signal is undone at the source (conjugated, `correct=False` to keep it; `stream.rx_conjugated`),
  `SigMFSink` keeps the context (marked `undone`), and `Memory.capture` carries it. The signal profile adds a
  `frequency` step (the carrier over the air, with what its reference is worth) and says whether an inverted spectrum
  is upstream (the receive chain known) or could be our own path.
- **Acquisition names QAM and APSK, and measures the roll-off.** `rp.sync.detect`, `Lock` and `Acquire` try the PSK, QAM
  and APSK definitions (`acquire.GROUPS`; children such as `dvbs2_16apsk` aren't other modulations), not only PSK. With
  `betas=None` (now the default) the roll-off is also read off the spectrum's edges (`rp.sync.rate.find_rolloff`: the
  matched-filter likelihood can't tell 0.05 from 0.15), and its nearest standard one (`rate.ROLLOFFS`, DVB-S2X's 0.05 to
  0.35) joins the three always tried; `Detection.rolloff` holds the measure, and the signal profile shows it ("roll-off
  0.05 (edges 0.06)"). A lock rechecks only the search's two runners-up each block (`Lock.RECHECK`), so an update costs
  what it did with three candidates.
- **Spectral inversion is found and put right, not picked as a map.** `rp.sync.Inversion(known)` (profile step
  `{"sync": "inversion", "header": ...}` or a complex `sequence`) matches a known sequence that turns (DVB-S2's
  pi/2-BPSK SOF) forwards and backwards on the symbol steps, so before carrier and frame sync, decides the sense by
  accumulated evidence and conjugates the stream back. `dvbs2/normal` and `dvbs2/mis` have it after timing: an inverted
  DVB-S2 carrier decodes as is. `CodeDetection.inverted` says the sense by a code on a
  standard's labelling (a shipped profile's map that decodes only conjugated, or only as received; None when that can't
  tell), and a signal profile always has a `spectrum` step: inverted, normal, or not observable. Random data on a
  constellation the same conjugated (every PSK, QAM, APSK) can't show the sense: only known structure or a code can.
- **16QAM, 32QAM, 16APSK and 32APSK are definitions**: `qam/16qam` (Gray per axis, and the `3GPP` map LTE and NR
  use), `qam/32qam` (the cross, quasi-Gray), `apsk/16apsk` and `apsk/32apsk` (the DVB-S2 labelling, free radii
  `gamma` / `gamma1`, `gamma2`). `apsk/dvbs2_16apsk` and `dvbs2_32apsk` extend them, the `rate` setting the radii as
  before. `rp.symbol.load("16QAM")` now finds `qam/16qam`; `generate` still makes any shape.
- **The blind tools try turned constellation maps.** `Constellation.blind_maps` (`maps`, then each turn and inversion
  of the maps that turn the points, such as DVB-S2 8PSK on 8PSK) is what `rp.analysis.identify` searches; a code found
  on one gives a profile step naming that map, and a correction that turns the symbols onto its points.
  `FrameSync(classify=...)` scores each candidate's turned point sets behind its word (the phase is absolute there) and
  publishes `mapping` with `modulation`.
- **Only your definitions, or only some standards**: `RPPS_CONFIG_SHIPPED=0` / `rp.use_shipped(False)` searches only
  the directories of `RPPS_CONFIG` / `rp.add_config_path`, so nothing shipped loads or is tried;
  `RPPS_CONFIG_TAGS=dvb-s2,lte` / `rp.select_tags([...])` has the blind tools (survey, identify, solve, the catalogue)
  try only definitions carrying one of those tags, plus the untagged generic ones. `python -m rpps ls` says when either
  is on, `ls --blind` lists what is tried.
- **The `example` tag: definitions made up to show a feature load and list, but no blind tool tries them.**
  `identify`, the survey's framed profiles, `solve`, the system catalogue and the CRC, scrambler, convolutional code
  and PSK searches list with `blind=True` (new on `rp.profile.ls`, `rp.code.ls`/`names`, `rp.link.ls`,
  `rp.code.scram.ls`, `rp.symbol.ls`). The shipped demos (`profile/demo/*`, `plan/demo/mftdma`, `table/demo/*`,
  `header/link/demo_*`, `sequence/word/demo_uw*`) carry it, so `profile.candidates()` no longer tries the two demo
  profiles. A user layer's file decides how its name lists, over a shipped one.
- **A parent can hold its children as rows, `"variants"`** (`{"columns": ["name", ...], "rows": [...]}`, a dotted
  column a key inside a dict: `params.gamma`): each row loads, lists, tags and is extended as the child file it stands
  for, by the same name. The DVB-S2 BCH codes (`bch/dvbs2_normal`, `dvbs2_short`), the CCSDS turbo rates, the DVB-S2
  16/32APSK radii and the DVB-S punctured-rate profiles are rows now: 41 files fewer, every name as before (the APSK
  radii since moved to a `rate` param: see Breaking).

**Packets: Wireshark, interfaces, transmitting**
- **Decoded frames live in Wireshark.** A profile's `"capture"` rules (`rpps.link.capture`) make each message kind a
  packet of its link type (`config/linktype`, `python -m rpps ls linktype`), taking the frame's parts it names and
  restoring what the link type expects: Bluetooth LE with its pseudo-header (channel, CRC checked and valid), AX.25,
  802.15.4 with its FCS, 802.11b with radiotap (rate, channel, FCS), DVB-S transport packets, DVB-S2 BBFRAMEs
  (Wireshark reads GSE inside), LTE and NR MIB and SIB1 (Wireshark's RRC dissectors); other kinds as exported PDU data.
  Each was checked against tshark 4.7's dissectors (BLE and 802.15.4 CRCs, 802.11 FCS verified by Wireshark).
- **`rp.source.PcapSink`**: pcapng to a file, a FIFO, stdout or a Windows named pipe (`pipe:NAME`), live: an interface
  per profile and kind, a comment per packet (check and verdict, frequency, quality, fields), the CRC-error flag on a
  failed check. `rp.source.Pcap` reads pcapng and pcap back. `rpps rx --pcap TARGET` (`--pcap - | wireshark -k -i -`),
  and `rpps rx --device` receives from a radio.
- **`tools/wireshark/rpps.lua`**: with `PcapSink(..., rpps=True)` (`--pcap-rpps`) each packet carries RPPS's header,
  shown as fields to filter on (`rpps.crc_ok == 0`, `rpps.profile`, `rpps.field == "type.name=ADV_IND"`) before its
  link type's dissector.
- **`rp.source.Tun`** (Linux): TUN/TAP both ways. Raw IP, Ethernet, or a TUN set to another link type (802.11,
  802.15.4, AX.25: `TUNSETLINK`, with packet information so the kernel takes non-IP packets); a link type made from the
  interface's (`"from"`: 802.15.4 with its FCS) is converted. `rpps rx --tun NAME[:LINKTYPE]`, `--tap NAME`. Tested in
  a user network namespace (`unshare -rn`), where Wireshark sees `link/ieee802.15.4`.
- **Transmitting packets**: `rp.profile.Encoder` undoes a capture rule (a header part gives the frame's fields, an FCS
  is made again) and sends each packet as a frame or burst; `rp.source.DeviceSink` transmits with a pysdrlib radio.
  `rpps tx --from-tun / --from-tap / --from-pcap` and `--device --cf --gain`. A packet captured, sent and received again
  is the same bytes (BLE, AX.25, the demo below).
- **A header inside a frame**: `Frame` publishes each good frame's start and length and anchors it, and a link header
  reads packets, so `{"link": "frame"}` then `{"link": "header"}` strips and reads a frame's own header
  (`demo/hdlc_header`). Messages carry the whole frame as received and its parts (`Message.frame`, `parts`) and the
  check behind `crc_ok` (`Message.check`).
- **`ieee802154/frames`**: the 2450 PHY with its SHR found and taken off and the PHR read: each PSDU a message.
- **Finding a link type after an unknown header** (`"linktype": "find"`): offsets scored by the link types'
  signatures (IPv4 length and header checksum, an EtherType and the IPv4 inside it). Found behind 0-64 random bytes in
  every one of 1000 frames; random bytes match at score 2 never in 500, at score 1 in 0.8%.
- `config/crc/internet16` (the Internet checksum); expressions take `in` and `not in`.
- **Packets that cross frames** (`{"link": "packets"}`, `rpps.link.packets`): a stream of packets in fixed frames' data
  fields cut back out by a pointer and each packet's length, per channel with its frame count, a lost frame dropping only
  the packets that crossed it; a check a packet carries for the one before (DVB-S2's CRC-8 in the sync byte).
  `ccsds/tm_packets` (TM transfer frame header `header/link/ccsds_tm`, space packets by the first header pointer per
  virtual channel, idle packets and frames passed over; Wireshark's `ccsds` dissector reads them) and `dvbs2/ts` (TS
  mode user packets by SYNCD and UPL, the sync byte checked and put back, captured as MPEG-TS). A framed link header
  takes its frame `length` from the profile, and its `payload` expression sees it.
- **Transmitting packets that cross frames**: `dvbs2/ts` transmits a transport stream given back to back, packing it
  into TS-mode BBFRAMEs itself (SYNCD per frame, each sync byte the CRC-8 of the packet before), the same however the
  stream is cut. A packets step's `tx` names the fields it publishes for the header after it at each frame start.
- **DVB-S2 null-packet deletion** (EN 302 307-1 annex D.3): `dvbs2/ts` reads NPD (and ISSY) frames, taking the DNP
  byte off each user packet and putting the deleted null packets back, so the transport stream comes out as it went in.
  A packets step's `keep`, `trailer` and `insert`.
- **IP in transport streams**: `header/link/mpeg_ts` (the transport packet header, adaptation field and all),
  `dvbs2/mpe` (MPE datagram sections, `header/link/dvb_mpe`) and `dvbs2/ule` (ULE SNDUs, `header/link/ule`) of a `pid`:
  sections and SNDUs cut across transport packets by the pointer field, per PID with its continuity counter, CRC-32
  checked, the datagrams captured as raw IP (Wireshark reads them).
- A profile's controls can drive a parameter in one direction only (`{"calc": ..., "on": "tx"}`).
- Fixed: a DVB-S2 transmitter given a first block too short for a frame sent its PL header twice.
- Packets through a radio and back without hardware: pysdrlib's simulated radios share an air (pysdrlib 0.5.1,
  `pysdrlib.air`): `DeviceSink("sim", air="lab", transmit=True)` into one, `rp.source.Device("sim", air="lab")` out of it,
  in real time.
- The LTE and NR channels say which check their messages passed (`Message.check`: PBCH and PDCCH CRC-16 or
  CRC-24C, PDSCH CRC-24A, or NR's CRC-16 for small transport blocks). `DeviceSink` takes pysdrlib's sim made with
  `transmit=True` (it asks the device as opened, not its class).

**Sync and signal**
- **`rp.sync.phase.DDCarrier`**: follows a carrier from decisions on any constellation (APSK, QAM too) by block
  estimation tracked across 32-symbol windows, after a preamble or word has taken the carrier off; `decided.follow` for
  a whole array. A profile's `carrier: dd` (`constellation`, `window`). `demo/mftdma` decodes with it what Costas did at
  every SNR down to -1 dB, and on 16APSK with a drifting, noisy phase it never slipped in 40 runs.
- **`rp.sync.equalize.BlockLS(..., blind=True)`**: a window whose decisions fail the gate is solved by block least
  squares constant modulus, then decision directed once the eye is open. On a channel that closes the eye it opened all
  20 seeds of QPSK and 16QAM (decisions alone failed 8 and 20). A profile's `equalize: ls` takes `"blind": true`.
  `rp.sync.equalize.symmetry(points)`.
- **`timing: mat`, the matched filter and timing in one** (`rp.sync.time.MatTrack`): the filter evaluated only at the
  symbol instants, its energy maximum tracked across windows; follows a clock 20 ppm off on DVB-S2 like `oerder_meyr`.
  `"device": true` runs it a group of windows a launch on a GPU, as `FrameSync(device=True)` does frame sync's metric.
- **SNR before lock** (`rp.sync.quality`): `m2m4(y, points)` from the symbols' moments, `from_sequence(y, ref)` from a
  known sequence (CAZAC: any shift, phase and multipath), `cyclic(x, sps)` from the spectral correlation at the symbol
  rate (any noise colour outside the band), `blind(x, sps)` from the empty band's eigenvalues.
- **`detect(esn0=, min_evidence=)` and `Lock.find(esn0=, min_evidence=)`**: an answer only when sure
  (`Detection.evidence`, `Detection.over_noise`), else `mod` is None and `Lock.find` raises NoLock.
- **Frame sync by named words** (`rp.sync.FrameSync`, `{"sync": "frame"}`): alternatives (`sequences`: {name: word};
  `zc`: Zadoff-Chu roots and shifts), the one found published as `word` with its fields; a word mid-burst (`before`,
  `length`); real levels kept real (`polarity`, `scale`); `segments` for a carrier that turns across a long word (by
  default a profile correlates a word in 16-symbol parts, at most 4); each match's `scale`, `cfo`, `esn0` published with
  its frame, `classify` naming the constellation; `count=` frames to find. `controls` drive later steps from these
  fields. A frame step takes a word (`sequence`, or `word` + `bits`) instead of a header, mapped through the profile's
  own steps, so a unique word sent after the FEC is found under any rotation.
- **Words of any width**: a `sequence` word may be longer than 64 bits; `rp.sync.Delimiter` matches it by FFT
  correlation. `rp.sync.word_errors(n_bits, false_alarm, positions)`: the most bit errors a delimit step may allow.
- **Bursts on many carriers** (`rp.sync.Bursts`; `{"sync": "burst", "carriers": [...] | "plan": ...}`): each carrier
  channelized from a capture at any rate, its neighbours filtered out, cut at absolute positions; with a plan each burst
  is placed (superframe, frame, slot, tx type, assignment), the plan's origin acquired and tracked from the unique words,
  `gate: "plan"` cutting slots energy can't see. A burst's fields drive later steps and ride on its messages
  (`fields["burst"]`). `rp.sync.PlanTx` places bursts by a plan on transmit.
- `{"sync": "timing", "method": "oerder_meyr", "clock": false}`: the phase only (a burst a few windows long).
- **`rp.signal.FFTBank`**: many channels of a capture from one FFT a hop, each at its own width, rate and exact centre,
  the same output however the input is cut.
- `rp.math.runs(mask)` and `rp.signal.filters.correlate(x, t)` (a template slid along a signal, by FFT blocks when long).
- `rp.sequence.zadoff_chu(u, N, shift)`.

**Codes, links and definitions**
- **Codes bit by bit**: any block code takes `append` (check bits after the codeword), `extend` (an overall parity
  bit), `layout` (where each codeword bit is sent) and `xor` (a pattern on the sent word), decoded in reverse, soft or
  hard. A `linear` code takes its parity bits as equations; the new `expr` type gives each codeword bit as an expression
  of the message bits. `fsm` trellis codes take a `length`. New: `bch/p25_nid` (BCH (63,16) and its DUID bit).
- **`{"symbol": "marker"}`** (known symbols before each frame: a sequence, or a Zadoff-Chu root and shift a control
  sets per frame) and **`{"symbol": "puncture"}`** (symbols at fixed places dropped, inserted on transmit: P25's status
  symbols).
- **Fields as definitions** (`rpps.link.fields`): signed, scaled, per-field `order`, `enum` names, `bytes` and `text`,
  sizes as expressions, `"if"`, `"from"`, groups (`"bytes"` sized, `"align"`), `"repeat"` and `"until"`, a field's
  `"tx"` on build. Link headers take them; headers and frames take `"payload_fields"`. `frame/ax25` reads addresses,
  control and PID; `header/ble_adv` reads PDU types, AdvA and AD structures; `dvbs/qpsk` reads the TS adaptation field.
- **Checksums** (`config/crc` `"type": "checksum"`: sum, Internet, Fletcher, Adler, XOR; `rp.link.checksum`) and
  **composite checks** (`"type": "composite"`: CRC parts over transformed views of the message, concatenated or XORed;
  `rp.link.check.register`), wherever a CRC goes.
- **Byte-stuffed framing** (`config/frame` `"type": "bytes"`): `frame/slip`, `frame/kiss`, `frame/ppp_async`, any
  block cut.
- **GSE** (`{"link": "gse"}`, `rp.link.gse.pack`): PDUs in DVB-S2 data fields, fragmented and reassembled.
- **The DVB-S2 PLHEADER reads DVB-S2X MODCODs**: `dvbs2_pl`'s first field `s2x`; a header definition can turn a field's
  code words (`"turn"`), and a table can apply only where fields have given values (`"only"`).
- **Bit kernels** (`rpps.math.bits.distance`, `find`, `unstuff`; C++ in `bits.cpp`): Hamming distance to a word at every
  position, bit destuffing over many spans. HDLC, `scan_hdlc` (6x) and FrameSync's hard-bit search use them.

**Profiles**
- **A branching profile pipelined**: `blocks.pipelined(profile.rx())` runs the trunk in one thread and the branches in
  another (`BranchRunner.pipelined_parts`), with the same output and messages as one thread at any block cut.
- **`p25/tsdu` and `dmr/burst`**: P25 phase 1 control channel TSDUs (NID and TSBKs, CRC-checked) and DMR bursts (every
  slot type; the data bursts' BPTC payloads), with their definitions.
- **Burst time plans** (`rpps.plan`, a `plan` resource): TDMA / MF-TDMA plans in DVB-RCS2's model, with frequency
  hopping (`hop`: an expression, or `ble_csa1`) and trains. From a definition, from a forward link
  (`rp.plan.builder("dvbrcs2/forward")`, read by the new `dvbrcs2/forward` profile), or learned from bursts. A builder is
  a definition too (`"base": "builder"`, `rpps.plan.air`).
- `demo/mftdma` (three carriers, two rates, three burst types, LDPC units), `examples/mftdma.py`,
  `examples/zc_modes.py`, `examples/profile_variants.py`.
- **Branches that read part of a frame**: `take` (item ranges of each frame) and `select` (only frames whose fields
  an expression accepts); frames of any length where a trunk control drives the branch's `frame`.
- **Params take `"choices"`** (each optionally a bundle of fields), **`"type"`, `"min"`, `"max"`**, checked at load.
  `rp.profile.variants(name)` lists a profile's combinations; `rp.profile.info` shows them.
- **`"when"` on a list item** (a step, any definition's list) and string literals, `ceil`, `floor`, `round`, `log2` in
  expressions; `and` / `or` short-circuit.
- **A child profile patches single steps**: `"steps"` as a dict by step id (merge, `null` to remove, `"+before:<id>"`,
  `"+after:<id>"`, `"+start"`, `"+end"`).
- **`requires` narrows a search**: `rp.profile.fits(name, baud=, bw=, Fs=, seconds=, input=)` says why a signal can't be
  that profile, `rp.profile.candidates(...)` lists the variants that may. `requires` is checked at load.
- The `mpower` carrier step takes a generated `"shape"`.
- A region's frame whose header CRC fails is dropped (`crc_ok` False) instead of failing the batch.

**Analysis**
- **`rp.analysis.spectrum.find`**: `find`, `fit_floor`, and `Finder`, a streaming finder for displays (`f.step(block)`
  gives a Survey with ids kept, independent of how the stream is cut, about 5 ms an update at 8192 bins). A signal not
  found again stays with `stale=True` (and `seen`) for `hold` seconds (-1, the default: for good). The detector runs in
  C++ when built (`find_detect`). `rp.analysis.Burst`: a `Signal` on part of the time (`duty`, `last`, `period`).
- **Burst analysis from real captures** (`rp.analysis.burst`): weak, slow, long and framed bursts; bursts that touch cut
  apart (`framing.frames.split`); known symbols anywhere or none (`shared_segments`, `Bursts.blind`); each burst's
  carrier from its preamble, tone pair or spectral centroid; long bursts follow their symbol clock (`retime`) and give
  LLRs; the TDMA frame from slot clustering. `learn_plan` learns a plan from detected bursts, `check_plan` judges one
  against them, `units(lengths)` splits burst lengths into overhead and code-block units.
- **Burst views** (`rp.viz`): `bursts` (a plan over a spectrogram, or a raster of superframes), `burst_timing`,
  `burst_stack`, `burst_terminals`, `plan_evidence`.
- **Blind CRC search** (`rp.analysis.framing.crc.search`): generator, init, xorout and coverage from frames.
- **What each header bit is** (`rp.analysis.framing.fields.map`): constants, counters, terminal ids, lengths, enums,
  saved as a link header definition.
- **Block codes from soft values** (`rp.analysis.code.block.linear.soft_dual`, `soft_find_length`, `soft_score`):
  BCH(63,51) named blind to 5 dB Eb/N0 (hard bits: above 6). `linear.frame_units`: a block code laid out in each frame's
  payload, found from few frames.
- **`rp.analysis.framing.randomness`**: NIST SP 800-22 tests and byte entropy, to tell encrypted from compressed or
  structured data; a code carrying random-looking bits says so (`fec.payload`).
- **`identify` sees a payload that repeats** (`repeat_period`, `CodeDetection.repeat`).
- **`rp.analysis.profile`**: `progress=`, `jobs=` (signals in forked processes), `hint=` (what an earlier look found),
  `symbols=` / `max_blocks` (reads on until a signal has symbols enough); TDMA bursts demodulated burst by burst; survey
  boxes refitted to their signals, carriers a notch separates or that sit side by side profiled each on their own; the
  carrier offset of framed profiles from their preamble; a profile's variants tried (`profile_params`).
- **Catalogue**: SCPC, DVB-RCS/RCS2 bursts, DVB-S2X, an unmodulated carrier, PM TT&C; features `burst`, `profile`,
  `sync`, `ssb_period`, `subcarrier`, `subcarrier_baud`. `python -m rpps ls system`.

**GPU and tools**
- **Oerder & Meyr and MPower on a GPU** (`OerderMeyr(device=True)`, `MPower(device=True)`; a profile's `"device": true`
  on `timing: oerder_meyr` and `carrier: mpower`): each window's sums, symbols and correction on the device, the
  tracking the host's, the host's output to float32 rounding. Each window waits on the device, so with 1 ms windows
  they are slower than the C++ host paths on an integrated GPU (the DVB-S2 receiver 1.3x slower on a Radeon 860M).
- **Device benchmarks re-run on an idle machine** (Radeon 860M against 16 CPU threads, 16-64 frames a batch): LDPC
  1.9-2.4x, BCH 2.0-3.6x, demap 4.2-8.6x, the DVB-S2 region 2.1x, the receiver end to end 1.1x; `timing: mat` on the
  device makes the receiver 16% faster. `tools/parallel_bench.py --front-device` puts the front's timing and carrier on
  the GPU (`--device` is the region alone, with any timing).
- **`tools/lte_bench.py`**: `lte/downlink`'s real-time factor in one thread and pipelined, and each step's load.
- **A parallel region on a GPU, CUDA or ROCm/HIP alike** (`Parallel("thread", xp=xp)`): LDPC, BCH and soft demapping
  run device kernels, with permutation, identity and header kernels so the DVB-S2 region stays on the device; bit for bit
  with the serial runner. On a Radeon 860M against 16 CPU threads the DVB-S2 region is 1.9x faster. `tools/device_bench.py`;
  Contributing, "Device kernels (GPU)".
- **Benchmarks keep results per machine** (`--save`, `--update-baseline`, `--check`, `--compare`; `.benchmarks/`).
  New: `tools/finder_bench.py`, `tools/modclass_bench.py` (the Es/N0 modulation detection works from),
  `tools/blind_bench.py` (what the blind code tools break, from how many symbols), `tools/ident_bench.py` (how far
  `rp.analysis.profile` gets blind on each shipped profile's signal, placed in a wider capture: box, rate, code, name).
- **Frames behind a sync marker, found blind** (`rp.analysis.framing.marked.layer`): a shipped profile's marker at one
  period, each additive scrambler restarted per frame, and the Reed-Solomon code inside at its interleaving depth
  (words that decode within t, against a random word's chance). `identify` runs it on channel bits and behind a Viterbi,
  so `ccsds/tm_rs` and `ccsds/tm_concat` are named from their symbols, at any depth.
- **`rp.profile.lineage(name)`**: the profiles a profile extends, nearest first.
- **`tools/ident_bench.py` variants and seeds**: `--variants plain inverted pad neighbour drift`, `--seeds`, the stop
  reasons tallied; DVB-S2 multistream, CCSDS TM packets, P25 and DMR signals.
- **`rp.symbol.mapping.bit_rotations`**: a constellation's turns that act on its labels as bit swaps and inversions
  (Gray QPSK's 90 degrees); **`rp.analysis.framing.frames.grid_of`**: the turns a constellation is symmetric under;
  **`rp.sync.acquire.onset`**: where a signal comes on in a block.
- **`rp.sync.FrameSync(cfo="track")`**: the carrier frequency tracked across frames from each frame's known symbols
  (the preamble and the header word it matched), started again when it changes, and refined by the phase from one
  preamble to the next; what it leaves (`cfo_left`) drives `rp.sync.PilotPhase(left=)`, which takes it off before its
  pilot line. The DVB-S2 profiles use it: with a 4e-4 or 2e-3 Rs carrier offset QPSK 1/2 decodes from 10 down to 2 dB
  Es/N0 (it decoded nothing at 6 dB and below: the 8th power never locks there, and the pilots alone alias).
- **One signal the survey cut into several boxes is profiled as one** (`rp.analysis.profile`): adjacent boxes whose
  cyclic spectra show one rate far under their widths (a spreading code's period: 802.11b's two halves either side of
  its Barker dip, 802.15.4's four pieces), or that are OFDM on one subcarrier grid and one symbol clock (pieces between
  empty subcarriers), are taken together; carriers side by side, each filling its own box or keeping its own clock,
  stay apart. The bench's `box` stage grades the box profiled.
- **Signals the linear chain doesn't take are named by the shipped profile that decodes them**
  (`rp.analysis.profile`): an unnamed signal is tried against each fixed-rate profile its box fits, on that profile's
  own channel of the capture (centred on the band the box sits in, filtered and resampled to its rate; an FM audio
  input on the discriminator's output), and named when its own checks verify, none refuted. GFSK bursts (`ble/adv`),
  pulse position (`adsb/mode_s`) and OFDM (`lte/downlink`, by its cell search and PBCH) are named from a capture;
  each profile's receiver does the work, nothing per standard in the analysis.
- **A drifting carrier is measured and taken off** (`rp.sync.acquire.drift`, `Detection.drift` in Hz/s): the M-th
  power's frequency segment by segment (the line through them), then its phase block by block (a quadratic), each
  only when it stands out of its own scatter. `detect` scores the symbols with the drift off, so Es/N0 under a Doppler
  rate reads as without it (1 MHz/s on QPSK: 3.8 dB low before, now within 0.1 dB); the profile shows it and takes it
  off the symbols its framed profiles read. The ident bench's drift variant: Es/N0 within 0.4 dB on the linear
  profiles (it read up to 16 dB low), all six named.
- **A good lock no code fits is read again** (`rp.analysis.profile`): the search's runner-up constellation, then twice
  and half the rate within the channel, the one that finds a code or a name kept (and said: a `retry` step); how many
  is `rpps._effort`'s `retries` (fast none, balanced 2, max 4). **`Hypothesis.p`** and **`Report.p(h)`**: a
  hypothesis's p-value, alone and over every hypothesis tried (the z_crit threshold tests at 0.01).
- **A profile built on the one a code names is named when its own layer verifies** (`rp.analysis.profile`): a packet
  layer's check is its packets' lengths meeting the frames' pointers (`rp.link.packets` counts `aligned`), so
  `ccsds/tm_packets` is named for space packets and `ccsds/tm_rs` for frames of other data.


### Changed
- **Faster where a receive found or rebuilt structure.** `rp.sync.Align` scores every bit offset, polarity and pattern
  position at once (`rp.math.bits.periodic_scores`): an acquisition attempt 2 ms instead of 165 ms,
  so DVB-S keeps up (4.1x to 0.67x real time in `tools/profile_bench.py`). A burst profile builds the steps after its
  burst step once and copies them per burst (BLE advertising 4.7x to 1.1x). A definition is expanded once and kept
  until a file of its `extends` chain changes, and config paths are resolved once.
- **Faster demapping and timing.** The LLRs share one exponential per point (the bit sums made from them), symbols go
  in cache-sized tiles, a long row splits over threads, and a row's noise comes from at most 4096 of its symbols
  (`rpps.math.demap.EM_SYMBOLS`, evenly strided, the same on the host, in numpy and on a device): one thread 2x (QPSK)
  to 4.6x (16APSK) faster. `OerderMeyr`'s window sums and the cubic interpolation (`interp.fractional`, 4 taps) run
  in C++: 62 to 157 Msamples/s.
- `tools/profile_bench.py`: each profile's receive on a synthetic signal, its steps' load and the heaviest step kinds.
- **Made-up codes, filters and windows are tagged `example`** (`ldpc/3_6`, `ldpc/gallager_96_48`, seven filters, three
  windows). Those built on a published method cite it in `ref`; `ldpc/3_6`'s comment no longer calls it a (3,6)-regular
  code, which it is not.
- **The tests are grouped by package**: `tests/unit/<package>/`, with `standards/`, `native/` and `policy/`, shared
  helpers in `tests/support/` (Contributing, Testing).
- **Definition files put on one line whatever fits in 120 columns** (`python -m rpps fmt`, `rp.save`): a profile's
  steps read one step a line (`{"sync": "carrier", "id": "carrier", "order": 8}`), `{"param": "sps"}` is one line, and
  config/ is a fifth shorter. Lists of numbers stay on one line; table `rows` one row a line.
- **A definition's `comment` can be a list of lines** (joined by spaces when it is read, at any depth); `fmt` cuts a
  comment too long for its line at a sentence or clause, so no line of prose runs past 120 columns.
- **A profile's position maps stay short on a long stream:** a change that keeps a step's rate (every header's) adds
  no anchor, and lookups no longer rebuild a list, so a receiver no longer slows down the longer it runs.
  `lte/downlink` at 15.36 MS/s went from 1.6x real time to 1.1x in one thread over 2 s of signal; the LTE grid and
  channel estimate also keep what a subframe's layout decides, and PDCCH decodes its candidates of a size in one
  Viterbi batch (`Viterbi.decode_batch` takes tail-biting codes).
- **No loop over samples or bits where a closed form or block form exists**, the same output to rounding at any block
  cut:
  - self-synchronizing scramblers are a FIR / recursion over GF(2) (`rp.math.gf2.fir`, `recur`): V.35 scrambles at
    195 Mb/s (was 0.7) and descrambles at 1.9 Gb/s; `Line("biphase_m" | "biphase_s" | "miller")` at 76 Mb/s;
  - `IIR` without the kernels is one state-space system filtered by chunks (13-39x faster); `DCBlock`, `Deemphasis`,
    `AMDemod` and `Squelch` are `IIR` sections (`rpps.signal.filters.iir.RunningMean`);
  - `rp.sync.PeakAGC` is a running maximum in logs (5-8x faster).
- **`rp.sync.detect` scores each candidate at its own Es/N0 from the symbols' moments** instead of letting each fit its
  own noise, which at low SNR named the densest candidate (QPSK at 4 dB was 64QAM 19 times in 20). `Detection.how`.
- **`rp.sync.Acquire` decides at fixed stream positions**, re-searching until two decisions agree: its detection no
  longer depends on how the stream is cut.
- **`AcquireFEC` decides at the end of a stream**, reuses the scans it already made as its window grows
  (`identify(prior=)`), and runs no blind tools on a rate Acquire only guessed (`min_line=5.0`).
- **Blind code identification**: soft decisions in the configured convolutional scan (K=7 1/2 down to Es/N0 2 dB, was
  6); convolutional before block codes, and the shortest block code of every bit map; the puncture search decodes a
  mother's patterns together (72 Viterbi calls where there were 1764); screens before full block and Viterbi scans
  (2.5-6x); the configured scan stops at an overwhelming fit (`decisive=20`); the blind Reed-Solomon search in C++
  (2.8x); `decode_tail` keeps nearly all of the window (DVB-S's RS(204,188) from 40k symbols, was 64k).
- **`frames.find` sees a short unique word from fewer frames** (40 where it took 80; `frames.comb_lags`);
  `frames.periods` gives `(lag, z)`. **`payload.fixed_word`** finds a word with bit errors (`word`, `bits`,
  `mismatches`, `errors`).
- **`matrix_mf` runs in C++** (9-10x). It and the numpy path raise IndexError when a symbol's support runs outside x,
  where numpy used to wrap round.
- `analysis.profile` channelizes every signal with one `FFTBank`; `signal_profile.framed` returns the profile's header
  ids as a sixth item and ranks a profile whose payload decoded first; `match_profile` returns (name, steps, params).
- `parallel_bench.py` and `resample_bench.py` take their positional arguments through argparse.
- **A framed profile is named by what its own checks verify.** `analysis.profile` ranks the profiles whose frames it
  finds by the steps whose check (CRC, FCS, a header's code) passed and those whose check kept failing, then the most
  general (`rp.profile.lineage`): DVB-S2 at 8 dB was named `dvbrcs2/forward` (the first by name, every DVB-S2 profile
  reading the same PL headers), a TS stream `dvbs2/ule`. A profile none of whose checks passes is not named.
  `identify` names the most general of the profiles with the same code steps (`ccsds/tm_rs`, not `ccsds/tm_packets`).
- **`rp.sync.phase.MPower` acquires from several windows** when one shows no M-th power line (`acquire`, 16384 symbols
  by default): DVB-S2 (M = 8) at 8 dB Es/N0 with a carrier 4e-4 of the rate off decoded no frame; now all but the
  first. Under 8 dB the pilots' phase still can't follow such an offset (a data-aided frequency is open).
- **`rp.sync.time.OerderMeyr` times from a sample a symbol** (it needed 2): under 4 samples a symbol its window is
  upsampled by the least power of 2 to 4 (`rp.math.interp.upsampled`) and the symbols read with the 12-tap sinc under 2.
  A 30 MBd carrier in 50 MS/s (1.67 samples a symbol) receives as at 3.33, with no re-extraction.
- **Blind analysis is 2-4x faster** (`tools/ident_bench.py`, 15 dB: DVB-S2 126 to 31 s a case, 802.11b 138 to 42, LTE
  141 to 48, CCSDS TM concatenated 135 to 47; the test suite 478 to 209 s). The convolutional scan's z for every
  generator pair comes from two matrix products (it built each relation: P^2 exponentials a stream pair); the
  Reed-Solomon scan's first syndromes at every phase from one prefix XOR; `math.gf2.rank` by the C++ elimination;
  `identify` looks for frames behind a marker before an RS scan over every phase (found, the scan has nothing to
  add); `rp._config.ls` keeps its answers while no definition file changes (a listing was 20 ms, asked hundreds of
  times a profile).
- **Blind code scans reach lower SNR.** `identify`'s Reed-Solomon scan scores words that decode within t when no phase
  has clean words (`rs_decode_scan`, off at effort "fast"): RS(204,188) behind a DVB-S Viterbi is found at 6 dB Es/N0
  (8 before). The blind convolutional scan weighs each parity relation by its bits' LLRs: an unknown K=6 code is found
  at 0 dB from 8192 symbols, where the hard count found none, its false alarms unchanged.
- **`rp.sync.Acquire` measures from where the signal comes on** (`onset`): 4000 samples of noise before a carrier read
  15 dB as 8.4 and lost its decode; now within 0.3 dB.
- **`analysis.profile` re-locks on a frame's unique word** when the continuous lock's decisions fail the gate
  (`framing.frames.pilot_frames`, frame by frame) instead of stopping there; frames are cut on their constellation's own
  symmetry (`grid_of`): BPSK was turned 45 degrees off its points.
- **`rp.sync.phase.MPower` tracks a carrier its windows can't show one at a time**: under the gate it holds the line and
  measures the last `acquire` symbols together (as it acquires); acquired again, it keeps to the 2 pi / M branch of the
  line it held. At 8 dB under M = 8 it acquired again and again, each time possibly 45 degrees round, mid-frame.


### Fixed
- LTE cell search: a Zadoff-Chu peak at an offset whole subcarriers away could outscore and hide the true one (seen
  with 1 and 4 transmit ports), so a cell was not acquired; every peak is now tried and the SSS decides. The DCI 1C size
  was counted over the wrong number of resource blocks (the same sizes by coincidence).
- **The `galois_right` register scrambles:** it shifted its feedback out before the output, so data went through
  unchanged after the first register length. It is now `galois_left` mirrored.
- **The `tukey` and `planck_taper` windows take odd lengths** (they raised `IndexError`).
- **`rpps gen-ldpc` writes definitions that load:** no `"base"`, and the shipped files' form (extending `dvbs2_64800`).
- **The `lowpass`/`highpass` filter prototypes name their shapes** when given an unknown one (`ValueError`, not
  `UnboundLocalError`).
- `Mat` could put a refined timing's first symbol's support before its buffer (numpy wrapped round to the block's end).
- `signal_profile.framed` failed on profiles that end in branches (`dvbs2/mis`), ending the framed pass for every
  profile.
- A profile with a guessed convolutional code failed to build (`Guess` read an old definition layout).
- `payload.signatures` found a periodic word in random bits (2 hits in 15 frames read as z 8) and called them structured.
- The blind convolutional scan found equal generators on any two equal bit streams (a BPSK carrier read as QPSK) and
  called the signal solved; pairs with a common factor are skipped.
- Which of two equivalent convolutional codes won the configured scan depended on the codes tried before.
- `analysis.profile` called a framed signal solved on its first headers alone, and a burst signal on demodulation
  alone; a frame with under 64 payload symbols raised and lost the signal's profile.
- `spectrum.burst.demodulate` found only one of two burst kinds on a carrier when the gate opened late on the first
  bursts.
- A profile's change for a step that had not run yet was placed as if positions started at 0 (every burst of a burst
  profile).
- `rp.sync.Burst`'s noise floor stopped at a handful of unusually quiet windows and called a whole capture one burst.
- `BurstTx` refused a burst that starts a little before the last one, within its `lag`.
- A block definition's `decoder` that can't be built from its code raised AttributeError; it is a ConfigError saying why.
- A framed link header with no payload gave no frames, and a header whose last bit ended a block was lost at the end
  of a stream.
- A profile's output joined decoded bits and passed-on LLRs as one array (the bits read as LLRs); it is all LLRs now.
- **The configured Reed-Solomon scan read dual-basis codes in the conventional basis** (`identify`'s `scan_rs`):
  CCSDS RS behind a Viterbi was never found.
- **`analysis.signal_profile.framed` lost every profile's frames when one candidate failed to build.**
- **`identify` names a profile at the interleaving depth it found** (`match_profile` binds the params a profile's code
  steps take: `ccsds/tm_rs` at depth 1 came out at its default, 5).
- **A signal at 2 samples a symbol locked at a wrong rate** (`rp.sync.rate.find_baud`, `Lock.find`): |x|^2 put its
  rate line on Fs/2, outside the search, and a noise peak was taken (16QAM at 0.17-0.53 of its rate). With no clear line,
  x is interpolated to twice its rate and searched to Fs/1.5, a line there taken when clear and the signal as wide as it.
- **`ble/adv`, `p25/tsdu` and `dmr/burst` filter to their channel before the discriminator**: over wider noise it fell
  under FM's threshold (BLE at 15 dB Es/N0: 18 of 123 packets, now 116 of 153; P25 at 20 dB: 3 of 9 TSBKs, now 9, and 7
  at 15 dB; the ident bench names P25 from a capture).
- **A profile's checks verify it when they pass in a tenth of its frames or more** (`analysis.signal_profile`; was: as
  often as they fail): a CRC-24 passing on 28 of 149 weak packets is no chance. And a profile built on the one a code
  names isn't taken when a layer of its own gives nothing (`dvbs/si` on transport packets that carry no tables), nor a
  framed profile one of whose checks is refuted (DVB-S2's PLS read on 802.15.4 chips, its BBHEADER CRC never).
- **`analysis.profile` raised AttributeError** retrying a signal whose channel couldn't be made.
- **`rp.analysis.burst.shared_segments` raised a math domain error** on hundreds of bursts (a weak or absent network):
  the chance of them agreeing underflowed to 0. It is no shared segment, and the bursts are demodulated blind.
- **A convolutional profile decoded at only some carrier phases** (`dvbs/qpsk`: 5 of 12): nothing resolved the 90 degree
  ambiguity an M-th power carrier leaves. `rp.sync.Puncture` tries the constellation's turns (`bit_rotations`) with its
  offsets and applies the one that decodes; and it decides on the first window where one hypothesis clearly wins, not on
  the stream's first (where timing and carrier were still settling and every offset decoded badly).
- **A message's `sample` was early in a burst profile by whatever its preamble step dropped** before the preamble
  (`ble/adv`: a burst cut early placed its PDU before the packet): `rp.sync.Preamble` tells the profile what it dropped.
- **`rp.analysis.profile(jobs=)` raised ValueError on Windows**, which has no `fork`: it spawns its processes there
  (`source` and `hint` must then pickle, and a script needs its `__main__` guard). `File` and `SigMF` sources pickle.

## 0.6.0 (2026-11-22)

### Breaking
- `rp.analysis.find_signals` is gone: `rp.analysis.survey(x, Fs, baud=False)` gives the same signals (`nested=False`
  is now `survey`'s).
- The names that warned are gone: `rp.analysis.spectrum.burst.demodulate` (`rp.analysis.burst.demodulate`),
  `rp.analysis.modulation.cumulants.classify` (`rp.sync.cumulants.classify`), and `rp.analysis.profile`'s `blocks`,
  `block` and `max_blocks` (`seconds`, `max_seconds`).
- **RPPS is licensed under the GPL, version 3 or later** (GPL-3.0-or-later), from this release; 0.5.0 and earlier stay
  MIT. A program that distributes RPPS, or a work based on it, does so under the GPL's terms.
- **`stream.dropped` counts source samples**, a radio's overruns and a threaded source's discarded blocks alike (it
  counted blocks for `Blocks.threaded(drop=True)`).
- `ldpc.min_sum(llr)` is `ldpc.propagate(llr)`: the layered schedule runs min-sum or sum-product (the definition's
  `"check"`, or the effort level's). `rpps._effort.iters(base)` is `scale("iters", base)`, `maxlog(base)` is
  `choice("maxlog", base)`.
- **A burst profile's `p.tx()` places the bursts:** a call gives the samples up to its burst's start (the gap before it),
  not the burst; `tx.flush()` gives the rest. Send the packets and write what comes out (`examples/profile_loopback.py`).
  `rpps tx --gap` is seconds, not samples.
- **pysdrlib 0.5 is required.** **Sample formats follow pysdrlib 0.5's names** (SigMF's: the bits of I alone): `cf32` is two float32 (numpy complex64,
  a `.cfile`), `cf64` complex128, `ci16t` int16 pairs (a gqrx `.cs16`), `ci8t` int8 pairs. What RPPS called `cf64` is
  `cf32`, `ci32t` is `ci16t`, `ci16t` is `ci8t`. `rpps rx/tx/survey/profile --fmt` defaults to `cf32`.
  Raw filter files (`import_fir`, `import_iir`, `read_table` `dtype=`) take the same names (`i8t ui8 i16t i32t` for the
  integers) or a numpy dtype with its byte order (`"<i2"`); a bare numpy code is refused (`"i8"` is int64 to numpy).
- `rpps.sync.acquire.refine_timing` is `rp.sync.track_timing(x, sps, beta, span=8, rounds=2)`.
- **The detection rides on each block:** stages read `meta.det` (and `Data.det`), the detection the block went through
  `Acquire` with, not `meta.stream.det`, which is only the latest. A stage of your own that read `meta.stream.det` should
  read `meta.det`; setting `stream.det` by hand still reaches blocks no Acquire stamped.
- **`ble/adv` receives packet by packet:** a burst step cuts the capture into packets and each is demodulated on its own
  (timing and carrier offset from its access address, found by a preamble step). Its runner gives a list, one output per
  packet, each with its own `stream.est`; `sync={"timing": {"method": "known"}}` is no longer needed.
- **Decode status comes with the decode; nothing of it stays on the code.** One loaded code can now decode on several
  threads (before, a thread could read another's status, and get its `failed` mask).
  - Through operators: `out = data / code`, then `out.errors` (per codeword: corrected bits or symbols, -1 where it
    failed). `Coding.errors` is gone.
  - Direct calls: `msg, errors = code.decoder.decode(x, status=True)` replaces reading `decoder.errors` after
    `decode(x)`. The same applies to `fsm.decode_batch(x, status=True)`.
  - CRC: `crc.ok` is gone; `crc.decode(bits, status=True)[1]` is `[0]` if it checked out, `[-1]` if not.
  - LDPC: `converged` is gone; it is `errors >= 0`, and `decode_codewords` returns `(hard, converged)`.
  - HDLC: `last` is gone; `decode(bits, status=True)` gives 0 or -1 per frame found, and `deframe(bits)` every frame
    with its FCS verdict and the aborts.
  - `Marker.errors` (the word's bit errors per frame) is on the decoded data: `out.errors`.
  - `Line.errors` is gone; a Manchester invalid pair is still marked in `out.failed`.
  - Turbo: `decoder.llr` is gone; `decoder.app(x)` gives the a-posteriori LLRs of the message bits (the decoded bits
    are `app(x) < 0`), as the BCJR decoders' `app` does.
  - fsm: the decided paths' output words come from `decoder.paths(x)` (bits, words), not from a private attribute.
  - A code implementation defines `_decode(x, ...) -> (output, errors or None)`; `_code.decode` wraps it.

### Added
- The `mm` timing step takes `biphase` (Manchester symbols, timed on their mid-symbol transition) and `interp`:
  RDS as a profile, built in code and run (`examples/e2e_profile.py`).
- **More of the stable API** (the Building on RPPS guide): `analysis.profile`, `source.Memory`, `waveform.classify`,
  `cumulants.classify`, `fsk.analyze`, `hopping.track`, `burst.demodulate` and `framing.frames` `find`, `cut`,
  `coherence`, `periods`: a change is called out, and a rename warns for a release.
- **`rp.sync.Lock.follow(x, at=pos)`:** the block right after a lock's, its symbols joining on with no symbol dropped
  or repeated at the seam, the carrier phase on the same branch of its M-fold symmetry; so a display gathering symbols
  over contiguous blocks locks only the new block (1.5 ms for 2500 samples, against 21 ms for `update` over 41000).
  `find` and `update` take `at` too; a block that isn't the next raises NoLock, and a timing jump over 0.3 symbol
  makes the lock stale.
- **Channels in shared memory:** `rp.source.ShmSink(name or [names])` publishes blocks (a channelizer's columns, one
  channel each) as pysdrlib shared-memory streams (`pysdrlib.shm.ShmStream`) at their positions, with each channel's
  centre, width, parent span and label for a view. Another process receives one like a radio,
  `rp.source.Device("shm@rpps.<name>")`. Example: `examples/channel_shm.py`.
- **`Device` follows a retune and ends when the device is lost:** a "freq" / "rate" event while streaming cuts the
  block there and starts the stream over at the new setting; pysdrlib's `err.Lost` ends the blocks (the last flushing,
  `device.lost` says why) instead of raising. `Device` also takes a target string (`"hackrf@SERIAL"`, `"shm@rpps.ch3"`,
  `"host/hackrf-0"`), opened with `pysdrlib.open` and closed by `close()`.
- **Load covers everything, and as one number:** `stream.load()` now times pipes (`/`, `*`: decoders) as well as
  stages, and a parallel region's workers; `stream.load(window=s)` over the last `s` seconds of signal;
  `stream.realtime(window=None)` the busiest thread's load (<= 1.0 keeps up).
- **GPU-ready parallel region, vendor neutral:** `rp.parallel.Parallel(..., xp=xp)` runs a region's kernels on an
  array module such as CuPy (CUDA or ROCm/HIP); `rpps._accel.device()` picks it (`RPPS_DEVICE=none|cuda|hip`). A plan
  uploads a batch once, downloads it once, and moves it explicitly around kernels that need numpy (`to:host`,
  `to:device` in `describe()`); kernel constants go to a device once (`Kernel.const`).
- **Positions stay true to time across a gap:** `Device` stamps each block from the radio's own count (pysdrlib's
  `index`), so samples it lost move `meta.pos` on, and every stage carries a gap in its input into its output positions
  (as it does a block `threaded(drop=True)` discarded). `stream.t0` is the radio's clock (`hw_time`) or the host's at
  the first sample, so `meta.time_of(k)` dates a live stream.
- **What an analyser shows of a lock:** `rp.sync.Lock` keeps its block (`lk.x`) and gives `decisions()`, `errors()`
  (per symbol: error vector, EVM and magnitude error as a percentage of the constellation's rms, phase error in degrees),
  `summary()` (EVM rms and peak, MER, magnitude and phase error, and from a fit of the symbols as kI I + kQ Q + c: IQ
  offset, gain imbalance and quadrature error), `derotated()` (x as the symbols see it), `matched(up)` (the matched
  filter between the symbols, `up` points a symbol: eye diagrams; one convolution read between the samples, its
  instants the symbols; `exact=True` the filter's matrix at every point) and `reference()` (the
  decided symbols through the ideal pulse). The measures are `rp.sync.quality.errors` and `summary` for any symbols.
- `Signal.channel()` gives the front end's `delay` [s] and `settle`: the output samples a new stream starts with before
  every filter is full (its start-up transient), so a display drops exactly those.
- **More effort knobs, measured** (`tools/effort_bench.py`: the lowest Es/N0 each chain decodes at, and its speed, per
  level). `max` decodes LDPC by layered sum-product (native `ldpc_sumproduct`: 0.19 dB over min-sum on DVB-S2 64800 1/2
  QPSK, 0.47 dB on 16200 3/5 8PSK, in fewer iterations), lists 4x the polar paths (SC codes list 4; 0.25-0.5 dB), and
  gives a turbo product code one more Chase bit (with 4x its iterations: 0.47 dB). `fast` halves the polar list and takes
  one Chase bit off. An LDPC definition may name `"check": "sumproduct"` itself.
- **Only the message kinds wanted:** `profile.kinds()`, `profile.rx(kinds=...)`, `Decoder(..., kinds=...)`,
  `ProfileInfo.kinds`, `rpps rx --kinds`: only those kinds come out, and only the steps they need run (their steps and the
  headers that drive them): unneeded branches are not built, a chain ends at its last needed step. LTE's MIB alone
  takes about half the time, DVB-S2's PL headers alone skip the LDPC (about 20x faster).
- **Decoded messages:** every frame a profile receives is also an `rp.profile.Message` (kind, fields, payload, crc_ok,
  sample, time, freq, quality), from `runner.take_messages()`, placed in the stream the runner was given. Link headers,
  HDLC, the DVB-S2 PL header, the LTE and NR channels emit them; DVB-S TS packets (with PID) and CCSDS transfer frames are
  cut by the runner (`"message"` on a step); failed frames come too, `crc_ok` False. `rpps rx --messages` prints them as
  JSON lines.
- **What a profile needs:** `"requires"` in every profile (baud, Fs, bw, min_samples, input, from_cf);
  `rp.profile.info(name, baud=, **params)` and `rp.profile.catalogue()` describe them (`ProfileInfo`).
- **`rp.profile.Decoder(name, Fs, offset, cf, baud, bw, **params)`:** a selected signal's samples to the profile's
  messages: shift, staged decimation and a fractional resampler to the profile's rate (an FM demodulator for AX.25's
  audio), the rate measured first where the standard leaves it open. `feed(samples, start=, time=)` takes blocks that need
  not follow on (an overlap is cut, a short gap filled, a long one starts over); `status` says "measuring", "searching",
  "locked" or "lost", why, and the load.
- `analysis.code.block.ldpc`: blind quasi-cyclic codes. `qc_generator` solves the generator's circulants from about
  k/z + 9 words (each word gives z equations; the reliable words solve, held-out ones check), `circulant_size` finds z,
  and `qc_checks` finds sparse checks in the generator itself: sums of two to four shifted parity blocks whose
  information dependences nearly cancel. An LDPC code's dense generator hides those from a word-level search unless the
  words are many.
- `Lock.update(..., recheck=True)` scores the other modulations the search tried on the same symbols and calls the
  lock stale when one fits better (a QPSK lock on 8PSK at 10 dB loses only some 5 dB of Es/N0).
- `rp.analysis.measure_band(x, Fs, freq, bw, cf)`: a band given by hand measured as `find_signals` measures what it
  finds (power, SNR, height, duty), as a `Signal`.
- `rp.wave.demod(..., kind="pm")`: the phase, carrier offset and phase removed, with peak and rms phase deviation.
- The stable API also holds `rrc_pulse`, `spectrum.cyclic` (`alpha_profile`, `features`, `ORDER_NAMES`) and
  `spectrum.scf.coherence`.
- `rp.sync.Lock`: a signal's symbols as a snapshot, for programs that seek, pause and retune. `Lock.find(x, Fs)` searches
  (raises `rp.errors.NoLock` with the reason), `lock.update(block)` follows rate, timing, cfo and phase on any later block,
  consecutive or not, with no search; `lock.stale` says when to search again; `lock.refine(longer)` searches the rate
  again on more signal. `Acquire` runs on it.
- `rp.sync.best_tau` runs the matched filter once and interpolates it (4-20x faster, the same timing); `best_tau`,
  `track_timing`, `matrix_mf` and `centres_in` are exported from `rp.sync`.
- `find_signals(nested=False)` leaves out bands that hold other signals; `Signal.id`, and `Survey.match(previous)` keeps
  ids from survey to survey.
- `rp.wave.demod(x, Fs, kind, bw)`: FM, AM, USB or LSB audio from one block, no state or delay, with FM offset and
  deviation, AM depth, and the tone and SINAD of a test tone.
- README: the API other programs can build on, and an import-cost test (no scipy, matplotlib or pysdrlib on `import rpps`).
- `analysis.spectrum.burst`: bursts of several kinds, each with its own preamble (a TDMA network's burst types each carry
  a unique word): when the bursts share fewer than `min_shared` symbols they are grouped by length, each group's own
  preamble found (`burst_kinds`), and every burst acquired on its kind's (`BurstResult.kind`, `Bursts.preambles`).
- **Speed: LTE and NR downlinks near real time.**
  - `polar_scl`, a C++ polar list decoder: about 20x the numpy one, the same paths and metrics. Polar's N is checked
    without building G.
  - NR's PDCCH decodes each aggregation level's candidates in one batch; the PDSCH's LDPC code is built once per size.
  - NR and LTE cell derotation from a two-table ramp, not an `exp` per sample.
  - LTE CRS channel estimation for every port and symbol in a few array operations; control-region maps cached.
  - Results unchanged: LTE outputs bit-identical on the band 13 capture.
  - NR: several times faster, about real time or better.
  - LTE: about real time at 15.36 MS/s (was 5x).
  - Cell search: the samples filtered and decimated once, each offset a turn (LTE) or a roll of their spectrum with
    half-size inverse FFTs (NR): LTE 470 ms -> 90 ms, NR +-60 kHz 520 ms -> 250 ms.
- **5G NR downlink to SIB1, through LEO Doppler (NTN):** the profile `nr/downlink` and `rpps.grid.nr` (15 kHz).
  - `NrCell`: PSS search over a wide carrier offset (default +-60 kHz), SSS, the block index and half frame from the PBCH
    DM-RS. Then every SS/PBCH block tracked by two second-order loops: the offset and its rate, the slot timing and the
    clock's rate. Out come whole slots from a frame start.
  - `NrGrid`: a frame per slot. `PBCH` (MIB and timing bits, polar), `PDCCH` (CORESET 0 and the Type0 search space from
    the MIB, CCE-to-REG interleaving, DCI 1_0 to the SI-RNTI), `PDSCH` (DM-RS, TBS, 16 and 64QAM, LDPC, the block's CRC).
  - `nr.tx`: a synthetic downlink, and `leo()`, a satellite pass (delay and Doppler from a circular orbit).
  - Tables `nr/coreset0_15_15`, `nr/type0_fr1`, `nr/pdsch_tdra_a`, `nr/mcs_pdsch_1`, `nr/tbs`. The SS/PBCH block, BCH and
    PBCH scrambling match py3gpp bit for bit (`tests/unit/vectors/nr_py3gpp_ssb.json`).
  - Through a 600 km pass at 2.185 GHz: every MIB and SIB1 over 3 s across closest approach, and at 46 and 50 kHz offsets.
  - On air (HackRF): two live cells at 15 kHz decode to SIB1, one in n5 (MIB 100/100, SIB1 41/42) and one in n25 (MIB
    100/100, SIB1 50/50).
  - The phase NR's upconversion gives each symbol (38.211 5.4): one cell applied it, one (sharing its carrier with LTE)
    did not. Given `fc` (the block's raster frequency), the cell search tells which (its offset measure is not fooled by
    it), and the PDSCH tries both, the CRC choosing.
- **DVB-S2 multiple input streams:** `dvbs2/mis`, one demodulator and decoder, then a branch per input stream. Branches:
  a control whose header is in the trunk drives steps in the branches (the PLS sets every stream's BBFRAME length). Link
  headers: `select` ({field: value}) keeps only the frames with those values (`skipped` counts the others).
  `dvbs2/normal` transmits multistream frames from each frame's `sis` and `isi` fields.
- **5G NR codes:** `nr_polar` (`block/polar/nr_pbch`, `block/polar/nr_dci`): the polar sequence and input interleaver of
  38.212, code size, puncturing and shortening, the sub-block and coded-bit interleavers, CRC-aided list decoding with
  the DCI's 24 ones and RNTI mask (`paths()` for a blind search). `nr_ldpc` (`block/ldpc/nr_bg1`, `nr_bg2`): both base
  graphs with every lifting set, a structured encoder, filler and the punctured 2 Z, the circular buffer at each
  redundancy version and the modulation-order interleaver; `segment()` and `base_graph()` for transport blocks. CRCs
  `crc24_nr_c`, `crc11_nr`, `crc6_nr`; tables `nr/polar_sequence`, `nr/polar_interleave`.
  Checked against py3gpp vectors (`tests/unit/vectors/nr_py3gpp.json`): LDPC and its rate matching, the CRCs and the
  polar encoder are bit-exact.
- **LTE downlink to SIB1:** the profile `lte/downlink` and the package `rpps.grid` (`grid` steps).
  - `grid.lte.LteCell`: cell search (PSS, SSS, carrier offset), then each half-frame's PSS tracked (the sample clock),
    the samples cut into whole half-frames from a subframe 0; acquired again when lost, zeros for what was missed.
  - `grid.lte.LteGrid`: a frame per subframe, its resource grid and the channel of ports 0-3 from the reference signals.
  - `grid.lte.PBCH`, `PCFICH`, `PDCCH`, `PDSCH`: the MIB and port count, the CFI, DCI 1A / 1C in the common search space,
    and the transport block a DCI 1A allocates (turbo, CRC-24A), with transmit diversity for 1, 2 or 4 ports. Each publishes
    what it decoded, so the profile's branches drive one another.
  - `grid.lte.tx`: a downlink (cell signals, MIB, CFI, a DCI and its PDSCH) to test with; the table `lte/tbs`.
  - `rpps rx --branch NAME`: a profile that branches gives that branch's bits.
- **Branches in profiles:** a last `{"branch": ...}` step fans the chain out into branches that read the same blocks
  (`rpps.profile.branch`), in order, each in its own stream; a header in one branch drives steps in the branches after
  it, at the trunk position of its fields; `frame` makes the branches read whole frames. Receive only.
- **Burst transmission in profiles:** `p.tx()` of a profile with a burst step is a `BurstTxRunner`: a call sends one
  burst, through steps built anew for it (no more `flush=True` a packet by hand), and gives the samples up to its start
  (`flush=True` or `tx.flush()`: the rest). The burst step places the bursts (`rp.sync.BurstTx`): `gap_s` apart, or at
  `at=` [s] (TDMA slots), with `ramp_s` raised-cosine power ramps, on a carrier each (`freq=`, or the step's `hop` list
  cycled) on a stream of rate `Fs`: MF-TDMA carriers may share a slot (they add), and a hopping carrier keeps the phase
  of one continuous oscillator. `tx.sent` records each burst's start, length and carrier. A preamble step with
  `"attach": true` sends its own waveform before each burst (`Preamble.attach_tx()`, a `rp.sync.PreambleTx`). `ble/adv` sends 1 ms apart.
  `rpps tx`: `--gap` is in seconds; `--hop`, `--rate-out`. Receiving MF-TDMA or hopping takes a channelizer before the
  profile (a channelized burst step is not built).
- **Burst demodulation in profiles:** a `{"sync": "burst"}` step; the steps after it are built anew for every burst
  (`rpps.profile.burst.BurstRunner`). A `{"sync": "preamble"}` step finds each burst's preamble, its waveform made by the
  profile's own transmit side; on real input (FSK) by the correlation coefficient, with the offset level taken off. Known
  timing takes an `anchor` (a preamble's find). `rpps rx` takes runners that give lists. Live BLE channel 37: every
  packet the hand-written receiver (projects/ble) gets, and 4 more of 106.
- `rp.sync.Burst`: a stream cut into the bursts that rise out of its noise floor, each a `Data` of its own stream at its
  absolute position, so what follows acquires every packet fresh. `Blocks` and `Pipeline` run what follows on each burst
  (a stage may now give a list). Its floor is taken from the noise windows alone (`quiet`), so bursts filling nearly
  all the air are found; zero windows (padding) count as the quietest noise.
- `rp.sync.Preamble`: a burst's preamble by a known waveform (normalized correlation) or its repetition (Schmidl & Cox),
  with the carrier offset the repetition gives, optionally taken off.
- `rp.sync.ToneLock`: an oscillator locked to a pilot, mixing at a harmonic (FM stereo's 38 kHz from 19 kHz; ATSC's pilot
  to DC); windows at absolute positions.
- A source checkout warns on `import rpps` when the in-place `rpps._native` was built from other C++ sources than
  `csrc/rpps_native` has now (`rpps._accel.stale`); rebuild with `python tools/builder.py -c`. Installed packages are not checked.

### Changed
- **`Survey.match` ids are a signal's own:** a signal missing for a survey or a few (`hold`, 8) gets its id back when it
  returns, and a new signal takes an id never used before in the chain, so signals coming and going never renumber the
  others (`survey.lost`, `survey.next_id` carry it on).
- `stream.busy` holds each operator's own time (what it runs inside it is counted for the inner operator, not twice)
  and includes pipes.
- `rp.source.Sink` leaves scaling to pysdrlib's `FileSink(scale=True)` (the inverse of `File`'s) instead of its own:
  the same bytes in every format.
- **Documentation in one place per kind, built with Zensical:** the site (https://anonoei.github.io/RPPS/) has guides
  (`docs/guide/`: the data model, receiving, profiles, definitions, unknown signals, real time, building on RPPS) that
  embed the tested `examples/` scripts, and an API reference rendered from the docstrings by mkdocstrings, replacing
  pdoc. The design that was README.dev.md is in the package docstrings (`rpps.base`: model, rule, categories,
  contracts, type tags, streaming rules; `rpps.sync`, `rpps.profile`, `rpps.parallel`, `rpps.analysis`, `rpps.wave`,
  `rpps.symbol`, `rpps.grid`, `rpps._effort`); its workflow parts are `docs/contributing.md`, the roadmap
  `docs/roadmap.md`, config/README.md `docs/guide/definitions.md`. README.dev.md, `src/rpps/README.md`, the
  subpackage READMEs, `examples/README.md` and `pdoc_templates/` are gone. The `docs` extra is zensical and
  mkdocstrings-python; `python tools/builder.py -d` builds into `site/`. `builder.py` moved to `tools/`.
- **For agents:** AGENTS.md, and `llms.txt` / `llms-full.txt` on the site (AGENTS.md, every
  package docstring and every public signature in one file), generated by `tools/gen_docs.py`.
- `examples/integrating.py`, shown in the Building on RPPS guide: a `Lock` followed across blocks, and a `Decoder` from a
  band at another rate and offset to `Message` records.
- Python blocks in README.md and `docs/` run in the tests (`tests/unit/test_docs.py`), as do checks that every example
  is shown and every package has a docstring.

### Fixed
- **`framing.frames.find` no longer frames noise:** one loud sample or a few positions coherent by chance passed as a
  unique word (65536 random QPSK symbols at 10 dB gave a "period" in 21 searches of 30, a different one each time).
  Products are clipped, and a word is taken only when chance could not have made it over every position and candidate
  period (`false_alarm`, 1e-3); with many frames the per-position threshold comes down, so real frames are found more
  often (13 frames at 10 dB, 0 dB over 65 frames), but never under `min_coherence` (0.2): a structure a few percent of
  frames share (pilot blocks at a short lag) is significant over thousands of frames, and not a unique word.
- **`find_signals` on a crowded band:** a signal a small gap from a louder neighbour was measured against the
  neighbour's level, not the gap's, and dropped out of some surveys; and the receiver's roll-off reaching just past
  the band edge was reported as a narrow signal with a negative SNR.
- `rp.source` refuses a pysdrlib older than 0.5 (ImportError naming the version and the fix): its format names
  differ ("cf32" was two float16), so a capture was read as noise and nothing locked.
- Eye diagrams (`rp.viz.eye`) are upright (they were drawn upside down), take a block with no whole trace (a stream's
  short last block), keep their alpha in range with few traces, and `eye.Q` updates with Q; a debug print is gone.
  `examples/e2e.py` and `e2e_mat.py` draw in rpps' dark style again (`rp.viz.subplots`, `rp.viz.styled()`).
- `analysis.spectrum.waveform.classify` judges the envelope of bursts inside them by the smoothed power
  (`waveform.on_samples`), not by each sample's: filtered PSK in bursts was called constant envelope, its dips between
  symbols dropped.
- `analysis.modulation.cumulants.classify` takes about 2 ms instead of 0.5 s: the moment-cumulant formula merges
  partitions with the same moments once (C84: 109 terms, not 4140), each candidate's theory is computed once, and the
  power share is fitted for every share at once.
- `analysis.spectrum.burst.demodulate` and `framing.frames.bursts`: a given `baud`, `mod` or `beta` narrows each
  burst's acquisition instead of being searched for again (the rate was searched on every burst even when given).
- `rp.sync.Lock.find`, `update` and `refine` raise `NoLock` with a reason for whatever holds no symbols, never numpy's
  errors: samples all zero ("no signal: the samples are all zero"), NaN or inf ("not all finite"), a rate of 0 when any
  line is taken (a constant), estimates that come out non-finite ("nothing like symbols here"). Their arithmetic runs
  under its own numpy error state, so a caller's `np.seterr(all="raise")` no longer turns an underflow into a
  `FloatingPointError`. `update` on zeros now says "all zero" (it said "fewer than 16 symbols").
- `rp.analysis.spectrum.scf.coherence` of silence (all-zero samples) is 0, not NaN with a 0/0 warning (an empty channel
  next to a signal already read 0); samples that are not finite are a `ValueError` saying so.
- `rp.analysis.spectrum.cyclic.features` likewise: silence has no lines whatever `np.seterr` says, samples that are not
  finite are a `ValueError` saying so, and a sequence varying only by rounding (an exactly constant input) no longer
  shows a symbol-rate line found in its residue.
- `rp.sync.BurstTx` (a burst profile's `p.tx()`): a burst added after `take(flush=True)` with an `at` before the
  flushed end failed inside numpy. A flush now ends the stream: the next burst starts a new one, its `at` from that
  stream's start (`sent` is still readable until then); a start in samples already handed out is refused by name.
- `rp.profile.Decoder.feed`: a step back of more than the block (a seek without `reset()`, file playback) was cut as an
  overlap, so every block was dropped until the index passed the old one; it now starts over. A long gap or a seek
  gives the frames the profile held instead of dropping them. `reset()` and a restart forget the block times and the
  last good message (messages took times from the old stream, `status` said "lost" from it).
- **Faster `Lock.update` and `wave.demod`** (a display following a signal every frame):
  - `best_tau` reads each candidate timing's symbol instants off the matched filter with a 12-tap windowed sinc instead
    of upsampling the whole output 16 times by FFT: `track_timing` about 5x faster (8 -> 1.5 ms a block of 8192 samples
    at 20 samples a symbol), and a followed rate no longer biased by the linear read between upsampled points (50007 ->
    50001 Bd on a 50 kBd signal).
  - `sync.candidates` reads each constellation once per config search path: a recheck no longer finds the files every block.
  - `wave.demod` skips the channel filter when `bw` is Fs and the audio filter when `audio_bw` is Fs/2 (the whole span),
    filters the audio on the half spectrum, and keeps complex64 input in single precision: FM over the whole span 20 -> 4 ms
    for 50000 samples.
- `analysis.spectrum.burst`: a long burst type (thousands of symbols, where the gate can open tens of symbols from the
  start) got no preamble of its own and was acquired on another kind's; `burst_kinds` now aligns with a near and a wider
  search. A burst far off carrier (a large share of a turn a symbol) was acquired on data; each burst's blind carrier
  offset now comes off before its preamble search, and the reported `cfo` includes it.
- `analysis.code.block.ldpc.qc_generator` refused words whose information bits include constants (a header's): it now
  solves with those unknowns free and lets the held-out words judge.
- An HDLC frame step flushed with fewer bits held than a flag raised instead of giving nothing.
- `analysis.code.block.linear.sparse_checks` returned nothing when given fewer than k + 16 words (all went to the solve,
  none were left to verify on). It now keeps some aside first.
- Pipelined (`.pipelined`, `.threaded`), a stage after `Acquire` could take a refinement made for a later block, its
  detection or its sps, depending on the threads' timing: the output differed from run to run.
- `sync.time.Mat` dropped a symbol when a refinement moved the timing a little earlier: it now moves to the nearest
  point of the refined lattice, not the first one after.
- `analysis.spectrum.waveform.on_off`: the period of bursts much shorter than their frame came out as the smallest lag
  searched (inside a burst the autocorrelation is near 1 at every lag). It is now the earliest true peak, within 10% of
  the highest, past the autocorrelation's first dip, per lag over its overlap, searched up to half the record (at most
  0.5 s). The power is smoothed over at least 32 samples (a narrow cut's symbols swing at 2 us).

## 0.5.0 (2026-11-20)

### Breaking
- `rp.analysis.find_signals` is gone: `rp.analysis.survey(x, Fs, baud=False)` gives the same signals (`nested=False`
  is now `survey`'s).
- The names that warned are gone: `rp.analysis.spectrum.burst.demodulate` (`rp.analysis.burst.demodulate`),
  `rp.analysis.modulation.cumulants.classify` (`rp.sync.cumulants.classify`), and `rp.analysis.profile`'s `blocks`,
  `block` and `max_blocks` (`seconds`, `max_seconds`).
- **Loaders take one reference**, the path below the resource: `rp.code.load("conv/k7_171_133/3_4")`,
  `rp.link.load("crc/crc32_mpeg2")`, `rp.signal.filters.load("pulse/rrc/0p35")`. A loaded code is named by that path
  (`"rs/204_188"`), not its family folder.
- **`rp.symbol.load` reads definitions only** (`"psk/qpsk"`); shapes by name come from `rp.symbol.generate("16QAM")`.
  `load_or_generate` is for names a detector hands over.
- **Definition aliases are gone.** Definitions now have parents (`"extends"`, `"abstract"`) and tags
  (`rp.tags()`, `rp.tagged("dvb-s2")`, `rpps ls --tag`):
  - `constellation/dpsk` is gone: DPSK is a constellation after a differential step.
  - `sequence/recurrence/dvb_energy` is `sequence/recurrence/dvbs2_bb`.
  - Convolutional codes have one set of keys for encoder and decoder (the split form is gone).
  - Linear codes take `"n"`, `"k"` (not `"code": [n, k]`).
  - `profile/dvbs` takes the code rate as a parameter; the per-rate profiles pin it.
- **Profile steps name what they load:** `{"code": "conv" | "block" | "interleave", "name": ...}` instead of
  `{"code": "fec", "type": ..., "name": ...}`; a filter step is `{"signal": "filter", "name": "fir/..."}`; a puncture sync
  is `{"sync": "puncture", "conv": ...}`. Your own profiles need the same change.
- **`rpps.analysis` is a tree:** `spectrum/`, `modulation/` (`detect` was `modulation.py`), `sequence/`, `code/conv/`,
  `code/block/` (`linear` was `block.py`), `code/interleave` (was `interleaver.py`), `framing/` (`frames` was
  `framing.py`). No old paths are kept; the top-level helpers (`profile`, `detect`, `find_signals`, `survey`, `psd`) are
  unchanged.
- **Renamed in `rpps.analysis`:**
  - `spectrum.cyclic.spectrum_floor`
  - `sequence.recurrence.bit_windows`
  - `code.conv.tcm.label_windows`
  - `code.interleave.recurrence_z`
  - `spectrum.waveform.on_off`
  - `framing.telemetry.TelemetryFrame`
- **GF(2) helpers live in `rpps.math.gf2`:**
  - `berlekamp_massey` returns `(polynomial, length)`, plus `pdivmod`, `pmul`, `pgcd`, `porder`, `fwht` and `rank_ints`.
  - `code/matrix.py` is gone: use `math.gf2.parity_to_gh` / `gh_to_parity`.
  - `utils.inth.binary.entropy` is `math.bits.entropy`.
- **Removed:**
  - The real-time spectrum viewer (`viz/rt`, `viz/ot`, `viz/blit`, `viz/dialog`) and `analysis/stft` (use `analysis.psd`).
  - `base/buffer`, `source/err`, `convert.read_array`, `errors.DecodeError`.
  - `Signal.baud` (use `width`).
- **Kernels moved:** the kernel protocol (`Form`, `Batch`, `Kernel`) is `rpps.base.kernel`, and `parallel.kernels` is
  gone. Operator control (`publish`, `anchor`, `of`, `Control`) is `rpps.base.control`.
- `rp.viz` no longer sets a global matplotlib style on import.
- `tests/examples` moved to `examples/`, and `tests/dev` and `tests/prop` were removed.

### Added
- **Packet links from definitions:** line codes (NRZI, Manchester, bi-phase), sync markers, header FCS, and streaming
  HDLC. New profiles: BLE advertising, Mode S / ADS-B, AX.25 AFSK1200, CCSDS TM (RS and concatenated).
- **`rpps tx`:** a profile's transmission to a file. `rpps rx` and `rpps show` were also added.
- **Codes:**
  - LDPC with layered normalized min-sum.
  - Turbo product codes (Chase-Pyndiah).
  - Polar (SC, list, CRC-aided).
  - Reed-Muller, Reed-Solomon dual basis, and CCSDS turbo.
- **Sources:**
  - `Source.ppm`, which corrects Fs and cf for the radio's reference error.
  - `Source.REP` / `APPLIED`, and `profile.rx(source=src)`.
  - SigMF and WAV in, WAV out (`rp.source.write_wav`, `WavSink`), and TCP/UDP sources.
- **Signal processing:**
  - `rp.Tee`, which runs one stream through named branches.
  - `rp.signal.baseband`.
  - `sync.CPSync`, OFDM timing from the cyclic prefix.
  - TLL timing.
  - Effort levels (`rp.set_effort`).
- **Blind analysis:**
  - Cumulants, spectral coherence, matrix pencil, FSK / CPM / PM, and impairments.
  - Scramblers and linear recurrences.
  - Turbo constituents and interleavers, polar frozen sets, LDPC reconstruction, TCM checks.
  - Hopping, DSSS, telemetry framing, separation and cancellation, and the catalogue.
- **Faster:** native FIR / IIR / frequency shift, polyphase TX, a thread pool, cached code tables, and blind search in
  about a third of the time.
- `examples/`: one runnable script per recommended way of using RPPS, run by the tests.

### Changed
- `import rpps` no longer imports pysdrlib; File, Device, Sink and the formats import it when used.
- The data path no longer imports `rpps.analysis`.
- The TPC decoder follows Pyndiah: more iterations no longer hurt.

### Fixed
- SigMF sources unmap their data file on close, so Windows can delete it.

## 0.4.1 (2026-11-17)

### Changed
- Wider analysis library, modulations, FEC and scramblers.

## 0.4.0 (2026-11-13)

### Breaking
- `rp.analysis.find_signals` is gone: `rp.analysis.survey(x, Fs, baud=False)` gives the same signals (`nested=False`
  is now `survey`'s).
- The names that warned are gone: `rp.analysis.spectrum.burst.demodulate` (`rp.analysis.burst.demodulate`),
  `rp.analysis.modulation.cumulants.classify` (`rp.sync.cumulants.classify`), and `rp.analysis.profile`'s `blocks`,
  `block` and `max_blocks` (`seconds`, `max_seconds`).
- Packages renamed: `serial` is `source`; filters, samples and channel are `signal`; `mod` is `symbol`; `coding` is `code`.
- `chain` is gone: a whole signal is a profile (`rp.profile.load`), with header-driven control.
- Sync estimators are block-rate loops, with per-sample loops as the fallback.
- Requires `pysdrlib>=0.4.3`.

### Added
- Optional C++ kernels (`rpps._native`, pybind11) with Python fallbacks.
- The frame-parallel runner, and batch / vectorized kernels.
- FEC definitions for P25, DMR, LTE, ATSC, BLE and Wi-Fi; a CRC of any width and length.
- Remez filter design, a chunked polyphase resampler, Oerder & Meyr estimation, and a least-squares equalizer.
- Signal quality, signal finding, the signal survey and its CLI.
- `projects/`: worked receivers on real signals.
