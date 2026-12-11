# Changelog

RPPS is 0.x: a minor version may rename or remove things, and old names are not kept as aliases (except the stable API
in the Building on RPPS guide, which warns for one release). Every release lists what breaks under **Breaking**, with
what to use instead.

## 0.11.0 (Unreleased)

### Radios

- Fixed: `rp.source.DeviceSink` (`rpps tx`, `rpps reply`) could cut off the end of a transmission: closing it dropped
  what the radio had queued (up to a quarter of a second, more over a server). It now waits for it to go out; a `with`
  block left by an error or Ctrl-C still drops it (`close(drain=False)`).
- A radio's converter at full scale is said even where the samples can't show it (a strong signal outside the band, with
  a software down-converter): `stream.overload`, `stream.overload_at`, an `overload` stream event, and `rpps monitor`
  says it.
- `rp.source.Device(notch=)` and `--notch FREQ[:WIDTH]` take a strong signal out of the stream.
- A sample rate the radio is expected to lose samples at is warned of.

### Mode S between the samples

- `adsb/mode_s` reads frames wherever they fall between a 2 MS/s receiver's samples: half a sample off it read none,
  at any signal level. At 30 dB it now reads every frame at any offset (frames 2 us apart or more); under that, where
  two transmitters' pulses share a sample, 97 in 100 or better. More frames at every level (12 dB, a quarter sample off:
  138 of 200, was 48). Costs: about 640 frames a second that fail their parity on noise alone (was 220), and
  3.3-4 MS/s through busy air (was 4; a 2 MS/s capture).
- Profiles of many short frames (`adsb/mode_s`, `dme`, `ieee802154/frames`, `acars/vhf`, `p25/tsdu`) receive faster:
  `link header`, `code marker` and `code line` take all of a block's frame starts in one call (an operator's
  `decode_frames`) instead of the block being cut at each. The same output, messages and positions.
- New `sync timing` method `preamble` (`rp.sync.time.PreambleTiming`): frames sent whenever there is one, the symbol
  grid placed anew at every preamble the samples correlate with, the frame's start published as `sync delimit` does.
  With `pairs` (pulse position bits), a frame whose pulses spill into their neighbours is decided as a sequence
  through the pulse its own preamble was received with (kernel `pair_path`), and a shorter frame does not hold off
  the one sent after it. With `above` (an on-off envelope), a preamble's pulses stand that many times over the
  receiver's quiet level, so noise taking the preamble's shape is not a frame; `adsb/mode_s` sets 3.5.
- `code line` takes `check` (`rp.code.Line(..., check=False)`): equal halves of a Manchester pair do not fail the frame.
- New pulse `rect/sample` (no receive filter).
- `template/ook_burst` times each packet from its sync word with it: half a sample off it lost one packet in three.
- **Breaking:** `adsb/mode_s` runs at `sps` 4 by default (was 1): give `sps=1` to transmit at 2 MS/s. Its `delimit`
  and `agc` steps are gone; the step publishing the frames is still `preamble`.

### Meteor offset QPSK

- `meteor/lrpt_oqpsk` reads wherever the signal starts: depending on that, neither `quadrature` value read it. A quarter
  turn of offset QPSK's carrier is also half a symbol of timing, so either rail can come out a symbol early.
- `sync puncture` takes `rails` (`rp.sync.Puncture(..., rails=True)`): each rail a symbol late is tried too.
- **Breaking:** `meteor/lrpt_oqpsk` has no `quadrature` parameter.

### VDES bursts under noise

- `vdes/ter_*` read nothing with noise 40 dB or less under the signal, and read at 60 dB: the burst was cut where the
  power rose, after the start of the syncword's waveform. `rp.sync.Preamble` with a shaped complex template now finds
  it with the tail ahead of its first symbol cut off (any burst and preamble profile gains this).
- `vdes/ter_*` search their 4th power's line within 0.005 cycles a symbol: 2 bursts in 40 were lost to noise taken for
  the line.

### Bursts

- Fixed: a burst the stream ended in lost its last samples short of a detector window, and with them often a packet
  (`template/ofdm_burst` read nothing when the capture stopped with the signal).

### Over the air at 30 dB

- Fixed: `btbr/fhs`, `sco`, `dv` and `ev` read little or nothing with noise on the signal: the burst gate started inside
  the access code (`sync burst` keeps 32 samples before it).
- Fixed: `dmr/voice` had bit errors in the first burst after quiet; its timing is estimated over 1024 symbols (213 ms).
- `ais/vhf` and `vdl4/gfsk` transmit their training sequence and one flag a side, as their standards have it, and
  `vdl4/gfsk` no longer loses frames of a clean signal. HDLC frame definitions take `training` (bits sent before the
  flags) and `idle` (flags either side besides a frame's own).
- DVB-SH transmitters start the time interleaver with pseudo-random units in its delay lines, as a running one has
  (`"fill": "random"` of a `forney` interleaver), not zeros, which made spikes of whole OFDM symbols. A frame given
  less data than it holds is still zeros there.

### Testing a profile over the air

- `rpps check --air` can also drift the carrier (`--drift`), delay by a fraction of a sample (`--delay`) and set the
  sample clocks apart (`--clock`), and from Python go through a channel stage (`air={"channel": ...}`). An unknown key of
  `air` is an error.

### FFT

- `rpps.math.fft` runs on pysdrlib's FFT in place of its own kernel (bit-identical on the powers of two it had, and as
  fast). It takes every length 8 M, M of no prime factors but 2, 3 and 5 (24, 96, 120, 8640...), where it used
  powers of two from 64 and numpy for the rest: single precision at those lengths is 4 to 6 times numpy's rate.
  pysdrlib is now a build requirement. `rpps.math.fft.SHORTEST` is gone; `kernel_takes(n)` says what runs on the kernel.

### FFT: real input, and a stale build

- New `rpps.math.fft.rfft` (as `np.fft.rfft`, plus `out`) on pysdrlib's real-input FFT, for real samples of 16 M points, M
  of no prime factors but 2, 3 and 5: about 15 times numpy's rate in single precision, 2 to 5 in double. The
  correlations, `sync.rate`, FM and PM analysis, spreading-code spectra and the overlap-add `signal.filters.convolve`
  of real signals use it (convolution 1.5 to 1.8 times faster). Complex input and other lengths are numpy's.
- `rpps._native` is reported stale when pysdrlib's FFT headers changed since it was built, not only RPPS's own sources.

### 802.11 on real air

- Fixed: `ieee80211b/long` could take the carrier from a side line of the chips' 4th power (every 250 kHz, from an echo
  and the repeating Barker word) and read almost nothing of real packets. The carrier step now searches +-125 kHz.
- Fixed: real transmitters that filter their chips to the chips' own bandwidth gave `ieee80211b/long` no timing at all.
  Oerder & Meyr (`sync timing`, `rp.sync.time.OerderMeyr`) takes a spreading code (`sequence`, `code=`) and times by
  the despread power where there is no chip line.
- Fixed: at 5.5 and 11 Mb/s `sync spread` moved its chip alignment on the CCK payload, losing the end of packets.
  New `hold`: windows agreeing after which the alignment stays.
- New `ieee80211b/short`: 802.11b with the short PLCP (header at 2 Mb/s), with `header/ieee80211b_plcp_short` and
  `scramble/feedthrough/ieee80211b_short`. A header's `preamble` takes `zeros`.
- Fixed: `rpps trace` on a capture took 1 sample a symbol where none was given, not the profile's, and could blame the
  wrong step.
- Fixed: `crc4_ieee80211ax`, HE-SIG-A's and EHT U-SIG's check, was the wrong polynomial: it is the first 4 bits of
  HT-SIG's CRC-8. Real HE headers passed 1 time in 16, by chance. CRC definitions take `keep`.
- Faster: a burst profile that ends in branches (`ieee80211a/ofdm`, `ieee80211n/ht_mixed`, the TETRA uplinks, `uat/adsb`)
  built its receiver anew for every burst; it is now reused. On a busy 5 GHz channel `ieee80211a/ofdm` takes half the
  time and `ht_mixed` a third.
- Faster: `sync burst` measures window powers with less work.
- `ieee80211b/long` and `ieee80211b/short` run at 2 samples a chip (22 MS/s, was 44): as good, and less work.
- `rpps monitor` tries Wi-Fi's common channels (2.4 GHz 1, 6, 11; 5 GHz 36-48, 149-165) without waiting to identify
  them: `ieee80211b/long` and `ieee80211a/ofdm` have `requires` `channels`.
- `ieee80211b/long` and `header/ieee80211b_plcp` check the PSDU's CRC-32: a frame is good, and given out, only when it
  passes. New `rpps.sync.spread.despread_power`.

### Radio gain
- `rp.source.Device(lo_offset=)`, `--lo-offset` and the page's **DC leakage**: the LO off the frequency, so the radio's
  DC spike is outside the band (pysdrlib's `set_rx_lo_offset`).
- `auto` (`rp.source.Device(rx_gain="auto")`, `--gain auto`) searches over a tenth of a second a step, so bursts are seen,
  and sets 6 dB under the highest gain that doesn't clip (`rp.source.settings.source`). `track` and `track-snr` search
  the same way.
- `rpps serve` starts a radio on `auto`.
- A gain changed while receiving (`track`, `track-snr`) is noted at `meta.stream.gain_at`, and `rpps monitor` and
  `survey --watch` start their noise floor again there: the step could read as a signal over the whole band.

### Boxes in the workbench
- Boxes are drawn by hand (on a spectrum or a waterfall) or found by **Survey**, and are kept: numbered on the views,
  listed under them, each cut out or removed on its own. A box is cut with its time as well as its band.

### Burst time plans
- `rpps serve` has a **Bursts** tab (experimental): every burst of a file on time against frequency, its systems and
  their channels, each system's time plan learned and drawn folded on its frame, and saved as a plan definition. It is
  the workbench with these added: **Demodulate** puts a system's receive steps in the chain, and each step after runs on
  each burst.
- `rp.analysis.burst.Trial.cut_steps()` gives the step that cuts a system's bursts out, whatever their modulation, and
  `rp.analysis.chain.Chain.set_steps` puts a list of steps in place of a chain's.
- `rp.analysis.burst.Group.records()` gives a system's bursts as `learn_plan` and `check_plan` take them, and
  `Group.index` says which bursts of the inventory it holds.
- `rp.analysis.burst.learn_plan` finds the whole period of a pattern that also holds together at a divisor of it (a hop
  sequence, slots of one length): it took the shortest.

### Fewer false boxes
- `rp.analysis.survey(x, Fs, band=(low, high))` (`rpps survey --band LOW HIGH`) looks only inside a band, for samples a filter has been through. The
  workbench's **Survey** and **Search** pass what a low-pass or channelize step before them left: behind a sharp low-pass
  they listed dozens of boxes of its stopband and the noise it passed.
- A short burst that repeats (a Bluetooth advertisement) is one box, in a survey and a monitor: it was cut at the ripple
  of its own spectrum into several narrow ones.
- A survey (`find`, `Finder`, `rpps monitor`, the page) makes one box of the pieces of a narrow keyed signal: a burst of
  unshaped FSK read as its tones, what is between them and its skirts. Boxes are joined only where they are on at the
  same times, side by side and under 150 kHz together (`rp.analysis.settings.read.JOIN_*`).
- A streaming survey (`Finder`) reads a bursty signal's SNR from the frames it is on at every step; between readings it
  could be off by 10 dB.
- A strong burst's sidelobes (12 dB and more under it, beside it, on when it is) are not boxed as signals of their own.
- `rpps monitor --keep` also keeps the samples of a bursty signal it never gets to identify, so it can be opened in the
  workbench.
- `rpps monitor` leaves out clicks: weak bursts boxed over nearly the whole band, whole or as what is left either side of
  a signal (`rp.analysis.settings.monitor.CLICK_*`).
- `rpps monitor` also leaves out what stands little higher than the whole band does while it is on (a burst of noise
  across the receiver, of which the survey boxed whatever part it found): `Finder.band_rise`.
- `rpps monitor` makes one signal of a flat burst the survey cut in two (`join_halves`); each half had an id of its own.

### Monitor: one id a signal, fixed channels at once
- `rpps monitor` gives a signal one id for the run: boxes are matched by how their bands overlap, a box inside a
  signal's band is a piece of it (unless it stays where it is: a carrier of its own), and ids are not forgotten. On
  five minutes of a 2.4 GHz band: 58 ids, from 906. `offset` and `width` in the signals file now follow a signal's
  boxes slowly, and stay put once it has a `demod`.
- Identifying is faster, most of all in `rpps monitor`:
  - A `try` step's screen takes headers whose payload is sent least significant bit first: `btbr/edr`'s eSCO search
    (64 clocks by every length) is some seven times quicker.
  - `requires` `band` for ATSC, DAB, DVB-T and T2, ISDB-T, UMTS and cdma2000: none is tried on a signal outside their
    bands where the capture's centre frequency is known (`rp.profile.settings.catalogue.BANDS = False` tries all).
  - A radio's identify processes use one kernel thread each (`rp.analysis.settings.monitor.IDENTIFY_THREADS`).
  - A signal read and left unnamed is not identified again unless it is 6 dB stronger (`RETRY_DB`), and what overlaps
    one waits for what does not. `requires` `band` for NR leaves it out of the 2.4 GHz ISM band.
- `rpps monitor` removes a receiver only while one goes on losing a tenth of the stream (for ten seconds), and then
  that one: a stall of a second no longer costs a signal minutes.
- A box identify named for the signal beside it, which a receiver already has, is listed unnamed, not as that signal
  again.
- `rpps monitor` stops in under a second on a radio, or on Ctrl-C: identify under way is dropped, and the receivers do
  not work through what waits for them (`Monitor.close(finish=)`, `rp.profile.Receiver.close(timeout=)`).
- A profile may name the carriers it is always on (`requires` `channels`; `rp.profile.channels(cf, Fs)`), and the
  monitor tries those directly: Bluetooth LE advertising, ADS-B and AIS are received in about a second, not after the
  survey and identify get to them.

### Docker
- `docker/`: a Dockerfile of the released wheel and one built from the checkout (`Dockerfile.source`), compose files
  that run a monitor of a radio, add its page (`rpps serve`) or hand it a GPU, and a guide. The image has what a GPU is
  reached through. It replaces the `Dockerfile` at the root and its `gpu` and `nvidia` targets.

### Long monitor runs
- Fixed: `rpps monitor` on a wide live band ran out of memory within minutes. Memory it had freed stayed with the
  allocator (gigabytes after a few minutes at 32 MS/s): it is now given back as it runs, by the identify processes too.
- `rpps monitor` finds a signal's entry at once, however many it holds: with a thousand it spent a quarter of a block's
  time on that, and lost samples for it.
- Fixed: `rpps monitor` stopped with `OutOfMemory` when memory ran short just as it started a receiver.
- A radio's monitor identifies a second signal at once only where memory holds it
  (`rp.analysis.settings.monitor.IDENTIFY_BYTES`).
- A code search over many frequencies (a profile's long pattern, such as GPS L2C) holds only the delays it searches:
  several hundred MB less, the same results.
- Fixed: `rp.profile.Receiver` kept the queue, pipe and thread of every signal it had ever received, and started a
  new filter bank and its thread each time it received again after having nothing to.
- Fixed: a radio's signal too wide for the filter bank could be 40 s behind, in gigabytes of shared memory, where blocks
  are long (a wide stream). It is now at most `LIVE_SECONDS` behind, in at most `rp.profile.settings.receive.RING_BYTES`.
- Fixed: `--pcaps` kept a file open for every signal ever received. A signal received again adds a section to its file.
- Fixed: `status.jsonl` wrote every ended receiver's status again each second (gigabytes over a day). A status is now
  written when it changes.
- A profile's `requires` may name the radio bands it is used in (`band`), and a search leaves it out for a carrier
  outside them: DME is no longer "received" on a 2.4 GHz band, nor GPS searched for there. Set for DME, GPS, ADS-B, AIS,
  Bluetooth and Bluetooth LE; `rp.profile.settings.catalogue.BANDS = False` for recordings made through a converter.
- `rpps monitor` takes a narrow box inside a running receiver's channel as a piece of its signal (not identified, and not
  received twice).

### A page in the browser (experimental)
- `rpps serve <folder>`: a `rpps monitor` folder in a browser, as it runs or after: a frequency-time map of its signals,
  a table of what each is, and the messages of the one chosen. A new package, `rpps.ui`, and extra, `rpps[ui]`
  (websockets).
- `rpps serve <file>`: the workbench, for I/Q samples, symbols or bits: each layer seen as it is (spectrum, waterfall,
  I/Q, constellation, raster, hex, messages), searched for what is in it, steps applied one on another (suggested by the
  search or picked from a filtered list), changed in place and reordered by dragging, saved as an ordinary profile
  (`--dest`). `rpps serve` alone opens a file from the page. There is no password: it listens on this machine alone.
  **Search all** builds the chain, search after search; symbols are rotated by dragging their constellation, which is
  marked with each point's bits; the spectrum of samples or symbols is inverted with a button.
  **Packets:** bits are cut into frames (a shipped marker, a known or constant sync word), and messages read for their
  types, fields and check, with a button that adds the header verifying the CRC and naming the fields.
- `analysis.chain.Chain`: samples, symbols or bits and the steps on them, searched and built from a script as the
  workbench does it (`search`, `apply`, **Search all** as `build`, `cut`, `rotate`, `start_from` a profile, `save`).
- `analysis.Region`: a band and a time of a capture, for the survey's signals in it (`of`) or to take it out of the
  samples (`span`, `steps`).
- `analysis.burst.keyed(x, Fs)`: two-tone FSK and on-off keyed signals, bursts or steady, with the steps to their bits
  (`Trial.symbol_steps`). The workbench takes them from samples, each burst a message.
- `rpps serve`: what is running is shown with its time and what it is trying, and can be cancelled (a cancelled
  "Search all" keeps what it found). A footer says the version and whether the server is there, a banner when it is not.
  Plots arrive in a third to half the time (the socket no longer compresses).
- `analysis.chain.Chain.search` and `build` take `progress` (rp.events); `chain.Kind` names what a layer holds.
- "Search all" is faster where nothing is keyed (a QPSK file: 79 s to 27 s): bursts that are neither FSK nor on-off keying
  are no longer demodulated and run through profiles (`analysis.burst.trial(..., profiles="keyed")`).
- Cancel takes under a second or two in the worst case (was up to 7): `rp.events.stopping` and `checkpoint`, a stop
  point between events in the long searches.
- Faster: blind searches' autocorrelations are padded to a fast transform length (`math.fft.autocorrelation`); a
  scrambler search of 200 000 bits took 1.3 s, now 0.23 s, and faster again with a byte-counting kernel
  (`math.bits.fir_byte_counts`).
- `sync.CancelTones` (step `{"sync": "cancel_tones"}`): tones on a signal (a jammer, a carrier leaking through, a spur)
  are estimated window by window and subtracted, leaving the signal around them.
- `identify.signals` reads a signal with a strong tone on it: where no modulation was read and a line stands in its
  band, it is read again with the tones cancelled (a QPSK with a tone 3 dB under it read as 16QAM, with no steps). The
  steps it gives cancel them too. A signal read as bursts is not read again.
- Fixed: after a box is cut out, searches keep to the signals centred in its band; they took the neighbours, still
  in the samples, for the signal picked. `analysis.burst.keyed` takes a `region`.
- Fixed: a divide-by-zero warning from burst gating on captures that hold exact zeros.
- Fixed: `analysis.burst.find` marked a modulated signal a few bins wide at 0 Hz as the radio's own leakage.
- Workbench: drag a box on a waterfall to cut a signal and a time out of a capture; a **whole file** view picks from
  anywhere in a long recording (`Workbench.select`).
- `rp.source.read_bits(path)`: the bits of a file, one a byte, packed or `.npy`.
- `rpps rx` reads a file of symbols or bits (`--as`, `--format`) for a profile that starts after demodulation.
- Workbench: undo and redo, and a chain started from a profile (`Workbench.start_from`) to see how far a file gets.
- The workbench's settings forms come from the profile schema: plain names, the help under each field, a control by
  type, applied as you change them. `rpps schema` gives each step setting that "title" (`rpps.profile.title`).
- Fixed: `sync.Delimiter` took a negative `length` or `errors`.
- `framing.messages.cut(bits)`: the length and sync word of fixed-length frames. `Messages.header(crc)`: a link header
  definition of their leading fields and check.
- Fixed: `identify.bits` missed a scrambler where a blind block code explained the same bits (by where they start).
- Fixed: `framing.payload.fixed_word` found nothing over hundreds of frames with several constant fields.
- Fixed: `framing.bits.frame_length` dropped a frame length that was a multiple of a much weaker short lag.
- `SignalID.symbol_steps()`: the profile steps from a capture's samples to an identified signal's symbols, for linear
  modulations and plain OFDM (to its carriers' values).
- `analysis.burst.keyed` gives steps for four-tone FSK and for hoppers (each carrier's bursts cut and demodulated) too.
- `rpps serve` records a stream into the workbench, and records it again running the same steps; runs and stops
  `rpps monitor` on a stream, a recording or the open file; and opens a signal the monitor found in the workbench. Its
  recordings and runs go into `--work` (default `rpps_work`).
- Workbench: a **Source** card (file, stream or recording). A stream is a pysdrlib radio or shared-memory stream, found
  here or on servers announcing themselves, or raw I/Q over TCP or UDP; watched live, its newest samples run through your
  steps and retuned as you go; **Survey** boxes the signals on the spectrum and waterfall, once or as they change, and
  a box cuts its signal out. `rpps[ui]` brings `pysdrlib[remote]`, for finding servers.
- Fixed: `rpps monitor` stopped while it was still starting ended with a traceback.
- `rp.source.Latest(source, count)`: the newest `count` samples of a live source, read in a thread of its own.
  `rp.source.Blocks.close()` lets go of a stream not read to its end.
- `rp.source.Device.stop()` ends its blocks from another thread, also while they wait on a silent sender (`tcpiq`,
  `udpiq`).
- Workbench: **Preview** runs a step without adding it, and a profile a search names opens on its signal.
- `rpps monitor --keep`: each signal's own samples, `<out>/captures/<id>.sigmf`.
- `rpps monitor --spectrum`: the stream's spectrum as it goes, `<out>/spectrum.jsonl` (`analysis.monitor.spectrum`; a
  file that stays small). `analysis.spectrum.boxes.Finder.spectrum()` gives the mean and peak it holds.
- Monitor page: the source and runs fold away.
- Monitor page: the waterfall says how much time it shows, and rolls at the span chosen (10 to 60 s).
- Monitor page: the live spectrum, about ten times a second, signals boxed on it, with max hold, min hold and box
  hold, above a waterfall with each signal outlined.
- Workbench streams: frequency and rate are typed with units (`433.92M`, `2.4 MS/s`, pysdrlib's `units`), gain is a
  slider, decibels, the radio's own or any of pysdrlib's automatic ones; the plots show absolute frequencies and a double-click on a live spectrum or
  waterfall tunes there.
- `rp.source.Device(rx_gain=)` and `--gain` also take `track`, `track-snr` and `agc`: gains kept adjusting
  (`set_rx_gain_mode`); `auto-snr` is named beside `auto`.
- The page's address keeps its view and settings: a reload or bookmark comes back to the view, run, signal, stream
  settings, layout and source tab; a recording and the steps on it are offered back with **Restore**. Nothing is started
  by opening a link.
- With `rpps serve` gone the page can still be looked through: what was seen stays, what needs the server is greyed.
- `rpps monitor` ends in order on SIGTERM (a service manager, `docker stop`) as on Ctrl-C.
- `rp.source.Device.record(path, seconds)`: a stretch of a radio into a recording, giving up on one that is silent.
- `analysis.chain.Chain.preview`, `open_found` and `reread`.
- The C++ kernels build without GCC warnings.
- Fixed: a `wave shape` or `wave fm` step with no samples a symbol raised a TypeError instead of saying it needs `sps`.
- Fixed: `Profile.rx` with no step left to run raised a TypeError instead of saying so.

### Header-driven receivers
- Fixed: a frame was dropped when its header and a payload the decoder could not yet decode were processed together:
  the header's settings were never applied (`lora/explicit` lost frames with a large `rp.profile.settings.runner.MIN_SEGMENT`).
  A header whose own bits decoded now drives the steps before it even when the payload failed.

### pysdrlib 0.10.0
- **Breaking:** RPPS needs pysdrlib 0.10.0. Its radios now refuse a frequency they can't tune, and a transmit rate out
  of range (a HackRF below 2 MS/s), instead of moving to the nearest: `rp.source.Device` and `DeviceSink` raise
  pysdrlib's `err.InvalidValue` (a `ValueError`), closing a radio they opened.
- Transmitting through a pysdrlib server now needs it started with `--allow-tx`.
- `--device` without `--cf` leaves the radio or stream at its own frequency instead of tuning to 0 Hz.
- The scanners under `projects/` skip, saying so, the frequencies their radio can't reach.

### Receive speed
- Fixed: `python -m rpps build` over an already built module failed on Windows ("Access is denied": the command had
  the module loaded), and a build that failed still exited 0.
- Fixed: `acars/vhf` could not be received through `rp.profile.Decoder` (so by `rpps rx` and `rpps monitor`): its
  requirements did not say its samples a symbol.
- The streaming Viterbi decoder runs a feed-forward code's butterflies side by side (AVX2): about 5x faster, the same
  bits. A 2 MBd DVB-S carrier now fits in one core.
- A receiver started with a backlog is cut out of it by the shared filter bank in the parent: only its own channels are
  sent to it, not the whole band.
- FFTs of 2^17 points and more use fewer threads when none are asked for (more were slower): up to 2.6x faster, and the
  long-FFT filter bank at 100 MS/s about 2x.
- Header fields are parsed faster (every framed receiver: a few percent for ADS-B, about 10% for DVB-S).
- Blind identification builds a `try` step's chains when a frame first needs them: about 20% faster on a Bluetooth LE
  signal.
- `wave.Matched` leaves out the ends of its pulse that hold under 0.01% of its energy (`rp.wave.settings.shape.TAIL`):
  DVB-S about 12% faster, the same packets.
- DVB-S receives with `timing: mat`, which on the CPU now evaluates its matched filter at the symbols only: about a
  quarter faster again. It starts from a measured clock rate, so it locks with the clock 300 ppm off (before, under
  100), and has a form of its own on a GPU, for `rp.parallel.Channels` and grouped receivers.
- BPSK and QPSK are demapped in closed form (about 25x faster, the same LLRs), and a row's noise is estimated from at
  most 1024 of its symbols (was 4096).
- Searching for a bit stream's alignment is about 10x faster, the same result: a DVB-S signal too weak to decode takes
  a third of the CPU it did.
- 802.11b is received more than twice as fast, the same bits: a burst runs as one piece, cut only where its header
  changes something (`rp.profile.settings.runner.WHOLE`), and a header's changes no longer read definition files.

### A polyphase bank for wideband receiving
- `rp.signal.PFBank`: the band cut into equal channels, twice oversampled, with any run of them put together again
  (`span`, `synthesis`). Its work does not grow with the signals taken from it.
- `rp.profile.Receiver` (and so `rpps rx` and `rpps monitor`) uses it instead of one long-transform `FFTBank`: channels
  settings.receive.SPACING (50 kHz) apart, each signal's put together in its own process. Narrow signals and streams
  from a few MS/s up are banked too; only a signal too wide for that gets the whole stream. Measured on an 8-core Ryzen
  5700G at 100 MS/s, the bank takes about 0.4 of real time, from 0.9.
- Fixed: `rpps monitor` could call a banked signal's receiver stalled while it was working, and identify it again: a
  file ran far ahead of such receivers, and their counts came seldom (`settings.receive.STATUS_SECONDS`).
- **Breaking:** `settings.receive.BANK_D`, `BANK_WIDTH` and `BANK_N` are gone (`SPACING`).

### Testing a receiver: fuzzing and replies
- `rp.profile.fuzz.variants` and `rpps tx --sweep FIELD=SPEC / --fuzz N / --log`: header fields swept or changed at
  random, lengths sent wrong, wrong checks. `rp.profile.Encoder.single` makes one frame complete in itself, and
  `Encoder.bits(override=..., spoil=...)` forces header values and a bad check.
- `rp.profile.Responder` and `rpps reply`: rules (JSON, or Python functions) answer decoded messages, with a state for
  exchanges of several steps, a rate limit and a guard against answering itself.

### Systems, on-off keyed remotes and message analysis
- `config/system` links the profiles that now exist (GSM, EDGE, DAB, DVB-T, ISDB-T, DVB-S2X, DVB-RCS2, Bluetooth BR,
  IRIG 106, P25 phase 2) and gains entries for DECT-2020, DRM, RDS, DVB-SH, GPS L2C and L5, MIL-STD-188-181, 802.15.4g, Z-Wave,
  wM-Bus, NAVTEX and the amateur modes. A system's `also` lists other profiles whose decode counts as it (802.11a and
  ac for Wi-Fi OFDM, which a decode by `ieee80211a/ofdm` used to count against).
- `config/system` frequencies and rates checked against the standards and the ITU allocations: DECT-2020's operating
  bands, the amateur bands (FT8, WSPR, PSK31, JT65), the HF maritime bands (SITOR), DRM's broadcasting bands, UHF
  SATCOM's receive and transmit ranges, further SUN FSK bands and 300 kbaud, wM-Bus C2's 50 kbaud.
- `rpps identify` lists, for a signal no profile names, the systems its measures fit (`SignalID.systems`).
- `rp.symbol.DFTSpread(size)` / `{"symbol": "dft", "size": ...}`: transform precoding (SC-FDMA, DFT-s-OFDM), so
  the cellular uplinks' waveform can be defined. No uplink profile yet.
- `{"code": "line", "name": "prefix", "words": [..., ...]}` / `rp.code.Line("prefix", words)`: pulse-distance and
  pulse-width coding (words of unequal length).
- Checksum `"algorithm": "lfsr"`: the LFSR digest many battery sensors send.
- `rpps new --template ook_burst`: an on-off keyed remote or sensor.
- `rp.analysis.framing.checksum.search`: sums, XOR, nibble sums, Fletcher, Internet and LFSR digests, where
  `crc.search` finds nothing. `rp.analysis.framing.messages.read`: the types of message in a set of frames, each one's
  fields, the check and a hex table of what changes (`rpps bursts --messages`).
- The burst trial reads pulse-width and pulse-distance keying as data bits (it gave chips), and its on-off unit no
  longer runs short at high SNR.

### Breaking
- `header/ieee80211b_plcp`: the payload is the PSDU less its FCS. Transmitting appends the CRC-32 (LENGTH counts it);
  receiving takes it off and drops frames that fail.
- Tags are a tree. Renamed: `bluetooth` is `bluetooth-classic`, `dect` is `dect-classic`, `p25` is `p25-phase1` (and now the umbrella of both
  phases); gone: `3gpp-umts` (`umts`), `3gpp2` (`cdma2000`), `imbe` (`p25-phase1`), `tcp-ip` (`ppp`), and `v.35` and `milstd188110`, which one
  definition carried each (untagged, so a narrowed blind search always tries them). `ls --tags` prints the tree.
- pysdrlib 0.9.1 is the oldest RPPS takes (`rx_rates`, which `projects/common/radio_io.rate_limits` reads: a radio now receives at rates below and between its hardware's). The RX-888's sample scale changed in 0.9.1 (a full-scale tone is amplitude 1 at any model and rate), so a level calibration made on an RX-888 before it is off: run `projects/reference/power.py` again.
- `rp.analysis.survey` reads its spectrum at a fixed bin width, `settings.capture.BIN_HZ` (1.53 kHz, or `bin_hz=`),
  whatever the sample rate: the same signals give the same boxes at 25, 50 or 100 MS/s. It reads at least
  `settings.capture.FRAMES` frames and `settings.capture.SAMPLES` samples (now a least, not the read). Things
  `settings.read.LINE_BINS` (8) bins wide or less (12 kHz) are lines, not boxes.
- `survey(more=)` (`rpps survey --more`) defaults to 0: no second, finer look (it split rough wide signals into
  specks); given, it reads up to that many samples, at most twice the first read.
- The survey's boxes are read from the top down: a line lowered from each peak to the floor, a thing what holds its
  sides a step or more (carriers on a pedestal that shows only in their notches come up as themselves).
- The survey's reading takes four more settings, each a setting:
  `settings.read.PROMINENT` (a peak standing that many steps over where it meets another is a thing), the spread-signal
  palindrome (`EDGE_DB`, `LOPSIDED`, `LONG`, `MIRROR`: 802.11b and 802.15.4 read as one box, not their lobes) and `CLIP`
  (a thing clipped by the end of the spectrum that falls over a fifth of its width is a hump, not a carrier). `MIN_SNR`
  is -3 dB, `STEP_DB` 0.75, `FILL` 0.5, `LINE_BINS` 8. identify no longer runs `refit_boxes`, `carriers_in` or
  `split_at_rate` (they stay in `rpps.analysis.spectrum.boxes`).
- RPPS needs pysdrlib 0.9.0. Format names are pysdrlib's common ones: `ci8`, `ci16`, `ci32`, `cu8` (not `ci8t`, `ci16t`,
  `ci32t`, `cui8`), from `pysdrlib.Formats` (`rp.source.formats` keeps no names of its own).
- `rp.source.Socket` is gone: raw I/Q in UDP datagrams is a radio, `rp.source.Device("udpiq://:5004", sample_format=...)`
  (pysdrlib's udpiq; a stream that stops is a read's `timeout`).
- `rp.source.Device` and `DeviceSink` open a driver name, target or stream as pysdrlib's options do
  (`pysdrlib.options.request`), when made: such a device is closed by `close()` or when it is lost, not when its blocks end.
- The commands' `--device` takes pysdrlib's options (`--remote`, `--serial`, `--label`, `--init`, `--arg`; "host/": the
  server picks a radio that can tune and sample as asked) and udpiq:// streams; `rpps tx --device` too.
- projects/: `RPPS_RADIO`, `PYSDRLIB_REMOTE`, `RPPS_CHANNELS` and `RPPS_ANTENNA` are gone: `--radio` and pysdrlib's
  options, else `PYSDRLIB_RADIO` (`host/` for a server's choice) or `PYSDRLIB_SERVERS`; `--rx-channels 2` for two
  receive channels, each one's port picked by pysdrlib by the frequency.
- `dvbs/qpsk` (and the profiles extending it) transmitting is a running transmitter's: the output starts after a warm-up
  of MPEG null packets (the interleaver full of them) on an energy dispersal group, and ends on a whole group after the
  interleaver has given out the last data (`"idle"`); every packet sent comes back. Its data is whole transport packets.
- `dvbt/native` transmitting ends as a running transmitter does: MPEG null packets after the data until the outer
  interleaver has given it all out, on a whole group of 8; every packet sent comes back (the last 11 stayed in the
  interleaver before). Its data is whole transport packets.
- `header/acars` reads its text as the payload, the characters up to and with the suffix (ETX or ETB), not as fields
  `t0` to `t221`; its check is the frame's FCS. `acars/vhf` transmitting takes the header's characters as fields (their
  parity bits set) and the text as data (ETX added unless it ends with ETX or ETB), and sends DEL after the BCS itself.
- `header/gps_lnav_subframe`'s payload is 190 bits: word 10's last two are its parity's (IS-GPS-200 20.3.5.2), not
  data; `gps/lnav` and `gps/l1ca` transmit 190 bits a subframe.
- `ccsds/tc`, `tc_clear` transmitting is PLOP-2 (CCSDS 231.0-B-4 7.5): the acquisition sequence (`acquisition` octets),
  then each frame's CLTU with its tail sequence and an idle octet; a frame's last codeword is completed with the fill
  pattern (alternating from a 0), not zeros.
- `atsc/8vsb` transmitting: the output starts after a warm-up (the interleaver filled with null packets, that output
  dropped) and ends on a whole field of null packets, as a continuous transmitter's would.
- `header/uat_basic`, `uat_long`: the bytes after the address are the payload, not a `data` field.
- `header/uat_uplink`: the ground station's header is its fields (`lat`, `lon`, `position_valid`, `utc_coupled`,
  `app_data_valid`, `slot_id`, `tisb_site_id`, two reserved) and the 424 bytes of application data its payload, in place of
  one 432-byte `data` field.
- A transmitter given `fields` that no header's controls take raises a ConfigError (they were dropped); a header field
  worked out on transmit (`"tx"`) that does not fit its bits raises (it was cut: an 802.15.4 PSDU of 200 octets).
- `gps/lnav`, `gps/l1ca` transmitting: words 2 and 10 of every subframe end in the bits that make their parity's last two
  zero (IS-GPS-200 20.3.5.2), whatever the data gave there.
- `dmr/voice` receiving: each burst's vocoder bits are the `voice` message's payload (`header/dmr_voice`), not a `voice`
  field; the embedded LC is one BPTC (`fec/block/product/dmr_emb_lc`, step `bptc` in place of `rows`), its parity row
  checked, and `header/dmr_embedded_lc` and `interleave/block/dmr_emb_lc_order` are its 77 bits (no parity row's 11).
- Branch steps describe the whole frame, and transmit with no `"tx"`: a branch transmitter's `"tx"` `"fill"` is the
  branch step's `"known"` (its sync word may be `{"step": id}`, the frame sync's word for the frame), and branches only
  a transmitter sends are ordinary branches the step's `"transmit_only"` names. The branch profiles that can't transmit
  yet say so (`"receive_only"`: OFDM training and reference signals, 802.11n/ac/ax/be training fields).
- `gsm/tch_fs` is `gsm/downlink` with a traffic timeslot (`extends`): its params, the broadcast carrier's steps, and the
  SACCH's blocks as `sacch` messages (`header/gsm_xcch`).
- `gsm/downlink` receiving: a control block's 23 octets are the `block` message's payload (`header/gsm_xcch`, its Fire
  code an FCS), not an `l2` field.

### Added
- Umbrella tags: tags.json says which tags a tag is `in` (`"in": ["wifi"]`), and an umbrella stands for everything under it: `ls --tag wifi`,
  `rp.tagged("dvb")`, `--tags aviation` (and `$RPPS_SELECT_TAGS`) narrowing a blind search to a whole family. `--tag a,b` (`rp.tagged("a,b")`)
  is either. New umbrellas: `wifi`, `dvb`, `3gpp`, `cellular`, `bluetooth`, `dect`, `p25`, `wsjt`, `aviation`, `maritime`, `land-mobile`,
  `amateur`, `broadcast`, `satellite`, `short-range`, `protocol`.
- `config/system/aviation_maritime/link16.json`: Link 16 (JTIDS/MIDS) is recognised by its features (MSK chips at 5 Mchip/s, 7.8125 ms
  slots, hops over 960-1215 MHz); its hop pattern is keyed, so no profile receives it.
- `dme/x`, `dme/y_reply`, `dme/y_interrogation`: DME and TACAN pulse pairs (3.5 us pulses, 12, 30 or 36 us apart), received (each pair is a
  message at its position) and transmitted (rectangular chips, not the standard's Gaussian shape). Spacings and pulse width from public sources
  citing ICAO Annex 10; TACAN's bearing and ident are not read. `config/system/aviation_maritime/dme.json` for the identifier.
- `link16/pulse`: Link 16 message symbols from one dehopped hop channel (MSK chips, 32-chip CCSK, RS(31,15), 75-bit words), received and
  transmitted, with the user's own PN cover (`cover` param). **Not validated** against the standard or a real signal: the structure is assumed
  from public theses (S0 and the shift rule are public; the cover, hop, sync, interleaver, header code and RS generator are not) and every
  definition says so. Link 16 stays recognised by `config/system/aviation_maritime/link16.json`.
- `vdl4/gfsk`: VDL Mode 4 bursts (19200 bit/s GFSK, index 0.25, BT 0.28, NRZI, 24-bit training sequence, HDLC flags and stuffing, FCS), received
  and transmitted burst by burst. From ETSI EN 302 842-1; the FCS polynomial is assumed to be HDLC's and the frame's fields (source address, burst
  id, reservation) are not split out (ICAO Doc 9816 not read): **not validated** against a real signal. `pulse/gaussian/bt0p28`,
  `frame/vdl4` and `config/system/aviation_maritime/vdl4.json` go with it.
- `gbas/vdb`: GBAS VHF data broadcast bursts (D8PSK at 10 500 symbols/s, the 48-bit synchronization field, SSID, transmission length and (25,20) training
  FEC, a message block with its header and CRC-32Q, Reed-Solomon (255,249) application FEC, the 1 + x + x^15 scrambler), received and transmitted burst by
  burst. Checked against the standard's own examples (Annex 10 Vol I Attachment D 7.15, Tables D-7, D-7A, D-9, D-10A: scrambler input, symbols, FEC, CRC).
  The message block's length is a profile param (`bytes`, one length a profile) rather than read from the transmission length; the message's own fields
  (3.6.6) are not split out; the raised cosine's split into a root raised cosine each side is assumed. `fec/block/rs` takes `zero_fill` (virtual zero
  fill after the message, VDL Mode 2's and GBAS's: not the same code as a shortened one); `crc/crc32_gbas`, `fec/block/linear/vdl_header_25_20`,
  `scramble/additive/vdl_pn15` and `config/system/aviation_maritime/gbas.json` go with it.
- `tetra/uplink` (control burst, SCH/HU), `tetra/uplink_f` (normal burst with training sequence 1: one SCH/F block over both halves) and
  `tetra/uplink_hd` (training sequence 2: two SCH/HD or STCH blocks): a TETRA mobile's bursts (ETSI EN 300 392-2: pi/4-DQPSK at 18 ksym/s, tail bits,
  extended or normal training sequence, block code, rate 2/3 RCPC, the (K, a) block interleaver and the extended-colour-code scrambler), received burst by
  burst and transmitted, checked against a mobile written from the standard's text. The base station's colour code is the params `mcc`, `mnc` and `cc`
  (the synchronization burst gives them: `tetra/downlink_sync`); the MAC PDU's fields are not read, and a traffic channel (the same training
  sequence 1) is not decoded. **Not validated** against a real signal. `scramble/additive/tetra`, `interleave/block/tetra`, `header/link/tetra_mac`
  and three training sequences go with it; `sequence/recurrence/tetra_scramble` takes the colour code (zero by default).
- `dvbrcs/return` (traffic bursts, `bytes`: ATM cells or MPEG2-TS) and `dvbrcs/csc` (the common signalling channel burst, its fields and CRC-16): DVB-RCS
  (first generation, ETSI EN 301 790 V1.5.1) return link MF-TDMA bursts, QPSK with the root raised cosine at 0.35, the preamble the network's choice
  (params `preamble` and `preamble_bits`; a placeholder is the default), randomized and duo-binary turbo coded (the existing `fec/block/turbo/dvbrcs`) at
  any rate and order; received burst by burst and transmitted, checked against a terminal written from the standard's text. **Not validated** against a
  real signal; the concatenated Reed-Solomon and convolutional option, SYNC and ACQ bursts and the burst time plan are not made.
  `scramble/additive/dvbrcs`, `dvbrcs_csc` (the randomizer and the CRC together), `header/link/dvbrcs_csc` and `dvbrcs_trf` go with it.
- OFDM resource maps take `covers` (and `rp.wave.OFDMTx` / `OFDMRx` `covers=`): a sign on each `block` samples of a first symbol, prefix
  included, for a training field that repeats a short sequence under a cover sequence (DECT-2020's STF: seven 16-sample repetitions under
  1 -1 1 1 -1 -1 -1); the receiver takes the signs off before the FFT, so the symbol's carrier values read as sent, and `map.waveform(l)` (the
  template of `sync preamble` with a `map`) has them. `dect2020/type1` and `dect2020/type2`: a DECT-2020 NR packet's Physical Control Channel
  (ETSI TS 103 636-3 and -4; 27 kHz subcarriers, 64-point DFT at 1.728 MS/s): the STF found by its waveform, the DRS pilots on every fourth carrier,
  the 98 control resource elements (QPSK, the Gold sequence of 0x44454354, the LTE turbo code rate matched to 196 bits, CRC-16) and the Type 1 (40 bit)
  or Type 2 (80 bit) Physical Layer Control Field, checked against a transmitter written from the specification's text. **Not validated** against
  a real signal; receive only (the data channel, packets of their whole length and other numerologies are not made, nor the CRC masks of closed loop
  and beamforming). `ofdm/dect2020/pcc`, `scramble/additive/dect2020_pcc` and `header/link/dect2020_pcc1` and `dect2020_pcc2` go with it.
- `vdl3/burst` (variants `vd`, `m_up`, `m_up_3t`, `h`, `m_down`, `m_entry`): VDL Mode 3 bursts (D8PSK at 10 500 symbols/s, training sequences S2, S2* and S1, extended
  Golay (24,12), RS (72,62) over GF(256), X^15 + X + 1 scrambler), received and transmitted burst by burst, checked against a transmitter written
  from ICAO Annex 10 Vol III 6.4. **Not validated** against a real signal; the scrambler's taps, the RS bit order and the root-raised-cosine split
  of the alpha = 0.6 raised cosine are assumptions, the V/D header's fields and the voice vocoder are not read. `config/system/aviation_maritime/vdl3.json`,
  `fec/block/linear/vdl3_golay`, `fec/block/rs/vdl3_72_62`, `pulse/rrc/0p60` and `scramble/additive/vdl_pn15` go with it.
- `vdes/ter_11`, `ter_14`, `ter_17`: VDES terrestrial bursts (ITU-R M.2092-2 VDE-TER: pi/4-QPSK at 19.2 / 38.4 / 76.8 kBd, syncword and Link ID,
  scrambler, rate-1/2 turbo code with the link's interleaver and puncturing, CRC-32), received and transmitted. Checked against an independent
  transmitter written from the Recommendation's text; **not validated** against a real signal. `config/system/aviation_maritime/vdes.json`,
  `fec/block/turbo/vdes`, `interleave/block/vdes_turbo`, `constellation/psk/pi4_qpsk` and `scramble/additive/vdes` go with it.
- `symbol.Turn` and the `symbol turn` step: a cyclic per-symbol rotation (pi/4-QPSK's alternating 45 degrees), the count kept in the stream.
- `sync preamble` with `correct` and a complex template also takes the carrier phase of the match and, without `repeat`, a data-aided carrier
  offset (the lagged product of the match) off the output; `est["phase"]`.
- `wmbus/t1`, `c1_a`, `c1_b`: Wireless M-Bus T1 and C1 (100 kchip/s 2-FSK, 3-out-of-6 or NRZ, frame formats A and B), received and
  transmitted. Built from the standard's published chip sequences and the open CRC catalogue; the chip rate, nominal deviation (T1 ±50 kHz,
  C1 ±45 kHz) and sync words agree with TI AN121 and rtl_433; the pulse is an assumption. Checked on real telegrams (rtl-wmbus's RTL-SDR captures): chip 1 the higher frequency, the T1 and C1 format A frames and CRCs; the chips are timed by a loop (a meter's chip rate wanders up to 0.5% within a frame) and the start word is matched to 2 errors. S1 and R2 (Manchester, 32.768 and 4.8 kchip/s) are not there.
- `link header` takes `blocks`: a payload of data blocks each followed by its CRC (`{"crc": ..., "bytes": [16]}`, the last size repeated),
  checked per block, the CRCs taken out on receive and put in on transmit; the message's `blocks_ok` says which failed. `header/wmbus_a` and
  `wmbus_b` (Wireless M-Bus frame formats A and B) and `crc/crc16_en13757` use it.
- `codebook` FEC type: a code given as its table of code words, decoded by maximum likelihood (hard or soft); `block/codebook/wmbus_3of6` is
  Wireless M-Bus T-mode's 3-out-of-6 code (EN 13757-4).
- `ieee802154/oqpsk_915` and `oqpsk_868` (with `frames_oqpsk_915`, `frames_oqpsk_868`): the 802.15.4 sub-GHz O-QPSK PHY (IEEE 802.15.4-2006 6.8):
  16-chip symbols (`sequence/set/ieee802154_oqpsk16`), 1 Mchip/s (250 kb/s) and 400 kchip/s (100 kb/s).
- `ieee802154/bpsk_915` and `bpsk_868` (with `frames_bpsk_915`, `frames_bpsk_868`): the mandatory sub-GHz BPSK PHY (6.6): differential
  bits, 15-chip sequences (`sequence/chips/ieee802154_bpsk15`), raised cosine pulses of roll-off 1 (`pulse/rc/1p00`), 40 and 20 kb/s.
- `rp.analysis.burst.find`, `BurstFinder`, `Inventory`: every burst of a capture at every frequency in one pass (a short-time
  spectrum, each bin's floor from its quiet frames, connected cells by union-find; time, frequency, width, SNR, level;
  the radio's LO, band edges and a strong burst's keying marked as artifacts; the same under any block cut; about 20 MS/s).
  `group` / `Inventory.groups()`: bursts of one system (one width, one channel grid, never two at once and moving between
  channels: a hopper's channels, spacing, dwell). `trial`: what a group is (FSK rate and tones, on-off keying, linear by
  `burst.demodulate`, LoRa chirps: bandwidth, spreading factor, sync word), the bits the bursts share and their CRC, and the
  shipped profiles that fit run on them, naming the group by a passed check or a frame in most bursts. `rpps bursts
  <capture>` prints it (`--list`, `--json`, `--nfft` for narrow signals). `tools/bench_bursts.py`, `examples/bursts.py`.
  It stands beside the survey's burst times, `sync.Burst`, `waveform.on_off` and `hopping.track`. The chirp systems it
  tries (profile, sync word, bandwidths) are a table, `config/table/analysis/chirp_systems.json`; a frame's sync word is
  read off its chirps, so one not in the table is still found. A group's bursts under `MIN_FRAMES` frames are left out.
  `rpps bursts --device` keeps `--seconds` of the radio for the trials.
- `rpps identify` names a box by the burst tooling when no shipped profile verifies on it (`Z-Wave R3`, `802.15.4g` FSK
  and LoRa now named in `tools/bench_ident.py`; 0.6-1.4 s each); narrow boxes get a frame as long as 1/width.
- `rp.analysis.spectrum.hopping.spacing(channels)`: the greatest common step of channel frequencies (`track` uses it).
- `rp.math.prob.norm_isf`, `gamma_isf` and `rp.math.spectral.periodogram_dof` (the Hann periodogram's degrees of
  freedom), moved out of the survey's `boxes.frames` for the burst finder to share.
- `sync frame` takes a `pilot` for its transmit side: the pilot its frames are found by, added beside the channel
  (`rp.sync.PilotTx`; a `Pilot` may be complex, a quadrature PN pair, with a `gain`; a profile's `pilot` says
  `level_db`, its power over the channel's). `wave shape` takes a `filter` in place of a `pulse`: a standard's baseband
  filter given as taps (`cdma2000/sync` uses its own, so its transmit side upsamples).
- `cdma2000/sync` transmits: the pilot, and each Sync Channel Message a capsule (MSG_LENGTH worked out, the CRC-30)
  starting a superframe, padded to its end, the start-of-message bit 1 in its first frame (C.S0004-E 3.1.2.4.1.2);
  receiving, a capsule is read from each frame whose start-of-message bit is 1 (it tried nine starts in every 16
  frames, and lost a capsule across them), three times as fast.
- `code take`'s `start`: transmitting, the items not taken in a block a frame starts in (a start-of-message flag, the
  rest `fill`); receiving, a block that begins with them publishes `{"start": 1}` from its first item taken, for the
  controls to start a frame there. The `link header` step's `pad_to`: transmitting, each frame padded with zeros to a
  multiple of that many bits (a superframe).
- `rpps check --loopback`: `"data": "space"` sends CCSDS space packets (whole primary headers); `ccsds/tm_packets`,
  `aos_packets` and the GOES and Meteor profiles extending it loop them back whole (13 of 13 packets, every piece).
- A link header's payload may end at a unit (`"payload": {"until": "c == 3 or c == 23", "max": 222, "unit": 8,
  "parity": "odd", "end": 3}`): units read until the expression holds, each with a parity bit set transmitting (and
  counted where it disagrees receiving, `parity_failed`), and `"end"` added where the payload does not end itself;
  `"postamble"`: known bits after the FCS. `acars/vhf` round-trips its own transmission (it gave none back before).
- The `link frame` step's `lead`: transmitting, flags before a stream's first frame (a TNC's TXDELAY); `ax25/afsk1200`
  and `ax25/g3ruh9600` send `txdelay` (0.3 s, Dire Wolf's default) of them, so the first frame comes back too.
- A profile's `"idle"` takes `"at"`: the step whose transmit output its units are; the steps from it on make them of
  the data, and the filler goes in after them (`dvbs/si`: sections in transport packets among null packets).
- A branch profile's `"idle"` (`{"branch", "unit"}`): at the end, filler units go into that branch until its
  interleaver has given out the data (`Interleaver.held_bits`); `dvbsh/tdm` ends on null transport packets once its
  time interleaver drains, and every packet sent comes back.
- `rpps.sync.NoiseSquelch`: zeros while an FM discriminator gives noise (its power above the signal's band, over a span
  centred on each sample, so a transmission is kept whole, the noise beside it cut to within half a symbol); a
  profile's `squelch` sync step takes a method (`power`, the default: `rpps.sync.Squelch`; `noise`), and the `fm` wave
  step's `"squelch"` (true or its settings) puts it right after the discriminator.
- `rpps check --air` (`rp.profile.check(..., air={})`): the loopback also through a pysdrlib air, after quiet of
  several lengths and once ending with the signal, read in blocks, with noise (`--snr`) and a frequency offset
  (`--offset`); a run that finds less than the plain loopback is a warning.
- The `signal subcarrier` step (`rpps.signal.Subcarrier`): receiving, a subcarrier's upper sideband shifted to 0;
  transmitting, the data on a sine subcarrier phase modulating the carrier (PCM/PSK/PM) at `index` radians.
  `ccsds/tc_pm` transmits, checked against PLOP-2's bits written from CCSDS 231.0-B-4.
- `code marker`'s `tail`: a word after each frame of no fixed length (the CLTU tail sequence).
- Block codes: a `frame` control (transmitting, the frame's length: its last codeword is completed where it ends) and
  the definition key `fill` (the bits that complete it, repeated; zeros without it).
- Profiles: `"receive_only"`, why a profile has no transmit side (`tx()` refuses, saying it; `rpps check` shows it), set on
  those whose transmitter would not be a real one's (`lora/explicit`, `tetra/downlink_sync`,
  `umts/pccpch`, `gps/l1c`, `dvbsh/tdm_auto`, `p25/channel`, `dvbrcs2/forward`).
- Profiles: `"idle"`, a continuous transmitter's filler (`rpps.profile.idle`): units of null packets warm it up (their output
  dropped), pad its end to a whole frame, and `tx.idle(n)` sends n of them. `atsc/8vsb` has it.
- `rpps.sync.FollowTx`: a `follow` step transmits, each value times a period of its code (`gps/l1ca` sends the C/A signal,
  checked sample by sample against IS-GPS-200).
- `rpps.sync.Pilot`: a `follow` step's `"pilot"`, a code with no data sent beside the spread data, in quadrature or in
  alternate chips. `gps/l2c` (the CL code between the CM chips) and `gps/l5` (the Q5 code times NH20) transmit, checked
  against IS-GPS-200 3.2.3 and IS-GPS-705 3.3.1.5.
- Words codes: `"solve"`, data bits set so that parity bits come out zero (`words/gps_lnav`'s t bits).
- The `signal shift` step's `phase` (turns at the first sample); one by `cycles` is a known rotation and transmits
  (`dvbrcs2/return`, `return_spread`: pi/2-BPSK, checked against the standard's bursts).
- Branches after a burst step transmit: each burst a frame of `{branch: bits}` (`tx(frame, fields=..., rate=...)`).
  `ieee80211a/ofdm` transmits, sample by sample the standard's annex G packet (its FCS corrected): LENGTH worked out
  from the data, SERVICE, FCS, tail and pad bits, the tail cleared after scrambling, the seed a field (`scr`).
- Branch transmitters: `"tx"` `"fields"` (a header's field from the bits each branch is given) and `"frame": null`
  (open frames where the receiver's `frame` is a cap); a frame's fields drive any of its steps that take controls.
- Link headers: `"trailer"` (zeros after the frame, transmitting) and the `pad_to` control (on to a multiple).
- Additive scramblers: `clear` (a step's `"clear": n` bits zeroed after scrambling, from where a control says).
- `table/ieee80211a/rate`: `ndbps`, data bits an OFDM symbol.
- `uat/adsb` transmits (a burst `{"long" or "basic": the bits after the address}`, bit-exact against dump978's
  codewords); `gps/cnav2` transmits (a frame `{"toi": [], "sf2": ..., "sf3": ...}`, symbol-exact against IS-GPS-800's
  chain); `dvbt/auto`, `isdbt/auto`, `dvbt2/auto` and `dab/auto` say they receive only (their siblings given the
  parameters transmit).
- `uat/uplink`, `demo/mftdma`, `dvbrcs2/return_spread`, `sigfox/uplink`, `ieee802154/frames`, `gps/l1ca`, `dvbsh/tdm`,
  `dvbsh/ofdm` have a `"loopback"` that round-trips; `uat/uplink` sends its synchronization word.
- `link reassemble` transmits: a message cut to fragments, its check appended, each fragment's fields from their `"tx"`
  (over `i`, `n`, `bits`), checked against the receiver's index, segments, first and last. The step's `"tx"`: `split`
  (data bits a fragment), `head` (a first fragment of fields alone), `cycle` (a message a frame, one segment of it in
  turn: M17's LICH), `fill` (a fragment where no message's is), `place` (where a first fragment may go), `frame`.
- `pocsag/paging` transmits (a page a call, `fields={"address", "function"}`): preamble, batches with their sync word,
  each address codeword in its frame, idle codewords between, matching the recommendation's sample by sample; a
  `"loopback"`.
- A transmitter given fields and no data sends a frame of the fields alone (a tone-only page), in place, before the next.
- `dstar/dv` transmits (a frame a call: the header, or a superframe's 1512 voice bits and a 20-byte text): preamble,
  header, superframes with the text's blocks and filler in their slow data, the end pattern (MMDVM's), matching the
  standard's chain bit for bit; each frame's voice bits are now a `voice` message (`header/dstar_voice`); a `"loopback"`.
- `dpmr/fdma` transmits (a frame a call: header, payload or end frame): preamble, frame syncs, header copies, control
  channels, payloads and colour codes, matching the specification's chain; receiving, each payload is a `payload`
  message and the colour codes `cc`/`header_cc` messages (`header/dpmr_payload`, `dpmr_cc`); a `"loopback"`.
- Branch transmitters: a `"tx"` `"frame"` comes before the receiver's `frame` (frames of several lengths).
- `nxdn/traffic` transmits (a frame a call: LICH, SACCH, FACCH1 or voice in either half, UDCH): the LICH's parity and
  dibits, the frame sync, through NXDN's transmit filter, matching MMDVMHost's chain sample by sample; receiving, the
  voice halves are `voice`/`voice_2` messages (`header/nxdn_voice`); a `"loopback"`.
- Pulses: `"inverse_sinc"` (x / sin x below a band: a transmit filter for an integrating receiver),
  `pulse/rrc/0p20_inverse_sinc`; the `wave shape` step's `"tx_pulse"` (a transmit filter of its own).
- `ysf/dn` transmits (a frame a call: FICH, the header's or data channels, each mode's voice), matching MMDVMHost's
  chain sample by sample; receiving, the voice channels are `voice_vd1`, `voice_vd2`, `voice_fr` messages, a vocoder
  frame each (`header/ysf_voice_*`); a `"loopback"`.
- `dmr/voice` transmits (a superframe a call, `{"voice": its six bursts' 1296 vocoder bits}`, fields `fs.word`, `emb.cc`,
  `lc`): burst A's voice sync, the EMB (LCSS 1, 3, 3, 2, 0) and the embedded LC with its parity row in bursts B to E,
  burst F's null embedded message. A mobile (`ms_voice`, `ts1_voice`, `ts2_voice`) keys each burst on alone, ramping in
  its guard time; a base station (`bs_voice`, in slot `slot`) sends the CACH between bursts (the TACT's AT, TC and
  LCSS; short LCs, null unless `slc` gives them) and the other slot's idle bursts. Both match ETSI TS 102 361-1's text
  sample by sample; a `"loopback"`.
- Branch transmitters: `"tx"` `"keyed"`, a transmitter on for parts of a frame alone (power ramps, off between: a TDMA
  mobile); a `"tx"` `"fields"` list sends the header once a value in the frame, and its expressions read the `fields`
  given.
- `gsm/downlink` transmits a base station's whole broadcast carrier (`tx({"ccch": [23 octets, ...]}, frames=n,
  rate=1625e3/6)`, params `bcc`, `ncc`, `fn0`): the 51-multiframe's FCCH, SCH and BCCH/CCCH blocks on timeslot 0,
  dummy bursts in its idle frame and on timeslots 1 to 7, as GMSK; matching TS 45.002/45.003's text sample by sample,
  and a `"loopback"`.
- Branch steps: `"unit"` (trunk items a frame item: `frame`, `take` and `known` count symbols where the receiver reads
  samples), `"points"` (known bits as symbols); a frame's length on transmit is the period of the sync step that starts
  the frames, where nothing else says it.
- The `wave cpm` step's `"receive": "laurent"`: the samples turned back by the modulation's rotation (pi h a symbol), for
  a linear receiver after it, and the modulator on transmit (`gsm/downlink`, `gsm/tch_fs` in place of their shift).
- Branch steps: `"counters"`, frame counters both ways: one from a step's fields on receive (counted on by their age), from
  the frames sent on transmit, the rest expressions over it; a `select` or signalled `take` names the branch step for
  them, and a transmitter's frames carry them (for `select`, `known`, `"tx"` `"fields"`; `frames=n` without a plan).
  `gsm/downlink`, `gsm/tch_fs` and `gsm/edge_mcs5` count the TDMA frame number from the SCH (their selects over `t2`,
  `t3`); `gsm/downlink` transmits from it with no plan.
- Branch transmitters with a plan: a branch the plan doesn't place is in the frames its `select` holds for, and a list
  given by a branch's name is drawn on whenever its frames take more than it has made, kept from call to call (GSM's
  `tx({"ccch": [blocks]}, frames=n)`: a plan of counters and fields alone). The `rpps check` loopback's `"plan"`.
  An item may be a message as the receiver gives it out (`{"payload": bits, "fields": {...}}` or a `Message`), its
  fields the branch's header's for the frame it goes in.
- `gsm/tch_fs` transmits (params `timeslot`, `slots="integer"`, `bcc`, `ncc`, `fn0`; `tx({"ccch": [...], "tch": [speech
  messages], "sacch": [23 octets, ...]}, frames=n, rate=1625e3/6)`): gsm/downlink's carrier with the speech channel on
  its 26-multiframe and the SACCH in its frame of each, matching TS 45.002/45.003's text sample by sample; a
  `"loopback"`. `rpps check --loopback` transmits with the loopback's params where the defaults receive only.
- `ieee80211n/ht_mixed` and `ht40_mixed` transmit one stream with the convolutional code (a burst `{"ht": an MPDU's
  bits less its FCS}`, fields `{"htsig": {"mcs": 0-7, "short_gi", "aggregation"}}`): L-STF to the last data symbol as
  the test's transmitter written from the joint proposal writes them, L-SIG's LENGTH from the burst's TXTIME, HT-SIG's,
  the service, tail and pad bits made, at 40 MHz the legacy fields and HT-SIG on both halves; a `"loopback"`. HT-SIG
  sends its tail (`header/ieee80211n_htsig` `"trailer"`), the HT maps their HT-STF. `ht_mixed` takes `width` (20 or
  40 MHz), and `ht40_mixed` is it at 40 MHz (`extends`).
- `link delimited` transmits: a frame's bits one record behind its delimiter (or none: `delimited` false), its check,
  a `"trailer"` and the `pad_to` control's pad.
- OFDM maps: `"scale"`, the amplitude a map's symbols are sent with (a field normalized by its own carriers: 802.11n's
  HT fields after the legacy ones); receivers have it in the channel.
- OFDM map cells: `"copy"`, reserved cells that send what another carrier of the symbol does (802.11n's legacy fields
  duplicated on a 40 MHz channel's upper half).
- Branch transmitters: `"combine": "overlay"` where takes overlap keeps the first branch's items; a header that
  publishes `"failed"` sends `"ok"` with its fields, as it is received (a select on it holds); the frame's headers' tx
  fields read those worked out before them (`fields['htsig']['length']`) and the `"tx"` `"values"` (constants: a
  profile's params); one port's carriers take one layer's items.
- `rp.wave.CPM` takes a binary modulation's symbols (+1 a 0, -1 a 1). Codes: `"pad"` as `{"bits", "value": 1}` (ones:
  GSM's stealing flags, now 1 on its control channels).
- DMR: `header/dmr_tact`, `dmr_short_lc`, `fec/block/product/dmr_short_lc`, `interleave/block/dmr_short_lc`;
  `fec/block/linear/parity_8_7`, `parity_4_3` (single even parity).
- `rpps.code.Surround`, the transmit-only `code surround` step: a preamble before a transmission and an end word after it.
- `wave shape`'s `"held"`: a symbol pulse scaled so that a held level keeps its value (an FSK's levels before FM, whose
  deviation it is); `pulse/rrc/0p50_span8`.
- `m17/rf` transmits: preamble, link setup, stream frames with the LICH's sixths of the link setup, or a packet's frames,
  and the EOT, matching the specification's transmitter; a `"loopback"`.
- `link packets` transmits `frame_fields` (the M_PDU's first header pointer, built and put in at each frame's start)
  and a channel (one a stream), and `"pad"` fills the last frame with an idle packet. `ccsds/tm_packets`,
  `ccsds/aos_packets`, `goes/hrit`, `goes/lrit`, `meteor/lrpt` and `meteor/lrpt_oqpsk` transmit a stream of space
  packets (`fields={"vcid", "scid"}`), frame by frame as CCSDS 132.0-B-3 and 732.0-B-4 build them.
- Controls: `"counts"`, fields that count the frames on transmit (a virtual channel's frame count).
- `sync carrier` `mpower`'s `"max_frequency"`: the acquisition searches only so far.
- `link packets` frames the stream itself on transmit (`"frames"`): transport packets with a pointer field only where a
  section starts, 0xFF stuffing where one would start past its reach or the PID changes, a continuity counter a PID.
  `dvbs2/si`, `dvbs/si`, `dvbs2/mpe` and `dvbs2/ule` transmit (a section, datagram or PDU a call, with its header's
  fields and PID), the transport packets ISO/IEC 13818-1 2.4.4.2 makes of them, sample for sample.
- Controls on transmit: a framer a layer (each counting its frames where its `"frame_step"` reads; then
  `fields={header: fields}`), `"frame": "call"` (a frame a call); a framer's own fields its header lacks drive the steps
  after the header (a section's PID).
- `rp.sync.find_symbol`: a cell search. It looks for a resource map's known symbol in a whole capture, over the
  identities it may carry and a grid of carrier offsets, folded on how often it comes: LTE's primary sync (`lte/sync`,
  `n_id2`, every 5 ms) or NR's (`nr/sync`). It returns `SymbolHit`s (identities, offset, start, score), best first.
- A survey keeps the lines it sees, where before it dropped them: tones, unmodulated carriers and spurs, in
  `Survey.lines` (each a `Signal` with `line` set). They are not among the signals, so identify and the monitor don't
  process them. `rpps survey` lists them after the signals.

### Changed
- The survey times bursts it used to call continuous. A box whose frames' band power varies far more than a continuous signal's
  (`settings.read.BURSTY`) is gated into bursts however weak its mean is over the capture (a 5% duty burst at 10x the
  noise was dropped: its mean over the capture did not pass the detector) and timed on frames shorter than its bursts when
  they are shorter than one; a box steady over a box that is on part of the time is on when it is (it was measured over
  the whole capture: too weak to pass, or called continuous). A Finder times such bursts too (a 25% duty carrier of 4 frames a
  burst was steady in every step), on `settings.read.BURST_FRAMES` frames or more.
- Identify names NR downlink on a survey that only sees a fragment of it: a profile whose param says `"reach": true` (the carrier
  offsets its cell search covers: `lte/downlink` and `nr/downlink` `span`) is run again, found no sync, with it as wide as its channel
  leaves room about the box (`settings.framed.REACH`, 500 kHz at most). `bench_ident` NR: unnamed in 17.8 s, named in 7 s.
- The survey's boxes reading takes its running medians by a partition at the middle (the same values as `np.median`, about a tenth less time a recording).
- Faster identify on bursts and CRCs: a burst's runner is reset and used again for the next burst (a copy of every operator
  per burst was most of a BLE capture's time), the blind CRC search's polynomial GCDs run in a C++ kernel (`rpps.math.gf2.pgcd_ends`,
  the Python loop its reference; a 802.15.4g capture took 77 s, now 9), and its shipped-CRC list and x^n tables are kept; registers shifted by x^n come from them.
- The survey cuts each box at the valleys of the spectrum between flush carriers (a row of carriers read as one, a notch
  under a carrier's skirt): the mean eroded over a half-width and over four times it is the line, read at each scale of
  `settings.read.CUT_NEAR_HZ` (3 to 24 kHz: combs of 49 kHz carriers as well as 150 kHz ones), a valley standing
  `settings.read.CUT_K` noise deviations over it cuts. A thing others stand on (a pedestal) is cut where none stands
  when few stand on it and they cover a share of it (`settings.read.CUT_HELD`: a comb under a carrier), and not when many do.
- The survey reads each region again on a coarser smoothing (`settings.read.COARSE`, blocks of 4 and 16 bins), its step
  following the noise left: a weak wide carrier (1-3 dB over the floor, 2 MHz) that the fine line never lifts a step is
  found; what it finds is added where no finer reading found a thing, and a thing whose sides fall over a third of its
  width (a hump) is not.
- `rp.sync.FrameSync` with `segments` or alternatives correlates every segment from one transform of the stream
  (`rp.signal.filters.CorrelationBank`, new): the same frames, 2.3x-2.7x faster (a 32768-chip cdma2000 pilot in 384
  segments, 38400-chip UMTS CPICH in 128, DMR-like alternatives), so identify tries those profiles on a box in less time.
- Identify decodes a word once however many profiles it tries read it (`rp.code.coding.remembered`, within
  `rp.code.sharing`: soft decoders, `settings.coding.REMEMBER` items or more): DVB-S2's variants share the PL frame and
  the LDPC, and a DVB-S2 identify takes about a third of the time. Profiles built in one identify are kept for the
  next while their definitions are unchanged (`settings.framed.BUILT`): a monitor's later looks build none again.
- `rp.analysis.framing.frames.find` finds a unique word too weak to stand out a position at a time (new `fold`: the
  positions of a box summed first): 8 frames at 0 dB Es/N0 with a 256-symbol word, 10 of 10 found (0 before); 32 frames at
  -6 dB, 10 of 10 (0 before); a weak word is given whole, where its longest coherent run was a scrap. `find` is also
  about twice as fast (the products formed once a period). Its blind conv scan's period test reads the longest
  2-3-5-smooth stretch (`rp.math.fft.fast_length`, new; numpy's FFT is ~13x slower at a length with a large prime factor).
- Identify looks at continuous frames' payloads as at bursts': a CRC they carry and the fields at their start
  (`framing.crc.search`, `framing.fields.map`), from up to 3 symbols into the unique word, where no code was found.
- identify's join_boxes and cyclic_rate ask the cyclic features for the symbol rate alone (no carrier lines): join_boxes
  in half the time, cyclic_rate in a third; a box's rate is estimated on at most `settings.capture.BAUD_SAMPLES` of
  its channel (the same rates, two thirds the time).
- `rp.analysis.survey`, `SignalFile.identify`, `rpps survey` and `rpps identify` read 2**19 samples by default, not
  2**17 (`settings.capture.SAMPLES`), in frames of a 32nd of them (`settings.capture.FRAMES`; `find` keeps its 16th).
  The survey finds more of the signals
  and splits more of the boxes that held two; short bursts (BLE advertising) are found as before or better. A survey of 100 MS/s with symbol
  rates takes about 60 ms more. A spectrum this fine can show an OFDM carrier's empty centre subcarrier, so the survey
  can return that carrier as two boxes; identify joins them again (`join_boxes`).
- `identify`'s `join_boxes` cuts each box from one FFT of the capture instead of transforming the whole capture for
  each box: 7 to 60 times faster (4 s to 0.5 s on a 100 MS/s capture with 50 boxes).
- `rp.sync.rate.find_baud` (the survey's symbol rates) is 2.5 times faster: its spectrum is padded to a power of two
  and its floor is a running mean. The rates it gives agree with the earlier ones to 3e-5.
- A burst profile with a `try` step copies its receiver for each burst without copying the chains made for the
  hypotheses: they are shared, as the step's builder shares them, so they are no longer made again each burst. A copy
  of `btbr/acl` takes 0.6 ms, not 18 to 75. identify of an OFDM piece of an LTE carrier, on which the Bluetooth
  profiles cut thousands of bursts, takes 10 s, not 81, with the same result.
- A survey's symbol rates take a third less time, so a 100 MS/s survey takes 92 ms, not 126 (median). A box cut to a
  channel 3 or more times its width (`settings.capture.ONE_PASS`) is searched for a rate under Fs/2.5 only: no rate it
  holds lies above that, and the estimates are the same.
- The survey's level reading (`spectrum.boxes.read`) follows each level's runs in arrays: the same boxes, `find` 14%
  faster on 2**21 samples of 100 MS/s.
- `identify` profiles a box that others stand on when it shows an OFDM cyclic prefix itself (`join_boxes`): LTE's
  reference signals, read as narrow boxes on the carrier's, are the carrier's own, not signals on a raised floor. Such a
  box was skipped before. A transponder's raised floor shows no prefix and is still skipped. `Signal.merged` gains a
  third item, why the boxes were joined.
- `identify` runs each shipped profile of a fixed rate once a band: boxes of one signal (pulses or bursts the survey
  cuts into pieces) that find the same band for a profile are given what its run there gave, not run again. Results
  are the same; identify of a 100 MS/s capture takes 10 to 25% less time.

### Fixed
- `sync.SpreadSync` gates by its code's own ratio when that is under `settings.spread.GATE` (`settings.spread.SELF`): a code of 8
  chip pairs shows 1.6 over its median offset at best, and never locked.
- `rpps identify --out` on a SigMF recording named by its stem (`cap.sigmf`): it reads the `-data` file (pysdrlib's
  `sigmf.paths`) and a rerun skips the signals it wrote.
- The survey's floor keeps its last fit where a refit would follow a signal (a wide carrier read as the floor), and
  divides its first guess's bias: a hump over a flat floor stays a hump.
- The survey's groups of frames, tested together, grew a detection over the low threshold of their most: on a long read
  (thousands of groups) one carrier marked the whole band and narrow carriers were lost. It grows at p_lo/groups.
- `rp.code.Marker` of frames by control and `rp.code.Take` keep where a stream's frame starts in the stream (its ctx),
  not on the operator: one serves streams apart, a marker's each beginning with the word, and a frame start is begun
  once in each.
- `sync align` with a check locks at the stream's end on what it holds: a capture whose last frame has less than a
  period after it (one frame alone) reads it. Before, acquisition waited for a period more that never came.
- `gps/cnav2` (and `gps/l1c`) take the carrier by block estimation (`mpower`, 1 s windows, the search within 0.01
  cycles a symbol), not a Costas loop, which drifted on noise before the signal and lost a frame after a quiet lead.
  Its loopback and documentation transmit at the symbol rate, 100 a second (they said 50). `gps/cnav` (`gps/l2c`,
  `gps/cnav_l5`, `gps/l5`) the same, its search within 0.03 cycles a symbol.
- `sigfox/uplink` takes what the preamble left of the carrier by block estimation (`mpower`, 32-symbol windows), not a
  Costas loop (the same packets over the air).
- A branch transmitter of a plan's or counters' frames sends every block it began: at the end, frames go on until what
  the branches made is out (padded with the 0 point). Before, `gsm/tch_fs` cut its last control, speech and SACCH
  blocks short at the last frame asked for. A profile's `"idle"` drains a branch through the plan's next frames, and
  `gsm/tch_fs` sends a speech frame of zeros at the end, for the last block's second half (block diagonal). The drain
  counts the interleaver's delay in the branch's items (after the codes and bursts that follow it), and frames that place
  nothing the branches hold are dropped when the end gives up on them (warned), not sent as padding.
- A profile transmitting bytes frames them as it does bits: the runner takes a call's bytes as bits (positions too), so
  a `frame` of DFL bits falls every DFL bits. Before, `dvbs2/normal` given bytes in one call made one frame's controls
  only (the frames after it went out without pilots, and were lost), and `dvbs2/ts` mixed byte and bit positions.
  `dvbs2/ts`'s loopback sends whole transport packets.
- `gps/l2c` and `gps/l5` say what their loopback sends (three and four messages, at the symbol rate): `rpps check
  --loopback` fed them data at the chip rate (l5: an allocation of 126 GiB). The plain loopback receives in blocks, its
  noise added a block at a time, and a transmitted pilot is added a piece at a time: l5's takes 6 GB, not 17.
- `rpps check --air` passes a long transmission through the air a step at a time (`settings.check.AIR_STEP`): an air's
  ring holds 2^24 samples at most, and `gps/l1ca`'s 37 million were heard from the 20 millionth on (0 of 8 found).
- `rpps.sync.phase.MPower` corrects the window before the one it acquires in (a signal starting late in a window), by
  the line carried back: the window is held until the next says how (on the device too).
- `rpps.sync.ofdm.PilotAlign` slides half a window past a window it can't align, not a whole one, so a frame start
  late in a window is still found; `dvbsh/ofdm`'s loopback finds frames by the TPS, as over the air.
- A framed header transmitting puts in each frame the payload its `payload` says, the rest padded (it filled the frame:
  `drm_sdc`'s spare bits, GPS word 10's parity bits); one naming a field worked out from the payload still fills it.
- `rp.wave.Matched` gives its delay at the stream's end (half its taps, of zeros), as do a matched filter fused into
  `timing: known` or `mat` and its device form: `Shape` sends the pulse's tail, so a stream that ends with the signal
  keeps its last symbols (`dpmr/fdma` lost its last frame, `ccsds/tm_concat` its last transfer frame). The device
  Oerder & Meyr timing ends its stream with the last block's samples, as the host stage does.
- `rpps.sync.time.OerderMeyr` where a signal starts or ends part way into a window (a half of silence or a squelch's
  zeros): the window it starts in is held and timed by the next, whole one (or by itself where that is weaker); one it
  ends in does not move the loop; a window of zeros says nothing at any gate. Its device form does the same. The FM
  voice profiles lost a frame at the start or end of a transmission after quiet.
- `rpps.sync.FrameSync` does not match a preamble in the rounding left in zeros (a squelch's) by its FFT correlation:
  a window under `settings.frame.DUST` of the loudest preamble's energy matches nothing.
- `dmr/voice`, `dpmr/fdma`, `nxdn/traffic`, `ysf/dn` squelch the discriminator's noise (`"squelch": true` on the `fm`
  step), so the timing and frame sync see the transmission, not the noise around it.
- The profile schema takes a `"receive_only"` that is an expression (`gsm/tch_fs`).
- `rp.link.Text` (prefix codes, Varicode) does not read a character the stream ends in before its separator: it was
  cut, or is noise (PSK31 gave a stray character for the symbol after the signal).
- `rpps.sync.CPMSync` (MSK, GMSK, SOQPSK) does not start its timing loop on a window of noise (its lines against the
  power a quarter symbol rate off them, `settings.cpm.GATE`): a capture with a whole window of silence before the signal
  locked on the noise (`irig106/soqpsk_tg`, `milstd188181/soqpsk` read 1 bit in 5 right). The window before the first
  that passes comes out too, timed by it (the signal may start in it, or be too weak there to pass).
- `rpps.sync.PatternSearch` compares detections of different windows in one unit: a clean, strong frame raised its own
  window's noise level, so a partial match in the quieter window before it won (`lora/*` read a frame 4 symbols early,
  wrong, at high SNR).
- A block code transmitting frames of a stream held a frame's last bits over into the next one's first codeword (CCSDS
  telecommand put the next start sequence inside a codeword): a profile's `frame` control drives it to complete the frame.
- A link header sent a frame of its fields alone when the first block reaching it was empty (data still on its way).
- `meteor/lrpt_oqpsk` took its carrier, for some data, from the line offset QPSK's 4th power has at half the sample
  rate (nothing then decoded); it searches within 0.06 cycles a sample.
- `rpps.wave.cpm.stages.CPMDemod` searches again when the signal arrives part way through its first window (ARTM locked
  to noise on a wrong frequency and symbol offset), following the best few of each offset.
- A header that is not framed and has a field named `length` takes a control's `length` as that field (802.11's
  SIGNAL), not as a frame length.
- `rpps.sync.PlanTx`: a burst whose fields name no window says which of superframe, frame and slot is missing.
- `code marker` of a fixed length places each frame's data where it starts (positions after it no longer drift by the
  words taken off).
- `identify` read a signal through a channel bank as long as its batch's narrowest signal needed, so what it found could
  change with `jobs` (a burst count, a burst's length near a threshold). Every batch's bank now takes the length all the
  signals need together (`rp.signal.FFTBank.size`, new), and `jobs=1` and `jobs=4` give the same results. A shipped
  profile's band is cut by a bank as long as all the box's bands need, so a band run once (`shipped`'s cache) gives
  what it would give run again.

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
- A config cache for slow storage ([Definitions](docs/guide/definitions.md#reading-the-config-once)):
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
  DVB-S2 carrier decodes as is (the pool's 23.8 MBd group). `CodeDetection.inverted` says the sense by a code on a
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
