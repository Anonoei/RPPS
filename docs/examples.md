# Examples

Each script in [examples/](https://github.com/Anonoei/RPPS/tree/main/examples) shows the way RPPS recommends doing one
thing, and checks that it worked. Run them from the repository root (`python examples/<name>.py`). The ones in the first
table make their own signals and need nothing else; `tests/unit/policy/test_examples.py` runs them, and the guides show them in
full.

| Script | Shows | In |
| --- | --- | --- |
| quickstart.py | Bits to symbols and back in ten lines | [The data model](guide/data-model.md#bits-to-symbols-and-back) |
| operators.py | `*` encodes, `/` decodes, links made of operators, partial blocks, `Uncoded` before a link layer | [The data model](guide/data-model.md#operators-links-and-partial-blocks) |
| soft_decisions.py | LLRs from the demodulator straight into the decoder, and what deciding early costs | [The data model](guide/data-model.md#soft-decisions) |
| channel_and_sync.py | A simulated channel built from stages, and blind recovery with the block estimators | [Receiving](guide/receiving.md#a-simulated-channel-and-recovery-with-block-estimators) |
| cpm.py | Continuous-phase modulation: transmit, a channel, and a soft-output coherent receiver | [Receiving](guide/receiving.md) |
| streaming_io.py | Sources and sinks (SigMF), iterating vs by hand (`stream=`, `ctx=`), pipelined threads and their load | [Receiving](guide/receiving.md#sources-sinks-and-carried-state) |
| channel_shm.py | Several signals at once: one process channelizes, the others each receive a channel from shared memory | [Real time](guide/real-time.md#more-than-one-signal) |
| profile_loopback.py | A known signal from one definition: a profile transmits with header fields and receives in any block cut | [Profiles](guide/profiles.md#transmit-and-receive) |
| testing_receivers.py | Frames made wrong on purpose, and answering what is received | [Profiles](guide/profiles.md) |
| parallel_rx.py | A profile's frame-parallel region on threads and processes, the same output as the serial runner | [Profiles](guide/profiles.md#more-than-one-core) |
| own_profile.py | Your own profile found in a capture, with each result as it comes | [Unknown signals](guide/unknown-signals.md#your-own-definitions) |
| own_definitions.py | A new signal as JSON definitions in your own config directory, one profile extending another | [Definitions](guide/definitions.md#your-own-signal-in-your-own-directory) |
| profile_variants.py | One profile, several variants (choices and `when`), and an HDLC FCS built from two CRC-8s (a composite check) | [Definitions](guide/definitions.md#variants-choices-and-when) |
| zc_modes.py | A Zadoff-Chu preamble whose root picks each frame's modulation and code, through a table, frame by frame | [Profiles](guide/profile-building.md#a-preamble-that-says-what-follows) |
| ofdm_links.py | IEEE 802.11a/g, DVB-T and DAB+ from resource maps: each transmitted through echoes and a carrier offset and received by its profile | [Profiles](guide/profile-building.md#ofdm-systems) |
| mftdma.py | DVB-RCS2 MF-TDMA: the burst time plan and clock read from the forward link, bursts of two reference waveforms sent on it and each decoded in its slot; a plan learned from the bursts |
| tetra_session.py | TETRA random access: a mobile written as reply rules listens to a base station's carrier, asks for a slot, reads the grant and sends in the slot it was given, all on samples |
| list_definitions.py | Every shipped definition, as `python -m rpps ls` prints them | [Definitions](guide/definitions.md) |
| integrating.py | `rp.sync.Lock` found once and followed on later blocks; `rp.profile.Decoder` from a band at another rate and offset to `Message` records | [Building on RPPS](guide/integrating.md#a-lock-and-a-profiles-messages) |
| by_hand.py | A signal taken apart by hand: a demodulated signal read as bits (`slicer`), a span erased, fields of frames named | [In a browser](guide/ui.md#by-hand) |
| unknown_signal.py | `rp.analysis`: survey a capture, then name the profile for each signal or say what is unsolved | [Unknown signals](guide/unknown-signals.md) |
| finding_signals.py | Boxes on the signals in a capture, at once or block by block for a display | [Unknown signals](guide/unknown-signals.md) |
| bursts.py | The bursts of a capture: found, grouped into systems, and tried | [Unknown signals](guide/unknown-signals.md) |
| workbench_files.py | Files with layers you know, to take apart with `rpps serve <file>` | [In a browser](guide/ui.md#files-to-practise-on) |
| wireshark_packets.py | Decoded packets in Wireshark, and packets back out: a profile's capture rules, pcapng, and the transmitter | [Packets](guide/wireshark.md) |
| dvb_si.py | DVB service information out of a transport stream: the network, its services and the time | [Packets](guide/wireshark.md#dvb-service-information) |
| packet_compression.py | IP over an HDLC link with compressed headers and payloads, from definitions alone | [Packets](guide/wireshark.md#compressed-links) |

These need more than the package:

| Script | Shows | Needs |
| --- | --- | --- |
| [e2e.py](https://github.com/Anonoei/RPPS/blob/main/examples/e2e.py) | FM RDS by block estimation (Oerder & Meyr timing, M-th power carrier), live plots | the [PySDR RDS recording](https://pysdr.org/content/rds.html) at `data/fm_rds_250k_1Msamples.iq`, matplotlib |
| [e2e_mat.py](https://github.com/Anonoei/RPPS/blob/main/examples/e2e_mat.py) | The same RDS receiver with block estimators and no loops | the same recording, matplotlib |
| [e2e_profile.py](https://github.com/Anonoei/RPPS/blob/main/examples/e2e_profile.py) | The same RDS receiver as a profile built in code and run; RDS blocks found by their checkwords, the station's name read | the same recording |
| [live_profile.py](https://github.com/Anonoei/RPPS/blob/main/examples/live_profile.py) | Survey and profile the signals of a live radio | a radio or I/Q server (pysdrlib) |
| [window.py](https://github.com/Anonoei/RPPS/blob/main/examples/window.py) | The window functions and their spectra | matplotlib |

Worked receivers on real signals (FM with RDS, BLE, ADS-B, Wi-Fi, ATSC, LTE, P25/DMR, spectrum sweeps, TDOA) are in
[projects/](https://github.com/Anonoei/RPPS/tree/main/projects), each with its own README.
