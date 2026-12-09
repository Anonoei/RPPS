# projects

Worked examples of using RPPS (with [pysdrlib](https://github.com/Anonoei/pysdrlib) for the radio) on real signals. Each folder is one project with its own README. They are plain scripts: run them from the repo root (`python projects/ble/ble_scan.py ...`), every script answers `--help`.

## Where to start

| difficulty | project | what it shows |
|---|---|---|
| beginner | [fm_radio/](fm_radio/) | FM broadcast receiver with stereo and RDS: the shortest path from samples to sound |
| beginner | [ble/](ble/) | Bluetooth LE advertising: GFSK demodulation, whitening, CRC-24, PDU parsing |
| beginner | [adsb/](adsb/) | 1090 MHz ADS-B / Mode S: pulse-position decoding, CRC, aircraft position |
| intermediate | [wifi/](wifi/) | 802.11b DSSS and 802.11a/g OFDM receivers, MAC parser, access-point scanner |
| intermediate | [spectrum/](spectrum/) | wideband sweeps, channel occupancy, allocation lookup, live sweep monitor, gain tuning |
| intermediate | [reference/](reference/) | what a receiver's measurements are worth: its reference and an LNB's LO from LTE cells, each carrier's feed from a two-feed capture, dBFS to dBm |
| intermediate | [tdoa/](tdoa/) | locating a transmitter from time differences between synchronised receivers (simulation-tested) |
| advanced | [atsc/](atsc/) | ATSC 8VSB digital TV: equaliser, trellis, Reed-Solomon, MPEG transport stream, live monitor |
| advanced | [lte/](lte/) | LTE downlink: cell search, MIB, SIB1 and SI messages, carrier scanner |
| advanced | [p25_dmr/](p25_dmr/) | P25 phase 1 / 2 and DMR control and voice decoding, IMBE vocoder, live monitor |

Order within a level does not matter. `common/` holds the helpers every project shares (below), `tests/` the tests.

## Setup

Any radio pysdrlib supports works. Install RPPS and pysdrlib (and `pw-play` or `paplay` for sound).

- **Which radio:** `--radio` (with `--remote`, `--serial`, `--label`: pysdrlib's options), else `PYSDRLIB_RADIO=<pysdrlib driver or target>`; unset uses the first radio pysdrlib finds.
- **Remote radio:** `PYSDRLIB_RADIO=host/` (a `pysdrlib server` on the machine with the radio: it picks one that can tune and sample as asked; `host/b210` names one), or `PYSDRLIB_SERVERS` to look on several; every script that opens the radio through `common/radio_io.py` uses it.
- **Gain** is one number everywhere (`--gain`, the ladders): a fraction 0-1 of the radio's own range (pysdrlib `set_rx_gain`), so the same fraction is the same place in the range on any radio.
- **Two receive channels:** `--rx-channels 2` makes `wifi_scan`, `ble_scan`, `vhf_scan`, `voice_scan`, `lte_scan` and `gain_search.py` test two gains per capture on a radio with two receive channels; it needs the same signal on both inputs. pysdrlib picks each channel's port by the frequency (its frontends file says which antenna is on which port).

## common/

- `capture_file.py`: read and write sample files through `rp.source`: the format an extension names, else cf32; SigMF too.
- `radio_io.py`: open the radio, set gains, grab samples, count clipping, `capture_clean` (the highest non-clipping gain for bursty signals).
- `gain_search.py`: choose the gain for a band.

### gain_search.py

    python projects/common/gain_search.py 507M --sig 500.5M 505.5M --vac 508M 513M    # tune MHz, the signal's band, an empty band

Tries gains from 0 to 1 in steps of 0.05 and scores each: in-band SNR, minus a large penalty for ADC clipping, minus a penalty for lines in the empty band that most settings don't show (overload and intermodulation the gain caused). A line present at nearly every setting is the band's own, or the radio's spur, and isn't counted. Prints the answer as a `--gain G` flag. Do this for each band: a gain that suits FM is not right for UHF.

### Recording a capture

    python -m rpps record hackrf --freq 507M --rate 20M -t 0.6 --gain 0.8 -o data/capture.cf32

`--device` takes a radio here or on a pysdrlib server (`server/hackrf-0`). `.cf32` is complex64, which the scripts here read (`.cf64` is complex128). A name ending `.sigmf` records SigMF.

## Conventions

- **Gain:** tune it for the band to remove artifacts (clipping, the intermodulation lines overload makes), not just to maximise SNR. `gain_search.py` scores both.
- **Clock error:** a radio's reference is typically tens of ppm off and drifts, so every tool here estimates the carrier offset instead of assuming it.
- **Captures** are complex64 (`.cf32`) at the stated sample rate, centred so the DC spike misses the signal. Keep them in an untracked `data/`.
- **Standards:** each project's README says which parts of which standard were used; when a decode stalls, read the standard.
- **Imports:** a script starts with a one-line bootstrap that puts every project folder on `sys.path` via `_paths.py`, so any script can import any other module and runs from any directory. Module names are unique across folders.
- **Tests:** `python -m pytest projects/tests` (every script compiles, imports and answers `--help`; synthetic-signal tests for ADS-B, ATSC and the sweep).
- Listen-only: nothing here transmits, and encrypted traffic is not decoded.
