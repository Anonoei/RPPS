# Coming from GNU Radio

What a GNU Radio block is here, and how to bring in filters and codes made elsewhere.

## Blocks and their equivalents
| GNU Radio | Here |
|---|---|
| `fec` LDPC `.alist` | `import_alist` |
| `digital.crc`, reveng entries | `crc`: reveng's fields; `check` is verified on load |
| `additive_scrambler`, CCSDS, DVB | `sequence/recurrence` (the register as a recurrence: `taps`, `init`) and `scramble/additive` naming it (`frame` = restart structure, `period`) |
| `scrambler_bb`, G3RUH, V.35 | `scramble/feedthrough` (`register`: fibonacci, galois_left or galois_right; `poly` = the polynomial's exponents, 1 + x^14 + x^17 is [14, 17], as the standards write it; `seed`). A recurrence's `taps` are positions in its window instead, from 0 |
| `cc_encoder_def(polys, k, rate)` | `rp.code.Conv(...)`, or the mother code `conv/k<K>_<g1>_<g2>` and its punctured rates `conv/k<K>_<g1>_<g2>/<rate>`; generators are bit lists (`0o171` is `[1,1,1,1,0,0,1]`), the first bit multiplying the current input |
| `firdes.low_pass(gain, Fs, cutoff, transition, window)` | `fir` `windowed`: `cutoff`, `transition`, `atten_db`, `units: "hz"`, `gain` |
| `firdes.root_raised_cosine` | `pulse/rrc/<alpha>` |
| `fir_filter_ccf` | `fir` `taps` (complex: `taps_imag`) |
| `iir_filter_ffd(fftaps, fbtaps)` | `ba_def(fftaps, fbtaps, convention="gnuradio")`. Default `oldstyle=True` adds the feedback terms, so `a = [1, -fbtaps[1:]]`; `oldstyle=False` is scipy's |
| `single_pole_iir_filter_ff` | `iir` `single_pole` |
| `differential_encoder_bb`, NRZI, Manchester | profile step `{"code": "line", "name": "nrzm" \| "nrzi" \| "manchester" \| "thomas" \| "invert"}` (`rp.code.Line`) |
| `correlate_access_code`, sync words | `sequence/word` plus `{"sync": "find_word", "sequence": ...}` to find it and `{"code": "insert", "sequence": ...}` to attach / strip it |
| `conjugate_cc` (spectral inversion) | `{"signal": "conjugate"}`; or a constellation map "inverted" at the symbol level |
| `freq_xlating_fir_filter` + decimation | `{"signal": "channelize", "freq": ..., "width": ...}` (designed from the stream's rate) |
| `rational_resampler` | `{"signal": "resample", "up": ..., "down": ...}` |
| `quadrature_demod` / `frequency_modulator` | `{"wave": "fm", "h": ..., "sps": ...}` (FSK, GFSK, GMSK) or `{"wave": "fm", "deviation": ...}` (analog) |
| `am_demod`, `ssb` | `{"wave": "am"}`, `{"wave": "ssb", "bw": ..., "sideband": ...}` |
| `hdlc_framer` / `hdlc_deframer` | `frame/hdlc` and `{"link": "framing", "name": "hdlc"}` (streaming, any block cut) |
| `packet_headergenerator` + CRC trailer | `header/link` with `fields`, `payload` and `fcs` (a CRC over header and payload after the payload) |

Anything GNU Radio builds from parameters can be built without a file: `rp.code.Hamming/RS/Repetition/Conv`, or `rp.code.init(name, dict)`.
Frequency hopping is written in a burst plan (`hop`), not as a step of a profile.

## Bringing in existing data
Definitions never point at other files. Convert instead; the result is a normal definition:
```python
# docs: skip
rp.signal.filters.import_fir("taps.f32", dtype="f32", name="my_lp", dest="mine")     # also .txt/.csv, .npy/.npz, C/Python arrays, Xilinx .coe
rp.signal.filters.import_iir("sections.npy", form="sos", name="my_iir", dest="mine") # form: sos | ba | zpk
rp.code.import_alist("code.alist", "mine", dest="mine")                     # LDPC, MacKay alist
rp.add_config_path("mine")
```
Without `name` they return the dict. Arrays in memory go through `fir_def`, `sos_def`, `ba_def`, `zpk_def`. An existing file is only replaced with `overwrite=True`.
