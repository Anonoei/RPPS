# tools/

Scripts for working on RPPS: none of them is part of the installed package. Run them from the repository root
(`python tools/<name>.py --help` lists each one's options; its docstring says more).

## Everyday

| Script | What it does |
|---|---|
| `builder.py` | the local build helper: `-s` setup, `-c` C++ kernels, `-d` docs, tests, release |
| `check.py` | the tests and benchmarks of what a change touches, run together |
| `gen_docs.py` | the generated documentation: API pages, profile pages, reference pages, the llms files (the nav's lists are rewritten when a family is new) |
| `screenshots.py` | the UI screenshots in `media/` (README, UI guide, gallery) from synthetic captures; retake them for each release |
| `capture.py` | a test transmitter's samples (`support.mod:function --arg k=v`) written to a file the CLI can run on |
| `spec_table.py` | a table out of a standard's .docx (`--find`, `--table N --json`), for a config table |
| `register.py` | what a new profile still needs: tags, a CHANGELOG line, a roadmap row, a test (`--fix`: format, nav, docs) |
| `gen_ldpc.py` | DVB-S2 LDPC definitions from xdsopl/LDPC's address tables |

## Finding a regression

| Script | What it does |
|---|---|
| `compare.py` | speed against another commit, both run side by side |
| `find_regression.py` | the commit a test or a benchmark got worse at (`--bench NAME --metric TEXT`: by halves in a worktree; not a hand-made `git bisect`) |
| `fuzz.py` | damaged signals into the blind and receive tools, which must answer or say why not |

## Benchmarks

Each takes `--save`, `--update-baseline`, `--check` (exit 1 on a regression) and `--compare FILE`: `_bench.py` keeps the
results in `.benchmarks/<name>/` (git-ignored: they are of this machine). Run them on an idle machine.

### Speed

| Script | What it measures |
|---|---|
| `bench_stages.py` | stages, Python loops against the C++ kernels; a chain threaded against not |
| `bench_kernels.py` | every `rpps._native` kernel: time, and a hash showing its output did not change |
| `bench_profile.py` | where each shipped profile's receive time goes, step by step |
| `bench_parallel.py` | DVB-S2 frames a second, serial against the parallel runner (`--gpu`) |
| `bench_wgpu.py` | every GPU against the host: whole receivers by channels, each kernel by batch size |
| `bench_resample.py` | the fractional polyphase resampler |
| `bench_monitor.py` | a whole `rpps monitor` run: speed, memory (its own and its processes'), what it keeps; `--minutes` for a soak |
| `bench_lte.py` | real-time factor of the LTE downlink profile |

**Changing a shader or a device stage:** run `bench_wgpu.py --update-baseline` before and `--check` after, on discrete
and integrated GPUs of more than one machine. Drivers compile the same shader differently, so a change that is free on
one GPU can slow another.

### Sensitivity and accuracy

| Script | What it measures |
|---|---|
| `bench_fec.py` | BER and FER of the main codes; the Eb/N0 each needs |
| `bench_snr.py` | each profile in noise and off frequency: frames received against Es/N0 and carrier offset, bit errors against theory, charts |
| `bench_cpm.py` | the CPM receiver: bit errors against Eb/N0, and speed |
| `bench_effort.py` | per effort level, the lowest Es/N0 each chain decodes at, and how fast |
| `bench_modclass.py` | the lowest Es/N0 each modulation detector names each constellation at |

### Blind analysis

| Script | What it measures |
|---|---|
| `bench_finder.py` | the signal finders against synthetic scenes: detection, false boxes, placement, SNR, time |
| `bench_boxes.py` | the survey's boxes on scenes of real transmissions with known bands (adjacent carriers, bursts, the shipped profiles' own signals, a weak FM AFSK, a transponder hump), scored as found / partial / missed, split and false boxes; `--set read.NAME=v` to see what a setting would do |
| `bench_work.py` | the work the library does, counted exactly (`rpps._work`: definitions loaded, profiles and steps built, operators copied, scans run, solves made) its CPU time over a calibration loop and the memory it grows by (`--limit-gb`, 1 by default), on `check`, survey, identify and scan workloads, each in a process of its own: a count that grew is repeated work whatever else the machine runs; `--check` fails on it |
| `bench_bursts.py` | the burst tooling on synthetic scenes: speed, recall, grouping, what the trial reads (LoRa frames, Z-Wave, 802.15.4g named) |
| `bench_ident.py` | how far `rpps.analysis.identify.signals` gets on each shipped profile's signal, and whether its result receives it |
| `bench_blind.py` | which codes and scramblers `rpps.analysis.identify` breaks, from how many symbols |
| `bench_catalogue.py` | which of your own profiles a signal is, with the shipped definitions off |
