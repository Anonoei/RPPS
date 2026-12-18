# AGENTS.md

Read this first: it says where everything is.

RPPS (RF Parameter Processor Suite) is a Python library (numpy, optional C++ kernels) that generates and processes radio
signals: filters, sync, modulation, FEC, framing, and whole standards (DVB-S/S2, 802.11b, 802.15.4, BLE, ADS-B, CCSDS,
LTE and 5G NR to SIB1) as JSON profiles, plus blind analysis of unknown signals. It stays **signal agnostic**: a new
signal should be new definitions plus existing operators.

## If you have a recording

Look here before writing a script. Captures are raw samples, `.npy`, `.wav` (two channels: I and Q) or SigMF; a raw one
needs `--fs` unless its name says the rate.

| To | Run |
|---|---|
| see the frames a profile decodes | `rpps rx P capture --messages` |
| the capture is at another rate than P's, or the signal is off center | add `--freq 0`, or the offset: `--freq 250k` (P leaves the symbol rate open: `--baud 9600`) |
| it decodes nothing: find the step that loses the signal | `rpps trace P capture` (the same `--fs`, `--freq`, `--baud`) |
| look at what a step gave | `rpps trace P capture --until STEP --out step.npy` |
| check bits against a standard's sample data | `rpps trace P capture --until STEP --expect 0x1acffc1d` |
| compare with another decoder | `rpps rx P capture --against frames.txt` (a frame a line, in hex) |
| make a file for another decoder to read | `rpps tx P out.wav --rate BAUD --random 4k` or `rpps tx P out.cf32 --rate BAUD --in data.bin` |
| not know what the signal is | `rpps identify capture` |

## Commands

```
python tools/builder.py -s      # pip install -e ".[dev]"
python -m rpps build            # build the C++ kernels in place (rpps._native), for this Python
python -m pytest -n auto -m "not slow"                                     # what CI runs
RPPS_NO_NATIVE=1 python -m pytest -n auto -m "not slow and not kernels"    # the Python loops
python tools/builder.py -d      # docs: API, profile pages + llms files (tools/gen_docs.py), zensical --strict
python tools/screenshots.py      # media/ui_*.png for the README and UI guide: retake before each release (chromium, so `dx` here)
python -m rpps ls [resource]    # shipped definitions; also: show, graph, steps, rx, tx, reply, survey, identify, fmt
python -m rpps check <profile or file.json> [--loopback]    # every mistake of a definition at once
python -m rpps new <resource>/<name> [--from X | --type T]  # start a definition in your own directory
python -m rpps docs [name] [--copy DIR]                    # the guides and examples, as the wheel carries them
python -m rpps schema --vscode        # JSON Schemas of profiles and definitions + the VS Code setting for them (guide: Editor setup)
python -m rpps cache                # the config as one local file (slow storage); cache status / clear
python -m rpps monitor <capture or --device> --out DIR [--pcaps | --pcap -]   # every signal found, identified and received into a folder each
python -m rpps extcap --install     # RPPS and RPPS monitor as Wireshark capture interfaces; rpps wireshark --install: dissector, profile
python -m rpps serve [DIR|FILE]     # in a browser: a monitor folder, or samples/symbols/bits to take apart (rpps.ui, experimental; rpps[ui]);
                                    # --settings FILE for its options, --install-service [--user] for a systemd service
python -m rpps info                 # version, kernels and CPU extensions, machine, GPU, libraries, settings (nothing measured)
python -m rpps bench                # measure this machine and report (CPU, GPUs, storage); changes nothing
python tools/find_regression.py GOOD --bench NAME [--metric TEXT] | --test ID   # the commit a benchmark or test got worse at
```

A stale `rpps._native` warns at import: rebuild (`-c`) after touching `csrc/`.

## The model in one screen

```
samples -> symbols -> channel bits -> data bits -> packets
 signal (conditioning: samples -> samples)        sync (estimate + correct, at any representation; never in the data)
 wave (samples <-> symbols) | symbol (symbols <-> channel bits, LLRs on receive) | code (channel <-> data bits) | link (data bits <-> packets)
```

- Operators: `data * pipe` encodes, `data / pipe` decodes (`Pipe`: symbol, code, link); `data + stage` processes (`Stage`:
  signal, sync, wave); `pipe * pipe` / `stage + stage` make a `Pipeline`; `data >> sink` writes.
- `rp.Data` wraps an array with `Meta` (`Fs`, `sps`, `cf`, absolute position `meta.pos`, the stream). A `Stage` keeps
  per-stream state in `new_state(meta)`, held by `stream`; a `Pipe` keeps leftovers in `ctx`. Output must not depend on
  how the input is cut into blocks (any length, including 0).
- Form vs representation: `dtype` (SAMPLES, REAL, SYMBOLS, LLR, BITS, BYTES, MSG) and `Rep` (SAMPLES, SYMBOLS, CHANNEL,
  DATA, PACKETS). Operators check `takes()`; a link refuses channel bits (`rp.code.Uncoded()` between them).
- LLRs are log(P0/P1) (positive = 0). Bits are MSB first. `bool` arrays are bits, `uint8`/`bytes` are bytes.
- **Where a function goes is decided by what it takes and gives**, not what a standard calls it: estimating an unknown is
  sync; inserting/removing known structure belongs to the transform where it lives; finding where it starts is sync.
- Sync: block estimation over windows at absolute positions, tracked across windows (`sync.track`), is first class;
  per-sample loops (Costas, M&M, LMS) are second class.
- A profile (`config/profile/<family>/<mode>.json`) lists a signal's steps in receive order; `p.rx()` runs them,
  `p.tx()` runs the transforms inverted in reverse. Headers drive later steps through `controls` (positions, not time).

Full design: the `rpps.base` docstring (model, rule, categories, contracts, gray areas, type tags, streaming rules).

## Where things are

| Path | What |
|---|---|
| `src/rpps/<pkg>/` | one package per category: source, signal, sync, wave, symbol, code, link, profile, parallel, sequence, plan, analysis, base, math, utils, viz, ui |
| `src/rpps/<pkg>/__init__.py` | **the package's documentation** (its docstring), rendered in the API reference |
| `config/<resource>/` | JSON definitions: constellation, pulse, filter, sequence, scramble, fec, interleave, crc, frame, header, ofdm, beacon, linktype, table, plan, profile; `tags.json` |
| `csrc/rpps_native/` | C++17 kernels (pybind11), a folder per package, compiled via `units/`; the Python loop in the calling stage is the reference |
| `docs/` | the site: guides (`docs/guide/`), examples index, contributing, roadmap; `docs/api/`, `docs/profiles/`, `docs/reference/` and `docs/llms*.txt` are generated |
| `tools/` | (`tools/README.md` says what each does) `builder.py` (setup, kernels, tests, docs, release), `gen_docs.py` (API and profile pages, llms files), benchmarks (`bench_*.py`) |
| `examples/` | one self-checking script per recommended usage; the guides embed them and the tests run them |
| `tests/unit/` | a folder per package, plus `standards/`, `policy/`, `native/`; helpers in `tests/support/` |
| `projects/` | worked receivers on real signals, each with a README |

Imports run down the chain: nothing in the data path imports `analysis`, `profile` or `parallel` (`test_layering.py`).
Nothing under `src/` may import scipy (`test_numpy_only.py`).

## Where to read more

| Question | Read |
|---|---|
| What package X holds, and its rules | `src/rpps/X/__init__.py` docstring (`help(rpps.X)`) |
| Sync methods, feedforward rules | `rpps.sync` |
| Profile features (bursts, branches, grids, messages, kinds, requires) | `rpps.profile`; header-driven control: `rpps.profile.control` |
| What else a profile can say (before adding a feature) | the table in `rpps.profile`; `python -m rpps keys profile` |
| Step kinds a profile can name, and their keys | `rpps.profile.steps`, `python -m rpps steps [category kind method]` |
| Definition format, names, `extends`, tags | `docs/guide/definitions.md` |
| What each resource holds; named config paths and the cache | `docs/guide/resources.md`, `docs/guide/config.md` |
| Which blind tool answers which question | `rpps.analysis` |
| Parallel region, batch kernels | `rpps.parallel` |
| Effort levels and measured gains | `rpps._effort` |
| Making it faster | `docs/guide/speed.md` |
| How to use it for a task | `docs/guide/*.md` |
| Setup, test markers, kernel pitfalls, CI, releases, finding a regression | `docs/contributing.md` |
| Everything at once | `docs/llms-full.txt` (after `python tools/gen_docs.py`) |

## Conventions

- **Operators first:** keep features inside `*`, `/`, `+`, `>>` rather than adding setup calls.
- **No aliases:** a rename or move drops the old name and fixes the callers; one name per definition. The one exception
  is the stable API (`docs/guide/integrating.md`): its old name stays one release, warning, then goes.
- **Be explicit:** fix a caller rather than loosen a contract check.
- **Private stays private:** no `_name` of another class or package, no new package cycle; operator state of a stream
  never on the operator (`docs/contributing.md`, Design rules).
- **Keys are declared** beside the code that reads them, in the change that does: a step's at the end of its builder's
  module (`rpps/profile/steps/`), a definition's beside its loader's `register_domain` (`python -m rpps keys <resource>`).
- **Batched first, for the GPU:** every process (operators, codecs, identify, survey, monitor) should take many
  channels, signals, windows or hypotheses in one call. It speeds NumPy and C++ too; give new work a batch axis, then a
  device form, and measure (`docs/contributing.md`, Design rules).
- **Python first, then C++:** write the stage in Python with a block-cut test; move hot loops to `csrc/` behind
  `rpps._accel.native`, keeping the Python loop as the reference the tests compare against. A primitive's kernel goes
  behind a `rpps.math`/`rpps.signal` wrapper that stages share; one stage's loop stays in that stage until a second caller.
- **Tuning numbers go in the package's `settings.py`**, read as `settings.<module>.<NAME>` where used; a default
  argument is `SENTINEL` (`docs/contributing.md`, Settings).
- **Decoders return status, never keep it** (`decode(x, status=True)`), so one loaded code serves many threads.
- **Read the standard** when a decode does not work, instead of guessing.
- **Before pushing:** `ruff check`, `pyright` and the tests of every area touched pass on the final tree (after a squash or rebase too): CI runs them all, and a pushed break costs a 30-minute run.
- **Statistical tests** assert with a margin measured over many seeds.
- **No `out=` on a reduction or an accumulation** (`np.sum`, `max`, `mean`, `any`, `median`, `cumsum`, `cumprod`, `.reduce`,
  `.reduceat`, `.accumulate`): numpy 2.3.0 to 2.3.4 never free that array, and a long `rpps monitor` grows until it is
  killed. Assign the result (`c[1:] = np.cumsum(x)`), even where `out=` looks like the obvious saving
  (`tests/unit/policy/test_numpy_out.py`).
- **Docs live with what they describe:** concepts in the package/module docstring, usage in a guide that embeds an
  example script. Python blocks in README.md and `docs/` run in the tests (mark untestable ones
  `# docs: skip`). User-facing changes go in CHANGELOG.md under Unreleased: a line or
  two under Breaking, Added, Changed or Fixed and its area, no heading per feature (`docs/contributing.md`, Changelog).
- Branch from `dev`; `main` is released.
