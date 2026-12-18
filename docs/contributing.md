# Contributing

How RPPS is built and how to add to it. The design (the model, the rule that decides where a function goes, the
categories' contracts, the streaming rules) is [`rpps.base`](api/base.md); read it before adding an operator.

## Where documentation goes

| Kind | Home |
|---|---|
| What a package, module or operator is and why (design, rules, contracts, method, references) | its docstring: the API pages render it |
| How to use RPPS for a task (recommended ways, end to end) | a guide in `docs/guide/`, embedding a script from `examples/` with `--8<-- "examples/<name>.py"` |
| A runnable, self-checking demonstration | `examples/<name>.py`, run by `tests/unit/policy/test_examples.py` |
| What agents need first | `AGENTS.md`; `llms.txt` / `llms-full.txt` are generated from it and the docstrings |
| Definition file formats | `docs/guide/definitions.md`, `docs/guide/resources.md` |

Python blocks in README.md and `docs/` run in `tests/unit/policy/test_docs.py` unless they hold `# docs: skip`. `python tools/builder.py
-d` builds the site with `--strict`, so a broken snippet path or docstring cross-reference fails the build.
It charts every shipped profile (`docs/profiles/`), so one that no longer builds fails too; a new profile family needs
its page in `zensical.toml`'s nav (the build prints the list).

## Setup and workflow

```
git clone https://github.com/Anonoei/RPPS && cd RPPS
python tools/builder.py -s        # pip install -e ".[dev]"
python -m rpps build               # build the C++ kernels in place (C++17; RPPS_BUILD_JOBS files at once)
python tools/builder.py -t        # pytest
```

`tools/builder.py -h` lists the rest: `-d` docs (API and profile pages, llms.txt, then `zensical build` into `site/`; `zensical serve` to preview), `-b` sdist and wheel (then `twine check`), `-l` local install, `-v M|m|p` version
bump and `-u` upload (both dry runs without `-r`; upload goes to TestPyPI without it).

`pyproject.toml` is the only place that names a dependency, CI included: `[build-system]` (setuptools, numpy, pybind11),
`dependencies` (numpy, pysdrlib), extras `viz` (matplotlib), `test` (pytest, pytest-xdist, coverage), `oracle` (scipy), `docs` (zensical, mkdocstrings-python),
`dev` (all of them plus twine, build, bumpver). It also holds `[tool.cibuildwheel]`, `[tool.bumpver]` and the pytest markers.

Branch from `dev`, merge back into it; `main` is released. Scratch scripts are not committed; worked examples that reuse
RPPS and may be upstreamed go in `projects/`.


## Repository layout

```
src/rpps/            the package: one sub-package per category (rpps, Where things are)
csrc/rpps_native/    C++ kernels, built as rpps._native (optional)
config/              JSON definitions, copied into the wheel as rpps/config
tests/unit/          the test suite, a folder per package
tests/support/       helpers the tests share; tests/vectors/ reference vectors
tests/run_wheel_tests.py  the kernel tests and examples against an installed wheel (cibuildwheel)
examples/            one script per recommended way of doing a thing, each checking itself
docs/                the guides (markdown; docs/api/, profiles/, reference/ and the llms files are generated)
projects/            worked examples on real signals (FM, ADS-B, ATSC, LTE, P25 ...), each with a README
data/                captures (git-ignored)
tools/               builder.py (the local build helper), gen_docs.py (API, profile and reference pages, llms files),
                     benchmarks run by hand, bench_<name>.py (stages, profile, ident, blind, fec, cpm, modclass,
                     finder, boxes, work, effort, lte, parallel, wgpu, resample, catalogue, monitor), fuzz.py (damaged signals into the tools), check.py (the tests and benchmarks of a change), find_regression.py (which commit made one worse), compare.py (speed against a commit); each benchmark takes --save, --update-baseline and --check
                     (tools/_bench.py), keeping this machine's results in the git-ignored .benchmarks/<name>/
setup.py             builds the native module and copies config/
```

**Decoder regressions:** `python tools/bench_fec.py --check` measures the BER and FER of the main codes (convolutional,
LDPC, turbo, TPC, polar, short block and algebraic) and compares the Eb/N0 each needs with this machine's baseline
(`--update-baseline` on a good commit first); its charts, in `.benchmarks/fec/charts/`, draw the baseline behind
the new curves. Run it after touching a decoder or its kernel.

**Receiver regressions:** `python tools/bench_snr.py --core --check` receives ten profiles in noise and off frequency
(about 4 minutes) and compares the Es/N0 each needs for 90% of its frames and how far off frequency it reads with this
machine's baseline; its charts are in `.benchmarks/snr/charts/`. Without `--core` it runs every profile that has a
`"loopback"`. Run it after touching sync, a filter or a shared receive step.

**Crashes:** `python tools/fuzz.py --cases 1000 --jobs 8` gives damaged signals to the blind and receive tools, which
must answer or raise an error they mean to. A failure prints the seed that repeats it.

`python -m rpps` has `ls`, `show <ref>`, `check <ref>`, `steps`, `schema`, `rx`, `tx`, `survey`, `identify` and
`fmt`. In code,
`rp.load("<resource>/<name>", **params)` loads any definition.


## Adding things

- **A definition** (constellation, code, scrambler, pulse, CRC, sequence, header, table, profile): a JSON file in
  `config/<resource>/` (the folder says what it is) with `type`, `comment` and `ref`; `python -m rpps ls <resource>` to see it,
  `python -m rpps fmt --check` for style.
- **What runners ask of an operator** is declared on `rpps.base.Pipe` and `Stage` with defaults (`CONTROLS` and
  `control`, `mark_frame`, `pos_rate`, `EMITS`, `BATCH`, `SCOPE`, `params_snapshot`...): override what applies.
- **An implementation** (a code type, a sync method): put it in its category's package (`rpps.base`, The rule); subclass
  `Pipe`, `Stage` or `BitStage` with `CATEGORY`, `takes` and `SCOPE`; register its loader and its profile step
  (`rp.profile.steps.register_step`, `register_sync_method`), or name any `Stage` by module path in a profile
  (`{"signal": "class", "class": "mypkg.Gain", "args": {...}}`). A code type subclasses `code.CodeType` and defines
  `_decode(x, ...) -> (output, errors per codeword or None)`, keeping nothing of the call on itself. Write Python first
  with a block-cut test; move hot loops to C++ after.
- **A step key** (a new setting a builder reads): declare it in the same module as the builder, at its end
  (`declare_steps`, `declare_methods`, `declare_merged`: `"<type>[!] help"`, "!" when a step needs it; your own
  registrations take `keys=`). The tests run strict: a builder reading a key its kind or method does not declare fails
  them.
- **A definition key** likewise: `_config.declare_definition` beside the `register_domain` of its loader, with `"!"`
  only where the loader cannot do without it.
- **A sync estimator:** block operations over windows at absolute positions, tracked by `sync.track`. A per-sample loop is
  second class, chosen by name in `defaults`.
- **A signal:** a profile, which should need no new operator code ([Profiles](guide/profiles.md)).
- **A source:** subclass `Source`, say what representation and sync it gives, set its rates and each block's position.
- **Branches:** `data + rp.Tee(a=..., b=...)` runs each branch in its own stream (FM stereo L+R and L-R); profiles stay one chain.


### A standard, start to finish

```
python -m rpps new profile/<family>/<mode> --from <a close profile>   # a child; --template gfsk_burst|psk_burst|ofdm_burst|ook_burst: a working copy to change step by step
python -m rpps check <family>/<mode> --loopback        # loads, lists every mistake at once, transmits and receives itself
python -m rpps check <family>/<mode> --air --snr 20     # and over a pysdrlib air: several leads, the end, in blocks
python -m rpps trace <family>/<mode> --loopback        # how much each step gave: the first that gave nothing is where to look
python -m rpps trace <family>/<mode> --loopback --until <step> --expect 0x475c58cc...   # the step's bits against the standard's sample: names a shift, an inversion or a bit order
python -m rpps trace <family>/<mode> capture.cf32 --fs 4e6 --until timing   # the same on a capture, stopping at a step
python tools/register.py --fix                         # what is missing (tags, CHANGELOG, roadmap, test); formats, writes the nav and docs
```

1. Read the standard's sample data first (most have an appendix of access codes, headers, CRCs): a test built from it
   settles every bit order before a profile exists.
2. Build the parts as definitions, a CRC, scrambler, header, sequence; `gf2mod(x, g)` and `bitrev(x, n)` in expressions work
   a block code's parity out of the construction, so a profile takes the standard's own parameter (a LAP, a primary
   scrambling code) and not a pasted constant.
3. Write the profile's steps in receive order. Transmitting comes with it for every transform; a `try` step (hypotheses) sends
   by its first hypothesis (`"tx"` picks another), so `--loopback` exercises the whole chain.
4. Write the test's transmitter from the standard's text with `tests/support/radio_tx.py` (`lsb`, `whitener`, `crc`,
   `remainder`, `gfsk`, `psk`, `linear`, `spread`, `ofdm`, `impair`, `receive`), not with the profile: a profile's loopback proves it agrees with itself only.
   `tools/register.py` says when a profile's tests have no transmitter of their own.
5. Hypotheses (`code try`) over a number are `"each": {"n": {"range": [0, 28]}}` and `"calc": {"slice": "[0, 54 + 8*(1 + n)]"}`.
   Messages are kept one for a place and kind; hypotheses that read the same place and can all check (an unknown clock)
   name their `"kind"`s, or the runner warns that one was dropped.

### What each addition touches

| Adding | Files |
|---|---|
| a definition | `config/<resource>/<name>.json` |
| a kind of definition, or a key of one | its loader's module (loader, `declare_definition`, `register_domain`) |
| a code type | `src/rpps/code/types/<name>.py` (`CodeType`, `@register`), its import in `code/types/__init__.py`, its keys in `code/serial.py` |
| a step kind or sync method | the operator in its package; builder and keys in one `rpps/profile/steps/` module |
| a kernel | `csrc/rpps_native/<package>/<name>.cpp`, a `units/` include, `core/module.cpp`; the Python loop stays beside its caller (Native kernels) |
| a device form | the operator (`rows_form`, with a GPU) and the backend in `rpps/_gpu/webgpu/` (Device kernels) |
| something runners ask of operators | a default on `rpps.base.Pipe` or `Stage`, then the overrides |

A stage's block-cut test uses `tests/support/blocks.py` (`run` over `cuts(n)`): the same output for any cut.

## Design rules

For new and changed code. `tests/unit/policy/test_encapsulation.py` checks the first (and that packages don't come to
need each other), with a list of what broke it when it was written: the list only shrinks.

1. Nothing outside a class reads or writes its `_names`, and nothing outside a package imports its `_names` (the root
   `rpps._*` helpers are everyone's).
2. What a caller asks of an operator is declared on `Pipe` or `Stage` with a default, not looked for with `getattr`.
3. What a stream leaves behind lives in `new_state` or `ctx`, never on the operator.
4. A key is declared beside the code that reads it where registration allows it (`keys=`).
5. A function of several phases sharing mutable locals becomes a class.
6. Everything is batched, and meant for the GPU: see below.

**Batched first.** Every process (operators, codecs and the analysis: identify, survey, monitor) should be able to take
many channels, signals, windows or hypotheses in one call, and be optimized for GPUs. Batching speeds the host too (fewer
calls, vector instructions, threads across rows), so write new work with a batch axis from the start: batched in NumPy or
C++, then its [device form](#device-kernels-gpu), the host path staying as the reference. Much of the library does not yet
do this; a loop over items one at a time is something to remove, not a pattern to copy. Measure each step.

## Native kernels

`rpps._native` (C++17, pybind11, `csrc/rpps_native/`) holds the per-sample loops and decoders (AGC, Costas, timing,
equalizers, IIR sections, the one-pole loops of the `loops` packages, Viterbi, BCJR, LDPC, polar list decoding, RS, BCH, demapping, resampling, FIR decimation, carrier and
frame sync), bit-level work on hard bits (`math/bits.cpp`: the Hamming distance to a word at every position, bit destuffing;
`rpps.math.bits.distance`, `find`, `unstuff`) and the blind
tools' slow loops (`analysis/`). Without a compiler the build warns and RPPS runs its Python loops.

**The Python loop is the reference.** Every kernel's Python version stays in the stage that calls it, and tests compare the
two (`tests/unit/native/`, `tests/unit/parallel/`): a kernel changes speed, never results beyond rounding.
Stages look `rpps._accel.native` up when they run, so tests can switch it off.

`RPPS_NO_NATIVE=1` leaves the kernels out, `RPPS_REQUIRE_NATIVE=1` makes a failed build an error (CI and wheels) and
`RPPS_SIMD` caps the vector paths (the shared hot loops take the first value they see): all are in
[Environment variables](reference/environment.md), made from `rpps._env.VARIABLES`, where a new one is listed.

**Layout.** One folder per package the kernels serve (`signal/`, `sync/`, `wave/`, `symbol/`, `code/`, `math/`,
`analysis/`), with `core/` (shared helpers, the thread pool, the module) and `simd/`. A kernel file is
`namespace rpps::<name>` with its functions in an anonymous namespace and a `bind(m)`.

**Compile units.** pybind11's headers cost seconds in every file compiled, so `setup.py` compiles `units/*.cpp`, each
including several kernel files, plus the two builds of the hot loops and of pysdrlib's FFT (`simd/fft_*.cpp`, which
include its header from `pysdrlib.get_include()`: pysdrlib is a build requirement).

**Vector paths** (`simd/`). A kernel with an AVX2, AVX-512 or GFNI path marks it `RPPS_TARGET`, picks it by
`simd_level()` (`cpu.hpp`) and keeps a portable loop, which is all `CPPFLAGS=-DRPPS_NO_SIMD` builds. Loops several
kernels share, or that need compiler vectorization for AVX2, go in `loops.inl`, built twice (`dispatch.hpp`). Only
that AVX2 build has the FMA flag, and only `madd8` (the resampler's reads) may use it.

Adding one: write `csrc/rpps_native/<package>/<name>.cpp`, include it in one of `units/*.cpp`, add `<name>` to the list
in `core/module.cpp`; keep the Python fallback behind `_accel.native`; release the GIL for anything long; test it against
the Python loop and add a case to `tools/bench_kernels.py`.

**Where a kernel's Python side lives.** A kernel that is a primitive on plain arrays (bits, correlation, interpolation,
GF(2) elimination) sits behind a wrapper in `rpps.math` or `rpps.signal` that holds the Python reference, and stages call
the wrapper (`rpps.math.bits.distance` serves FrameSync, HDLC and blind framing). A kernel for one stage's loop stays
behind that stage until a second caller appears, then moves down to a wrapper. Don't generalize a kernel ahead of
its second caller. Portable bit helpers (`ctz64`, `popcount64`) are in `core/common.hpp`.

Pitfalls found the hard way:
- **`long long` loop and tap indices.** CPython builds with `-fno-strict-overflow`, so `int` indices are not widened: 3x
  slower inside the module.
- **A bigger compile unit inlines less.** A helper taking a lambda, called per sample, can stop being inlined (10%
  on `rotate_line`): mark it `RPPS_FORCE_INLINE`. A shared copy-out helper made `bit_unstuff` 3x slower.
- **FMA lengthens a dot product's dependency chain:** don't add it without more accumulators and a benchmark.
- **Size `parallel_for` chunks by work** (about 128k multiply-adds), not items; the pool is persistent and reset after a fork.
- **Keep BLAS products out of per-block paths:** OpenBLAS spins between calls and slows everything around it
  (`OPENBLAS_NUM_THREADS=1` shows it).
- **Benchmark best-of-N in one process** (`tools/bench_kernels.py`, whose hashes also show a change kept every output bit; `bench_stages.py`,
  `bench_parallel.py`, `bench_resample.py`).

## Device kernels (GPU)

The GPU is reached through wgpu-py (`pip install -e ".[dev,gpu]"`), which uses the graphics driver's Vulkan, DirectX 12
or Metal: no CUDA or ROCm. wgpu is an optional extra; nothing imports it until a device is asked for.

- **Layout.** `rpps._gpu` documents the operations a backend gives; `rpps/_gpu/webgpu/` is the one backend, a `.wgsl`
  file beside the Python that runs it. Callers (`rpps.symbol.kernels`, `rpps.code.kernels`, `rpps.sync`) keep
  their host path, the reference.
- **A step over many channels** (`rpps.parallel.Channels`) runs on the device when its operator declares a
  `rows_form` for a GPU beside its host code (`rpps.base.device`); a new one needs nothing outside the operator and the backend.
- **Single precision** throughout: tests compare decisions where the host converges, frame failures at the waterfall
  within a margin. WGSL has no 64-bit integers or doubles; instants are two words of 32.32 fixed point. Its `sin` and
  `cos` are inexact, so twiddles and phase lines come from the host.
- **Tests** that need a GPU use `tests/support/gpu.py` and skip without one. `RPPS_GPU=none` leaves the GPU out;
  `RPPS_GPU=wgpu` insists, and takes a software adapter (Mesa's lavapipe).
- **One submission, one wait:** each costs far more than a small dispatch, so what an operation reads goes in the
  submission of its dispatches (`Core.run(steps, reads=...)`). Its tuning numbers are in `rpps/_gpu/settings.py`.
- **Measure a shader change against the old one.** Keeping values in private arrays to avoid recomputing them made the
  demapper up to three times slower on an integrated GPU, and dropping a branch that was always taken from the filter
  made a whole chain 6-12% slower on another. `python tools/bench_wgpu.py --check` times the whole receivers on every GPU
  of the machine; run it on discrete and integrated GPUs of more than one.
- **Bind groups** are cached by buffer identity only for buffers the backend keeps (`Core.step`): a stream's own are
  freed, and Python reuses their ids.
- Measure with `python tools/bench_wgpu.py` (whole receivers and each kernel, host against device) and
  `python tools/bench_parallel.py 64 4 --gpu --batch 16` (the DVB-S2 region end to end), on an idle machine: the host
  side uses every core, so a busy one flatters the GPU.

## Settings

A number someone might tune (a threshold, a limit, a batch size) goes in its package's `settings.py`, in a class named
after the module that reads it, with its comment:

- Read it through the module, where it is used: `from .. import settings`, then `settings.fsk.ENVELOPE`. A name
  imported out of a settings file, a module-level copy or a default argument would keep the old value.
- A default argument is `SENTINEL` (`rpps._sentinel`), resolved in the function:
  `if extra is SENTINEL: extra = settings.linear.EXTRA`.
- A value an object builds something from (a table, a margin) is taken once, in its constructor.
- What is never tuned stays beside its code: a standard's numbers, mathematics, number formats, values a C++ kernel
  holds. List it in `FIXED` of `tests/unit/policy/test_settings.py`, which fails on any other module-level number.

## Caches

A function whose result is kept for its arguments uses `@_cache.cached("TABLE")` (`rpps._cache`), not `functools.cache` or
`lru_cache`: those keep without limit, or count entries however large they are. A cache has a budget in bytes, named by
its class in `rpps.base.settings.cache` (`SMALL`, `TABLE` for arrays, `BIG` for long ones); results are shared, so not to be
written to. A cache asked for what it pushed out grows up to a ceiling, and then stops taking more rather than push out and
make the same thing again; `rpps._cache.info()` says how each is doing. `tests/unit/policy/test_cache.py` fails on a cache
of the old kind (a lookup of numbers or names on a hot path is listed there).

## Strings

What RPPS says to a person (error messages, warnings, CLI help, prints) is not written in the code that says it. It is in
`src/rpps/_strings/en/`, a Python file a package, with `common.py` for what several packages say:

```python
# docs: skip
# _strings/en/profile.py
no_branch = "{name}: there is no branch {branch!r}"

# profile/branch.py
raise ConfigError(_s.no_branch(name=self.name, branch=b))
```

Write the message as an f-string where it belongs, then run `python tools/strings.py move <file>`: it moves the text to
the package's file, reuses a string that is already there, and rewrites the call. `tests/unit/policy/test_strings.py`
fails on a message left in the code, a string nothing reads, and a call whose values don't match its template. Templates,
plurals, lists and locales: the docstring of `rpps/_strings/__init__.py`.

## Testing

`ruff check` (errors and pyflakes rules, `pyproject.toml`) passes too: CI's Lint job runs it.

**Before every push**, run what CI's jobs run, not only the tests of the folders you touched: `ruff check` (an import left
out after a cleanup is an `F821` that only a path the tests don't reach would show), `pyright` (CI pins 1.1.414), and the
test folders of every area the commits touched, on the final tree after any squash or rebase. A squash or rebase can drop
a line a later commit needs. Push only when all pass.

Where a test goes (`policy/test_test_layout.py` holds the folder rules):

| Test of | Folder under `tests/unit/` |
|---|---|
| a package, `rpps.<name>` (and its sub-packages, as `analysis/spectrum/`) | `<name>/` |
| definitions, parameters, the command line | `config/` |
| a whole standard, received or built from its definitions | `standards/` |
| a C++ kernel against its Python loop | `native/` |
| a rule of the repository: layering, imports, contracts, docs, examples | `policy/` |

File names are unique across the folders, and say the subject.

```
python -m pytest -n auto -m "not slow"                       # the fast tests (every CI job)
python -m pytest -n auto -m slow                             # the long ones (a CI job)
RPPS_NO_NATIVE=1 python -m pytest -n auto -m "not slow and not kernels"   # the Python loops
python -m pytest -m oracle                                   # the scipy comparisons (needs .[oracle])
python -m pytest tests/unit/sync                             # one package
python -m pytest tests/unit/signal/test_remez.py             # one file
python -m pytest -m native                                   # the C++ kernels against the Python reference
coverage run -m pytest -n auto && coverage combine && coverage report
```

`-n auto` runs on half the cores (every core where `CI` is set), and each worker keeps BLAS and RPPS's own pools to
one thread (`tests/unit/conftest.py`), so the machine stays usable; `RPPS_TEST_WORKERS=4` chooses the workers.
An idle worker takes tests queued on a busy one (`--dist=worksteal`, in `pyproject.toml`): a few tests take most of the
time.

The analysis tests have a folder for each part of `rpps.analysis`, so a change runs on its own
(`python -m pytest -n auto tests/unit/analysis/spectrum`):

| Changed in `src/rpps/analysis/` | Run in `tests/unit/analysis/` |
|---|---|
| `burst/` | `burst` |
| `code/` | `code`, `identify` |
| `framing/` | `framing`, `identify` |
| `identify/`, `catalogue.py` | `identify` |
| `modulation/` | `modulation`, `identify` |
| `sequence/` | `sequence`, `identify` |
| `survey/`, `spectrum/` | `spectrum`, `identify` |

A change to a C++ kernel the analysis uses also runs `tests/unit/native/test_analysis.py`.

`python tools/check.py` picks the tests and benchmarks for the files changed (`--base dev` for the whole branch, `-n` to
see the choice) and runs the tests and accuracy benchmarks side by side. A changed definition calls for whole folders:
`--narrow` runs only the test files that name a profile using it, for while you work on it.

`python tools/compare.py REF <bench>` measures speed against another commit, running the two alternately so that the
rest of the machine's work falls on both alike.

`python tools/find_regression.py GOOD --test <node id>` (or `--bench <name>`) finds the commit a test or a benchmark got worse
at, searching by halves in a temporary worktree, running each commit's own script (so a benchmark renamed since still
runs). `--bench` takes `--args` for the benchmark and `--metric TEXT`: only a worse result whose name holds TEXT counts
(`--bench modclass --args "--mods 32QAM --detectors detect" --metric "32QAM detect"`). Use it instead of a hand-made
`git bisect`: a benchmark script run from this checkout against another tree's `src` tests this checkout's code (they put
their own `src` first on the path). It warns when a commit is good after one that was bad: a noisy or marginal result
(a case on the edge of detecting) has no single commit.

| Marker | Meaning |
|---|---|
| `slow` | over about 30 s with the kernels in a parallel run; left out of the fast tests, run by one CI job (Linux, 3.12) |
| `kernels` | over a minute without the kernels; left out of the no-kernel run |
| `native` | everything in `tests/unit/native/` (set by its `conftest.py`); skipped without the kernels |
| `oracle` | compares against scipy through `pytest.importorskip`; skipped without it |

- **RPPS must not need scipy**; nothing under `src/` may import it (`policy/test_numpy_only.py`).
- `tests/unit/conftest.py` sets the Agg backend and gives the fixtures `rng` (seeded) and `config_layer` (a user config
  directory for one test). A test that leaves a config layer or the kernel switch changed fails.
- `tests/support/` holds what several files share, imported as `from support.signals import awgn`: signals, block
  cuts, the kernel switch (`support.native`). No test file imports another.
- `policy/test_contracts.py` runs every definition against its category's contract, so new definitions are covered automatically.
- Documentation is tested: `policy/test_docs.py` runs its Python blocks, and `policy/test_docs_names.py` checks that what
  it names is there (`rpps` commands and options, `rp.` names, environment variables, script commands, links and
  anchors). A name that is gone on purpose goes in its `GONE`.
- A statistical test asserts with a margin measured over many seeds, not one lucky seed.
- `projects/tests` hold the worked examples' tests; they need no radio. Run them on their own (`pytest projects/tests`).


## Documentation

- **One home per fact.** Write each in one place and link to it from everywhere else: a second copy goes stale.
- **A list the code holds is generated** (`tools/gen_docs.py`: commands, environment variables, step and definition
  keys), never typed. One that has to be typed (the table of resources) gets a test against the code.
- **Guides say how to do a thing**; the Reference and API pages list what there is.

## Changelog

A change a user can see gets an entry in CHANGELOG.md under the `## Unreleased` heading, in the change that makes it. It
is written for someone upgrading, not for whoever wrote the code.

A release has these sections, in this order, leaving out those with nothing in them:

```markdown
## Unreleased

### Highlights

- The few things someone deciding whether to upgrade should know, a line each.

### Upgrading

- What to do when upgrading, where there is more to it than the entries under Breaking.

### Breaking

#### Radios, sources and commands
- `rp.source.Socket` is gone: `rp.source.Device("udpiq://:5004", sample_format=...)`.

### Added

#### Profiles
- `wmbus/t1`, `wmbus/c1_a`: Wireless M-Bus meters.

### Changed

#### Speed
- Viterbi about 5x faster.

### Fixed

#### Monitor and long runs
- Ran out of memory within minutes on a wide live band.
```

- **One or two lines an entry.** Say what changed for the user. Measurements, causes and internals go in the commit
  message and the docstrings.
- **No new heading for a piece of work.** Put the entry under Breaking, Added, Changed or Fixed, in the `####` area that
  fits (add an area where none does). A section named after a branch or a feature scatters the breaking changes.
- **Merge into the entry that is there** when a change continues one already listed.
- **Breaking** takes every rename, removal and changed default or output, with what to use instead. No `Breaking:`
  or `Fixed:` prefixes: the section says it.
- **Fixed** is for what was wrong in a release. A fix to something still unreleased changes its entry under Added.
- **A new profile is named in full** (`` `family/mode` ``, not `family/*`): `tools/register.py` looks for it, and so
  does a reader.
- **Say what is not validated** against a real signal.

## CI and releases

| Workflow | When | Does |
|---|---|---|
| `tests.yml` | push to `main` / `dev`, pull requests, weekly | fast tests on Python 3.10-3.15, Ubuntu and Windows (two shards each), and 3.12 on Linux arm64; the slow tests; the oracle tests on 3.12; the no-kernel pass (three shards); GPU kernels on software adapters; sdist → wheel and the examples in a clean venv; the Docker image; the docs build; `ruff check`; the fast tests against the oldest pysdrlib `pyproject.toml` allows; on pull requests to `main`, a release wheel |
| `deploy-docs.yml` | push to `main` | `python tools/builder.py -d` (Zensical) to GitHub Pages |
| `python-publish.yml` (Release) | a GitHub release | waits for the commit's Tests run to pass; cibuildwheel, a job a wheel (CPython 3.10-3.15; Linux x86_64 and arm64, Windows; each wheel must carry `rpps._native` and pass `tests/run_wheel_tests.py`); checks the tag against the version, publishes by trusted publishing (which names this file); then `docker-publish.yml` |
| `docker-publish.yml` | called by the release; by hand with a tag | builds the release's image from PyPI, tests it, pushes it to ghcr.io and Docker Hub |

No commit is tested twice: a pull request from `dev` shows its push's checks, and a push to `main` whose files already
passed on another branch skips the jobs. `RPPS_TEST_SHARD=1/2` runs every second test, which is how CI splits a pass.
Actions are pinned to commits, which Dependabot proposes to move. `pysdrlib` is capped below its next minor version
(`pyproject.toml`, `docker/Dockerfile`): raise the cap when RPPS works with it.

**Before a release**, check what a release has missed before:

- **Screenshots.** `python tools/screenshots.py` retakes `media/ui_*.png` from synthetic captures and stamps `media/VERSION`
  (`tests/unit/policy/test_screenshots.py` fails until it matches the release). Look at each picture: if a scene no longer
  shows what its caption says, change the scene in the tool. It needs chromium, so run it in `dev` with `dx`.
- **The UI guide** (`docs/guide/ui.md`) against the page, tab by tab. Every renamed button, new view or moved tab in the
  changelog is in the guide too.
- **Generated docs.** `python tools/builder.py -d` regenerates them and builds the site (`--strict`).
- **Numbers in prose:** the profile count, install lines, `docs/guide/docker.md`'s version and the pysdrlib floor agree with
  `pyproject.toml`, `docker/Dockerfile` and `config/`.
- **The roadmap** lists what is new and nothing built as missing (`python tools/register.py`).
- **Benchmarks** (`bench_*.py --check`) and the examples.

To release: check CHANGELOG.md's section against [Changelog](#changelog) and rename its `## Unreleased` heading to
`## X.Y.Z (date)`; `python tools/builder.py -v p` (or `m`, `M`) previews the bump, `-r` makes it (edits `pyproject.toml` and
`src/rpps/__init__.py` and `docker/Dockerfile`, commits, does not tag); merge to `main`; publish a GitHub release tagged exactly `v<version>`.


## Conventions

- **Operators first:** keep features inside `*`, `/`, `+`, `>>` rather than adding setup calls.
- **No aliases:** a rename or move drops the old name and fixes the callers. The one exception is the stable API
  ([Building on RPPS](guide/integrating.md)): its old name stays one release, warning, then goes.
- **Be explicit:** fix a caller rather than loosen a contract check.
- **Category by what it takes and gives** (`rpps.base`, The rule).
- **Read the standard** when a decode does not work, instead of guessing.
- **Examples live in `examples/` and `projects/`**, scratch stays uncommitted; reuse RPPS so useful parts can move
  into the package.
