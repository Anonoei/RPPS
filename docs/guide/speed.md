# Speed

How to make a receiver faster: what to measure, what to change in your own definitions, and which arguments and
environment variables there are. Running a radio live (threads, gaps, several signals) is in [Real time](real-time.md).

## Measure first

| Question | Tool |
|---|---|
| Which operator is slow? | `out.stream.load()`: each operator's time as a fraction of the signal's (1.0 is real time) |
| Does it keep up? | `out.stream.realtime(window=2)`: the busiest thread (`<= 1.0` keeps up) |
| What took a blind search so long? | `rpps profile ... --timing` |
| Are the C++ kernels loaded? | `rpps._accel.available()` |

The largest single factor is usually the native kernels (`rpps._native`): the per-sample loops and decoders run in C++
and release the GIL. Without them RPPS runs its Python reference loops. They are built with the package; in a source
checkout, build them with `python tools/builder.py -c`, and rebuild when an import warns that they are stale.

Benchmarks in a source checkout:

| Script | Measures |
|---|---|
| `tools/bench_stages.py` | stages, with and without the kernels |
| `tools/bench_effort.py` | what each effort level costs and gains |
| `tools/bench_parallel.py 64 4` | the DVB-S2 parallel region; `--device` on a GPU |
| `tools/bench_device.py` | each GPU kernel against the host, by batch size |

Measure on an idle machine, since kernels and executors use every core.

## Effort: speed against sensitivity

`fast`, `balanced` (the default) and `max` set how hard decoders, demappers and timing recovery work.

```python
import rpps as rp

old = rp.set_effort("fast")     # from now on
with rp.effort("max"):          # for a block of code
    pass
rp.set_effort(old)
```

From the shell, `RPPS_EFFORT=fast python ...` sets it for a process, and `rpps rx --effort fast` for a receive.
`rpps rx` always applies its `--effort` (default `balanced`), so use the flag there, not the variable.

`fast` halves decoder iterations and polar lists, uses max-log demapping and cubic timing interpolation: it needs more
SNR to decode. `max` goes the other way. A level scales what a definition says, and can change mid-stream. The table of
every setting, with measured gains and rates, is in [`rpps._effort`](../api/rpps.md#rpps._effort).

## Your own definitions and profiles

| Change | Why it helps |
|---|---|
| Lower a code's `iters` (LDPC, turbo, product codes) or `list` (polar) | decoding is often most of the time; effort scales these |
| `"maxlog": true` on a turbo code | cheaper than exact log-MAP |
| Use block estimators for sync rather than per-sample loops | block estimation over windows is the first-class path; try a method without editing the file: `rp.profile.load(name, sync={"timing": {"method": "oerder_meyr"}})`, or `rpps rx --sync timing=oerder_meyr` |
| Use `known` or `fixed` timing where the grid is known | skips the estimator (a loopback or a synthetic test) |
| Add `"parallel": "<step id>"` | the per-frame rest of the chain can use more cores or a GPU |
| Ask only for the messages you need: `p.rx(kinds={...})`, `rpps rx --kinds` | only the steps those need are built |
| Sample at no more than the chain needs | cost follows the sample rate; from 4 samples per symbol up, balanced timing interpolation is cubic, the cheapest |

After a change, check that it still decodes: `python -m rpps check <profile or file.json> --loopback`. The keys a step
or a definition takes are listed by `python -m rpps steps` and `python -m rpps keys <resource>`.

## More than one core

**Threads along the chain.** For a stream, give the source and each stage a thread of its own:

```python
# docs: skip
blocks = rp.source.Device("hackrf", cf=915e6, Fs=10e6)(65536).threaded(drop=True)
for out in blocks.pipelined(rx):
    ...
```

`threaded(drop=True)` discards blocks when the stages fall behind, instead of waiting. Longer blocks cost less per
sample, at a block's latency (`rpps rx --block`, default 65536).

**Frames in parallel.** A profile that marks its parallel region runs the work after frame sync and the header in
batches:

```python
# docs: skip
rx = p.rx(parallel=rp.parallel.Parallel("thread", workers=4, max_batch=16))
```

| `Parallel` argument | Meaning |
|---|---|
| `executor` | `"inline"` (one thread, batched; the default), `"thread"` or `"process"` (no shared GIL, so what stays Python scales) |
| `workers` | threads or processes (default: `RPPS_THREADS`, else one a core: half the CPU count) |
| `max_batch` | frames of one kind run together (default 16) |
| `block` | samples the front takes at a time from a longer call, so it overlaps the region (0: all of it) |
| `device` | run the region's kernels on a GPU (inline or thread executor only) |

Not every chain can be split: a step that keeps state across frames cannot be inside the region. See
[`rpps.parallel`](../api/parallel.md) and [Profiles](profiles.md#more-than-one-core).

**A process per signal.** When one process is not enough, see
[More than one signal](real-time.md#more-than-one-signal).

## Tuning to the machine

Where a GPU pays, and what block a parallel runner should take, differ from one machine to the next. Measure yours once:

```
python -m rpps optimize                 # everything below, saved and applied from then on
python -m rpps optimize compute         # the CPU and GPUs only
python -m rpps optimize storage --path /data    # one drive only
python -m rpps optimize status          # what is applied, against the defaults
python -m rpps optimize clear           # back to the defaults
```

| Measured | What it sets |
|---|---|
| each GPU against the CPU, on LDPC | which GPU is used, and whether LDPC goes to it at all |
| demapping, the channel bank, preamble search | the size each goes to the GPU from, or never |
| the DVB-S2 receiver at several block sizes | `Parallel(block=)`'s default, with and without a GPU |
| multiply, FFT and filtering in `complex64` and `complex128` | nothing: reported (RPPS works in `complex64`) |
| a drive's write and read speed | nothing: reported, to compare with a capture's rate |

A default is moved only where the other choice was clearly faster (`rpps._gpu.settings.optimize`), so on many machines
few values change, or none; `status` lists those that did.

The file (`optimize.json` in the cache directory, `$RPPS_CACHE_DIR`) holds for the machine it was measured on, and is
left alone on another. It is applied once a process, when a GPU is opened or a parallel runner made; a setting your
program has changed itself stays. `RPPS_OPTIMIZE=off` ignores it. Measure again after changing hardware or drivers, or
after upgrading RPPS. Run it on an otherwise idle machine: what else runs is measured too.

## Starting faster: the config cache

Every lookup checks the config's files, so an edit is used at once. On a hard disk or a network share that is slow.
`python -m rpps cache` keeps the config as one local file, used from then on (`cache status`, `cache clear`): each
process compares it with the files once. Or take the config as it is with `rp.config_cache(True)` (memory) or
`rp.config_cache(True, disk=True)`. In all of these, edits made while a process runs are not seen until a refresh:
[Reading the config once](definitions.md#reading-the-config-once).

## Blind searches

`rp.analysis.profile` and `rpps profile` do much more work than a known profile. Narrow it:

| Python | Shell | Effect |
|---|---|---|
| `jobs=8` | `--jobs 8` | signals at once, each in a process (the shell does this by default) |
| `signals=`, `freq=` | `--signals`, `--freq` | only these |
| `seconds=` | `--seconds` | how much of the capture each signal is run over |
| `blind=False` | `--no-blind` | no blind searches or other readings of a signal: only the definitions are tried |
| `budget=` | `--budget` | seconds of work a signal, then it is left unfinished |
| `tags=` | | only definitions with these tags |
| `device=True` | | the channel bank on a GPU |

`rp.select_tags` and `rp.select_paths` narrow what every blind tool tries.

## Environment variables

| Variable | Effect |
|---|---|
| `RPPS_EFFORT=fast\|balanced\|max` | the effort level at start |
| `RPPS_THREADS=n` | threads for kernels and executors that spread work (default: the CPU count) |
| `RPPS_DEVICE=none\|wgpu` | `none`: never use a GPU; `wgpu`: require it, a software adapter too |
| `RPPS_SIMD=0` | run the kernels' plain loops, not their AVX2 build |
| `RPPS_OPTIMIZE=off` | ignore what `rpps optimize` measured |
| `RPPS_BUILD_JOBS=n` | files compiled at once when building the kernels |
| `RPPS_CONFIG_CACHE=1\|disk` | start with the config cache on (memory, or memory and disk) |
| `RPPS_CACHE_DIR=dir` | where the disk cache is kept (default: the user's cache directory) |
| `RPPS_SELECT_TAGS=a,b` | searches try only definitions with these tags, with `blind=False` too (`rp.select_tags`) |
| `RPPS_SELECT_PATHS=name,name` | searches try only these config paths and what they use, with `blind=False` too (`rp.select_paths`) |
| `RPPS_CONFIG_SHIPPED=0` | leave the shipped definitions out |
| `OPENBLAS_NUM_THREADS=1` | stops OpenBLAS spinning between calls, which can slow everything around it |

For finding a fault or comparing paths, not for speed:

| Variable | Effect |
|---|---|
| `RPPS_NO_NATIVE=1` | never load the C++ kernels |
| `RPPS_VITERBI_ISA=generic\|avx2\|avx512` | the vector path of the batch Viterbi (else the widest the CPU has) |
| `RPPS_NO_LANES=1` | batch Viterbi one sequence at a time |
| `RPPS_NO_GFNI=1` | the scalar loop of the blind Reed-Solomon count |

## GPUs (WebGPU)

```
pip install rpps[gpu]
```

RPPS reaches the GPU through [wgpu-py](https://github.com/pygfx/wgpu-py), on the graphics driver: Vulkan, else
Metal or DirectX 12. No CUDA or ROCm toolkit is needed. Nothing uses the GPU unless asked, and
without a usable one the host runs instead.

| Ask with | What runs on the GPU |
|---|---|
| `Parallel("thread", device=True)` | the region's layered min-sum LDPC decoding, BCH syndromes and soft demapping |
| a step's `"device": true` | frame sync's preamble correlation, and `mat` timing |
| `FFTBank(..., device=True)` | the channel bank's transforms |

- **Small work stays on the host,** where it is faster: short LDPC codes, small batches to demap, short searches and
  banks. The cutoffs are `settings.gpu.LDPC_MIN_N` (`rpps.code`), `settings.gpu` (`rpps.symbol`),
  `settings.frame.GPU_MIN` (`rpps.sync`) and `settings.fftbank.GPU_MIN` (`rpps.signal`).
- **`max` effort decodes LDPC on the host** (sum-product).
- **Single precision.** The host is the reference.
- **Tested hardware is limited:** AMD GPUs, on Linux and Windows. NVIDIA, Intel and Metal are untested. Tune to
  yours with `python -m rpps optimize`; `python tools/bench_device.py` shows each kernel.
- **wgpu's own variables** choose the adapter: `WGPU_BACKEND_TYPE`, `WGPUPY_WGPU_ADAPTER_NAME`.

## CUDA and ROCm

There is no CUDA or ROCm backend today; the only GPU path is WebGPU above. A backend for compute hardware is on the
[roadmap](../roadmap.md): it would implement the same device operations (`rpps._gpu`) as the WebGPU one, so callers
would not change. An FPGA backend is also listed there.

## Known to be slow

The profiles measured below real time are listed in the [roadmap](../roadmap.md#speed).
