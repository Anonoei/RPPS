# Speed

How to make a receiver faster: what to measure, what to change in your own definitions, and which arguments and
environment variables there are. Running a radio live (threads, gaps, several signals) is in [Real time](real-time.md).

## Measure first

| Question | Tool |
|---|---|
| Which operator is slow? | `out.stream.load()`: each operator's time as a fraction of the signal's (1.0 is real time) |
| Does it keep up? | `out.stream.realtime(window=2)`: the busiest thread (`<= 1.0` keeps up) |
| What took a blind search so long? | `rpps identify ... --timing` |
| Are the C++ kernels loaded? | `rpps._accel.available()` |

The largest single factor is usually the native kernels (`rpps._native`): the per-sample loops and decoders run in C++
and release the GIL. Without them RPPS runs its Python reference loops. They are built with the package; in a source
checkout, build them with `python tools/builder.py -c`, and rebuild when an import warns that they are stale.

Benchmarks in a source checkout:

| Script | Measures |
|---|---|
| `tools/bench_stages.py` | stages, with and without the kernels |
| `tools/bench_effort.py` | what each effort level costs and gains |
| `tools/bench_parallel.py 64 4` | the DVB-S2 parallel region; `--gpu` on a GPU |
| `tools/bench_wgpu.py` | every GPU against the host: whole receivers by channels, each kernel by batch size |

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

**Many subframes at once.** `lte/downlink` and `nr/downlink` can also read `n` subframes (NR: slots) at a time, in
much less processing a second of signal than `p.rx()`, on one stream:

```python
# docs: skip
rx = rp.profile.load("lte/downlink", n_rb=50).rx(batch=20)
for block in blocks:
    rx(block)
    messages = rx.take_messages()
```

The messages are those of `p.rx()`, up to `n` subframes later (LTE: up to `2n`, its front end running a batch ahead
in a thread); a block with `flush` gets the rest. It does not go with `workers` or `parallel`. Finding a cell is not
batched: with none on air the search is slower than the samples arrive.

**Branches in processes.** A profile whose receiver branches (`lte/downlink`, `nr/downlink`) can run the steps before
the branches here and each group of branches in a process of its own, so it goes as fast as its slowest part:

```python
# docs: skip
with p.rx(workers=[["pbch", "pcfich"], ["pdcch", "pdcch_0", "pdcch_2"], ["pdsch"]]) as rx:
    for out in blocks + rx:
        messages = rx.take_messages()
```

The messages are those of `p.rx()`; output comes a few blocks late (the flush block, or `rx.drain()`, gets the rest).
`rpps.profile.pipeline` says what else differs.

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
| `gpu` | run the region's kernels on a GPU (inline or thread executor only) |

Not every chain can be split: a step that keeps state across frames cannot be inside the region. See
[`rpps.parallel`](../api/parallel.md) and [Profiles](profiles.md#more-than-one-core).

**A process per signal.** When one process is not enough, see
[More than one signal](real-time.md#more-than-one-signal).

## Measuring the machine

Where a GPU pays differs from one machine to the next. `bench` measures yours in some seconds and reports; it saves and
changes nothing:

```
python -m rpps bench                          # everything below
python -m rpps bench compute                  # the CPU and GPUs only
python -m rpps bench storage --path /data     # one drive only
```

| Reported | To decide |
|---|---|
| multiply, FFT and filtering in `complex64` and `complex128` | what double precision costs (RPPS works in `complex64`) |
| each I/Q file format (8, 16, 32 bit integers; 16, 32, 64 bit floats) to and from `complex64` | which format to record in |
| each GPU against the CPU: LDPC, demapping, the channel bank, preamble search, size by size | whether `gpu=True` pays |
| a drive's write and read speed | what capture rate it holds |

RPPS uses a discrete GPU before an integrated one; wgpu's `WGPUPY_WGPU_ADAPTER_NAME` names another. Run it on an
otherwise idle machine: what else runs is measured too.

## Starting faster: the config cache

Every lookup checks the config's files, so an edit is used at once. On a hard disk or a network share that is slow.
`python -m rpps cache` keeps the config as one local file, used from then on (`cache status`, `cache clear`): each
process compares it with the files once. Or take the config as it is with `rp.config_cache(True)` (memory) or
`rp.config_cache(True, disk=True)`. In all of these, edits made while a process runs are not seen until a refresh:
[Reading the config once](definitions.md#reading-the-config-once).

## Blind searches

`rp.analysis.identify.signals` and `rpps identify` do much more work than a known profile. Narrow it:

| Python | Shell | Effect |
|---|---|---|
| `jobs=8` | `--jobs 8` | signals at once, each in a process (the shell does this by default) |
| `signals=`, `freq=` | `--signals`, `--freq` | only these |
| `seconds=` | `--seconds` | how much of the capture each signal is run over |
| `blind=False` | `--no-blind` | no blind searches or other readings of a signal: only the definitions are tried |
| `budget=` | `--budget` | seconds of work a signal, then it is left unfinished |
| `tags=` | | only definitions with these tags |
| `gpu=True` | | the channel bank on a GPU |

`rp.select_tags` and `rp.select_paths` narrow what every blind tool tries.

## Environment variables

| Variable | Effect |
|---|---|
| `RPPS_EFFORT=fast\|balanced\|max` | the effort level at start |
| `RPPS_THREADS=n` | threads for kernels and executors that spread work (default: the CPU count) |
| `RPPS_GPU=none\|wgpu` | `none`: never use a GPU; `wgpu`: require it, a software adapter too |
| `RPPS_SIMD=generic\|avx2\|avx512` | cap the kernels' vector paths (else the widest the CPU has) |
| `RPPS_MAX_MEMORY=4G` | the most one large read, capture or `collect()` may take, and what the processes of identify (`jobs`) and of `rp.profile.Receiver` (one a signal; a signal without room waits) must fit together (default: the free physical memory, never swap); `0`: don't check |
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
| `RPPS_NO_LANES=1` | batch Viterbi, LDPC min-sum and max-log SISO one word at a time |

## GPUs (WebGPU)

```
pip install rpps[gpu]
```

RPPS reaches the GPU through [wgpu-py](https://github.com/pygfx/wgpu-py), on the graphics driver: Vulkan, else
Metal or DirectX 12. No CUDA or ROCm toolkit is needed. Nothing uses the GPU unless asked, and
without a usable one the host runs instead.

| Ask with | What runs on the GPU |
|---|---|
| `Parallel("thread", gpu=True)` | the region's layered min-sum LDPC decoding, BCH syndromes and soft demapping |
| a step's `"gpu": true` | frame sync's correlation of a long preamble, `mat` and Oerder & Meyr timing, in calls large enough to pay |
| `FFTBank(..., gpu=True)` | the channel bank's transforms |
| `rpps rx signals.json --gpu`, `rpps monitor --gpu`, `Receiver(gpu=True)` | whole receivers of signals sharing a profile |

- **Small work stays on the host,** where it is faster: short LDPC codes, small batches to demap, short searches and
  banks. The cutoffs are `settings.gpu.LDPC_MIN_N` (`rpps.code`), `settings.gpu` (`rpps.symbol`),
  `settings.frame`, `matrack` and `om` (`rpps.sync`) and `settings.fftbank.GPU_MIN` (`rpps.signal`).
- **`max` effort decodes LDPC on the host** (sum-product).
- **Single precision.** The host is the reference.
- **Tested hardware is limited:** AMD GPUs, on Linux and Windows. NVIDIA, Intel and Metal are untested. Measure
  yours with `python -m rpps bench`; `python tools/bench_wgpu.py` shows each kernel.
- **wgpu's own variables** choose the adapter: `WGPU_BACKEND_TYPE`, `WGPUPY_WGPU_ADAPTER_NAME`.

### Many streams of one signal

`rp.parallel.Channels` receives many streams with one profile, in step. Its steps run on the GPU from the first for as
far as they have a form there, then on the host, a channel at a time; without a GPU all of it is the profile's own
receiver. `describe()` says where each step runs.

```python
import numpy as np
import rpps as rp

p = rp.profile.load("dvbs/qpsk_3_4")
packets = bytes([0x47] + [0]*187)*100
x = np.asarray(p.tx()(rp.Data(packets, Fs=1e6, sps=1, flush=True))).reshape(-1)

rx = rp.parallel.Channels(p, channels=2, Fs=4e6, sps=4)
out = rx(np.stack((x, x)), flush=True)    # one array a channel
print(rx.describe())
print(len(rx.take_messages()[0]), "packets")
```

It pays with many channels: on one machine DVB-S passed an 8-core CPU between 8 and 32 channels, and led it about five
times at 128. With few channels or small blocks the CPU is faster, so measure.

### Signals of one capture

Signals of one profile in one capture can be received together: one front end on the GPU brings each its channel, and
every step of the profile runs there for all of them (`rp.profile.group`).

```
python -m rpps rx signals.json --explain                   # which signals would run on the GPU, and why not
python -m rpps rx signals.json --out out/ --gpu            # group those that can; the others on the host
python -m rpps rx signals.json --out out/ --gpu require    # refuse any that can't be grouped
python -m rpps monitor --device hackrf --cf 1250e6 --fs 20e6 --out out/ --gpu
```

A signal can be grouped when its entry says everything (a symbol rate, no param left to measure) and every step of its
profile has a device form: today DVB-S and the CCSDS profiles without header control. P25, DVB-S2, ADS-B, BLE and
others stay on the host. A group holds 8 signals (`settings.group.ROWS`) of one profile and params whose symbol rates
agree to 100 ppm.

8 signals of 1 MBd in a 20 MS/s capture, times real time (`python tools/bench_wgpu.py --only groups`):

| | DVB-S | CCSDS concatenated |
|---|---|---|
| 8-core server CPU (a receiver a signal) | 0.24 | 0.38 |
| Radeon Pro V620 | 1.7 | 1.8 |
| Ryzen iGPU (Renoir) | 1.5 | 1.8 |
| 8-core desktop CPU (7800X3D) | 0.29 | 0.47 |
| Radeon RX 7900 XTX | 3.8 | 4.3 |
| Radeon 860M iGPU (laptop) | 2.9 | 3.8 |

What differs from a receiver of its own:

- **A signal starts where it joins.** The monitor hands a receiver of its own the samples from before it was
  identified; a group can't, so about the first second of each signal is lost, and more of a short capture.
- **Output comes later:** a pass takes `settings.group.BLOCK` samples of each signal (33 ms at 4 MS/s).
- **Positions are coarse:** a message's `sample` is where the pass that gave it began, and it has no `time`.
- **The same frames where the channel decodes,** not byte for byte before lock or where it does not; after a break in
  the samples the device recovers differently and can lose a few more frames.

## CUDA and ROCm

There is no CUDA or ROCm backend today; the only GPU path is WebGPU above. A backend for compute hardware is on the
[roadmap](../roadmap.md): it would implement the same device operations (`rpps._gpu`) as the WebGPU one, so callers
would not change. An FPGA backend is also listed there.

## Known to be slow

The profiles measured below real time are listed in the [roadmap](../roadmap.md#speed).
