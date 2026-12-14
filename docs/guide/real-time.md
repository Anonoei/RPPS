# Real time

For every way to make a chain faster (settings, definitions, environment variables, GPUs), see [Speed](speed.md).

```python
# docs: skip
blocks = rp.source.Device("hackrf", cf=915e6, Fs=10e6)(65536).threaded(drop=True)  # the radio is read in a thread of its own
for out in blocks.pipelined(rx):     # and every stage of rx runs in its own thread
    ...
print(out.stream.load())             # each operator's time as a fraction of real time (over 1.0: too slow)
print(out.stream.realtime(window=2)) # one number, over the last 2 s of signal: the busiest thread (<= 1.0 keeps up)
```

- **Load.** `stream.load()` is each operator's own time over the signal's: stages (`+`) and pipes (`/`, `*`, the
  decoders) alike, and a parallel region's workers. 1.0 is exactly real time. `load(window=s)` measures over the last
  `s` seconds of signal, so a stage that slows down shows at once. `stream.realtime()` adds the loads up per thread and
  gives the busiest: serial work is the sum, `pipelined` work the slowest stage, a parallel region its workers' time
  over their number.

- **Profiles that branch.** `blocks.pipelined(profile.rx())` gives a branching profile's trunk one thread and its
  branches another (`BranchRunner.pipelined_parts`), with the same output and messages as one thread. Python holds
  both to one core between numpy and kernel calls, so they gain less than two threads would: `lte/downlink` at
  15.36 MS/s is 1.1x real time in one thread and 1.0x pipelined in blocks of 65536, 0.95x pipelined in 262144
  (`python tools/bench_lte.py`). Longer blocks cost less per sample, at a block's latency.
- **Native kernels.** The per-sample loops (AGC, Costas, timing recovery, equalizers, IIR, demodulators) and the decoders
  (Viterbi, trellis, BCJR / turbo, LDPC, Reed-Solomon, BCH, polar) run in C++ (`rpps._native`, built with the package)
  and release the GIL, so threads run them in parallel; batches of codewords are spread over the cores (`RPPS_THREADS`
  sets how many). Without a compiler RPPS uses its Python loops, the reference (`RPPS_NO_NATIVE=1` forces them).
  Compare with `python tools/bench_stages.py`.
- **Frame-parallel profiles.** After frame sync and the header, a profile's per-frame work can run on threads or
  processes in batches: [Profiles](profiles.md#more-than-one-core), [`rpps.parallel`](../api/parallel.md).
- **Effort.** `rp.set_effort("fast" | "balanced" | "max")`, `with rp.effort(...)`, `RPPS_EFFORT` or
  `rpps rx --effort` trade speed for recovered SNR: decoder iterations, exact or max-log demapping, the timing
  interpolator. The levels and their measured gains are in [`rpps`](../api/rpps.md#rpps._effort).
- **Memory.** What a receiver keeps stops growing: the newest of its control log, reports and untaken messages stay
  (`rpps.profile.settings.runner`; `stream.control.log.dropped` counts what went), and a loaded code unused for two
  minutes is dropped (`rpps.code.settings.coding`). Reading or collecting more than the free physical memory holds
  raises `rp.errors.OutOfMemory` first ([`RPPS_MAX_MEMORY`](speed.md#environment-variables)). To make sure an
  unattended receiver never swaps or takes the machine with it, give it a hard limit from outside, as with
  `systemd-run --user -p MemoryMax=4G -p MemorySwapMax=0 ...`.
- **Gaps.** Samples the radio lost (an overrun) and blocks `threaded(drop=True)` discarded are counted in `meta.pos`, at
  the source and through every stage, so positions and `meta.time_of(k)` stay true to time across a gap;
  `out.stream.dropped` is how many source samples were lost. `Device` dates the stream from the radio's clock where it
  timestamps its samples (else the host's).
- **Measure the machine.** `python -m rpps bench` reports what each GPU does against its CPU, and what its drive
  reads and writes ([Measuring the machine](speed.md#measuring-the-machine)).
- **GPUs.** With `pip install rpps[gpu]` (WebGPU: the graphics driver's Vulkan, DirectX 12 or Metal; no CUDA or ROCm),
  `Parallel("thread", gpu=True)` decodes a frame-parallel region's LDPC, BCH and demapping on the GPU, and runs on
  the host without one. How it works:
  [`rpps.parallel`](../api/parallel.md).
- **Only what you need.** `profile.rx(kinds={...})` builds only the steps the wanted messages need.

The pipelined threads and their load are shown end to end in
[streaming_io.py](receiving.md#sources-sinks-and-carried-state).

## What the radio says

A source counts what the radio lost (`stream.dropped`, and positions move on past it). Where the radio runs a software
down-converter (an LO offset, a rate its hardware doesn't make), a strong signal outside the band can overload the
converter without showing in the samples: `stream.overload` is the worst share of it at full scale, and a progress
callback gets an `overload` event. `rp.source.Device(notch=[freq])` (`--notch`) takes a strong signal at a known
frequency out of the stream. `lo_offset="auto"` moves the radio's DC leakage out of the band.

The rest of what a radio reports (pysdrlib's `on_event`) is kept too, as events (`rpps.events`; a
source's `progress=` callback gets them, and `rpps monitor` logs them): `stalled` (the radio stopped sending), `unlocked`
and `relocked` (its reference lost and regained lock: the stream keeps the ranges in `stream.unlocked`, and a recording's
annotations mark them), `reconnected` (it dropped out and came back), and `dropped` says where the lost samples began. A
radio you transmit on says when it ran short of samples (`underrun`) or stopped taking them (`stalled`).

## More than one signal

When one process is not enough (`stream.realtime()` over 1.0), there are three ways to split the work:

1. **A process per signal, each reading the radio.** On a pysdrlib server's machine every RPPS process opens
   the same radio (`rp.source.Device("localhost/hackrf-0")`): one controls it and the others receive from it. The server shares its samples in memory, so each process reads at its own pace, and each does
   its own wideband downconversion.
2. **One channelizer, a process per channel.** The wideband work is done once: one process publishes each channel as a
   pysdrlib shared-memory stream (`rp.source.ShmSink`), and each demodulator receives its channel like a radio,
   `rp.source.Device("shm@rpps.<name>")`. Positions stay true to time, a retune starts the receivers over, the
   publisher stopping ends their blocks, and a live view (pyspecan) or `pysdrlib.find()` sees the same channels.
3. **One process, a thread per channel**, for a few channels: `Channelizer`, then each channel's stages.

```python
--8<-- "examples/channel_shm.py"
```
