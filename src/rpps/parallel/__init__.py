"""Parallel processing of frames: a profile's frame-parallel region

Real time needs more than one core, and a GPU, later an FPGA. Once frame sync has found a frame and its header has set
the parameters, the rest is per-frame work with no state across frames. A profile marks where that region starts
(`"parallel": "<step id>"`); `rpps.profile.parallel` refuses a region with stream-scoped steps (`SCOPE = STREAM`), a
publishing header or a late change.

The unit is the **batch**, not the thread: N frames through one program pays on every target.

    profile.rx(parallel=rp.parallel.Parallel("thread", workers=4))   -> ParallelRunner
      front       the ordinary Runner, stopped at the region; the changes it resolved cut the input at frame starts
      Scheduler   frames -> batches of one key -> Executor (inline, threads by rows, processes, later FPGA) -> results in order
      BatchPlan   per key (the header's parameters, the frame's shape): the region's kernels, shapes checked, describe()
      Kernel      a pure function over [N, L] arrays, run(batch, gpu); LoopKernel runs frame by frame through the operators

- An operator gives its kernel with `op.kernel(params, how)`; a step without one runs through `LoopKernel`, which is also
  the oracle every kernel is checked against (`tests/unit/parallel/`). Kernels: `symbol.kernels` (`Demap`, `Rotate`,
  `Gather`), `code.kernels` (`BlockDecode`, `LdpcDecode`, `BchDecode`, `Permute` of an interleaver, `Identity` of a code a
  frame switches off, `XorMask`), `sync.kernels` (`PilotLine`), `link.kernels` (`HeaderDecode` of a framed header); the
  protocol is `rpps.base.kernel`.
- Kernels belong to generic operators, never a protocol; they hold their constants, keep shapes fixed per key, and mark a failed row instead of raising. `BatchPlan.describe()` is data, what a
  device library or HLS generator would build from.
- Processes use `fork` where available, else `spawn` (scripts need a `__main__` guard); each builds its region from a
  picklable `RegionSteps`.
- On `dvbs2/normal` the output equals the serial runner's bit for bit, for any block cut, worker count and batch size.
  Measure with `python tools/bench_parallel.py 64 4`.
- A region's messages are the serial runner's: the same kinds, fields, payloads and frames, so `kinds=` and capture
  rules work either way. A frame dropped in the region before its header was read is its link step's message with
  `crc_ok` False and no fields. A region with no link step gives a `"frame"` message a frame.

## Bursts (`rpps.parallel.bursts`)

A profile with a burst step takes `rx(parallel=Parallel("process", workers=4))` too (it needs no `"parallel"` region): each burst
runs on a worker, through the steps after the burst step, and the call gives the serial runner's outputs and messages in the
same order. The runner of the last burst (`last`) stays in the worker. Measured on `ieee80211a/ofdm`, 40 packets of 1000 bytes
at 54 Mb/s: 4 processes 2.1x, 8 processes 2.8x the serial runner; threads are slower (the GIL). Light bursts (a millisecond:
`dect/rfp`) do not pay for crossing a process.

## Many channels (`Channels`)

`rp.parallel.Channels(profile, channels, Fs)` receives many streams of one rate with one profile, whatever the profile
(header controls, bursts, branches). The front (`Runner.front`: the steps no header reads or drives, the same ones a
parallel region's front runs ahead) is one set of rows for all the channels: on a GPU as far as the operators declare a
`rows_form` there (rpps.base.device: matched filter, timing, carrier, demapper, puncture sync, Viterbi, align, frame
delimiter, marker, block and Forney deinterleavers, Reed-Solomon, additive descrambler, FM discriminator, differential
decoding). What follows is each channel's own runner, the channels as tasks of one batcher (rpps._batcher).
`restart(c)` gives a channel to another signal while the others go on. See the class, and rpps.profile.group for the
signals of one capture received this way.

## Devices (GPUs)

WebGPU through wgpu-py (`pip install rpps[gpu]`): Vulkan, else Metal or DirectX 12, from the graphics driver, so
no vendor toolkit is installed and nothing here names a vendor. `rpps._accel.gpu()` gives a backend (`rpps._gpu`) or
None; `Parallel("thread", gpu=True)` runs the region with it (inline or thread executors only: a GPU does not cross a
fork), on the host without one.

- **Operations, and what stays between them.** A backend operation takes numpy and gives numpy (single precision),
  unless the next kernel `takes_device`: then its rows stay on the device (`DeviceArray`) and go in the next
  operation's submission, so a region's demap, rotate, gather, permute, pilot line and LDPC can run as one chain. The
  operations are the layered min-sum LDPC decoder (`LdpcDecode`: codewords frozen as their parity holds, the done ones
  leaving the working arrays as they pile up), BCH syndromes (`BchDecode`: words with errors are located on the host),
  the soft demapper (`Demap`) and the region's own. The other kernels run on the host. The operations are the seam
  another backend (CUDA on compute hardware) would implement.
- **The host is the reference.** Every operation is compared with the host path in the tests, which skip without an
  adapter (`RPPS_GPU=wgpu` takes a software one too).
- **What stays on the host,** being faster there: LDPC codes shorter than `rpps.code.settings.gpu.LDPC_MIN_N`, short
  frames to demap (`rpps.symbol.settings.gpu`), sum-product decoding.
- **The front on a device** (`"gpu": true`): frame sync (the preamble's correlation, searches of
  `rpps.sync.settings.frame.GPU_MIN` positions or more, for a preamble the host would not correlate directly) and `timing: mat` (from `settings.matrack.GPU_MIN` samples a call); Oerder & Meyr from
  `settings.om.GPU_MIN`. Carrier estimation and per-sample loops stay on the CPU.
- Measured on AMD GPUs only (Linux and Windows; Vulkan and DirectX 12), the cutoffs mostly on an integrated one; NVIDIA,
  Intel and Metal are untested.
  `rpps bench compute` measures a machine.
"""
from .frame import Frame, Result, OK, DROPPED
from .executor import Executor, InlineExecutor, ThreadExecutor, ProcessExecutor, make
from .scheduler import Scheduler
from .kernel import LoopKernel
from .plan import BatchPlan, compile
from .worker import PlanWorker
from .runner import Parallel, ParallelRunner
from .channels import Channels
