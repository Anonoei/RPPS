"""GPU backends: the operations RPPS runs on a GPU (private; ask `rpps._accel.device()` for one)

A backend is an object with a fixed set of operations, each taking and giving numpy arrays in single precision. The caller
keeps the orchestration and the host path, which is the reference every operation is tested against. Nothing outside a
backend knows what it is built on, so another one (CUDA on compute hardware) is a second module with the same methods.

    gpu.name, gpu.adapter
    gpu.demap(y, points, labels, maxlog, iters, floor, stride)   # LLRs of rows of symbols
    gpu.ldpc(graph, llr, iters)                                  # (info bits, converged) of rows of codewords
    gpu.bch_syndromes(words, exp, nroots)                        # (words, nroots) syndromes of rows of bits
    gpu.preamble_metric(y, preamble, energy)                     # a preamble's correlation at every position
    held = gpu.hold(x); gpu.fir(x, taps)                         # samples on the device, for:
    gpu.energy / values(held, A, S, counts)                      # reads at instants
    gpu.fft_channels(segs, channels)                             # FFTBank's hops

The one backend is `webgpu` (WGSL through wgpu-py: Vulkan, DirectX 12 or Metal, whatever the graphics driver gives).
"""
