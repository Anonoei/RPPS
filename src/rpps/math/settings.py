"""Tuning values of rpps.math, one class a module: change them here, or while running

    rp.math.settings.demap.EM_SYMBOLS

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class demap: # rpps.math.demap
    EM_SYMBOLS = 1024 # A row's noise is estimated from at most this many of its symbols, evenly strided (`em_stride`): the
                      # variance from a thousand symbols is known to about 3 %, and it only scales the LLRs

class spectrogram: # rpps.math.spectral.spectrogram
    FFT_BINS = 1 << 16 # Bins transformed at once: more and the temporaries leave the cache (2x the time at 2**24)

class rolling: # rpps.math.rolling
    CHUNK = 1 << 23 # Elements of the window matrix built at a time

class fft: # rpps.math.fft
    GPU_MIN = 1 << 22    # A batch goes to the GPU only with this many items (rows x length) and
    GPU_MIN_N = 1 << 20  # transforms this long: under either, the way there and back costs more than 8 cores take
    BATCHED = 1 << 22 # A batcher's task transforms of more items than this run alone: copying them into a batch saves nothing
