"""Tuning values of rpps.signal, one class a module: change them here, or while running

    rp.signal.settings.convert.MAX_BYTES

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class convert: # rpps.signal.filters.convert
    MAX_BYTES = 64 * 2**20 # Coefficient files are small: anything bigger is the wrong file

class convolve: # rpps.signal.filters.convolve
    DIRECT = 16        # Filters shorter than this are cheaper to convolve directly
    MIN_SIGNAL = 4096  # and so are short signals
    GROUP = 1 << 18    # Samples per FFT call: the blocks of that many go through together
    BANK_BLOCK = 4     # CorrelationBank: FFT blocks this many times its longest template (4-8 cost least)
    BANK_CHUNK = 1 << 22 # CorrelationBank: products (templates x blocks x block length) per inverse-FFT call

class fftbank: # rpps.signal.fftbank
    BATCH = 128 # Hops transformed together (one 2-D FFT, each channel's bins of all of them at once): the numpy calls are per batch, not per hop and channel
    HELD = 1 << 23     # The most samples of those transforms a bank holds between calls (64 MB); a larger batch's are new each time

class pfbank: # rpps.signal.pfbank
    TAPS = 8         # The prototype's length in channel periods
    BETA = 8.0       # ... its Kaiser window
    GUARD = 1.3      # A signal's channels pass this many times its width
    EDGE = 0.2       # ... a run of channels is flat this far (in spacings) past its end channels' centres
    OVERSAMPLE = 2.0 # ... and its samples come out at this many times its width at least (a receiver filters and resamples them)
    BATCH = 64       # Frames folded and transformed together (they stay in the cache)

class filter: # rpps.signal.filters.filter
    ROWS_ALONE = 1 << 16  # Rows of a block this long or longer are filtered each on their own (shorter: end to end in one call)
    NATIVE_TAPS = 256 # Up to this many taps the native direct filter is faster than FFT blocks at any block length

class iir: # rpps.signal.filters.iir
    MAX_ORDER_TF = 8 # Above this, a transfer function (b, a) converts badly: use sections or zpk

class remez: # rpps.signal.filters.impl.remez
    DENSITY = 16

class fractional: # rpps.signal.sample.fractional
    CHUNK = 1 << 15 # Outputs gathered at a time by the Python reference: bounds its temporary to _CHUNK x taps

class resample: # rpps.signal.sample.resample
    CHUNK = 1 << 22 # Elements of the window matrix built at a time
