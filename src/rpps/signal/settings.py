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

class filter: # rpps.signal.filters.filter
    NATIVE_TAPS = 256 # Up to this many taps the native direct filter is faster than FFT blocks at any block length

class iir: # rpps.signal.filters.iir
    MAX_ORDER_TF = 8 # Above this, a transfer function (b, a) converts badly: use sections or zpk

class remez: # rpps.signal.filters.impl.remez
    DENSITY = 16

class fractional: # rpps.signal.sample.fractional
    CHUNK = 1 << 15 # Outputs gathered at a time by the Python reference: bounds its temporary to _CHUNK x taps

class resample: # rpps.signal.sample.resample
    CHUNK = 1 << 22 # Elements of the window matrix built at a time
