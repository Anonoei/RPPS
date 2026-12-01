"""Tuning values of rpps.math, one class a module: change them here, or while running

    rp.math.settings.demap.EM_SYMBOLS

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class demap: # rpps.math.demap
    EM_SYMBOLS = 4096 # A row's noise is estimated from at most this many of its symbols, evenly strided (`em_stride`): the
                      # variance of thousands of symbols is known to a few percent, and it only scales the LLRs

class rolling: # rpps.math.rolling
    CHUNK = 1 << 23 # Elements of the window matrix built at a time
