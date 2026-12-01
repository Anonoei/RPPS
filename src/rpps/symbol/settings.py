"""Tuning values of rpps.symbol, one class a module: change them here, or while running

    rp.symbol.settings.resource.MAPS_KEPT

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class resource: # rpps.symbol.resource
    MAPS_KEPT = 128
