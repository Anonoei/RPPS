"""Tuning values of rpps.sequence, one class a module: change them here, or while running

    rp.sequence.settings.recurrence.MAX_COMPONENTS

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class recurrence: # rpps.sequence.recurrence
    MAX_COMPONENTS = 1024 # Kept shared, the oldest forgotten first (seeds and arguments a header gives make new ones)
