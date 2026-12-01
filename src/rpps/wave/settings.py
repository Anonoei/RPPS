"""Tuning values of rpps.wave, one class a module: change them here, or while running

    rp.wave.settings.analog.TONE_FRACTION

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class analog: # rpps.wave.analog
    TONE_FRACTION = 0.5 # A tone holding this much of the audio's power is a test tone: SINAD is measured against it

class modulation: # rpps.wave.cpm.modulation
    GRID = 4096 # Points a symbol the phase pulse is integrated on

class trellis: # rpps.wave.cpm.trellis
    MAX_STATES = 1 << 14
