"""Tuning values of rpps.wave, one class a module: change them here, or while running

    rp.wave.settings.analog.TONE_FRACTION

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class analog: # rpps.wave.analog
    TONE_FRACTION = 0.5 # A tone holding this much of the audio's power is a test tone: SINAD is measured against it

class modulation: # rpps.wave.cpm.modulation
    GRID = 4096 # Points a symbol the phase pulse is integrated on

class cpm_demod: # rpps.wave.cpm.stages.CPMDemod
    ARRIVAL = 1.25 # A window this many times the power of the one last searched: the signal came part way through it
                   # (what the search found from noise can be a false lock: ARTM's frequency, the symbol first of a
                   # period), so it is searched again. CPM's envelope is constant: a steady signal's windows don't differ

class trellis: # rpps.wave.cpm.trellis
    MAX_STATES = 1 << 14

class stagger: # rpps.wave.stagger
    ERROR = 0.02 # Symbols a rail's delay may be rounded by, to a whole sample (25 samples a symbol or more: any rate)

class shape: # rpps.wave.shape
    TAIL = 1e-4 # Of a matched filter's energy that may be left off its ends (inter-symbol interference stays under -44 dB)
