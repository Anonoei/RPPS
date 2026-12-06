"""Tuning values of rpps.grid, one class a module: change them here, or while running

    rp.grid.settings.cell.CANDIDATES

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class cell: # support.gridref.lte.cell
    CANDIDATES = 16 # PSS peaks tried for a cell
    SSS_MIN = 0.45 # the SSS correlation of a cell (noise, and a PSS peak at a wrong offset: about 0.3)
    SSS_SURE = 0.7 # one no other candidate needs trying against
    SAME_CARRIER = 5e3 # [Hz] cells sharing a carrier differ by less (base stations are within 0.05 ppm; Doppler)
