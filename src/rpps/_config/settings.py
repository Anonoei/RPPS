"""Tuning values of rpps._config, one class a module: change them here, or while running

    rp._config.settings.disk.THREADS

Each is read where it is used, so a change takes effect at the next call
"""

class disk: # rpps._config.disk
    THREADS = 32 # Reads and stats of a config tree at once: on slow storage (a disk, the network) each waits on its own round trip
    BATCH = 24   # Done one after another and timed, this many at a time
    SLOW = 2e-4  # Seconds an item: past it the rest are waiting on storage, and go THREADS at a time
