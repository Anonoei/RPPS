"""Tuning values of rpps.parallel, one class a module: change them here, or while running

    rp.parallel.settings.runner.BLOCK

Each is read where it is used, so a change takes effect at the next call
"""

class batcher: # rpps._batcher
    PATIENCE = 0.005 # [s] a request waits no longer for tasks that are busy elsewhere (in Python, or holding a lock)

class executor: # rpps.parallel.executor
    PROCESS_BYTES = 1 << 28 # What a ProcessExecutor's worker is taken to need: no more are started than memory holds

class runner: # rpps.parallel.runner
    # Samples of a block the front takes at a time when a call brings more and the executor runs beside it, so that the
    # front of one block overlaps the region of the one before. DVB-S2, one call of 17 Msamples, 4 workers (Ryzen 7800X3D):
    # the CPU 19% faster at 512k than uncut; a 7900 XTX 24% and the integrated GPU 50% faster at 128k
    BLOCK = 1 << 19
    GPU_BLOCK = 1 << 17 # The same with the region on a GPU: smaller keeps it fed
