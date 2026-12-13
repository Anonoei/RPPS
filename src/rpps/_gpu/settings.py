"""Tuning values of rpps._gpu, one class a backend: change them here, or while running

    rpps._gpu.settings.webgpu.LDPC_EVERY

Each is read where it is used, so a change takes effect at the next call
"""

class webgpu: # rpps._gpu.webgpu
    ONE_AT_A_TIME = ("DiscreteGPU",) # Adapter types where threads' operations run in turn (overlapping them cost a
    # Radeon 7900 XTX 4% and gained a Ryzen's integrated GPU 15%, DVB-S2 at 4 workers)
    REGION_MIN = 16384    # Symbols a batch from which a region's chain starts on the device (as the demapper's)
    VITERBI_STEPS = 2**22 # Trellis steps of all its words in one Viterbi dispatch (a long dispatch is stopped by a driver)
    OSD_STEPS = 2**24     # Words x job pairs x rows of an ordered statistics search in one dispatch (small ones lose to submits)
    RS_WORDS = 2**16      # The most Reed-Solomon words in one dispatch
    LDPC_EVERY = 4        # Iterations between looks at which codewords are done (a wait for the device each look)
    CONSTANTS_KEPT = 512  # Constant arrays (graphs, points, twiddles, taps) kept on the device before they are dropped
    BINDS_KEPT = 4096     # Bind groups, and uniform blocks, kept before they are dropped
    STAGE_BINDS = 256     # Bind groups a stage keeps before it drops them

class bench: # rpps._bench (`rpps bench`)
    REPEAT = 7    # Timed runs of each case; the fastest counts
