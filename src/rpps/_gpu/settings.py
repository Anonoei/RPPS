"""Tuning values of rpps._gpu, one class a backend: change them here, or while running

    rpps._gpu.settings.webgpu.LDPC_EVERY

Each is read where it is used, so a change takes effect at the next call
"""

class webgpu: # rpps._gpu.webgpu
    ONE_AT_A_TIME = ("DiscreteGPU",) # Adapter types where threads' operations run in turn (overlapping them cost a
    # Radeon 7900 XTX 4% and gained a Ryzen's integrated GPU 15%, DVB-S2 at 4 workers)
    LDPC_EVERY = 4        # Iterations between looks at which codewords are done (a wait for the device each look)
    CONSTANTS_KEPT = 512  # Constant arrays (graphs, points, twiddles, taps) kept on the device before they are dropped
    BINDS_KEPT = 4096     # Bind groups, and uniform blocks, kept before they are dropped

class optimize: # rpps._optimize (`rpps optimize`)
    REPEAT = 7    # Timed runs of each case; the fastest counts
    CLEAR = 1.2   # How many times faster the other choice must be before a default is moved
    CHAIN_REPEAT = 3   # Timed runs of the whole receiver at each block size (each takes most of a second)
    CHAIN_FRAMES = 32  # Frames of the receiver's one long call: several of the largest block tried
