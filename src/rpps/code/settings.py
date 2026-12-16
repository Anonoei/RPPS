"""Tuning values of rpps.code, one class a module: change them here, or while running

    rp.code.settings.expr.MAX_K

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class bchgf: # rpps.code.types.bchgf
    CHUNK = 1 << 24 # Message bits encoded in one product: bounds the float copy of a long batch
    CACHED = 4      # Parity blocks kept (k x (n-k) floats: 12-30 MB for a DVB-S2 frame), shared by every instance of a code

class expr: # rpps.code.types.expr
    MAX_K = 16 # Message bits of a code decoded from its whole codebook (2^k words)

class interleave: # rpps.code.types.interleave
    GROUPED = 64 # Branches from which a Forney interleaver moves the branches of a delay together

class ldpc: # rpps.code.types.ldpc
    DENSE = 1 << 19 # Largest (n - k) n encoded through a dense generator matrix; past it by sparse substitution (sparse.py)
    LAYERS = 128 # Codes whose check layers are kept, at most (then they start over)

class osd: # rpps.code.types.osd
    MAX_N = 4096          # Longest code: an elimination of k x n bits per word
    MAX_PATTERNS = 1 << 26 # Error patterns per word
    BATCH = 64            # Words eliminated before they are searched together

class rs_soft: # rpps.code.types.rs_soft
    CHUNK = 64      # Trials decoded together at first, doubled up to LARGEST; the search stops after a chunk with a word it accepts
    LARGEST = 1024
    MAX_CHASE = 12  # 2^p patterns
    CEILING = 0.98  # The most likely a trial is to erase a symbol: even the worst one is sometimes kept

class scrambler: # rpps.code.scram.scrambler
    ADVERSE_CHUNK = 4096 # Bits a scrambler with an adverse state tries at once: made again from each inversion

class sequential: # rpps.code.types.sequential
    MAX_OUTPUTS = 12 # Outputs per step: a table of 2^n branch metrics per step
    BIAS = 0.9       # The default bias over the code rate (rate 1/2, K = 32: a fifth fewer frames fail at 2 dB than at 1.0)

class sparse: # rpps.code.types.sparse
    CHUNK = 64 # Codewords encoded at a time: bounds the memory of a long batch

class syndrome: # rpps.code.types.syndrome
    MAX_CHECK_BITS = 24 # Table of 2^(n-k) syndromes

class trellis: # rpps.code.types.trellis
    MAX_STATE_BITS = 16 # of a syndrome trellis

class turbo: # rpps.code.types.turbo
    BATCH_STEPS = 1 << 19 # Trellis steps a call decodes together (bounds the memory of a long batch)

class gpu: # rpps.code.kernels
    PATIENCE = 2.0    # [s] a batcher's GPU batch waits at most this for more tasks (it runs once all wait; early, narrow and slow)
    LDPC_MIN_N = 8192 # Shortest LDPC code decoded on a GPU: below it the host's decoder is as fast or faster
    OSD_MIN_PATTERNS = 1 << 18 # Fewest order 3 patterns a word searched on a GPU (k = 116): below it the host is as fast

class coding: # rpps.code.coding
    KEPT = 256 # Loaded codes `cached` holds, the longest unused going first (every shipped one fits: about 0.5 GB)
    IDLE = 120.0 # Seconds without use after which one goes too
    REMEMBER = 4096 # Soft inputs this long or longer: a search decodes each once (`remembered`)
