"""Tuning values of rpps.base, one class a module"""

class control: # rpps.base.control
    QUEUE = 65536 # Publications, anchors and messages kept of a stream no profile runner reads (the oldest go)

class memory: # rpps._memory
    FLOOR = 2**28 # Bytes below which an allocation is not checked
    CHUNK = 1 << 18 # A long block an operator works in pieces (rpps.base.pieces), this many samples each
    TRIM = 10.0   # Seconds between two hand-backs of freed memory to the system, at least
