"""Tuning values of rpps.base, one class a module"""

class control: # rpps.base.control
    QUEUE = 65536 # Publications, anchors and messages kept of a stream no profile runner reads (the oldest go)

class memory: # rpps._memory
    FLOOR = 2**28 # Bytes below which an allocation is not checked
