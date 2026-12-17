"""Tuning values of rpps.base, one class a module"""

class control: # rpps.base.control
    QUEUE = 65536 # Publications, anchors and messages kept of a stream no profile runner reads (the oldest go)

class memory: # rpps._memory
    FLOOR = 2**28 # Bytes below which an allocation is not checked
    CHUNK = 1 << 18 # A long block an operator works in pieces (rpps.base.pieces), this many samples each
    TRIM = 10.0   # Seconds between two hand-backs of freed memory to the system, at least

class cache: # rpps._cache
    TOTAL = 2**29 # Bytes all the caches hold at most together: an entry that would go past it is not kept (the cache's oldest go first)
    SMALL = 2**23 # A cache of small objects (tables of names, parsed definitions), bytes
    TABLE = 2**26 # A cache of arrays (windows, tables, code structures), bytes
    BIG = 2**27   # A cache of long arrays (a keystream a length), bytes
    SHARE = 0.5   # An entry over this share of its cache's budget is not kept: it would push out the rest
    CEILING = 4.0 # A cache that is asked for what it has pushed out grows to this many times its budget, at most
    GROW = 2.0    # Each time it grows, its budget is this many times as much
    WINDOW = 64   # Misses a cache is judged over: whether it pushes out what is asked for again
    THRASH = 0.25 # The share of a window's misses that were of an entry pushed out before: over it, the cache grows or stops taking more
    GHOSTS = 4096 # Keys of the entries pushed out that a cache remembers, to tell they are asked for again
    SAMPLE = 64   # Elements of a container looked at to size it (the rest taken as like them)
