"""Tuning values of rpps.profile, one class a module: change them here, or while running

    rp.profile.settings.chart.DEPTH

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class chart: # rpps.profile._chart
    DEPTH = 6 # Definitions used by definitions, followed this far

class chart_render: # rpps.profile._chart_render, the page's flow chart [px]
    WIDTH = 260  # a step's box
    HEIGHT = 72
    GAP = 30     # under a box, for the edge to the next
    BETWEEN = 48 # between two branches
    END = 28     # a start or end terminator's height
    PAD = 14     # inside a branch's frame
    LINE = 36    # characters of a branch's condition a line

class check: # rpps.profile._check
    BYTES = 4096   # A loopback's data, unless the profile or the caller says
    CHUNK = 64     # Bits of the sent data looked for in what comes out, piece by piece
    BLOCK = 1 << 22 # Samples a call the plain loopback receives (a long transmission's memory bounded)
    AIR_LEADS = (0, 1000, 2048, 4096, 10000) # Samples of quiet before the signal, a run each over the air (window grids
                                             # are often 2048 or 4096: a signal that starts on or just after one)
    AIR_TAIL = 4096 # Quiet after it (one run ends with the signal instead)
    AIR_BLOCK = 4096 # Samples a call of the receiver
    AIR_FREQ = 100e6 # Where the air's receiver is tuned (the transmitter `offset` from it)
    AIR_DELAY_SNR = 40.0 # With a fractional delay and no snr: its ringing on a hard-edged burst is faint, and over a
                         # floor 60 dB down a burst detector takes it for the burst
    AIR_STEP = 1 << 22 # Samples written into the air, then heard, at a time (its ring holds 2^24 at most)

class branch_tx: # rpps.profile.branch_tx
    FLUSH_FRAMES = 4096 # Frames in a row the end tries that place none of what the branches hold before it gives up (and drops them)

class catalogue: # rpps.profile.catalogue
    BANDS = True # A search leaves out a profile whose "requires" bands the signal's carrier is outside
    TOL = 0.05 # A measured rate or width this close (relative) to a profile's agrees: blind estimates are good to a percent or so
    NEAR = 12 # Profiles a signal is not, given with why (`explain`)
    EMISSION = True # A search leaves out a profile whose link says it is always on for a signal seen in bursts, and one that is always in bursts for a steady signal
    BURSTY = 0.9 # A signal on less than this share of the time is seen in bursts
    STEADY = 0.98 # ... on more than this, steady (when it was seen for STEADY_SECONDS)
    STEADY_SECONDS = 1.0 # A burst may be as long as this: a signal seen steadier for less says nothing

class decoder: # rpps.profile.decoder
    AUDIO_TRANSITION = 0.2 # The skirt of the channel filter before an FM discriminator, x the channel's width
    EVIDENCE = 10.0 # nats the modulation must lead by before it picks a param (rpps.sync.detect: 10 never named noise)

class continuous: # rpps.profile.continuous
    AHEAD_S = 0.03   # Seconds of samples left queued at the radio before the next chunk is made: a packet waits that long
    CHUNK_S = 0.005  # Seconds of idle a chunk holds, at least one unit (a flag); a unit of an idle carrier's
    PROBE_BITS = 256 # Bits a carrier idle's transmitter sends through a spare chain once, to learn its sample rate and level
    QUEUE = 256      # Packets waiting for a live source before the next is dropped (counted)
    REPORT_S = 1.0   # Seconds of the stream between reports
    POLL_S = 0.05    # Seconds a wait for the next packet lasts where nothing paces it (a file, a source that ends), and a full queue's

class fuzz: # rpps.profile.fuzz
    MUTATIONS = 3   # Changes a random variant has at most
    PAYLOAD = 1024  # Bytes the longest payload a random variant tries
    ALL_BITS = 16   # The widest field "all" sweeps
    GAP = 0.05      # Seconds of quiet after each variant `rpps tx` sends, unless --gap says

class group: # rpps.profile.group
    ROWS = 8        # Signals a group holds at most (a row without one still costs its share of a pass)
    BLOCK = 131072  # Samples a row of a pass on the device (a pass costs much the same for fewer: output waits this long)
    RATE = 100e-6   # Symbol rates this close (relative) share a group: the timing loop follows the difference
    WIDTH = 0.2     # ... and channel widths this close share its filters
    PASSES = 4096   # Passes remembered, for how far back a row added late can start
    FILL = 0.05     # The longest gap in the samples filled with zeros [s] (rp.profile.Decoder's `fill`)

class reply: # rpps.profile.reply
    RATE = 100   # Replies a second at most (two stations answering each other stop here)
    ECHO_S = 0.5 # A frame like one just sent is heard as our own for this long [s]

class receive: # rpps.profile.receive
    QUEUE = 8          # Blocks waiting for a signal's process, at most (a file)
    LIVE_SECONDS = 4.0 # ... a radio: seconds of the stream, then they are dropped
    RING_BYTES = 1 << 29 # ... or this much of it, where that is less (a wide stream's blocks, in shared memory)
    SLOT = 65536       # Samples a slot of the shared ring holds at least (and the first block's; a longer block is sent whole)
    SPARE = 8          # Slots of the shared ring beyond a queue's blocks (a radio's finds none free: the block is dropped)
    BLOCK = 0.02       # Seconds of samples a signal's decoder gathers after its front end (rp.profile.Decoder(gather=))
    STATUS_BLOCKS = 16 # Blocks between a signal's counts
    STATUS_SECONDS = 0.1 # ... or this much of its stream, whichever is first (a banked signal's blocks are long: its counts
                       # must not be old against the monitor's `stale`)
    # A wideband stream's channels are cut out once, by a filter bank in the parent (rpps.profile.shared):
    SPACING = 50e3     # ... its channels this far apart [Hz], or a little less (a power of two of them: 2048 at 100 MS/s). 25-50 kHz
                       # costs least at 100 MS/s; 6 kHz 1.5x that, and a 10 MHz signal slower than real time
    BANK_SECONDS = 1.0 # ... its thread may be this far behind the stream before a radio's blocks are dropped
    PIECE = 1 << 17    # Samples of a large array sent to a process at a time (rpps.profile.ring.InPieces)
    NICE = 5           # A radio's: how far below the process feeding them the signals run (os.nice)
    # No process is started that memory doesn't hold (measured: 40 to 110 MB of its own, DVB-S to LTE, before codes it
    # loads once it locks):
    PROCESS_BYTES = 3 << 26 # ... what one is taken to need
    LEFT_BYTES = 1 << 29    # ... and what is left free beyond that

class runner: # rpps.profile.runner
    MIN_SEGMENT = 1024 # Items at the re-run span's first step per piece, at least
    WHOLE = 1 << 16    # A call that ends its stream (a burst) of up to this many items runs as one piece, cut only where
                       # a change applies: no checkpoint every piece. A second re-run in it goes back to pieces
    MAX_REWINDS = 256  # Re-runs in one call before late changes are only reported
    OUT_BLOCK = 1 << 22 # Items a transmitter's step gives at most at once in `Runner.blocks`: the step is given its input a
                        # piece at a time, so a message of many millions of samples is never all in memory
    # What a long stream would otherwise keep for ever (the oldest go first):
    # (about 2.5 KB of all three a frame, up to twice the limit of the last two between trims: some 40 MB a receiver)
    KEYS = 8192       # publications remembered, so a re-run doesn't apply one twice
    LOG = 8192        # entries of the control log and of its reports (`stream.control`)
    ANCHORS = 8192    # of each step's position map
    MESSAGES = 262144 # decoded and not yet taken (`take_messages()`)
    FRAMES = 4096     # frames a branch reading part of them keeps the positions of

class pipeline: # rpps.profile.pipeline
    SLOTS = 3            # Blocks on their way between two processes at once
    SLOT_BYTES = 8 << 20 # Shared memory a block takes: a larger one goes through the queue itself
    BACK = 1 << 17        # Items before a block the trunk's positions are still sent for (frames held, headers' starts)
    POLL = 0.05          # Seconds between looks at whether the other processes still live

class batch: # rpps.profile.batch
    KEPT = 1024 # lookups kept, and lookups of frames joined

class compare: # rpps.profile._compare
    TOL = 1e-3        # an error over this much of the reference's level is a difference
    SEARCH = 1 << 20  # samples of each that are correlated to align the two
    TIE = 0.999       # no shift is kept while it correlates this close to the best (periodic signals match at many)
    FRAMES = 8        # differing frames described
    SYMBOLS = 6       # differing OFDM symbols described, of a frame
    PIECES = 100      # without a frame length, the capture is compared in this many pieces
    # In frequency (rpps.profile._compare_spectrum)
    BINS = 512        # bins of the spectra compared, where there are samples for them
    FINE_BINS = 16384 # bins a carrier offset is measured in
    OFFSET_BINS = 0.5 # an offset under this many of them is not said
    ALIKE = 0.8       # correlation from which two spectra are one shape moved, or a conjugate one signal
    UNLIKE = 0.5      # correlation under which the reference conjugated is tried
    RANGE_DB = 50     # spectra are compared down to this far under their peak
    BAND_DB = 3       # a bin this many dB from the reference's differs
    LINE_DB = 10      # a narrow difference is a line from this many dB
    LINE_BINS = 4     # and narrow up to this many bins within 6 dB of its peak
    WIDTH = 0.05      # occupied bandwidths this far apart are said
    CLOCK_WINDOWS = 64 # windows along the recordings their delay is measured in, for the sample clocks
    CLOCK_REACH = 16  # samples either side of the last window's delay a window is looked for
    CLOCK_EDGE = 64   # samples at the end of a resampled recording that are left out
    CLOCK_LEAST = 2e-3 # a drift or a fraction of a sample under this many samples is left alone
    BANDS = 6         # differing bands described
    LINES = 6         # lines described
