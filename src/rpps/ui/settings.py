"""Tuning values of rpps.ui, one class a module"""

class folder: # rpps.ui.folder
    TAIL = 200 # Messages of a signal given when it is chosen
    TAIL_BYTES = 1 << 21 # Read back at most, from the end of its messages file
    READ = 1 << 24 # Bytes of a file read in one look (a long run's is taken up over several)
    SPANS = 20000 # Spans of presence kept for the map, the newest

class server: # rpps.ui.server
    PORT = 8350
    POLL = 0.5 # Seconds between looks at the folder
    UPLOAD = 1 << 25 # Bytes of a file a browser may send
    PROGRESS = 0.1 # Seconds between the progress of a change that is sent

class plots: # rpps.ui.plots
    NFFT = 4096 # Bins of a spectrum, at most
    BINS = 512 # and of a waterfall's row
    MIN_NFFT = 16 # Samples under which neither is drawn
    ROWS = 600 # Rows of a waterfall sent, at most
    LOOKS = 4 # Transforms a row of a whole file's waterfall is read from
    RANGE = 70.0 # dB a waterfall's colours span, at most
    LABELS = 256 # A constellation of more points than this is drawn without its bits
    POINTS = 1 << 16 # Samples or symbols sent to be drawn as they are, at most

class workbench: # rpps.ui.workbench (and source)
    BITS = 1 << 23 # Bits of a file looked at, from its start
    SAMPLES = 1 << 21 # Samples or symbols of a file looked at, from its start
    FS = 1e6 # The sample rate taken until one is given [Hz]
    SPS = 4 # and the samples a symbol
    WHOLE = 0.97 # A selection of this share of the band or the time takes all of it
    SHORTEST = 64 # Samples a selection holds at least
    UNDO = 100 # Changes of the chain that can be taken back
    VIEW = 1 << 19 # Bits sent to a browser at once, at most
    MESSAGES = 200 # Messages of a layer sent
