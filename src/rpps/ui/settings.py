"""Tuning values of rpps.ui, one class a module"""

class bursts: # rpps.ui.bursts
    SECONDS = 60.0 # Of a file looked through for bursts, from its start, at most
    BLOCK = 1 << 20 # Samples read of it at once
    SHOWN = 20000 # Bursts drawn at most, the biggest
    HAND = 5000 # Bursts of a system set up by hand, at most

class folder: # rpps.ui.folder
    TAIL = 200 # Messages of a signal given when it is chosen
    TAIL_BYTES = 1 << 21 # Read back at most, from the end of its messages file
    READ = 1 << 24 # Bytes of a file read in one look (a long run's is taken up over several)
    SPANS = 20000 # Spans of presence kept for the map, the newest
    ROWS = 600 # Rows of the spectrum kept for the page, the newest

class work: # rpps.ui.work
    STOP = 30.0 # Seconds a run asked to stop has to write what it has
    LOG_LINES = 12 # Of what a run says, shown
    LOG_BYTES = 1 << 14 # read back from the end of its log for them
    RECORD = 60.0 # Seconds a recording made from the page holds at most
    SECONDS = 2.0 # and where the browser says none
    LABEL = 80         # characters of the name a run is given
    LOWEST = 1e4 # A frequency under this [Hz] is taken for a unit left off

class server: # rpps.ui.server
    PORT = 8350
    POLL = 0.1 # Seconds between looks at the folder
    UPLOAD = 1 << 25 # Bytes of a file a browser may send
    LISTED = 500     # Folders, and files, of one of the server's folders shown
    PROGRESS = 0.1 # Seconds between the progress of a change that is sent
    KEEP = 600.0 # Seconds a page's workbench is kept after the page goes, for its return
    DOWNLOAD = 1 << 29 # Bytes of a file the page is given, at most
    THREADS = 16  # Plots, surveys and the like worked on at once, at most (`rpps serve`)
    STOP = 1.0    # Seconds what is still being worked on is given when `rpps serve` is stopped

class plots: # rpps.ui.plots
    NFFT = 4096 # Bins of a spectrum, at most
    BINS = 512 # and of a waterfall's row
    MIN_NFFT = 16 # Samples under which neither is drawn
    ROWS = 600 # Rows of a waterfall sent, at most
    ZOOM_NFFT = 1 << 16 # Bins of the transform a zoomed spectrum is cut from, at most
    ZOOM_BINS = 1 << 13 # and of a zoomed waterfall's
    ZOOM = 1/64 # The narrowest share of the band zoomed to
    LOOKS = 4 # Transforms a row of a whole file's waterfall is read from
    RANGE = 70.0 # dB a waterfall's colors span, at most
    LABELS = 256 # A constellation of more points than this is drawn without its bits
    POINTS = 1 << 16 # Samples or symbols sent to be drawn as they are, at most
    BOXES = 100 # Signals of a survey drawn, the strongest
    SLICE_SPS = 8.0 # Samples a bit the slicer starts from where the layer has none

class figures: # rpps.ui.figures
    ROOM = 0.06         # Of an axis' span, left free at each end
    POINTS = 1 << 14    # Values of a line sent, at most
    TRACES = 4000       # Traces of an eye, at most
    LEVELS = 120        # Levels of a run's persistence plot
    EYE = (192, 320)    # Levels and columns of an eye's picture
    SAMPLES = 1 << 19   # Samples a figure reads of a layer, at most (bursts read more: FILE)
    FILE = 1 << 24      # Samples of the file bursts are looked for in, at most
    SYMBOLS = 1 << 17   # Symbols a figure reads, at most
    ROWS = 600          # Rows of a symbol raster
    LAGS = 8192         # Lags of an autocorrelation, unless asked for more
    FOUND = 0.9         # Of a match, from which a word is taken to be there
    BARS = 80           # Bars of a histogram
    BOXES = 20000       # Bursts or dwells drawn, at most
    ECHO = -25.0        # dB under the main path from which a tap is said to be an echo
    LANES = 40          # Rows of a message timeline
    HOP_SNR = 15.0      # dB a frame's peak is over its median bin to be a hop's

class generator: # rpps.ui.generator
    SECONDS = 30.0 # Of samples a recording made holds, at most
    BYTES = 1 << 16 # Random bytes asked for, at most
    SAMPLES = 1 << 25 # Samples of a profile's test data, at most (some are hundreds of millions: a satellite's ranging code)
    REPEAT = 1000 # Frames one after another in a recording, at most
    VARIANTS = 2000 # Frames a sweep or fuzz makes, at most
    GAP = 0.01 # Seconds of quiet after a frame where the profile does not say
    KEPT = 8 # Recordings made that can still be sent
    SENDS = 100 # Times a recording is sent at once, at most
    SAID = 8    # Lines a TAP sender's process says, kept to show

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

class profiles: # rpps.ui.profiles
    TRY_SECONDS = 120.0 # A profile's loopback trace asked for by the page has at most
    TRY_MESSAGES = 6    # Messages of each kind it shows
    CORRELATION = 4096  # Bits of a sync word whose autocorrelation is drawn, at most
    TAPS = 4096
    SPS = 8
    TRY_FRAMES = 32
    TRY_BYTES = 4096
    NOISE = {"none": 0.0, "low": 1e-3, "some": 0.03, "high": 0.1, "heavy": 0.3} # (of the signal's amplitude)         # Taps of a pulse drawn, at most
