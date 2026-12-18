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
    SOURCE_FILES = 200  # Definitions whose files a profile's Sources tab gives, at most
    SOURCE_BYTES = 400_000 # of text it gives, in all (a file past what is left is cut)
    TRY_SECONDS = 120.0 # A profile's loopback trace asked for by the page has at most
    TRY_MESSAGES = 6    # Messages of each kind it shows
    CORRELATION = 4096  # Bits of a sync word whose autocorrelation is drawn, at most
    TAPS = 4096
    SPS = 8
    TRY_FRAMES = 32
    TRY_BYTES = 4096
    BEHAVE_TOP = 30     # A profile's behavior chart: the signal over the noise it starts at (dB), where it ends, the step and the loopbacks at each
    BEHAVE_BOTTOM = -10
    BEHAVE_STEP = 4
    BEHAVE_TRIES = 10
    BEHAVE_POLL = 0.25  # Seconds between looks at whether a behavior chart's run was given up on, where it says nothing
    BEHAVE_APART = ("beacon",) # Kinds whose behavior is made in a process of its own, so that it can be ended in the middle of a build
    NOISE = {"none": 0.0, "low": 1e-3, "some": 0.03, "high": 0.1, "heavy": 0.3} # (of the signal's amplitude)         # Taps of a pulse drawn, at most

class previews: # rpps.ui.previews (the pictures of what a definition is and does)
    GRID = (96, 192) # Cells down and across of a matrix drawn
    SCATTER = 2400 # Points of a permutation drawn, at most
    RESPONSE = 256 # Frequencies a filter's response is given at
    TABLE_ROWS = 60 # Rows of a table shown
    IMPULSE = 128
    WINDOW_POINTS = 64
    LAYOUT_CELLS = 400
    BEACON_SNR_TOP = 10 # A beacon's behavior: the signal over the noise it starts and ends at (dB), the step, and the captures searched at each
    BEACON_SNR_BOTTOM = -30
    BEACON_SNR_STEP = 4
    BEACON_TRIES = 5
    PULSE_SYMBOLS = 20000 # A pulse's behavior: the symbols sent, the Eb/N0 range, and the one at which the timing is varied
    PULSE_EBN0_TOP = 12
    PULSE_OFFSET_DB = 8
    SCRAMBLE_BITS = 65536 # A scrambler's: the bits it is given, the longest run drawn, the lowest share, the spectrum's block and its points
    SCRAMBLE_RUN = 12
    RUN_FLOOR = 1e-5
    SCRAMBLE_BLOCK = 512
    SCRAMBLE_POINTS = 64
    SAMPLE_PULSE = 8 # A one-sample pulse is drawn this many samples wide, so that it shows
    PLAN_SLOTS = 40
    WORDS_MAX = 200 # What a code does: blocks tried per point, their bits in all, the bits shown as an example, the Eb/N0 range and the lowest rate drawn
    WORD_CELLS = 2_000_000
    EXAMPLE_BITS = 256
    EBN0_TOP = 12
    BLER_FLOOR = 1e-6
    SIM_SECONDS = 8 # The longest a code is run to draw its curve
    ERRORS_TOP = 40
    BER_FLOOR = 1e-5
    SER_FLOOR = 1e-5
    SYMBOLS = 40000
    SYMBOLS_TOP = 24
    CONV_MESSAGES = 1000
    CONV_BITS = 200
    CONV_EBN0_TOP = 8
    CPM_POINTS = 200
    GENERATOR_CELLS = 12_000_000 # A generator matrix of a code is drawn up to this many cells
    WEIGHT_EXACT = 14 # The weights of every codeword up to this many message bits, else of random ones
    WEIGHT_SAMPLES = 4000
    SCATTER_POINTS = 2400
    EYE_SYMBOLS = 400 # An eye: the random symbols sent, the first left out and the traces drawn
    EYE_SKIP = 20
    EYE_TRACES = 120
    SPECTRUM_FFT = 4096 # The transmit spectrum: its segments, how many it averages and the points it gives
    SPECTRUM_AVERAGES = 64
    SPECTRUM_POINTS = 512
    OFDM_SYMBOLS = 8 # The symbols of an OFDM frame drawn cell by cell, at least
    OFDM_CARRIERS = 96 # And the carriers across
    LDPC_ROWS = 40 # The checks drawn out one by one
