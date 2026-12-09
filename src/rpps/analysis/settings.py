"""Tuning values of rpps.analysis, one class a module: change them here, or while running

    rp.analysis.settings.linear.EXTRA

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class linear: # rpps.analysis.code.block.linear
    EXTRA = 48 # Rows beyond the row length
    LOW_RATE = 4 # Codes of rate under 1/LOW_RATE get the looser fill tests
    THREADS = 4  # Ranks worked out at once (the lengths and offsets tried); 1: in turn

class rs: # rpps.analysis.code.block.rs
    COMMON = (255, 204, 208, 207, 219, 225, 146, 126, 194, 160, 120) # DVB, ATSC, IESS-308/309/310, DSS, CCSDS (255), ...

class checks: # rpps.analysis.code.conv.checks
    KEEP = 4      # Annihilators used a code: the lightest (a check of weight w holds with a bias (1 - 2p)^w)
    PERIODS = 3   # Windows tried past the shortest that has a check: a longer one can have lighter checks
    BASIS = 10    # Basis vectors combined (every subset of them) for lighter checks

class mother: # rpps.analysis.code.conv.mother
    SCREEN = 2.5  # z the annihilators of a configured code must reach (hard or soft) at an alignment for it to be decoded

class puncture: # rpps.analysis.code.conv.puncture
    SCREEN = 3.0  # z the annihilators of a (mother, pattern) must reach at an offset for it to be decoded

class tcm: # rpps.analysis.code.conv.tcm
    CODE = 0.6 # A check's bias over the bias a code would have at this noise: more is a code

class interleave: # rpps.analysis.code.interleave
    RAILS = 16 # The most rails a blind search tries
    SCREEN = 128 # The longest code a matrix rule is searched for

class bits: # rpps.analysis.framing.bits
    MARKER_PERIODS = 64  # Codewords enough to find a pattern of up to 16 markers (frame_markers: three of each, past the first half)

class frames: # rpps.analysis.framing.frames
    PLAIN_TOP = 8 # Lags `comb_lags` also takes by their own correlation alone
    FOLD_WIDTHS = (32, 64, 128, 256) # `fold`'s box widths: a short word stands out at the narrow, a long one at the wide
    FOLD_OVER = 2.0 # `find` takes `fold`'s word over the per-position run's where its length x coherence over the floor is this much more

class marked: # rpps.analysis.framing.marked
    MAX_ERRORS = 2 # Bit errors a marker may have and still be one
    MIN_MARKER = 16 # Markers shorter than this match random bits too often to frame anything
    WORDS = 16 # Codewords a code hypothesis is scored on (at most)

class payload: # rpps.analysis.framing.payload
    WORD_AGREE = 0.9 # fixed_word: how often a word's position reaches `agree` (bit errors take some short of it)
    WORD_DENSITY = 0.75 # and the least share of its positions that do: under it, structure of another kind (a scrambler's
                        # keystream folded at a divisor of its period has columns agreeing far beyond chance, scattered, half of them)

class randomness: # rpps.analysis.framing.randomness
    ALPHA = 0.01

class telemetry: # rpps.analysis.framing.telemetry
    SMOOTH = 0.02    # s: the squared reference's smoothing
    SPLIT = 2.5      # |mean|/std of |soft symbol| for symbols that split into two levels (noise alone gives about 1.3)
    MANCHESTER = 0.9 # Fraction of chip pairs opposite for Manchester
    FRAME_R = 0.1    # Autocorrelation peak for a frame period
    MIN_FIXED = 0.05 # Fraction of a frame's bits fixed (beyond chance) for a frame
    MIN_FRAME = 64
    ABOVE = 4.0      # symmetry(): bins this many times the median count as signal
    SYMMETRIC = 0.4  # symmetry(): sidebands that mirror about the carrier, as phase modulation's do
    SIDEBANDS = 0.1  # symmetry(): their power to the carrier's: data in the phase, not a tone in noise

class scans: # rpps.analysis.identify._scans
    MIN_WORDS = 50 # Words a block code is scored on at an alignment: fewer are not scored (a window shorter than this many words of a code cannot show it)
    SCREEN_WORDS = 24 # Words an alignment is screened on before all of them are checked
    FIRST_CHECKS = 8 # Checks tried on every word before the rest: a word not of the code fails one of them but for 2^-8
    RS_WORDS = 12 # Words a Reed-Solomon hypothesis is scored on
    RS_PROBE = 8 # Words tried first at every phase (zero syndromes)
    RS_DECODE_PROBE = 3 # (decodes: a decode costs ~6 us; two of three decoding by chance ~3e-10 for RS(204,188))
    SCAN_BRANCHES = 16 # An interleaver of more branches is tried with the codes a shipped profile decodes behind it

class window: # rpps.analysis.identify._window
    KEPT = 24 # Results kept of what is worked out from a window of symbols (the least recently used go first)

class streams: # rpps.analysis.identify._streams
    KEEP_FROM = 8192 # Symbols from which `bit_streams` keeps what it gives (a shorter stream is cheaper to demap than to look up)
    FLOOR_SYMBOLS = 2**14 # The fewest a first window is halved to (`window_symbols`: only when every profile asks for less than MIN_SYMBOLS)
    MIN_SYMBOLS = 2**16 # The fewest symbols blind analysis starts on: the blind tools do not run on fewer, and rpps.sync.AcquireFEC's
                        # first window is this many (sync.settings.acquire_fec.WINDOW). A profile that verifies on fewer takes fewer
    CONV_SYMBOLS = 2**15 # Symbols the convolutional and block scans look at (the inner layers use all there are)

class fsk: # rpps.analysis.modulation.fsk
    ENVELOPE = 1.25 # E|x|^4/(E|x|^2)^2 in band over this: not constant envelope (8PSK RRC 0.35 is ~1.3-1.6)
    REPEAT = 0.2 # A tone the same as the one before this much more often than 1/M: sampled at twice the rate
    SPLIT = 2.5 # Width a cluster must shrink by when split for its halves to be two tones
    ISI_GAUSSIAN = 0.06 # Neighbours pulling a symbol this far (tone spacings) off its tone: a pulse longer than a symbol

class monitor: # rpps.analysis.monitor
    NFFT = 4096        # The survey's FFT, at least: a wide capture has more (BIN_HZ)
    BIN_HZ = 2000.0    # The widest bin of the survey [Hz]: at 16 MS/s a 4096-point FFT has 3.9 kHz bins, a 9 kHz signal is 2 of them and its box
                       # comes out 20 kHz wide (identification then fails); 8192 points read it as 12 kHz and name it
    MAX_NFFT = 32768   # ... as large as that gets: a look takes the frames it holds only (SURVEY_SAMPLES), so 100 MS/s costs 0.3 of real time
    SURVEY_SAMPLES = 1 << 20 # A look reads this many samples at most, the newest (about 30 ms of work: at 100 MS/s 10 ms of the 100 a look has, at
                       # 8 MS/s all of them); the survey holds the frames of several looks
    CHANNEL = 2.0      # A signal is cut out of the stream for identify as this many times the box's width (a box is no more than the signal's skirt)
    MAX_BANK = 1 << 21 # ... with a bank of transforms this long at most
    BACKLOG_SAMPLES = 1 << 24 # The most a receiver is given of what came before its signal was identified (it is sent as it is: a second of
                       # 100 MS/s is 800 MB, and a transform of all of it); a signal's own channel is cut for identify, whatever the rate
    BLOCK = 0.02       # Seconds of samples a block of the stream holds, at least (a block of 65536 is 0.7 ms at 100 MS/s)
    QUEUE = 2.0        # Seconds of the stream the reader may be ahead of the processing (a radio is read whatever the processing does)
    PERIOD = 0.1       # Seconds of the stream between looks at the survey
    HOLD = 2.0         # Seconds a signal not found again stays
    CAPTURE = 1.0      # Seconds of a signal before it is identified, and identified from
    STALE = 10.0       # Seconds a receiver may give nothing good before its signal is identified again (0: never)
    MARGIN = 0.5       # Seconds of samples held past CAPTURE (a file)
    LIVE_MARGIN = 5.0  # ... a radio: what identifying takes
    LEAST = 2**15      # Samples to identify from, at least
    FILL = 0.05        # The longest gap in the stream held as zeros [s]; at a longer one the samples held before it go
    LEAD = 0.5         # Seconds before a signal was first seen that its receiver starts (the survey sees it a little late)
    KEEP_DB = 3.0      # A signal already seen stays while its band's mean is this far over the floor, boxed or not
    REMEMBER = 300.0   # Seconds one gone, with no answer yet, keeps its id for when it returns
    TRIES = 3          # Times a signal no profile was found for is identified, while it stays
    RETRY = 5.0        # Seconds between them
    NICE = 10          # A radio's identify and trial processes: how far below the stream they run (os.nice)
    PACE = 2.0         # A radio: seconds between checks that the host keeps up
    BEHIND = 2         # Checks in a row with a receiver dropping samples before a signal is pruned
    RESUME = 30.0      # Seconds keeping up before a pruned signal is let back (doubled when that proves too many)
    SKIRT = 3.0        # A box holding one on its centre and at most this many times as wide is that one's skirt
    CENTRED = 0.1      # Of the narrower's width: how far apart two centres are for that
    TRIAL_GOOD = 3     # Messages not failed, more than those failed, for a profile already received to take a new signal
    PRESENT = 0.7      # Share of the looks over CAPTURE that must find a signal (not held stale) before it is identified

class pm: # rpps.analysis.modulation.pm
    BIMODAL = 2.5 # mean |soft symbol| over its scatter for data on the carrier (Es/N0 ~8 dB and up)
    PATTERN = 0.8 # sign agreement at some lag up to 64 symbols over this: a pattern of tones, not data
    MIN_SHARE = 0.05 # A carrier line holding less of the power than this is a pilot or a leak, not a PM carrier

class capture: # rpps.analysis.spectrum.boxes.capture
    SAMPLES = 1 << 19 # A survey's read (unless given): 2**17 misses more, and splits fewer of the
                      # boxes that held two; this costs about 25 ms more at 100 MS/s
    FRAMES = 32       # ... cut into frames of SAMPLES/FRAMES (unless nfft is given): 16 splits more of those boxes, but a
                      # frame of 4 ms (2**19 at 8 MS/s) dilutes a BLE advertisement under the burst detector
    THREADS = 4 # Signals' symbol rates estimated at once (fewer on a machine with fewer cores): more gains nothing
    ONE_PASS = 3.0 # A box's channel this many times its width or more: its rate is searched under Fs/2.5 alone (no
                   # rate a box holds lies over it)

class run: # rpps.analysis.identify.capture._run
    SHARE = (0.35, 0.40, 0.25) # A signal's work: reading, building its profile, the retries after (progress and time left)
    # What a process that identifies takes, so no more are started than memory holds (measured: 0.5 to 0.9 GB for 4 to
    # 10 million samples):
    PROCESS_BYTES = 2**28 # ... of its own
    SAMPLE_BYTES = 100    # ... a sample it reads

class framed: # rpps.analysis.identify.capture._framed
    EDGE = 0.002 # The width of a candidate channel's skirt, x its bandwidth (`shipped`)
    VERIFIED = 2 # Frames a step's check must pass (and pass a tenth of the time or more) for the step to count as verified
    NEAR_TRIES = 8 # Profiles holding more than the code found that are run to be proved (identify.near), those adding least first
    REFUTED = 3 # Frames a step's check must fail, passing under a tenth as often, for the step to count against the profile
    SYNCS = 4     # Frames a profile's sync word must be found for, none of its checks saying either way, to be guessed
    SYNC_BITS = 32 # A shorter sync word is found in noise too often to say anything
    BUILT = 128 # Profiles identify keeps built from one search to the next (the last used), while their definitions are unchanged
    WIDER = 2.0 # On a box a linear chain holds cleanly, no profile whose channel is more than this x the box is tried

class measures: # rpps.analysis.identify.capture._measures
    RATE_WIDTH = 0.85 # A signal narrower than this times its symbol rate wasn't timed at its rate
    STRONG = 0.1      # A code re-encoding under this times a wrong code's mismatch confirms the rate it was found at
    ESN0_GAP = 1.5 # dB: a linear carrier, locked, measures the Es/N0 its band's SNR gives to within about 1 dB (carriers on air
                   # that decode cleanly come in 0.5-1 dB under; this leaves the band estimate a little room). Further under it,
                   # the symbols don't sit on this constellation: not linear, a wrong rate, or carriers on top of each other
    NEAR = 2**20 # Channel samples kept for rpps.analysis.spectrum.waveform
    PM_OFFSET = 0.25 # A residual carrier this far (of the signal's width) from its centre isn't one: PM is symmetric about it
    CARRIER_SHARE = 0.01 # Power share of the strongest spectral bin (of 8192) worth a residual-carrier analysis
    SYMS = 2**18 # Tracked symbols kept for rpps.analysis.framing.frames

class repeat: # rpps.analysis.framing.repeat
    AGREE = 0.5 # |sum y[n] y*[n+P]| / sum |y|^2 above this: the symbols repeat with period P

class replica: # rpps.analysis.framing.replica
    MAX_DEGREE = 8 # The longest filter (taps before the bit itself) a copy is tried through
    MIN_CHECKS = 24 # Equations a start must keep beyond the unknown taps: a relation over fewer proves nothing (2^-24 a start)

class result: # rpps.analysis.identify.capture._result
    CHANNEL = 1.3 # The channel `demod` gives a profile of open rate, x the signal's width (its pulse skirts reach past it)
    MIN_PAYLOAD = 64 # Payload symbols (frames together) under which a frame's content is not looked into

class cyclic: # rpps.analysis.spectrum.cyclic
    HARMONICS = 12 # The highest harmonic of a rate a line is taken to be (lines weaken; any R has a high one near any f)
    CONSTANT_ENVELOPE = 1.2 # E|x|^4/(E|x|^2)^2 under this: FM, FSK, MSK, CPM (filtered PSK is 1.3 and more)
    REACH = 8

class spectrogram: # rpps.analysis.spectrum.boxes.frames.spectrogram
    FFT_BINS = 1 << 16 # Bins transformed at once: more and the temporaries leave the cache (2x the time at 2**24)

class read: # rpps.analysis.spectrum.boxes.read
    TRACK_DB = 0.5 # a region's level moving more than this since it was read: read again
    STEP_K = 3.0       # the line's step [noise deviations of the spectrum read: finer breaks sides on the noise,
                       # coarser misses weak signals]
    STEP_DB = 1.0      # and at least [dB]
    HOLD = 0.05        # a run's sides hold when they move under this of its width (2 points at least) in a step
    FILL = 0.75        # a thing whose sides what comes up out of it fills this much of is only them
    LINE_BINS = 4
    LINE_HELD = 0.98   # of a narrow box's power in LINE_BINS adjacent bins: a line (a tone holds 0.999 and more)
    MIN_SNR = 3.0      # [dB]

class scf: # rpps.analysis.spectrum.scf
    TAIL = 1.15

class waveform: # rpps.analysis.spectrum.waveform
    COMB = 0.3 # The correlation at twice the lag, over the peak's, of a comb
