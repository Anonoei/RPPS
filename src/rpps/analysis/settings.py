"""Tuning values of rpps.analysis, one class a module: change them here, or while running

    rp.analysis.settings.linear.EXTRA

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class product: # rpps.analysis.code.block.product
    HOLD = 0.9 # Share of an axis's words that must check
    NOISY = 0.7 # The share where nothing holds at HOLD: a bit error in 300 spoils a sixth of 64-bit words
    MAX_AXIS = 256 # Longest row tried
    MAX_PARITY = 16 # Longest axis taken for a single parity bit
    MAX_BLOCKS = 16 # Most blocks a frame
    SHIFT = 2 # Bits the code may start off the payloads' start, and fill them short or over
    LINES = 2048 # Words of an axis tested
    BLOCKS = 64 # Blocks looked at
    MAX_GAP = 512 # Most bits of a repeated frame that are not its code (the unique word)
    IDLE = 0.995 # Share of decoded bits that are one value when they are idle data, a scrambler taken off

class linear: # rpps.analysis.code.block.linear
    SYSTEMATIC_N = 256 # A known block length from which a code the rank search did not solve is tried as a systematic one
    EXTRA = 48 # Rows beyond the row length
    LOW_RATE = 4 # Codes of rate under 1/LOW_RATE get the looser fill tests
    CHECKS_Z = 8.0 # A blind block code's checks: how far from chance they must hold over the stream's words
    THREADS = 4  # Ranks worked out at once (the lengths and offsets tried); 1: in turn
    IDLE_DEGREE = 64 # A blind code gives way to a recurrence shorter than this in the differentially decoded bits

class scrambler: # rpps.analysis.sequence.scrambler
    RESTARTS = 24 # known_search: places a sequence may start again, of those that fit best, its seed is tried at

class rs: # rpps.analysis.code.block.rs
    COMMON = (255, 204, 208, 207, 219, 225, 146, 126, 194, 160, 120) # DVB, ATSC, IESS-308/309/310, DSS, CCSDS (255), ...

class checks: # rpps.analysis.code.conv.checks
    KEEP = 4      # Annihilators used a code: the lightest (a check of weight w holds with a bias (1 - 2p)^w)
    PERIODS = 3   # Windows tried past the shortest that has a check: a longer one can have lighter checks
    BASIS = 10    # Basis vectors combined (every subset of them) for lighter checks

class slicer: # rpps.analysis.modulation.slicer
    BINS = 256 # Levels the threshold is searched among
    SYMBOLS = 400 # Bits the eye is measured over, from the start
    PHASES = 64 # Instants of a bit the eye is searched at
    FLAT = 0.02 # An eye whose openings differ by less than this share of the best has no shape to find its middle by
    CROSSINGS = 8 # `edges`: fewer crossings of the threshold say nothing
    AGREE = 0.5 # and crossings that agree on a phase less than this much are not an edge
    SHARP = 0.8 # crossings that agree this much place the bit by themselves, over all the signal
    OPEN = 0.8 # How far up from the least to the best opening still counts as the eye's open part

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
    MULTIPLE = 0.5 # bits.frame_length: a multiple of a shorter length this much as strong is dropped
    PLAIN_TOP = 8 # Lags `comb_lags` also takes by their own correlation alone
    FOLD_WIDTHS = (32, 64, 128, 256) # `fold`'s box widths: a short word stands out at the narrow, a long one at the wide
    WORD_OVER = 0.15 # `find`: where the other positions are coherent too, a word is one only when this much more coherent than they are
    FOLD_OVER = 2.0 # `find` takes `fold`'s word over the per-position run's where its length x coherence over the floor is this much more

class marked: # rpps.analysis.framing.marked
    MAX_ERRORS = 2 # Bit errors a marker may have and still be one
    SHORT_CHANCE = 1e-3 # A marker seen twice says frames may be cut short only where two hits by chance are rarer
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
    SCRAMBLER_GAIN = 20 # `bits`: a blind block code gives way to a feedthrough scrambler whose output is this many times more
                        # structured than the bits (measured: 75 to 1700 where the "code" was the scrambler's taps, 6 on Golay)
    CONV_SYMBOLS = 2**15 # Symbols the convolutional and block scans look at (the inner layers use all there are)

class burst: # rpps.analysis.burst.find, .group, .trial
    FRAME = 25e-6      # find: frames about this long [s] (a power of two samples): shorter than the shortest burst wanted
    MIN_NFFT = 32      # ... at least this many samples (bins no wider than Fs/32)
    MAX_NFFT = 4096    # ... at most
    MAX_LONG_NFFT = 2**20  # ... at most, for a frame chosen for a narrow signal (frame_for)
    BINS = 3           # find: bins a cell's power is averaged over before it is tested
    PFA = 1e-9         # find: false alarms a cell, for a burst's strongest cell (at 20 MS/s about one false burst in 50 s)
    PFA_LO = 1e-2      # ... for the rest of its cells (the burst's extent)
    SEGMENT = 256      # find: frames whose noise level a bin is taken over at once
    HISTORY = 8        # ... the median of the last this many segments' (a bin a burst fills most of a segment keeps its level)
    QUANTILE = 20      # ... a segment's level: this percentile of the bin's quiet frames (under the low threshold)
    MIN_QUIET = 0.2    # ... a bin with fewer quiet frames than this share keeps the level it had (a long burst in it)
    STUCK = 1.0        # ... for this long at most [s] (then its level moved: a gain step, a carrier that stays on)
    MIN_CELLS = 4      # find: cells (frames x bins) a burst covers at least
    EDGE = 0.04        # find: a burst within this share of Fs of a band edge is the anti-alias filter's (an artifact)
    SPLATTER_FRAMES = 3  # find: a burst this many frames long or less ...
    SPLATTER_DB = 10   # ... that starts or ends within a frame of one this many dB stronger is that one's keying (an artifact)
    CENTRE_BINS = 2    # find: a burst this many bins of the centre
    CENTRE_WIDTH = 2.0 # and no wider than this many bins is the LO's (an artifact): a leak reads 1, FSK of 3 bins up not one
    JOIN = 1e-3        # group: bursts on one frequency less than this apart [s] are one (an OOK packet's pulses)
    WIDTH_TOL = 0.25   # group: bursts of one system are this close in width (a share of it)
    MIN_FRAMES = 3     # group: bursts at least this many frames long (shorter ones are noise pulses and keying)
    MIN_BURSTS = 4     # group: bursts a group has at least
    GRID_TOL = 0.12    # group: a channel this close to the grid (a share of the spacing) is on it
    OVERSAMPLE = 8     # trial: a burst is cut to baseband at this many times its width, at least (a whole decimation)
    TRIAL_BURSTS = 64  # trial: bursts of a group looked at, the strongest, spread over its channels
    HEADS = 16         # trial, profiles="named": linear bursts a header is looked for in, the longest,
    HEAD = 512         # ... each read for this many symbols,
    HEADER = 8         # ... and taken for one from this many shared on.
    REPEATED = 4       # ... Where they share none: the longest this many read whole, for a word repeating inside them
    CONSTANT = 1.1     # trial: a burst's envelope kurtosis, noise taken out, under this is constant (FSK, CPM, chirps;
                       #   RRC 0.35 QPSK is 1.2-1.3)
    OOK = 2.2          # ... over this, with an envelope that falls to the noise within the burst: on-off keying
    CHIRP_SHARE = 0.6  # trial: share of a burst's frequency steps at one slope (wrapping at the band) for a chirp
    OVERLAP = 0.1      # group: share of two channels' bursts that may overlap one on the other and still be one hopper
    LORA_FRAMES = 12   # trial: LoRa frames the profile is run on at most
    LORA_PAD = 24      # ... symbols of noise after a frame (the search reads its longest frame's length)
    LORA_PROBE = 3     # ... the sync word is chosen on this many (each word tried on them), the rest read with it
    TAIL = 0.35        # trial: share of a burst (its end: past the preamble) an FSK burst's rate is measured on
    FRAMES = 3         # learn_plan: a longer frame is looked for up to the capture over this many
    FILL = 0.5         # ... taken when its used slots are filled this share of their turns or more,
    FILL_GAIN = 1.5    # ... and this many times as often as the shortest's,
    FILL_NEAR = 0.9    # ... the shortest of those filled this near the best

class fsk: # rpps.analysis.modulation.fsk
    ENVELOPE = 1.25 # E|x|^4/(E|x|^2)^2 in band over this: not constant envelope (8PSK RRC 0.35 is ~1.3-1.6)
    REPEAT = 0.2 # A tone the same as the one before this much more often than 1/M: sampled at twice the rate
    SPLIT = 2.5 # Width a cluster must shrink by when split for its halves to be two tones
    ISI_GAUSSIAN = 0.06 # Neighbors pulling a symbol this far (tone spacings) off its tone: a pulse longer than a symbol

class signalfile: # rpps.analysis.signalfile (a stream followed)
    OVERLAP = 0.3  # A box is a signal's when the share of their two bands together that both cover is this much
    INSIDE = 0.8   # ... a piece of it when this much of the box is in its band
    STEADY = 0.8   # A piece found in this share of the last LOOKS surveys is a carrier of its own
    LOOKS = 30     # (3 s of them: settings.monitor.PERIOD)
    EXTENT = 0.05  # How far a signal's offset and width move toward each box of it
    TOGETHER = 0.2 # A steady piece is a carrier of its own when its signal was boxed whole in this share of the piece's looks (a tone
                   # on a wide signal is there with it; an FM station's carrier while its audio is quiet is there instead of it),
    ALONE = 150    # ... or when its signal has not been boxed whole for this many surveys (15 s)

class monitor: # rpps.analysis.monitor
    SPECTRUM_EVERY = 0.1  # Seconds of the stream between the spectrum's rows (spectrum.jsonl)
    SPECTRUM_BINS = 1024  # ... a row's bins at most
    SPECTRUM_ROWS = 600   # ... and rows kept (a minute of them)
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
    BURST_SNR = 6.0    # A burst this strong [dB in its band]
    BURST_LEAST = 0.002 # ... and this long [s] is identified from, though its signal is in too few looks to be there
    BURSTS = 32        # A signal's newest stretches on kept, to tell one seen again from a new one
    CLOCK = 5.0        # Seconds of the stream between the "clock" lines of status.jsonl (the page's clock when nothing else changes)
    HOLD = 2.0         # Seconds a signal not found again stays, until its profile says more (HOLD_BY)
    HOLD_BY = {"continuous": 1.0, # ... and after: by the "emission" of its link's access (rp.links). One that is always on is gone when it is off,
               "burst": 4.0,      # one of bursts is quiet between them,
               "either": 5.0}     # and a push-to-talk channel between overs
    FLAP = 15.0        # A signal back within this many seconds of being gone is at the threshold: its hold doubles each time,
    FLAP_HOLD = 30.0   # ... up to this many seconds (not where `hold` is given). Away for longer, it has its usual hold again
    CAPTURE = 1.0      # Seconds of a signal before it is identified, and identified from
    STALE = 10.0       # Seconds a receiver may give nothing good before its signal is identified again (0: never)
    MARGIN = 0.5       # Seconds of samples held past CAPTURE (a file)
    LIVE_MARGIN = 5.0  # ... a radio: what identifying takes
    LEAST = 2**15      # Samples to identify from, at least
    IDENTIFY_SAMPLES = 1 << 24 # ... and to identify or try a demod from, at most, the newest: a long capture of a very wide signal
                       # is hundreds of MB a copy, several held at once, where a fraction of a second of it names it
    AHEAD_BYTES = 1 << 29 # A file's: signals' channels cut before they are asked, held at most (one pass over the stream serves
                          # many; without, a wide capture's monitor spends most of its own time cutting them one by one)
    CHANNEL_CAPTURE = 0.5 # Seconds a profile's fixed channel is tried on (rp.profile.channels: BLE passes 7 checks in 0.25 s)
    CHANNEL_RETRY = 5.0   # Seconds between tries of a fixed channel nothing is received on
    IDENTIFY_BYTES = 3 << 29 # A radio's: what identifying one signal may take (a profile's long code search over a wide band does): a
                       # second at once only where there is room for it
    IDENTIFY_THREADS = 1 # Kernel threads a radio's identify and trial processes each use (RPPS_THREADS set: that): 8 are done
                       # 8% sooner for up to 2.5 times the CPU, which the stream and the receivers then do without
    FILL = 0.05        # The longest gap in the stream held as zeros [s]; at a longer one the samples held before it go
    LEAD = 0.5         # Seconds before a signal was first seen that its receiver starts (the survey sees it a little late)
    KEEP_DB = 3.0      # A signal already seen stays while its band's mean is this far over the floor, boxed or not
    REMEMBER = float("inf") # Seconds one gone, with no answer yet, keeps its id for when it returns (a bursting carrier is one
                       # signal however long it was quiet; the ids are as many as the band has places for)
    TRIES = 3          # Times at most a signal no profile was found for is identified, while it stays
    RETRY = 5.0        # Seconds between them
    RETRY_DB = 6.0     # ... and one that was read and left unnamed only when it is this much stronger than then
    STOP = 0.5         # Seconds a radio's receivers (and an interrupted file's) have to finish when the monitor closes
    NICE = 10          # A radio's identify and trial processes: how far below the stream they run (os.nice)
    PACE = 2.0         # A radio: seconds between checks that the host keeps up
    BEHIND = 5         # Checks in a row with a receiver losing LOSS of the stream before a signal is pruned
    LOSS = 0.1         # ... that much of it: less, and receiving one signal fewer would lose more than it saves
    RESUME = 30.0      # Seconds keeping up before a pruned signal is let back (doubled when that proves too many)
    STEADY = 0.95      # A signal on this share of the time, and found in this share of the looks, is not cut short of its quiet
    TRIM_WINDOW = 2e-4 # A signal's channel is cut short of its quiet: power over windows this long [s],
    TRIM_RISE = 2.0    # ... on where this many times the median window's (the noise: a signal is on less than half),
    TRIM_LEAST = 16    # ... or this many samples if that is more,
    TRIM_MARGIN = 2e-3 # ... with this much [s] of quiet kept each side of a burst, and no more between bursts than two of them
    SIDE_DB = 15.0     # A box this far under a neighbor [dB of SNR] and on just when it is, is a line of its spectrum
    SKIRT = 3.0        # A box holding one on its center and at most this many times as wide is that one's skirt
    CLICK_SPAN = 0.9   # Bursty boxes spanning this much of the sample rate, end to end,
    CLICK_FILL = 0.5   # ... this much of it theirs,
    CLICK_DB = 10.0    # ... each under this [dB, in its band]
    CLICK_ALIKE = 4.0  # ... and as strong as each other to this [dB], on at the same times: a click, not signals
    CLICK_RISE = 0.2   # or: where the whole band stands this much over its floor while a bursty box is on (power, as a share),
    CLICK_OVER = 4.0   # ... a box no more than this [dB] over that rise is part of it
    CENTRED = 0.1      # Of the narrower's width: how far apart two centers are for that
    KEEP_SAMPLES = 1 << 22 # keep: the most of a signal's channel written for it, the newest (32 MB)
    KEEP_SIGNALS = 500 # ... and the signals written for, the first ones (a long run over Wi-Fi makes thousands)
    TRIAL_GOOD = 3     # Messages not failed, more than those failed, for a profile already received to take a new signal
    HOP_GOOD = 1       # ... and for one that changes channel between packets: checks passed, none failed
    PRESENT = 0.7      # Share of the looks over CAPTURE that must find a signal (not held stale) before it is identified

class pm: # rpps.analysis.modulation.pm
    BIMODAL = 2.5 # mean |soft symbol| over its scatter for data on the carrier (Es/N0 ~8 dB and up)
    PATTERN = 0.8 # sign agreement at some lag up to 64 symbols over this: a pattern of tones, not data
    MIN_SHARE = 0.05 # A carrier line holding less of the power than this is a pilot or a leak, not a PM carrier

class capture: # rpps.analysis.survey.capture
    BIN_HZ = 100e6/65536 # A survey's bins [Hz] (1525.88), whatever the rate: the same capture at 25, 50 or 100 MS/s gives the
                         # same boxes. 3 kHz bins find fewer signals
    MIN_BINS = 4096 # ... and at least this many bins across the band: BIN_HZ holds from 6.25 MS/s up; a narrower capture is
                    # read finer (a 12.5 kHz LMR channel in a 96 kHz capture is 8 bins of 1.5 kHz: a line)
    FRAMES = 32 # ... and frames of it read at least (unless samples or nfft is given): a frame is 1/BIN_HZ (0.33 ms),
                # short enough for a BLE advertisement over the burst detector
    SHORT_NFFT = 256 # A capture too short for FRAMES frames keeps this many bins while 4 frames of them fit
    SAMPLES = 1 << 20 # ... and samples at least: 32 frames at 100 MS/s, longer at a lower rate (0.5 s at 2 MS/s), where
                      # reading is cheap and a few bursts between long silences are still caught
    THREADS = 4 # Signals' symbol rates estimated at once (fewer on a machine with fewer cores): more gains nothing
    BAUD_SAMPLES = 1 << 18 # A box's channel samples its rate is estimated on, at most: the rates all of them give, at 2/3
                           # the time (2^17 loses some)
    ONE_PASS = 3.0 # A box's channel this many times its width or more: its rate is searched under Fs/2.5 alone (no
                   # rate a box holds lies over it)

class run: # rpps.analysis.identify.capture._run
    SHARE = (0.35, 0.40, 0.25) # A signal's work: reading, building its profile, the retries after (progress and time left)
    # What a process that identifies takes, so no more are started than memory holds (measured: 0.5 to 0.9 GB for 4 to
    # 10 million samples):
    PROCESS_BYTES = 2**28 # ... of its own
    SAMPLE_BYTES = 100    # ... a sample it reads

class framed: # rpps.analysis.identify.capture._framed
    KEYED_BIN = 1e3    # `_verify.keyed_band`: the spectra's bins [Hz], about,
    KEYED_FRAMES = 8   # ... the fewest frames wholly on, and wholly off,
    KEYED_FLOOR = 10   # ... the percentile of the bins taken for the floor where too few are wholly off,
    KEYED_MOST = 2048  # ... the most read of either,
    KEYED_SMOOTH = 4e3 # ... smoothed over this [Hz],
    KEYED_DB = 2.0     # ... a bin switches with the box when it rises this much [dB] while it is on,
    KEYED_GAP = 1.0    # ... a run this near (x the wider) is the signal's other tone,
    KEYED_WIDER = 1.5  # ... and the box is asked about again when what switches is this many times its width
    EDGE = 0.002 # The width of a candidate channel's skirt, x its bandwidth (`shipped`)
    VERIFIED = 2 # Frames a step's check must pass (and pass a tenth of the time or more) for the step to count as verified
    NEAR_TRIES = 8 # Profiles holding more than the code found that are run to be proved (identify.near), those adding least first
    CHANCE = 0.01 # A step that tries many hypotheses verifies only on passes noise would give less often than this
    REFUTED = 3 # Frames a step's check must fail, passing under a tenth as often, for the step to count against the profile
    SYNCS = 4     # Frames a profile's sync word must be found for, none of its checks saying either way, to be guessed
    SYNC_BITS = 32 # A shorter sync word is found in noise too often to say anything
    BUILT = 128 # Profiles identify keeps built from one search to the next (the last used), while their definitions are unchanged
    REACH = 500e3 # Hz: how far a profile's "reach" param (the carrier offsets it searches) is widened for a profile that found no sync in its channel
    TONE = 0.25 # a band found under this x the box's width, the box within a profile's channel, is a tone of the box's signal
    WIDER = 2.0 # On a box a linear chain holds cleanly, no profile whose channel is more than this x the box is tried

class measures: # rpps.analysis.identify.capture._measures
    SUBSET = 0.85 # Symbols of a reading on as few of its points as a smaller constellation has, at or past this share: that
                  # constellation on a larger grid, not the larger one (8QAM on 16QAM's: 0.95 at 13 dB; 16QAM's own: 0.5)
    SMALLER = {"16qam": "8qam"} # {a constellation read: the one its symbols are read as where they sit on that few points}
    RATE_WIDTH = 0.85 # A signal narrower than this times its symbol rate wasn't timed at its rate
    STRONG = 0.1      # A code re-encoding under this times a wrong code's mismatch confirms the rate it was found at
    ESN0_GAP = 1.5 # dB: a linear carrier, locked, measures the Es/N0 its band's SNR gives to within about 1 dB (carriers on air
                   # that decode cleanly come in 0.5-1 dB under; this leaves the band estimate a little room). Further under it,
                   # the symbols don't sit on this constellation: not linear, a wrong rate, or carriers on top of each other
    NEAR = 2**20 # Channel samples kept for rpps.analysis.spectrum.waveform
    PM_OFFSET = 0.25 # A residual carrier this far (of the signal's width) from its center isn't one: PM is symmetric about it
    CARRIER_SHARE = 0.01 # Power share of the strongest spectral bin (of 8192) worth a residual-carrier analysis
    SYMS = 2**18 # Tracked symbols kept for rpps.analysis.framing.frames

class repeat: # rpps.analysis.framing.repeat
    AGREE = 0.5 # |sum y[n] y*[n+P]| / sum |y|^2 above this: the symbols repeat with period P

class replica: # rpps.analysis.framing.replica
    MAX_DEGREE = 8 # The longest filter (taps before the bit itself) a copy is tried through
    MIN_CHECKS = 24 # Equations a start must keep beyond the unknown taps: a relation over fewer proves nothing (2^-24 a start)

class tone: # rpps.analysis.identify.capture._tone
    SAMPLES = 1 << 17 # Channel samples looked at for a line
    PFA = 1e-9 # Chance of noise (or the signal's own spectrum, taken as noise) showing one that strong
    STRENGTH = 20.0 # A line's power over the floor around it, at least

class broadcast: # rpps.analysis.identify.capture._broadcast
    RATE = 240e3 # Sample rate a box is demodulated at [Hz], or the capture's where that is less
    MIN_RATE = 100e3 # A capture under this rate is not looked at
    SECONDS = 0.25 # Capture looked at, from its start
    WIDEST = 300e3 # Wider boxes are not centers of a station [Hz]
    NFFT = 8192 # Points of the discriminator's spectrum
    PILOT = 19e3 # The stereo pilot [Hz]
    PILOT_HZ = 50.0 # How far off it may read
    GUARDS = ((16e3, 18.5e3), (19.5e3, 22e3)) # What the multiplex leaves empty beside it [Hz]
    PILOT_DB = 20.0 # The pilot over the guard bands, at least (stations: 25-46 dB; other signals: 6 at most)
    WIDTH = 200e3 # A station's width, as a signals file has it [Hz]
    SAME = 25e3 # Centers this near are one station [Hz]
    REACH = 125e3 # A station's half width [Hz]: HD Radio's sidebands start past it

class result: # rpps.analysis.identify.capture._result
    CHANNEL = 1.3 # The channel `demod` gives a profile of open rate, x the signal's width (its pulse skirts reach past it)
    OFFSET = 1e-4 # `symbol_steps` shifts a signal further off than this, x its symbol rate
    SPS = 4 # and decimates down to this many samples a symbol, or the least above it
    OFDM_ROOM = 1.1 # OFDM's FFT is a power of two holding this much more than the occupied width
    OFDM_SIZE = 16 # and this many carriers at least
    OFDM_OFFSET = 0.05 # A center offset under this share of the carrier spacing is left
    RATIO = 1000 # Largest denominator of a resampling
    PASSBAND = 0.9 # A filter that leaves less than this share of the rate has what is outside it left out of searches
    MIN_PAYLOAD = 64 # Payload symbols (frames together) under which a frame's content is not looked into

class segments: # rpps.analysis.framing.segments
    MAX_HEADER = 6 # Most bytes of header before a fragment's data
    MIN_JOINED = 4 # IPv4 packets from several fragments each before it is taken
    SHARE = 0.6    # Share of the joined messages that must be IPv4 packets

class compression: # rpps.analysis.framing.compression
    MAX_HEADER = 4 # Most bytes of link header before the compressed packet, where identify looks for one
    MIN_PACKETS = 4 # Fewest packets rebuilt for a definition to be named
    SHARE = 0.5 # ... and the fewest, of those given

class checksum: # rpps.analysis.framing.checksum
    TAILS = 5 # Tail lengths tried: 0 .. TAILS - 1 bits after the field (a stop pulse)

class messages: # rpps.analysis.framing.messages
    HEADS = 256 # `common_word` looks this far into each frame
    COMMON = 0.8 # for a word this share of them hold
    ASKED = 3 # taken from one of the first few
    WORD = 16 # `cut`: a constant stretch shorter than this is not taken for the word frames start with
    MIN_FRAMES = 4 # A type's fields are mapped from this many frames
    MOST_VALUES = 8 # A type field takes at most this many values
    HEAD = 32 # and starts within this many bits

class systems: # rpps.analysis.identify.capture._systems
    SCORE = 0.5 # A system is listed from this score (rpps.analysis.catalogue.match)
    TOP = 3 # and at most this many

class cyclic: # rpps.analysis.spectrum.cyclic
    HARMONICS = 12 # The highest harmonic of a rate a line is taken to be (lines weaken; any R has a high one near any f)
    CONSTANT_ENVELOPE = 1.2 # E|x|^4/(E|x|^2)^2 under this: FM, FSK, MSK, CPM (filtered PSK is 1.3 and more)
    REACH = 8

class read: # rpps.analysis.survey.read
    TRACK_DB = 0.5 # a region's level moving more than this since it was read: read again
    STEP_K = 3.0       # the line's step [noise deviations of the spectrum read: finer breaks sides on the noise,
                       # coarser misses weak signals]
    STEP_DB = 0.75     # and at least [dB] (higher misses signals, lower adds false boxes)
    HOLD = 0.05        # a run's sides hold when they move under this of its width (2 points at least) in a step
    PROMINENT = 10     # a peak this many steps over where it meets another is a thing though its sides never held (a
                       # rounded hump: 802.11b's sidelobe stands 7 dB over its null)
    FILL = 0.5         # a thing what stands on it fills this much of is only them (carriers side by side, a skirt, a
                       # signal's own hump: 4FSK's fills 0.61 of it). True carriers on a pedestal take 0.0 (median) to
                       # 0.7 (90%) of it
    LINE_BINS = 8      # a line is this wide or less [bins: 12 kHz at capture.BIN_HZ]; a median over twice as many takes
                       # them out of what is read (narrower leaves more fragments)
    LINE_HELD = 0.98   # of a narrow box's power in LINE_BINS adjacent bins: a line (a tone holds 0.999 and more)
    JOIN_TIME = 0.8    # boxes on at the same times (this much of the shorter one's inside the other's) are pieces of one
                       # keyed signal (join.join_keyed),
    JOIN_LONGER = 2.0  # ... the longer on-time at most this x the shorter,
    JOIN_GAP = 1.2     # ... no further apart than this x the widest of them,
    JOIN_FILL = 0.5    # ... covering this much of what they span,
    JOIN_SNR = 6.0     # ... the strongest of them at least this [dB, in its band],
    JOIN_HZ = 150e3    # ... and together no wider than this [Hz]: the tones of a narrow keyed radio, not carriers
    JOIN_TONE_SNR = 12.0 # `join_tones`: tones at most this strong [dB, in its band] (a strong tone shows its skirts: 2-FSK at 20 dB stays two boxes),
    JOIN_TONE_DB = 6.0 # `join_tones`: two tones of one weak FSK signal as strong as each other to this [dB, each in its band],
    JOIN_TONE_NEAR = 2.0 # ... no nearer than this x the widest of them (nearer joins carriers side by side),
    JOIN_TONE_GAP = 30.0 # ... no further apart than this x the widest of them (FM AFSK 1200 at 8 dB: its tones 26 widths apart),
    JOIN_TONE_K = 4.0  # ... with what lies between them over the floor by this many standard errors of its mean
    HALF_GAP = 0.03    # `join_halves`, a burst cut in two: its pieces this near edge to edge (x the narrower)
    HALF_DB = 3.0      # ... and as strong as each other to this [dB, each in its band]
    BAND = 0.2         # `Finder.band_rise`: the whole band rose where the quietest this much of its bins did
    SIDE_DB = 12.0     # a box this far under a burst beside it [dB, each in its band], on when it is, is its sidelobe,
    SIDE_GAP = 0.2     # ... no further from it, or from its other sidelobes, than this x the burst's width,
    SIDE_WIDE = 1.5    # ... no wider than this x it,
    SIDE_LONGER = 3.0  # ... and on only while it is, as timed this much longer than it at most (weak ones are timed coarsely)
    MIN_SNR = -3.0     # [dB, in its band] the detector passed it at its width: under this is no signal anyway (3 dB dropped
                       # 49 right boxes 1-3 dB over the floor, 1 MHz wide, for no fewer false ones)
    # One spread signal (DSSS: 802.11b, 802.15.4) reads as things side by side split at its spectrum's nulls; it is a
    # palindrome whose outer pieces are lopsided (a long slope outside, a sharp null inside), where carriers side by side
    # have steep sides alike (a roll-off's). A piece's side: its width from a third of its fall to all of it, the fall
    # this many dB or what it has (to its null or the floor)
    EDGE_DB = 9.0
    LOPSIDED = 1.5     # an outer piece's steep side's slope over its long one's (802.11b 2.9 to 4.6, 802.15.4 8 to 20; a
                       # carrier's 1 to 2)
    LONG = 0.33        # and its long side this much of its width or more, and no more than all of it (802.11b's
                       # sidelobes 0.57, 802.15.4's outer lobes 0.4; carriers in a row 0.05 to 0.2 of theirs)
    MIRROR = 2.0       # a piece's sides' slopes and its width alike to its mirror's to this ratio
    REPEAT_SCALE = 0.5 # a bursty region's odd and even bursts differ by their variance [times that of noise] x this:
    # 0 the same packet each time (the step of one burst's frames), 1 or more different data (of all frames), between
    REPEAT_VARY = 40.0 # ... over this the content itself changes (the step of one burst's frames again)
    REPEAT_BURSTS = 16 # ... and over this many bursts too
    REPEAT_FRAMES = 32 # ... as under this many on-frames (too few to compare)
    MIRROR_DB = 9.0    # ... and its top to its mirror's to this [dB]
    CUT_K = 8.0        # a thing is cut at a valley of its line (CUT_NEAR_HZ and CUT_FAR_HZ) that this many noise deviations
                       # of the smoothed spectrum deep or more (carriers side by side with a notch between; lower cuts
                       # more true carriers apart, and adds false boxes)
    CUT_NEAR_HZ = (3e3, 6e3, 12e3, 24e3) # the scales a thing's line is read at: its core is the mean of the spectrum eroded over
                       # this half-width and over CUT_FAR times it (a notch between neighbors shows as a valley), the
                       # spectrum smoothed over this and a bin (8 bins and 4 times it: a carrier of 150 kHz; 49 kHz
                       # carriers of a comb need the finer ones)
    CUT_HELD = (5, 0.1) # a thing others stand on is cut (where none stands) when it holds this many or fewer, covering this share
                       # of it or more (a comb flush beside a carrier)
    COARSE = (4, 16)   # a region is read again with the line's smoothing this many times wider (weak wide carriers; the step
                       # follows the noise left), what it finds where no finer reading found a thing added
    BURSTY = 4.0       # a span's frames' band power varies this many times what a continuous signal's does (var / mean^2 over 2 / dof):
                       # timed on the shorter frames (bursts: median 16-50; continuous signals: 0.3)
    BURST_FRAMES = 8   # a Finder's span too weak over all its frames to stand alone is timed as bursts on this many frames or more (the tail of a
                       # burst gone is a box of a few frames, and a new id)
    CUT_FAR = 4        # (the far erosion over this many times the near)
    CLIP = 0.2         # a thing at an end of the spectrum has one side to show: it falls over this much of the thing's
                       # width or more is a hump (a filter's skirt, a band edge's ripple), not a carrier clipped (carriers there
                       # fall less than humps do)

class scf: # rpps.analysis.spectrum.scf
    TAIL = 1.15

class waveform: # rpps.analysis.spectrum.waveform
    COMB = 0.3 # The correlation at twice the lag, over the peak's, of a comb

class trial_steps: # rpps.analysis.burst.trials (Trial.symbol_steps) and keyed
    TRIES = 4 # Groups of bursts (or boxes) keyed signals are read from, at most
    SPS = 8 # Samples a symbol the capture is brought down towards
    OFFSET = 1e-3 # A carrier offset under this share of the symbol rate is left
    FSK_PASS = 0.6 # The low-pass of FSK: its deviation and this many symbol rates
    OOK_PASS = 2.0 # and of on-off keying, in symbol rates
    TRANSITION = 0.4 # its transition, in symbol rates
    CONTINUOUS = 0.9 # A signal on this share of the time is not cut into bursts
    OOK_SMOOTH = 16 # Chips the gate of on-off keyed bursts is smoothed over
    SHORTEST = 0.5 # The bursts taken: from this much of the short ones
    LONGEST = 2.0 # to this much of the longest

class chain: # rpps.analysis.chain
    SPS = 4 # Samples a symbol taken until a search finds a signal's own
    SEARCH_SYMBOLS = 1 << 17 # Symbols of a layer the code search is given
    TURN_BITS = 1 << 18 # Bits searched at each turn of symbols no code was found in
    DEPTH = 8 # Searches `build` makes one after another, at most
    TRIES = 4 # and readings of a layer it tries
    SEARCH = 1 << 20 # Bits of a layer the searches are given
    MARKER = 24 # Bits of a shipped marker, at least, taken to frame bits with no code inside (a shorter one turns up in data)
    RECUT = 16 # Bits of a constant field, at least, offered as where frames start instead
    FRAMES = 2000 # Messages of a layer read for their fields and check
    STRONG = 20.0 # z of a found layer called "strong" (else "weak")
    SHORTEST = 64 # Samples a part of the input holds at least
    RATIO = 1000 # Largest denominator of a resampling
    PASSBAND = 0.9 # A filter that leaves less than this share of the rate has what is outside it left out of searches

class region: # rpps.analysis.survey.region
    RATE = 8.0 # The rate a band taken out is brought to, in its widths (searches read 34 of 40 cuts at 4, 39 at 8)
    RATIO = 1000 # Largest denominator of the resampling
    SPS = 4 # Samples a symbol taken of a band taken out, where the capture's would leave under half that

class figures: # rpps.analysis.figures
    TRACES = 400      # Traces of an eye
    FLOOR = 5         # The percentile of the smoothed power taken for the noise's level
    OVER = 2.5        # Times that level, a sample of a signal's has at least
    SILENT = 1e-6     # Of the high (95th percentile) smoothed power, under which samples are nothing at all
    AT_ONCE = 1 << 18 # Distances worked out at once between symbols and a constellation's points
    SMOOTH = 32       # Samples the power is smoothed over to tell signal from noise
    QUIET = 0.25      # Of an eye's trace, the most that may be under ON
    CONSTANT = 1.15   # E|x|^4/E|x|^2^2 under which an envelope is constant
    PEAK = 3.0        # Standard deviations over the median a peak of an autocorrelation is
    SETTLED = 32      # Lags in a row an autocorrelation is down for, before a peak may be a repeat
    FRAMES = 4096     # Spectra of a persistence plot, at most
    RANGE = 90.0      # dB a persistence plot spans, at most
    LONGEST = 1 << 20 # Samples a spectrum of lines is made of, at most
    NEAR_DC = 0.002   # Of the sample rate, from 0: not looked at for a symbol rate
    LINE_DB = 15.0    # dB over the median level about it a line is
    FLOORS = 128      # Stretches of a spectrum each given its own median level
    SYMBOLS = 600     # OFDM symbols of a resource grid, at most
    JOIN = 0.0005     # Seconds of silence inside one burst, at most
    CHANNEL = 0.5     # Of a burst's width: bursts nearer than this are on one channel
    BINS = 1 << 14    # Steps of time the bursts' repetition is read in
    APART = 0.3       # The correlation a lag is under once it is past the bursts themselves
    REPEATS = 0.35    # and the least a period's is
    NEARLY = 0.85     # A shorter lag this near the best is the period
