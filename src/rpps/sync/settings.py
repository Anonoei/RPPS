"""Tuning values of rpps.sync, one class a module: change them here, or while running

    rp.sync.settings.acquire.FIT_MIN

Each is read where it is used, so a change takes effect at the next call. It holds for this process only: spawned
workers read this file. What never changes (a standard's numbers, a value a C++ kernel holds) stays beside its code.
"""

class cancel: # rpps.sync.cancel
    WIN = 8192 # Samples a window: tones are told apart, and followed, at about Fs/WIN
    COUNT = 4 # Tones taken off a window, at most
    STRENGTH = 20.0 # A line's power over the floor around it, at least (13 dB)
    PFA = 1e-6 # and its chance of being noise's

class spread: # rpps.sync.spread
    WINDOW = 64 # Symbols a window's offset is estimated over
    GATE = 2.0  # The best offset's despread energy over the median offset's, to count (noise alone: about 1.3 over 64 symbols)
    SELF = 0.6 # A code whose own best offset is under GATE over its median (few offsets, shifted copies of itself) gates at this
               # fraction of the way from 1 to what it shows on random symbols with no noise
    STAND = 1.3 # `lock`: the word's power at the offset it is read at, over the median offset's, at least (a code's shifted copies read about 2 over it; the word's symbols matching is the proof)
    HOLD = 1.15 # What it must beat the offset in use by, to move (802.15.4's codes are shifts of each other: 1.28 at 2 off)
    LAGS = 2**13 # Chip offsets correlated in one matrix product: bounded memory

class staggered: # rpps.sync.phase.StaggeredCarrier
    PERIODIC = 0.8 # A window's correlation with the one before (1: the same), at least, to take the drift between them (data symbols reach 0.5)
    GATE = 0.6 # A window's correlation with the preamble (1: clean), at least, to say which rail is which

class staggered_word: # rpps.sync.phase.StaggeredWordCarrier
    WINDOW = 32 # Symbols a phase estimate spans: it follows a frequency error to 1/8 of one over it
    ACQUIRE = 8192 # Symbols the frequency is found on
    PHASE = 0.25 # Of a window's phase error taken off the track
    RATE = 0.02 # Of it taken into the track's drift a window
    GATE = 0.75 # The word's correlation on both rails (1: clean), at least, to set the turn
    HOLD = 65536 # Symbols waited for a first word

class acquire: # rpps.sync.acquire
    FIT_MIN = 12.5     # dB: the fit's winner reading over this is scored by the fit, else by M2M4 (measured: 12 dips at
                       # 8 dB, where the leaning fit over-reads, 14 at 14-16 dB, where M2M4 fades)
    NULL_MARGIN = 10.0 # nats: what the leader must beat Gaussian noise by for min_evidence (noise alone: 1 block in 60)
    LADDER = (2, 4, 8, 12, 16) # The powers stepped through: a PSK's point count, an APSK's outer ring's
    LINE_PFA = 1e-4 # The chance noise gives a line that counts (rpps.math.spectral.lines)
    SEEN = 0.1 # |E s^M| a constellation needs to make the line at M
    SURE = 0.8 # |E s^M| that would have shown at a lower power (32QAM's 0.73 at 8 falls short of a line at times)
    HELD = 0.5 # What a line holds of unit symbols' power M to count: less may be a part of them (a BPSK preamble)
    LINE_MIN = 256 # Symbols under which no line is looked for
    BETAS = (0.2, 0.25, 0.35) # The roll-offs tried when the spectrum gives none, and beside its own on a short input
    ROLLOFF_SYMBOLS = 8192 # Symbols from which the spectrum's roll-off is trusted alone: at 2048 it reads 0.35 as 0.54 (median)
    ONSET_BLOCK = 256 # Samples a block of `onset`'s power profile
    ONSET_LEVEL = 0.25 # A block under this share of the median block's power is before the signal comes on

class acquire_fec: # rpps.sync.acquire_fec
    WINDOW = 2**16 # Symbols its first window holds (past `skip`) when the profiles say nothing, or FROM_CONFIGS is off: as
                   # analysis.settings.streams.MIN_SYMBOLS, which the blind tools wait for
    FROM_CONFIGS = True # The first window is what the usable profiles ask, no cap (`identify.window_symbols`): never under WINDOW
                        # unless every one asks for less (then a half of it, down to analysis.settings.streams.FLOOR_SYMBOLS); False: always WINDOW
    REDECIDED = 0.01 # A rate this far (a fraction) from the one the held symbols were taken at is another lock

class equalize: # rpps.sync.equalize
    PHASE_LINE = 3.0 # BlockLS blind: the M-th power's mean this many of its standard errors, or the phase is not read
    LOADING = 0.01 # BlockLS fractionally spaced: added to the normal equations' diagonal, of its mean

class follow: # rpps.sync.follow
    PULL_IN = 30 # Windows whose period-to-period turns give the frequency before it is measured from window to window
    PILOT_PIECE = 1 << 22 # Samples a transmitted pilot is added to at a time (its chip indices held for a piece only)

class solve: # rpps.sync.solve
    JOINT_BITS = 128 # the longest word solve_word solves an error count and a run together for (the work grows as bits^3)

class frame: # rpps.sync.frame
    GPU_MIN = 32768 # Positions searched from which "gpu" correlates on the GPU, where the host would go through the FFT (a
                    # preamble the host correlates directly stays there: no size pays on both discrete and integrated GPUs)
    NATIVE_CORRELATION = 256 # Longest preamble (symbols) correlated directly in C++; longer ones go through the FFT
    LONG_WORD = 64 # Delimiter: a longer word is matched by FFT correlation rather than window by window
    DUST = 1e-6 # FrameSync: a preamble-long stretch with less than this share of the loudest one's energy (60 dB down) holds
                # no frame: what an FFT filter's rounding leaves in a squelch's zeros matches, scale-free, as well as a signal

class plan: # rpps.sync.plan
    BANK = 40        # Carriers from which they are read from one filter bank; fewer: each is channelized on its own (which
                     # spreads over the cores, where the bank runs on one: under this it is slower on busy carriers)
    CHANNELS = 4096  # The bank's channels, at most
    OVERSAMPLE = 1.5 # A carrier's samples out of the bank, times its width, at least (its own channelizer follows)
    MARGIN = 1       # Prototype lengths of cells on each side of a burst it is made with

class preamble: # rpps.sync.time.preamble
    GATE = 0.8 # the correlation coefficient of the word and the samples a find needs
    CAPTURE = 1.4 # within a find's `hold`, another takes the grid only with this many times its correlation (3 dB)
    PLATEAU = 0.995 # offsets within a symbol reaching this share of a find's correlation: it is placed at their middle
    FADE = 0.25 # pulse position pairs: a pair summing under this share of a pulse (as the word had them) ends the frame
    SPILL = 0.1 # pairs are sequence detected when the fitted pulse's larger neighbor passes this share of its middle
    SPILL_NOISE = 1.0 # plus this many times the fit's residual (a noisy fit shows spill that is not there)
    TOUCH = 0.25 # a find starting before the frame before is silent: its weakest pulse at least this share of that one's
    AROUND = 64 # Symbols of a stretch whose quiet level is taken (PreambleTiming `above`)
    BEHIND = 16 # Stretches before a find's own that its quiet level is the least of
    QUIET = 0.3 # A stretch's quiet level: the sample this share of them are under


class matrack: # rpps.sync.time.matrack
    PHASES = 128      # Rows of the matched filter's matrix: instants are taken to this part of a sample
    MEASURE = 1024    # Symbols of a window the timing is measured on, about (a window has 2048 or more; 512 loses 0.5 dB)
    HALVES = 0.5      # The first window's halves give the clock's starting rate when the weaker one's energy swings this
                      # share of the stronger's, at least
    CLEARER = 2.0     # The loop is started again when a group's timing line is this much stronger than what it started
                      # from, two groups in a row
    GPU_MIN = 49152 # Samples held in a call from which "gpu" filters and reads on the GPU (break-even 32k on 5 AMD GPUs)

class squelch: # rpps.sync.squelch
    CUTOFF = 1.5 # NoiseSquelch: symbol rates above which the level is measured (4-FSK at roll-off 0.2, 8 symbols: at a
                 # 12 dB in-band SNR it stays under -5.7 dB, so under the 0 dB it closes at; discriminator noise is 5 to 8 dB
                 # and under -6 dB, where it opens, at most once in 2500 spans)
    SPAN = 8 # NoiseSquelch: symbols the level is averaged over
    TAPS = 121 # NoiseSquelch: the highpass's length
    CLICK = 3.5 # NoiseSquelch: a sample at or over this many deviations is a click, silenced (a carrier coming up or dropping
                # gets past the level, and outweighs a window of signal in a timing estimate),
    EDGE = 0.65  # where under this share of the symbols to one side of it are a signal's: by the carrier's edges. Silenced
                # everywhere, it costs a 4FSK receiver up to 4 dB

class om: # rpps.sync.time.om
    HALVES = 0.5 # The first window's halves give the clock's starting rate when the weaker line is this share of the stronger;
                 # a window is whole (the signal in both halves) when its line's or its energy's halves are this close
    GPU_MIN = 1 << 19 # Samples held in a call from which "gpu" sums and reads on the GPU (break-even 230k to 500k on 5 AMD GPUs)
    CODE_BLOCK = 32 # `code`: code symbols judged together
    CODE_LINE = 0.2 # `code`: a block's line over its despread power from which the code spreads it (802.11's Barker word:
                    # 0.27 at 0 dB a chip, 0.9 clean, about 0.8 on air; CCK and noise under 0.1)

class pattern_search: # rpps.sync.pattern_search
    ENERGY = 0.98     # Of a waveform's energy, the band it is correlated over
    PADDING = 32      # Samples either side of a cut moved by a fraction of a sample
    CHUNK = 1 << 21   # Transform points at a time
    LOCAL = 4         # A frequency's own noise level counts up to this many times the level of all frequencies
    REACH = 5         # Samples either side a wide pattern's peak is looked for along a delay-frequency ridge
    MEDIAN = 256      # Delays a level's median is taken over, at most (evenly spaced among them)
    ROWS = 64         # Frequencies at a time that the segments' correlations are added up over (their temporaries stay small)
    GRID = 1 << 26    # Correlation values (4 bytes) held at once: a bigger grid is searched a block of frequencies at a time

class beacon: # rpps.sync.beacon
    GEOMETRIES = 16 # Definitions at a sample rate kept (their maps and tables)
    PEAKS = 3 # Primary peaks of one hypothesis taken from a folded correlation
    FOLD_MIN = 8.0 # Peak over the median of the fold for a primary candidate (chance is 3-5)
    SMOOTH = 9 # Bins the channel is smoothed over when a cell's signals are taken out (what other cells put there stays)
    CANDIDATES = 16 # Primary peaks tried for a cell
    SECONDARY_MIN = 0.45 # The secondary correlation of a cell (noise, and a primary peak at a wrong offset: about 0.3)
    SECONDARY_SURE = 0.7 # One no other candidate needs trying against
    SAME_CARRIER = 5e3 # [Hz] cells sharing a carrier differ by less (base stations are within 0.05 ppm; Doppler)
    TRACK_FALL = 0.5 # A tracked period whose primary correlation is under this share of the cell's usual is a missed one
    TRACK_MEAN = 32  # Periods the usual is averaged over

class cpm: # rpps.sync.cpm
    GATE = 2.0 # A window counts when its lines' power is this over the same a quarter symbol rate off them (noise alone:
               # 0.7 median, 1.6 the most of 1500 windows of 512 symbols; SOQPSK at 0 dB a sample, 8 a symbol: 2.4 the least)

class decided: # rpps.sync.phase.decided
    CHUNK = 1 << 16 # Symbols decided at a time (the distance matrix is symbols x points)

class pilots: # rpps.sync.pilots
    SHARED = 32 # Estimator settings whose solved filters are shared, at most (then they start over)

class quality: # rpps.sync.quality
    FLAT = 0.9 # blind: noise eigenvalues flatter than this (geometric / arithmetic mean) are white noise

class rate: # rpps.sync.rate
    CLEAR_LINE = 5.0 # A symbol-rate line this many times its floor is not noise (noise peaks reach 3-4)
    ROLLOFF_MARGIN = 0.01 # A measured roll-off this far under a standard one still counts as it (`standard_rolloff`)
    ROLLOFFS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.5) # The roll-offs standards use (DVB-S2X's smallest three, DVB-S2's, 0.25, and 0.3 and 0.5 of the older links)

class rolloff: # rpps.sync.rolloff
    FIT_SYMBOLS = 2048 # Symbols fitted, at most: with the rate 2e-4 off, 11 of 540 wrong at 5 to 14 dB (4096: 28),
                       # none at 8 to 16 dB with it 1e-4 off
    MIN_SYMBOLS = 256
    BLOCK = 128 # Symbols a complex gain is fitted over: a carrier left a little off moves little in one
    DECIDE = 1024 # Symbols decided on one estimate of the carrier

class spatial: # rpps.sync.spatial
    RANK = 1e-6 # Smallest eigenvalue, of the largest, for ports to count as told apart

class subtract: # rpps.sync.subtract
    PAD = 32          # Zeros around the reference where it is delayed by a fraction of a sample (in the frequency domain)
    ITERATIONS = 8    # Newton steps of delay and frequency
    MIN_OVERLAP = 0.1 # The least part of the reference's energy that lies inside the samples

class mat: # rpps.sync.time.mat
    TAU_CHUNK = 1 << 16 # Symbol instants interpolated at a time by best_tau

class word: # rpps.sync.time.word
    SUB = 16    # Periods folded together while acquiring
    FOUND = 8.0 # The acquisition's peak over the spread of all its hypotheses' values, at least (noise alone reaches 5)
    SHOWN = 3.0 # and each group's value there over its own spread, in all but an eighth of the groups
    TAPS = 8    # The interpolator's (rpps.math.interp.fractional)
