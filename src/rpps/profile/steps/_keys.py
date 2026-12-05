"""What every shipped step kind and sync method takes (`declare`): each key's type, whether a step needs it, and what it
is. Defaults are the operators' own (a null, or a key left out). `python -m rpps steps <category> <kind>` prints them"""
from ...link import delimited, packets, reassemble
from ._core import declare, MERGED, METHODS

# Keys many kinds share
ARGS = "dict the definition's params"
NAME = "str the name its estimates are published under (stream.est)"
SPS = "float samples a symbol (the profile's `sps` by default)"
MAP = {"map": "str|dict! the resource map (config/ofdm, or inline)", "args": ARGS}
LAYOUT = {"layout": "str|dict! the known symbols (config/layout, or inline)", "args": "dict the layout's params"}
WINDOW = {"window": "float seconds an estimate spans", "min_symbols": "int the fewest symbols a window holds"}
BW = "float the tracker's bandwidth, of the window rate"
GATE = "float how clear an estimate must be to move the track"
BURST_TX = {"Fs": "float transmit: the output sample rate", "gap_s": "float transmit: seconds between bursts",
            "ramp_s": "float transmit: power ramp, seconds"}

def step(category, **kinds):
    for kind, keys in kinds.items():
        declare(category, kind, keys)

def method(kind, **methods):
    for name, keys in methods.items():
        declare("sync", kind, keys, name)

# ---- signal

_FIR = {"cutoff": "float|list! the cutoff [Hz], [low, high] for a band", "taps": "int the filter's length",
        "window": "str|dict the window `taps` are designed with", "transition": "float transition width [Hz] (with atten_db)",
        "atten_db": "float stopband attenuation [dB] (with transition)", "normalize": "str \"dc\": unit gain at 0 Hz",
        "gain": "float gain"}
CLASS = {"class": "str! the class by module path", "args": "dict its arguments"}

step("signal",
     filter={"name": "str! the filter definition (\"fir/...\", \"iir/...\")"},
     lowpass=_FIR, highpass=_FIR, bandpass=_FIR, bandstop=_FIR,
     decimate={"ratio": "int! keep one sample in this many", "offset": "int the first kept"},
     resample={"up": "int! interpolation", "down": "int! decimation", "taps": "int|list the polyphase filter"},
     channelize={"freq": "float the channel's centre [Hz]", "width": "float! its width [Hz]",
                 "oversample": "float output rate, in widths"},
     shift={"freq": "float frequency shift [Hz] (or cycles)", "cycles": "float turns a sample (or freq)"},
     conjugate={}, dc_block={"r": "float the pole's radius"}, deemphasis={"tau": "float time constant [s]"},
     **{"class": CLASS})

# ---- wave

step("wave",
     shape={"pulse": "str! the pulse definition (config/pulse)", "sps": SPS},
     stagger={"delay": "float Q's delay in symbols"},
     fm={"h": "float modulation index (FSK; or deviation)", "sps": SPS, "step": "float the levels' spacing",
         "deviation": "float analog FM's deviation [Hz]"},
     am={"alpha": "float the carrier mean's tracking rate (null keeps the mean)"},
     ssb={"bw": "float audio bandwidth [Hz]", "sideband": "str{usb,lsb} which", "taps": "int the filter's length"},
     ofdm={"map": "str|dict a resource map's time structure", "args": ARGS, "n_fft": "int FFT size (without a map)",
           "n_cp": "int cyclic prefix", "cps": "list prefix of each symbol of a slot", "frame": "int|list symbols a frame",
           "back": "int samples the window starts into the prefix",
           "carrier": "float [Hz] the carrier phase each symbol is turned by, from the start of each carrier_period (0: none)",
           "carrier_period": "int samples a carrier phase is counted in (a subframe)"},
     cpm={"name": "str! the modulation (config/cpm)", "sps": SPS, "reduce": "any the receiver's reduced pulse",
          **WINDOW, "max_symbols": "int the most symbols a window holds", "tail": "int symbols held for the decision",
          "phase": "bool track the carrier phase", "offset": "float the symbol offset", "bw": BW,
          "fmax": "float the largest frequency offset, of the symbol rate", "gate": GATE,
          "relock": "int windows off before it acquires again", "maxlog": "bool max-log soft output"},
     vsb={"rolloff": "float the Nyquist roll-off", "pilot": "float the pilot's level", "sps": SPS},
     **{"class": {**CLASS, "tx_class": "str the transmit class", "tx_args": "dict its arguments (default: args)"}})

# ---- symbol

step("symbol",
     constellation={"name": "str the definition (or shape)", "shape": "str a generated shape (\"16QAM\")",
                    "mapping": "any which bit map: an index or a word of its comment", "params": ARGS},
     interleave={"name": "str! the interleaver", "args": ARGS},
     take={"every": "int! out of every this many units", "first": "int from this one", "count": "int this many",
           "unit": "int symbols a unit"},
     qdelay={"length": "int! symbols a block", "delay": "int Q's cyclic delay"},
     multilevel={"name": "str! the multilevel definition", "args": ARGS},
     differential={"lag": "int symbols apart", "on": "bool off: passes through"},
     spread={"sequence": "str! the chip sequence", "args": ARGS},
     keying={"name": "str! the waveform set", "args": ARGS, "phase": "any a constellation the sign is keyed with",
             "coherent": "bool coherent detection", "noise": "float|str noise variance for soft output, or \"estimate\"",
             "pair": "bool symbols are chip pairs", "method": "str the detector"},
     carriers=MAP,
     header={"name": "str! the physical header", "read": "bool false: only taken off"},
     pilots={**LAYOUT, "data": "int data symbols a frame", "pilots": "any whether the pilots are sent",
             "repeat": "bool the layout repeats"},
     puncture={"every": "int! out of every this many symbols", "at": "list! these are dropped",
               "value": "float|list the symbol sent there"},
     marker={"sequence": "str symbols before each frame", "zc": "dict a Zadoff-Chu word: length, root, shift",
             "length": "int symbols a frame"},
     scramble={"sequence": "str the scrambling sequence (or phases)", "phases": "list the turns, written out", "args": ARGS,
               "offsets": "list where the sequence is read", "step": "float degrees a step", "length": "int symbols a frame",
               "layout": "str|dict known symbols turned apart", "known_step": "float their degrees a step",
               "data": "int data symbols a frame"},
     spacetime={"name": "str! the space-time code", "step": "int symbols apart"},
     layers={"name": "str the layer mapping", "args": ARGS},
     spatial_demap={"constellation": "dict! {\"name\" or \"shape\"}", "layers": "int spatial layers",
                    "noise": "float noise variance"},
     port_carriers={**MAP, "ports": "int transmit ports"},
     **{"class": CLASS})

# ---- code

_CODE = {"name": "str! the definition (null: a header names it)", "args": ARGS}
step("code",
     block=_CODE, conv=_CODE, interleave=_CODE,
     **{"try": {"frame": "int! items of a frame", "steps": "list! the chain each hypothesis reads a frame by ({\"hyp\": name} and "
                         "{\"hcalc\": expression} stand for its values)",
                "each": "dict {name: [values]}: every combination is a hypothesis",
                "hypotheses": "list hypotheses, as dicts (\"slice\": [a, b] reads items a to b of the frame)",
                "all": "bool every hypothesis that passes gives its frame, not the first alone",
                "accept": "str{checked,unfailed} a hypothesis passes by its chain's check (default) or by no frame of it being failed",
                "span": "bool what it publishes holds for the frame it was read from only (then the controls' defaults)",
                "params": "list names of live parameters controls give: a hypothesis's \"when\" and \"hcalc\" read them"}},
     scramble={"name": "str! the scrambler", "args": ARGS, "seed_component": "int which sequence `seed` seeds",
               "recover": "any recover the seed from known bits", "length": "int bits a frame",
               "offset": "int the sequence's start", "seed": "any its seed"},
     words={"name": "str! the check words (config/fec/words)"},
     diversity={"unit": "int! bits a unit", "step": "int! units an item moves on", "copies": "list! each copy's offset in units",
                "weight": "any each copy's weight", "fill": "any what fills in", "lead": "int units before the first"},
     take={"every": "int! out of every this many", "count": "int! this many", "first": "int from this one",
           "fill": "str a scrambler filling the rest on transmit"},
     uncoded={},
     line={"name": "str! invert, nrzi, nrzm, manchester, thomas..."},
     marker={"sequence": "str the word (or word, bits)", "word": "int|str the word inline", "bits": "int its length",
             "order": "str{msb,lsb} bit order", "length": "int bits a frame", "restore": "any put back the word not sent"},
     commutator={"name": "str! the trellis code", "ways": "int! encoders taking turns", "period": "int symbols a segment",
                 "advance": "int encoders skipped between segments", "unit": "int symbols a turn", "depth": "int traceback"},
     **{"class": CLASS})

# ---- link

_LINK = {"name": "str! the definition", "args": ARGS}
def _whole(module, keys):
    """A step its operator reads whole: the operator's own keys, which it checks (see the module)"""
    return {k: f"any see rpps.link.{module}" for k in sorted(keys - {"link", "id", "comment"})}

step("link",
     crc={**_LINK, "scramble": "str a scrambler taken off after the check"},
     frame=_LINK, compression=_LINK,
     header={**_LINK, "select": "dict only frames with these field values", "where": "str only frames this holds for",
             "values": "dict constants `where` names", "length": "int a framed header's frame length",
             "publish": "any also publish \"failed\" frames or the \"payload\""},
     encapsulation={"name": "str! the packets' definition (config/encapsulation)", "keep": "dict only the PDUs with these field values"},
     packets=_whole("packets", packets.KEYS), delimited=_whole("delimited", delimited.KEYS),
     reassemble=_whole("reassemble", reassemble.KEYS),
     text={"name": "str! the alphabet (config/alphabet)", "end": "str ends a message", "max": "int the most characters",
           "error": "str shown for an unknown one", "unshift": "any space returns to letters", "lead": "int transmit",
           "tail": "int transmit"},
     **{"class": CLASS})

# ---- sync: kinds with methods

declare("sync", "equalize", {"args": "dict the layout's params"})
for _kind in ("timing", "carrier", "agc", "ofdm"):
    declare("sync", _kind, {})
MERGED.update(METHODS)

method("timing",
       oerder_meyr={"sps": SPS, **WINDOW, "bw": BW, "gate": GATE, "name": NAME, "clock": "float|bool track the clock",
                    "gpu": "bool on the GPU"},
       mat={"sps": SPS, **WINDOW, "bw": BW, "delta": "float the energy search's step", "grid": "int instants a symbol",
            "gate": GATE, "relock": "int windows off before it acquires again", "group": "int windows a batch",
            "gpu": "bool on the GPU", "name": NAME},
       known={"sps": SPS, "anchor": "str the preamble step whose find starts the grid"},
       fixed={"sps": SPS, "offset": "int the first sample taken"},
       word={"word": "any! the periodic word", "period": "int! symbols between", "sps": SPS, "window": "int words a window",
             "acquire": "int words to acquire", "clock": "float the clock's range", "bw": BW, "gate": GATE,
             "relock": "int misses before it acquires again", "name": NAME},
       mm={"alpha": "float loop gain", "interp": "int interpolation", "biphase": "bool Manchester symbols"},
       gardner={"alpha": "float loop gain"},
       tll={"sps": SPS, "bw": "float loop bandwidth, of the symbol rate", "damping": "float damping", "name": NAME,
            "ted": "str{zx,el} the detector"})

method("carrier",
       mpower={"order": "int the power", "offset": "float the constellation's angle in it",
               "constellation": "str the definition `offset` comes from", "shape": "str or a generated shape",
               **WINDOW, "bw": BW, "gate": GATE, "relock": "int windows off before it acquires again", "name": NAME,
               "acquire": "int symbols the acquisition searches", "group": "int windows a batch"},
       dd={"constellation": "str! the points decided on", "window": "int symbols a window", "bw": BW, "name": NAME},
       pilots={**LAYOUT, "data": "int data symbols a frame", "pilots": "any whether the layout's pilots are sent",
               "lead": "float a position before the payload where the phase is 0", "name": NAME, "repeat": "bool the layout repeats",
               "search": "any search for the frame start"},
       ff={"window": "int symbols"},
       costas={"bw": "float loop bandwidth, of the symbol rate", "order": "int 2, 4 or 8"},
       none={})

_PROBES = {"constellation": "str! the data's constellation", "mapping": "any its bit map", **LAYOUT,
           "scramble": "dict what data symbols are turned by", "channel": "int channel taps", "pre": "int of them early",
           "forward": "int forward taps", "data": "int data symbols a frame", "repeat": "bool the layout repeats",
           "alone": "bool each frame on its own", "smooth": "int channel estimates averaged", "noise": "float noise variance",
           "ridge": "float regularization", "name": NAME}
method("equalize",
       ls={"constellation": "str! the points decided on", "taps": "int taps", **WINDOW, "iters": "int passes a window",
           "blend": "float how much of a new window's taps", "gate": GATE, "name": NAME,
           "blind": "bool constant modulus until the eye opens", "blind_iters": "int its passes",
           "scramble": "dict what data symbols are turned by", "layout": "str|dict known symbols to train on",
           "args": "dict the layout's params", "feedback": "int decision feedback taps", "data": "int data symbols a frame",
           "repeat": "bool the layout repeats"},
       dfe=_PROBES,
       mlse={**_PROBES, "maxlog": "bool max-log soft output", "detector": "str{mlse,dfe} the detector"},
       frame={"layout": "str|dict! the frame's known symbols", "levels": "list! the real levels", "taps": "int taps",
              "pre": "int of them early", "blocks": "int frames trained on", "train": "int symbols a pass",
              "iters": "int passes", "forget": "float how fast old frames are forgotten",
              "threshold": "float the frame sync's", "misses": "int before it searches again",
              "ignore": "list positions left out", "data": "int data symbols a frame", "name": NAME},
       lms={"taps": "int taps", "mu": "float step size", "constellation": "str decisions after training",
            "training": "str|list|dict the first outputs"},
       cma={"taps": "int taps", "mu": "float step size"})

_GAIN = {"target": "float the output level", "log": "bool track the gain in dB", "min_gain": "float smallest gain",
         "max_gain": "float largest gain"}
method("agc",
       agc={**_GAIN, "window": "float seconds an estimate spans", "mu": "any refused: the loop's setting"},
       loop={**_GAIN, "mu": "float the loop's rate"},
       peak={"target": "float the output level", "decay": "float how the peak falls"})

method("ofdm",
       cp={"map": "str|dict the resource map (or n_fft, n_cp)", "args": ARGS, "n_fft": "int FFT size", "n_cp": "int prefix",
           **WINDOW, "snr": "float assumed SNR [dB]", "bw": BW, "gate": GATE, "name": NAME},
       pilots={**MAP, "shifts": "int subcarriers searched either way", "window": "int symbols", "gate": GATE, "name": NAME},
       frame={**MAP, "symbol": "int the reference symbol", "shifts": "int subcarriers searched", "gate": GATE,
              "track": "int samples tracked either way", "bw": BW, "misses": "int before it searches again", "name": NAME},
       preamble={**MAP, "shifts": "int subcarriers searched", "gate": GATE, "match": "float the signalling's match",
                 "track": "int samples tracked", "misses": "int before it searches again",
                 "select": "any which signalling is taken", "name": NAME},
       word={**MAP, "words": "any! the words sent, frame by frame", "at": "int symbol", "frame": "int symbols a frame",
             "gate": GATE, "start": "str the word frames start with", "name": NAME, "where": "any the cells",
             "span": "int symbols a word", "values": "any the words' values"})

# ---- sync: kinds of their own whose settings also come from defaults

def merged(**kinds):
    for kind, keys in kinds.items():
        declare("sync", kind, keys)
        MERGED.add(kind)

_WORD = {"sequence": "str the word (config/sequence)", "word": "int|str the word inline", "bits": "int its length",
         "order": "str{msb,lsb} bit order"}
merged(
    frame={"header": "str the physical header whose preamble", "layout": "str|dict or a layout's known symbols",
           "args": "dict the layout's params", "template": "str{preamble,frame} the layout's part",
           "scramble": "dict how the layout's frame is turned", **_WORD, "word": "int|str|list the word inline",
           "sequences": "dict or named alternatives", "zc": "dict or a Zadoff-Chu set: length, roots, shifts",
           "cpm": "str the modulation words are sent with", "sps": SPS, "trim": "int symbols cut off a CPM word",
           "words": "bool publish the header's words", "gpu": "bool on the GPU", "name": NAME,
           "threshold": "float the correlation a frame needs", "max_length": "int the longest frame",
           "before": "int symbols of the frame before the word", "length": "int symbols a frame",
           "segments": "int|str|list parts correlated apart (\"auto\", or where each ends)", "scale": "bool scale the symbols by the word",
           "polarity": "bool match the inverted word too", "cfo": "any take off a frequency offset",
           "classify": "list constellations told apart", "margin": "float how much better the best must be",
           "min_symbols": "int to classify with", "count": "int frames published", "overlap": "bool a word inside a frame starts one",
           "period": "int symbols between words", "slack": "int around the period", "first": "int the first symbol searched",
           "best": "bool the best in each period", "search": "any carrier offsets searched", "confirm": "any frames to confirm"},
    delimit={"header": "str the link header whose preamble word", **_WORD, "errors": "int bit errors allowed",
             "name": NAME, "length": "int bits a frame", "keep": "bool give the word too",
             "polarity": "bool match the inverted word too"},
    align={"period": "int! items between markers", "markers": "any the markers", "pattern": "any or a pattern",
           "unit": "int items a unit", "polarity": "bool find inverted ones too", "name": NAME,
           "start": "str which marker starts", "publish": "any publish the frames", "check": "str|dict a check instead",
           "ok": "float the share that must pass", "acquire": "int periods to lock", "threshold": "float match needed",
           "misses": "int before it searches again", "stride": "int items between tries"},
    puncture={"conv": "str! the punctured code", "window": "int bits a decision", "rotations": "bool try the turns"},
    pilots={**MAP, "span": "list [early, late] channel spread", "snr": "float assumed SNR [dB]",
            "neighbors": "int pilots a cell reads", "name": NAME},
    squelch={"threshold_db": "float opens above", "hysteresis_db": "float closes this far below", "alpha": "float smoothing"},
    quality={"constellation": "str the points (default: the detected)", "bits": "int bits a symbol",
             "rate": "float code rate", "history": "int symbols kept", "minimum": "int needed", "name": NAME},
    inversion={"header": "str a physical header's preamble", "sequence": "str or a complex sequence", "window": "int symbols",
               "threshold": "float match needed", "evidence": "float to decide", "hold": "int symbols held", "name": NAME},
    startstop={"sps": SPS, "data": "int data bits", "parity": "str parity", "stop": "float stop bits", "mark": "float mark level",
               "name": NAME, "lead": "float transmit", "tail": "float transmit"},
    runs={"unit": "list [shortest, longest] dot [s]", "on": "list mark lengths", "off": "list space lengths",
          "smooth": "float smoothing", "window": "float seconds", "gate": GATE, "group": "int runs a step",
          "history": "int runs kept", "name": NAME, "sps": SPS, "ramp": "float transmit ramp"})

# ---- sync: kinds of their own

_PATTERN = {"sequence": "str! the pattern definition", "args": ARGS, "indices": "dict {param: [values]} searched together",
            "freq": "float|list offset, or [low, high] [Hz]", "step": "float frequency step [Hz]", "pfa": "float false alarms",
            "window": "int periods integrated"}
step("sync",
     burst={"factor": "float detection over the floor", "win": "int samples smoothed", "min_s": "float shortest [s]",
            "max_s": "float longest [s]", "percentile": "float the floor's", "history": "int samples kept",
            "settle": "int samples before", "quiet": "float end of a burst", "tail": "int samples after",
            "hop": "list transmit: carrier offsets cycled", **BURST_TX, "carriers": "list [{freq, width}]",
            "plan": "str|dict the burst time plan", "gate": "str{energy,plan} what finds bursts", "origin": "float ticks",
            "tol": "float timing tolerance [s]", "lock": "int bursts to lock", "margin": "float seconds around a slot",
            "oversample": "float rate, in widths", "sps": "float samples a symbol", "pad": "float seconds kept around",
            "cf": "float the plan's centre [Hz]"},
     preamble={"sequence": "str the word", "word": "int|str inline", "bits": "int its length", "order": "str{msb,lsb} bit order",
               "lead": "list bits before it", "repeat": "int samples it repeats with", "window": "int samples",
               "search": "int|list samples searched", "gate": GATE, "offset": "int samples to the frame",
               "correct": "bool take off the carrier offset", "name": NAME, "attach": "bool transmit it",
               "map": "str|dict a resource map's symbols", "args": ARGS, "symbols": "int|list which of them"},
     cpm={"name": "str! the modulation (config/cpm)", "sps": SPS, "ns": "int samples a symbol used", "window": "int symbols",
          "bw": BW, "frequency": "bool track frequency", "fmax": "float largest offset", "smooth": "float smoothing",
          "bandwidth": "float prefilter"},
     skip={"count": "int! bits left out at the start"},
     beacon={"name": "str! the beacon definition (config/beacon)", "offset": "float carrier offset [Hz]",
             "span": "float searched [Hz]", "resolution": "float step [Hz]", "acquire": "float seconds",
             "lose": "int misses before it searches again", "gate": "float the primary's correlation a period needs",
             "ident": "int the cell wanted (-1: the strongest)", "variant": "str the layout (auto: the secondary says)",
             "scs": "float the subcarrier spacing [Hz], where the definition takes it",
             "fc": "float the block's absolute frequency [Hz], where known", "pattern": "str the candidate blocks' pattern",
             "confirm": "list the steps of the read that places the frame (\"$pci\", \"$nfft\", \"$back\", \"$block\": the cell's identity, the FFT size, the window's start, the block's items)"},
    spread={"sequence": "str! a chip sequence or waveform set", "window": "int symbols an estimate takes",
                "pair": "bool chips even on I, odd on Q (complex chips at half rate)"},
     tone={"freq": "float! the pilot [Hz, or cycles a symbol]", "win": "int samples", "kp": "float loop gain",
           "ki": "float integral gain", "harmonic": "int locked on", "unit": "str{Hz,baud} of freq and search",
           "search": "float searched either way", "acquire": "int samples"},
     search={**_PATTERN, "drift": "float|list frequency drift [Hz/s]", "drift_step": "float", "limit": "int detections",
             "data": "bool|int data follows", "length": "int the block's length", "guard": "float after it",
             "derotate": "bool take off offset and drift", "normalize": "bool scale", "rep": "str{samples,symbols} given",
             **BURST_TX},
     follow={**_PATTERN, "spacing": "float correlator spacing", "bw": BW, "misses": "int before it searches again",
             "output": "str{prompt,samples} given", "samples": "int", "sps": "int samples a chip", "carrier": "any carrier loop"},
     ports={**MAP, "ports": "int transmit ports", "span": "list channel spread", "snr": "float [dB]",
            "neighbors": "int pilots a cell reads", "block": "int subframes",
            "interpolate": "bool the channel blends between windows of pilots (false: each window holds for its own symbols)"},
     port_training={"layouts": "list! a layout per port", "data": "int data symbols"},
     spatial={"method": "str{mrc,zf,mmse} the detector", "noise": "float noise variance"},
     **{"class": CLASS})
