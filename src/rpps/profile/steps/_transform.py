"""wave, symbol, code and link steps: transmit / receive pairs"""
import copy
import numpy as np

from ... import _config
from ...base.types import Rep
from ...errors import ConfigError
from ...link import delimited, packets, reassemble
from ._core import STAGE, DECODE, ENCODE, register_step, _need, _given, _complex, _word, ARGS, SPS, MAP, LAYOUT, declare_steps

def _pulse(name):
    """The pulse resource and whether it is a symbol pulse or a frequency pulse"""
    from ... import signal
    f = _config.find("pulse", name)
    if f is None:
        raise ConfigError(f"wave shape: no pulse {name!r} in config/pulse")
    kind = _config.read(f).get("kind", "symbol")
    return (lambda: signal.filters.load(f"pulse/{name}")), kind

def _squelch(given):
    """The noise squelch an fm step's "squelch" asks for, right at the discriminator (where its noise is): true, or
    rpps.sync.NoiseSquelch's settings"""
    from ... import sync
    if not given:
        return []
    if given is not True and not isinstance(given, dict):
        raise ConfigError(f"wave fm: \"squelch\" is true or {{cutoff, threshold_db, hysteresis_db, span}}, not {given!r}")
    args = {} if given is True else dict(given)
    if bad := sorted(set(args) - {"cutoff", "threshold_db", "hysteresis_db", "span"}):
        raise ConfigError(f"wave fm: \"squelch\" takes cutoff, threshold_db, hysteresis_db and span, not {bad}")
    return [(STAGE, sync.NoiseSquelch(**args))]

def _wave(kind, spec, rep, ctx):
    from ... import wave, signal
    sps = spec.get("sps", ctx["params"].get("sps")) if kind in ("shape", "fm") else None
    if kind == "shape":
        if ("pulse" in spec) == ("filter" in spec):
            raise ConfigError("wave shape: a \"pulse\" (config/pulse) or a \"filter\" (a filter definition's taps at the "
                              "samples a symbol: a standard's baseband filter), one of the two")
        if "filter" in spec:
            make, pulse_kind = (lambda: signal.filters.load(spec["filter"])), "symbol"
        else:
            make, pulse_kind = _pulse(spec["pulse"])
        sent = _pulse(spec["tx_pulse"])[0] if spec.get("tx_pulse") else make # (a transmit filter of its own: NXDN's)
        tx = [(STAGE, wave.Shape(int(_need({"sps": sps} if sps is not None else {}, "sps", "wave shape")), sent(), spec.get("held", False)))]
        rx = [(STAGE, wave.Matched(make()))] if pulse_kind == "symbol" else [] # (a frequency pulse has no matched filter)
        return rx, tx, Rep.SAMPLES
    if kind == "stagger":
        d = spec.get("delay", 0.5)
        return [(STAGE, wave.Stagger("i", d))], [(STAGE, wave.Stagger("q", d))], Rep.SAMPLES
    if kind == "fm":
        squelch = _squelch(spec.get("squelch"))
        if "deviation" in spec: # Analog: the levels in, the levels out (audio), nothing per symbol
            dev = spec["deviation"]
            return [(STAGE, wave.FMDemod(deviation=dev)), *squelch], [(STAGE, wave.FM(deviation=dev))], Rep.SAMPLES
        h, step = _need(spec, "h", "wave fm"), spec.get("step", 2.0)
        sps = _need({"sps": sps} if sps is not None else {}, "sps", "wave fm")
        rx = [(STAGE, wave.FMDemod(wave.fm_gain(h, sps, step))), *squelch,
              (STAGE, wave.Matched(signal.filters.ShapingRect(int(sps), int(sps), 1/int(sps)), unit=False))] # (integrate over the symbol)
        return rx, [(STAGE, wave.FM(h, step))], Rep.SAMPLES
    if kind == "am": # The envelope: on transmit the levels through their pulse are the envelope already
        return [(STAGE, wave.AMDemod(spec.get("alpha", 1e-3)))], [], Rep.SAMPLES
    if kind == "ssb":
        return [(STAGE, wave.SSBDemod(spec.get("bw", 2800.0), spec.get("sideband", "usb"), spec.get("taps", 201)))], [], Rep.SAMPLES
    if kind == "ofdm": # {"wave": "ofdm", "n_fft", "n_cp"}, or a resource map's time structure: {"map", "args"}
        if "map" in spec:
            from ... import symbol
            t = symbol.load_map(spec["map"], **(spec.get("args") or {})).timing()
        else:
            t = {"n_fft": spec.get("n_fft", 64), "n_cp": spec.get("n_cp", 16), **_given(spec, ("cps", "frame", "covers"))}
        return [(STAGE, wave.OFDMRx(**t, **_given(spec, ("back", "carrier", "carrier_period"))))], [(STAGE, wave.OFDMTx(**t))], Rep.SYMBOLS

# ---- symbol, code, link (operators that encode and decode)

def _pair(op_rx, op_tx, gives):
    return [(DECODE, op_rx)], [(ENCODE, op_tx)], gives

def constellation(spec):
    """The constellation of a {"symbol": "constellation"} step: "name", a definition ("psk/qpsk"), or "shape", a generated one
    ("OOK", "16QAM"); "mapping" picks a map; "params" are the definition's ({"name": "apsk/dvbs2_16apsk", "params": {"rate": "3/4"}})"""
    from ... import symbol
    if "shape" in spec:
        c = symbol.generate(spec["shape"])
        return c if spec.get("mapping") is None else c.set_mapping(spec["mapping"])
    return symbol.load(_need(spec, "name", "symbol constellation"), spec.get("mapping"), **(spec.get("params") or {}))

def _symbol(kind, spec, rep, ctx):
    from ... import symbol, sequence
    if kind == "constellation":
        make = lambda: constellation(spec)
        pair = _pair(make(), make(), Rep.CHANNEL)
        ctx["objects"]["constellation"] = pair[0][0][1] # (the decoder's: a puncture sync turns its labels, rp.sync.Puncture)
        return pair
    if kind == "interleave": # Cells moved: {"symbol": "interleave", "name": "block/dvbt_symbol", "args": {...}}
        ref = _need(spec, "name", "symbol interleave")
        make = lambda: symbol.Interleave(ref, **(spec.get("args") or {}))
        return _pair(make(), make(), Rep.SYMBOLS)
    if kind == "take": # {"symbol": "take", "every": 13, "first": 1, "count": 12, "unit": 96}: rpps.symbol.Take
        every = _need(spec, "every", "symbol take")
        make = lambda: symbol.Take(every, **_given(spec, ("first", "count", "unit")))
        return _pair(make(), make(), Rep.SYMBOLS)
    if kind == "dft": # {"symbol": "dft", "size": 48}: transform precoding (rpps.symbol.DFTSpread)
        size = _need(spec, "size", "symbol dft")
        make = lambda: symbol.DFTSpread(size)
        return _pair(make(), make(), Rep.SYMBOLS)
    if kind == "qdelay": # {"symbol": "qdelay", "length": 8100, "delay": 1}: a rotated constellation's cyclic Q delay
        length = _need(spec, "length", "symbol qdelay")
        make = lambda: symbol.QDelay(length, **_given(spec, ("delay",)))
        return _pair(make(), make(), Rep.SYMBOLS)
    if kind == "multilevel": # {"symbol": "multilevel", "name": "drm/16qam", "args": {...}}: rpps.symbol.Multilevel
        ref, args = _need(spec, "name", "symbol multilevel"), spec.get("args") or {}
        make = lambda: symbol.load_multilevel(ref, **args)
        return _pair(make(), make(), Rep.DATA)
    if kind == "differential": # {"symbol": "differential", "lag": 1, "on": true}
        make = lambda: symbol.Differential(**_given(spec, ("lag", "on")))
        return _pair(make(), make(), Rep.SYMBOLS)
    if kind == "turn": # {"symbol": "turn", "degrees": [45, 0], "offset": 0}
        degrees = _need(spec, "degrees", "symbol turn")
        make = lambda: symbol.Turn(degrees, **_given(spec, ("offset",)))
        return _pair(make(), make(), Rep.SYMBOLS)
    if kind == "spread":
        code = sequence.load(_need(spec, "sequence", "symbol spread"), **spec.get("args", {}))
        make = lambda: symbol.Spread(code)
        return _pair(make(), make(), Rep.SYMBOLS)
    if kind == "keying": # {"symbol": "keying", "name": a waveform set, "phase": a constellation, ...}: rpps.symbol.Keying
        s = sequence.load(_need(spec, "name", "symbol keying"), **spec.get("args", {}))
        make = lambda: symbol.Keying(s, **_given(spec, ("phase", "coherent", "noise", "pair", "method")))
        return _pair(make(), make(), Rep.CHANNEL)
    if kind == "carriers":
        ref, args = _need(spec, "map", "symbol carriers"), spec.get("args") or {}
        make = lambda: symbol.Carriers(ref, **args)
        return _pair(make(), make(), Rep.SYMBOLS)
    if kind == "header":
        name = _need(spec, "name", "symbol header")
        rx = symbol.load_header(name)
        rx.read = bool(spec.get("read", True)) # (false: only taken off)
        return _pair(rx, symbol.load_header(name), Rep.SYMBOLS)
    if kind == "pilots":
        layout = _need(spec, "layout", "symbol pilots")
        if spec.get("args"):
            from ...symbol.layout import load_layout
            layout = load_layout(layout, **spec["args"])
        make = lambda: symbol.Pilots(layout, **_given(spec, ("data", "pilots", "repeat")), name=spec.get("id", "pilots"))
        return _pair(make(), make(), Rep.SYMBOLS)
    if kind == "puncture": # {"symbol": "puncture", "every": 36, "at": [35], "value": -1}: P25's status symbols
        make = lambda: symbol.Puncture(_need(spec, "every", "symbol puncture"), _need(spec, "at", "symbol puncture"),
                                       _complex(spec.get("value", 0)), spec.get("id", "puncture"))
        return _pair(make(), make(), Rep.SYMBOLS)
    if kind == "marker": # Known symbols before each frame: a sequence with symbols, or a Zadoff-Chu length + root (controlled)
        def make():
            syms = None
            if "sequence" in spec:
                s = sequence.load(spec["sequence"])
                if not hasattr(s, "symbols"):
                    raise ConfigError(f"symbol marker: sequence {spec['sequence']!r} has no symbols (a bit word is `code marker`)")
                syms = s.symbols
            z = spec.get("zc") or {}
            return symbol.Marker(syms, spec.get("length"), z.get("length"), z.get("root"), z.get("shift", 0),
                                 spec.get("id", "marker"))
        return _pair(make(), make(), Rep.SYMBOLS)
    if kind == "scramble":
        from ... import sequence
        ref = spec.get("sequence") if "phases" in spec else _need(spec, "sequence", "symbol scramble")
        def make():
            seq = None if ref is None else sequence.load(ref, **spec.get("args", {}))
            return symbol.PhaseScramble(seq, spec.get("offsets", [0]), spec.get("step", 90), spec.get("length"),
                                        spec.get("id", "scramble"),
                                        **_given(spec, ("phases", "layout", "known_step", "data")))
        return _pair(make(), make(), Rep.SYMBOLS)

def _code(kind, spec, rep, ctx):
    from ... import code
    if kind in ("block", "conv", "interleave"): # {"code": "conv", "name": "k7_171_133/3_4"}; a null name: a header names it
        folder, name = kind, _need(spec, "name", f"code {kind}")
        def make():
            args = dict(spec.get("args") or {})
            if name is None: # Nothing (yet): a header names the code
                op = {"block": code.Block, "interleave": code.Interleaver, "conv": code.Convolutional}[folder](None, None)
                op.folder, op.name, op.load_args = folder, "none", args
                return op
            from ...code import coding
            restart = ctx.get("cache") # A restart: the definition as loaded before, in an operator of its own
            if restart or coding.search_memo() is not None or _config.frozen(): # (a search: likewise, rpps.code.sharing; `config_cache`)
                op = (code.cached if restart else code.shared)(f"{folder}/{name}", **args).fresh_copy()
            else:
                op = code.load(f"{folder}/{name}", **args)
            op.load_args = args # (what `control(name=...)` loads the next definition with)
            return op
        op = make() # (loaded once: transmit's is an operator of its own over the same code)
        return _pair(op, op.fresh_copy(), Rep.DATA)
    if kind == "scramble":
        ref = _need(spec, "name", "code scramble")
        def make():
            op = code.scram.load(ref, **spec.get("args", {}))
            if "seed_component" in spec:
                if not hasattr(op, "seed_from"):
                    raise ConfigError(f"code scramble {ref}: `seed_component` is an additive scrambler's")
                op.seed_from(spec["seed_component"])
            if "recover" in spec:
                if not hasattr(op, "recover_from"):
                    raise ConfigError(f"code scramble {ref}: `recover` is an additive scrambler's")
                op.recover_from(spec["recover"])
            if "clear" in spec:
                if "clear" not in op.CONTROLS:
                    raise ConfigError(f"code scramble {ref}: `clear` is an additive scrambler's, without `frame` or `period`")
                op.clear_bits = int(spec["clear"])
            # length: frames of a fixed length from the first bit, the sequence restarting at each (a CCSDS frame)
            start = {k: spec[k] for k in ("length", "offset", "seed") if k in spec}
            if start:
                bad = sorted(set(start) - set(op.CONTROLS))
                if bad:
                    raise ConfigError(f"code scramble {ref}: this scrambler takes no {bad}")
                op.control(**start)
            return op
        return _pair(make(), make(), Rep.DATA)
    if kind == "words": # Check words, parity following the word before, offset words: rpps.code.words
        make = lambda: code.load(f"words/{_need(spec, 'name', 'code words')}")
        return _pair(make(), make(), Rep.DATA)
    if kind == "diversity": # Copies sent apart combined: rpps.code.Diversity
        _need(spec, "unit", "code diversity"), _need(spec, "step", "code diversity"), _need(spec, "copies", "code diversity")
        make = lambda: code.Diversity(**_given(spec, ("unit", "step", "copies", "weight", "fill", "lead")))
        return _pair(make(), make(), Rep.DATA)
    if kind == "take": # {"code": "take", "every": n, "count": m, "first": 0, "fill": a scrambler, "start": bits}: rpps.code.Take
        _need(spec, "every", "code take"), _need(spec, "count", "code take")
        make = lambda: code.Take(spec["every"], spec["count"], **_given(spec, ("first", "fill", "start")))
        return _pair(make(), make(), Rep.DATA)
    if kind == "uncoded":
        return _pair(code.Uncoded(), code.Uncoded(), Rep.DATA)
    if kind == "line":
        make = lambda: code.Line(_need(spec, "name", "code line"), spec.get("words"), spec.get("check", True))
        return _pair(make(), make(), Rep.DATA)
    if kind == "marker":
        word, bits, order = _word(spec, "code marker")
        tail = None
        if spec.get("tail") is not None:
            from ...sequence.word import word_bits
            tail = word_bits(*_word(spec["tail"], "code marker tail"))
        make = lambda: code.Marker(word, bits, spec.get("length"), order, spec.get("restore", False), tail)
        return _pair(make(), make(), Rep.DATA)
    if kind == "surround": # Transmit only: a preamble before the first frame, an end word after the last (rpps.code.surround)
        from ...sequence.word import word_bits
        def ends(key):
            m = spec.get(key)
            if m is None:
                return None
            word, bits, order = _word(m, f"code surround {key}")
            return np.tile(word_bits(word, bits, order), int(m.get("repeat", 1)))
        return [], [(ENCODE, code.Surround(ends("lead"), ends("tail")))], Rep.CHANNEL

def _link(kind, spec, rep, ctx):
    from ... import link
    if kind == "encapsulation": # {"link": "encapsulation", "name": "gse"}: PDUs in packets that fill frames
        ref = _need(spec, "name", "link encapsulation")
        make = lambda: link.Encapsulation(ref, spec.get("keep"), spec.get("id"))
        return _pair(make(), make(), Rep.PACKETS)
    if kind == "packets": # Packets that cross frames: rpps.link.packets
        from ...link.packets import Packets
        make = lambda: Packets({k: v for k, v in spec.items() if k != "link"}, spec.get("id", "packets"))
        return _pair(make(), make(), Rep.PACKETS)
    if kind == "delimited": # Records behind checked delimiters: rpps.link.delimited
        from ...link.delimited import Delimited
        make = lambda: Delimited(spec, spec.get("id", "delimited"))
        return _pair(make(), make(), Rep.PACKETS)
    if kind == "text": # Characters by an alphabet (config/alphabet): rpps.link.text
        name = _need(spec, "name", "link text")
        make = lambda: link.Text(name, **_given(spec, ("end", "max", "error", "unshift", "lead", "tail")),
                                 name=spec.get("id", "text"))
        return _pair(make(), make(), Rep.PACKETS)
    if kind == "reassemble": # Messages split across frames: rpps.link.reassemble
        from ...link.reassemble import Reassemble
        make = lambda: Reassemble({k: v for k, v in spec.items() if k != "link"}, spec.get("id", "reassemble"))
        return _pair(make(), make(), Rep.PACKETS)
    if kind in ("crc", "frame", "header", "compression"): # {"link": "compression", "name": "vj_ppp"}
        name = _need(spec, "name", f"link {kind}")
        def make():
            op = link.load(f"{kind}/{name}", **spec.get("args", {}))
            if kind == "crc" and spec.get("scramble"): # Scrambled before the check: taken off after it
                from ... import code
                op.scramble = code.scram.load(spec["scramble"])
            if kind == "header" and spec.get("select"): # {"select": {"isi": 1}}: only the frames with those field values
                op.select = dict(spec["select"])
            if kind == "header" and spec.get("where") is not None: # {"where": expression over the fields, "values": {...}}
                op.where = (str(spec["where"]), dict(spec.get("values") or {}))
            if kind == "header" and spec.get("length") is not None: # A framed header's frame length, from the profile
                if not op.framed:
                    raise ConfigError(f"link header {name}: `length` is a framed header's frame length")
                op.length = int(spec["length"])
            if kind == "header" and spec.get("pad_to") is not None: # Transmitting, each frame padded to a multiple
                op.pad_to = int(spec["pad_to"])
            if kind == "frame" and spec.get("lead"): # Transmitting, flags before the first frame
                op.lead = int(np.ceil(float(spec["lead"])))
            if kind == "header" and spec.get("publish"): # (what more it publishes: rpps.link.header)
                op.publish_also(spec["publish"])
            return op
        return _pair(make(), make(), Rep.PACKETS)

# ---- the definitions steps load with arguments (a control sets one as "args.k"): where each is

def _source(resource, spec, key="name"):
    ref = spec.get(key)
    if isinstance(ref, dict):
        ref = ref.get("name")
    return None if not isinstance(ref, str) else _config.find(resource, ref)

def _code_source(folder):
    return lambda spec: None if not isinstance(spec.get("name"), str) else _config.find("fec", f"{folder}/{spec['name']}")

def _link_source(kind):
    return lambda spec: (None if not isinstance(spec.get("name"), str)
                         else _config.find(kind, spec["name"], "link" if kind == "header" else None))

_LOADING = {("wave", "ofdm"): ("args", lambda spec: _source("ofdm", spec, "map")),
            ("symbol", "constellation"): ("params", lambda spec: _source("constellation", spec)),
            ("symbol", "spread"): ("args", lambda spec: _source("sequence", spec, "sequence")),
            ("symbol", "keying"): ("args", lambda spec: _source("sequence", spec)),
            ("symbol", "scramble"): ("args", lambda spec: _source("sequence", spec, "sequence")),
            ("symbol", "interleave"): ("args", lambda spec: _source("interleave", spec)),
            ("symbol", "carriers"): ("args", lambda spec: _source("ofdm", spec, "map")),
            ("symbol", "multilevel"): ("args", lambda spec: _source("multilevel", spec)),
            ("code", "scramble"): ("args", lambda spec: _source("scramble", spec)),
            **{("code", k): ("args", _code_source(k)) for k in ("block", "conv", "interleave")},
            **{("link", k): ("args", _link_source(k)) for k in ("crc", "frame", "header", "compression")}}

for _cat, _fn, _kinds in (("wave", _wave, ("shape", "stagger", "fm", "am", "ssb", "ofdm")),
                          ("symbol", _symbol, ("constellation", "take", "qdelay", "dft", "multilevel", "differential", "turn", "interleave", "spread", "keying", "carriers", "header", "pilots", "scramble", "marker", "puncture")),
                          ("code", _code, ("block", "conv", "interleave", "scramble", "uncoded", "line", "marker", "words", "diversity", "take", "surround")),
                          ("link", _link, ("crc", "frame", "header", "encapsulation", "packets", "delimited", "reassemble", "text", "compression"))):
    for _k in _kinds:
        register_step(_cat, _k, *_LOADING.get((_cat, _k), ()))(_fn)

# ---- the keys these steps take (rpps._config.Key), checked when a profile loads

_CODE = {"name": "str! the definition (null: a header names it)", "args": ARGS}
_LINK = {"name": "str! the definition", "args": ARGS}
def _whole(module, keys):
    """A step its operator reads whole: the operator's own keys, which it checks (see the module)"""
    return {k: f"any see rpps.link.{module}" for k in sorted(keys - {"link", "id", "comment"})}

declare_steps("wave",
    shape={"pulse": "str the pulse definition (config/pulse)",
    "filter": "str or a filter definition's taps at the samples a symbol (a standard's baseband filter)", "sps": SPS,
    "held": "bool transmit: a held level comes out as it is (a symbol pulse before FM)",
    "tx_pulse": "str transmit: this pulse instead (one that makes up for the receiver's, NXDN's x / sin x)"},
    stagger={"delay": "float Q's delay in symbols"},
    fm={"h": "float modulation index (FSK; or deviation)", "sps": SPS, "step": "float the levels' spacing",
    "deviation": "float analog FM's deviation [Hz]",
    "squelch": "bool|dict receive: zeros while the discriminator gives noise (rpps.sync.NoiseSquelch; its settings)"},
    am={"alpha": "float the carrier mean's tracking rate (null keeps the mean)"},
    ssb={"bw": "float audio bandwidth [Hz]", "sideband": "str{usb,lsb} which", "taps": "int the filter's length"},
    ofdm={"map": "str|dict a resource map's time structure", "args": ARGS, "n_fft": "int FFT size (without a map)",
    "n_cp": "int cyclic prefix", "cps": "list prefix of each symbol of a slot",
    "covers": "list [block, signs] a sign each block of a first symbol (null: none)", "frame": "int|list symbols a frame",
    "back": "int samples the window starts into the prefix",
    "carrier": "float [Hz] the carrier phase each symbol is turned by, from the start of each carrier_period (0: none)",
    "carrier_period": "int samples a carrier phase is counted in (a subframe)"})

declare_steps("symbol",
    constellation={"name": "str the definition (or shape)", "shape": "str a generated shape (\"16QAM\")",
    "mapping": "any which bit map: an index or a word of its comment", "params": ARGS},
    interleave={"name": "str! the interleaver", "args": ARGS},
    take={"every": "int! out of every this many units", "first": "int from this one", "count": "int this many",
    "unit": "int symbols a unit"},
    qdelay={"length": "int! symbols a block", "delay": "int Q's cyclic delay"},
    dft={"size": "int! data symbols a block: the data cells of an OFDM symbol"},
    multilevel={"name": "str! the multilevel definition", "args": ARGS},
    differential={"lag": "int symbols apart", "on": "bool off: passes through"},
    turn={"degrees": "list! degrees symbol k is turned by (k % length), repeating", "offset": "int symbols before the pattern starts"},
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
    "data": "int data symbols a frame"})

declare_steps("code",
    block=_CODE,
    conv=_CODE,
    interleave=_CODE,
    scramble={"name": "str! the scrambler", "args": ARGS, "seed_component": "int which sequence `seed` seeds",
    "recover": "any recover the seed from known bits", "length": "int bits a frame",
    "offset": "int the sequence's start", "seed": "any its seed",
    "clear": "int bits zeroed on transmit after scrambling, from where a control's `clear` says"},
    words={"name": "str! the check words (config/fec/words)"},
    diversity={"unit": "int! bits a unit", "step": "int! units an item moves on", "copies": "list! each copy's offset in units",
    "weight": "any each copy's weight", "fill": "any what fills in", "lead": "int units before the first"},
    take={"every": "int! out of every this many", "count": "int! this many", "first": "int from this one",
    "fill": "str a scrambler filling the rest on transmit",
    "start": "list transmit: the rest's bits in a block a frame starts in (a start-of-message flag)"},
    uncoded={},
    line={"name": "str! invert, nrzi, nrzm, manchester, thomas..., prefix",
    "words": "list prefix: the channel bits of a 0 and of a 1, as strings",
    "check": "bool manchester, thomas: a pair of two equal halves fails its frame (default true)"},
    marker={"sequence": "str the word (or word, bits)", "word": "int|str the word inline", "bits": "int its length",
    "order": "str{msb,lsb} bit order", "length": "int bits a frame", "restore": "any put back the word not sent",
    "tail": "dict transmitting, a word after each frame ({\"word\", \"bits\"}: the CLTU tail sequence)"},
    surround={"lead": "dict transmit: a word before the first frame (word, bits or sequence; repeat)",
    "tail": "dict transmit: a word after the last (word, bits or sequence; repeat)"})

declare_steps("link",
    crc={**_LINK, "scramble": "str a scrambler taken off after the check"},
    frame={**_LINK, "lead": "int|float transmit: flags before a stream's first frame (a TNC's TXDELAY; rounded up)"},
    compression=_LINK,
    header={**_LINK, "select": "dict only frames with these field values", "where": "str only frames this holds for",
    "values": "dict constants `where` names", "length": "int a framed header's frame length",
    "publish": "any also publish \"failed\" frames or the \"payload\"",
    "pad_to": "int transmit: each frame padded with zeros to a multiple of this many bits (a superframe)"},
    encapsulation={"name": "str! the packets' definition (config/encapsulation)", "keep": "dict only the PDUs with these field values"},
    packets=_whole("packets", packets.KEYS),
    delimited=_whole("delimited", delimited.KEYS),
    reassemble=_whole("reassemble", reassemble.KEYS),
    text={"name": "str! the alphabet (config/alphabet)", "end": "str ends a message", "max": "int the most characters",
    "error": "str shown for an unknown one", "unshift": "any space returns to letters", "lead": "int transmit",
    "tail": "int transmit"})
