"""wave, symbol, code and link steps: transmit / receive pairs"""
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

def _wave_shape(kind, spec, rep, ctx):
    from ... import wave, signal
    sps = spec.get("sps", ctx["params"].get("sps"))
    if ("pulse" in spec) == ("filter" in spec):
        raise ConfigError("wave shape: a \"pulse\" (config/pulse) or a \"filter\" (a filter definition's taps at the "
                          "samples a symbol: a standard's baseband filter), one of the two")
    if "filter" in spec:
        make, pulse_kind = (lambda: signal.filters.load(spec["filter"])), "symbol"
    else:
        make, pulse_kind = _pulse(spec["pulse"])
    sent = _pulse(spec["tx_pulse"])[0] if spec.get("tx_pulse") else make # (a transmit filter of its own: NXDN's)
    tx = [(STAGE, wave.Shape(int(_need({"sps": sps} if sps is not None else {}, "sps", "wave shape")), sent(), spec.get("held", False)))]
    rx = [(STAGE, wave.Matched(make(), sps=spec.get("sps")))] if pulse_kind == "symbol" else [] # (a frequency pulse has no matched filter)
    return rx, tx, Rep.SAMPLES

def _wave_stagger(kind, spec, rep, ctx):
    from ... import wave
    d = spec.get("delay", 0.5)
    return [(STAGE, wave.Stagger("i", d))], [(STAGE, wave.Stagger("q", d))], Rep.SAMPLES

def _wave_fm(kind, spec, rep, ctx):
    from ... import wave, signal
    sps = spec.get("sps", ctx["params"].get("sps"))
    squelch = _squelch(spec.get("squelch"))
    if "deviation" in spec: # Analog: the levels in, the levels out (audio), nothing per symbol
        dev = spec["deviation"]
        return [(STAGE, wave.FMDemod(deviation=dev)), *squelch], [(STAGE, wave.FM(deviation=dev))], Rep.SAMPLES
    h, step = _need(spec, "h", "wave fm"), spec.get("step", 2.0)
    sps = _need({"sps": sps} if sps is not None else {}, "sps", "wave fm")
    rx = [(STAGE, wave.FMDemod(wave.fm_gain(h, sps, step))), *squelch,
          (STAGE, wave.Matched(signal.filters.ShapingRect(int(sps), int(sps), 1/int(sps)), unit=False))] # (integrate over the symbol)
    return rx, [(STAGE, wave.FM(h, step))], Rep.SAMPLES

def _wave_am(kind, spec, rep, ctx):
    # The envelope: on transmit the levels through their pulse are the envelope already
    from ... import wave
    return [(STAGE, wave.AMDemod(spec.get("alpha", 1e-3)))], [], Rep.SAMPLES

def _wave_ssb(kind, spec, rep, ctx):
    from ... import wave
    return [(STAGE, wave.SSBDemod(spec.get("bw_hz", 2800.0), spec.get("sideband", "usb"), spec.get("taps", 201)))], [], Rep.SAMPLES

def _wave_ofdm(kind, spec, rep, ctx):
    # {"wave": "ofdm", "n_fft", "n_cp"}, or a resource map's time structure: {"map", "args"}
    from ... import wave
    if "map" in spec:
        from ... import symbol
        t = symbol.load_map(spec["map"], **(spec.get("args") or {})).timing()
    else:
        t = {"n_fft": spec.get("n_fft", 64), "n_cp": spec.get("n_cp", 16), **_given(spec, ("cps", "frame", "covers"))}
    return [(STAGE, wave.OFDMRx(**t, **_given(spec, ("back", "carrier", "carrier_period"))))], [(STAGE, wave.OFDMTx(**t, **_given(spec, ("shift",))))], Rep.SYMBOLS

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

def _symbol_constellation(kind, spec, rep, ctx):
    make = lambda: constellation(spec)
    pair = _pair(make(), make(), Rep.CHANNEL)
    ctx["objects"]["constellation"] = pair[0][0][1] # (the decoder's: a puncture sync turns its labels, rp.sync.Puncture)
    return pair

def _symbol_interleave(spec):
    # Cells moved: {"code": "interleave", "name": "block/dvbt_symbol", "args": {...}} on symbols
    from ... import symbol
    ref = _need(spec, "name", "code interleave")
    make = lambda: symbol.Interleave(ref, **(spec.get("args") or {}))
    return _pair(make(), make(), Rep.SYMBOLS)

def _symbol_take(spec):
    # {"code": "take", "every": 13, "first": 1, "count": 12, "unit": 96} on symbols: rpps.symbol.Take
    from ... import symbol
    every = _need(spec, "every", "code take")
    make = lambda: symbol.Take(every, **_given(spec, ("first", "count", "unit")))
    return _pair(make(), make(), Rep.SYMBOLS)

def _symbol_dft(kind, spec, rep, ctx):
    # {"symbol": "dft", "size": 48}: transform precoding (rpps.symbol.DFTSpread)
    from ... import symbol
    size = _need(spec, "size", "symbol dft")
    make = lambda: symbol.DFTSpread(size)
    return _pair(make(), make(), Rep.SYMBOLS)

def _symbol_qdelay(kind, spec, rep, ctx):
    # {"symbol": "qdelay", "length": 8100, "delay": 1}: a rotated constellation's cyclic Q delay
    from ... import symbol
    length = _need(spec, "length", "symbol qdelay")
    make = lambda: symbol.QDelay(length, **_given(spec, ("delay",)))
    return _pair(make(), make(), Rep.SYMBOLS)

def _symbol_multilevel(kind, spec, rep, ctx):
    # {"symbol": "multilevel", "name": "drm/16qam", "args": {...}}: rpps.symbol.Multilevel
    from ... import symbol
    ref, args = _need(spec, "name", "symbol multilevel"), spec.get("args") or {}
    make = lambda: symbol.load_multilevel(ref, **args)
    return _pair(make(), make(), Rep.DATA)

def _symbol_differential(kind, spec, rep, ctx):
    # {"symbol": "differential", "lag": 1, "on": true}
    from ... import symbol
    make = lambda: symbol.Differential(**_given(spec, ("lag", "on")))
    return _pair(make(), make(), Rep.SYMBOLS)

def _symbol_spread(kind, spec, rep, ctx):
    from ... import symbol, sequence
    code = sequence.load(_need(spec, "sequence", "symbol spread"), **spec.get("args", {}))
    make = lambda: symbol.Spread(code)
    return _pair(make(), make(), Rep.SYMBOLS)

def _symbol_keying(kind, spec, rep, ctx):
    # {"symbol": "keying", "name": a waveform set, "phase": a constellation, ...}: rpps.symbol.Keying
    from ... import symbol, sequence
    s = sequence.load(_need(spec, "name", "symbol keying"), **spec.get("args", {}))
    make = lambda: symbol.Keying(s, **_given(spec, ("phase", "coherent", "noise", "pair", "method")))
    return _pair(make(), make(), Rep.CHANNEL)

def _symbol_carriers(kind, spec, rep, ctx):
    from ... import symbol
    args = spec.get("args") or {}
    if "ports" in spec or "ports" in args:
        from ._spatial import port_carriers
        return port_carriers(spec)
    ref = _need(spec, "map", "symbol carriers")
    make = lambda: symbol.Carriers(ref, **args)
    return _pair(make(), make(), Rep.SYMBOLS)

def _symbol_header(kind, spec, rep, ctx):
    from ... import symbol
    name = _need(spec, "name", "symbol header")
    rx = symbol.load_header(name)
    rx.read = bool(spec.get("read", True)) # (false: only taken off)
    return _pair(rx, symbol.load_header(name), Rep.SYMBOLS)

def _symbol_pilots(kind, spec, rep, ctx):
    from ... import symbol
    layout = _need(spec, "layout", "symbol pilots")
    if spec.get("args"):
        from ...symbol.layout import load_layout
        layout = load_layout(layout, **spec["args"])
    make = lambda: symbol.Pilots(layout, **_given(spec, ("data", "pilots", "repeat")), name=spec.get("id", "pilots"))
    return _pair(make(), make(), Rep.SYMBOLS)

def _symbol_puncture(spec):
    # {"code": "take", "every": 36, "drop": [35], "value": -1}: P25's status symbols
    from ... import symbol
    make = lambda: symbol.Puncture(_need(spec, "every", "code take"), _need(spec, "drop", "code take"),
                                   _complex(spec.get("value", 0)), spec.get("id", "take"))
    return _pair(make(), make(), Rep.SYMBOLS)

def _symbol_marker(spec):
    # Known symbols before each frame: a sequence with symbols, or a Zadoff-Chu length + root (controlled)
    from ... import symbol, sequence
    def make():
        syms = None
        if "word" in spec:
            s = sequence.load(spec["word"])
            if not hasattr(s, "symbols"):
                raise ConfigError(f"code insert: {spec['sequence']!r} has no symbols (a bit word is inserted among bits)")
            syms = s.symbols
        z = spec.get("zc") or {}
        return symbol.Marker(syms, spec.get("length"), z.get("length"), z.get("root"), z.get("shift", 0),
                             spec.get("id", "insert"))
    return _pair(make(), make(), Rep.SYMBOLS)

def _symbol_scramble(spec):
    from ... import symbol, sequence
    ref = spec.get("sequence") if "phases" in spec else _need(spec, "sequence", "code scramble")
    def make():
        seq = None if ref is None else sequence.load(ref, **spec.get("args", {}))
        given = _given(spec, ("phases", "layout", "known_step", "data"))
        if given.get("phases") and spec.get("offset"): # (symbols before the pattern starts)
            k = int(spec["offset"]) % len(given["phases"])
            given["phases"] = [*given["phases"][len(given["phases"]) - k:], *given["phases"][:len(given["phases"]) - k]]
        return symbol.PhaseScramble(seq, spec.get("offsets", [0]), spec.get("step", 90), spec.get("length"),
                                    spec.get("id", "scramble"), **given)
    return _pair(make(), make(), Rep.SYMBOLS)

def _on_symbols(rep, ctx, says):
    """Whether a step that takes bits or symbols is given symbols: from what it receives, or, first in a chain whose input
    may be either, from whether its settings are ones only symbols have"""
    known = ctx.get("known", rep)
    return says if known is None else known == Rep.SYMBOLS

def _code_block(kind, spec, rep, ctx):
    # {"code": "fec", "name": "k7_171_133/3_4"}: a block code, a convolutional code or check words, whichever config/fec
    # has by that name; a null name: a header names it
    if kind == "interleave" and _on_symbols(rep, ctx, False):
        return _symbol_interleave(spec)
    from ... import code
    name = _need(spec, "name", f"code {kind}")
    folder = kind if kind != "fec" or name is None else code.coding.fec_folder(name)
    if folder == "words":
        words = lambda: code.load(f"words/{name}")
        return _pair(words(), words(), Rep.DATA)
    def make():
        args = dict(spec.get("args") or {})
        if name is None: # Nothing (yet): a header names the code
            op = (code.Interleaver if folder == "interleave" else code.Block)(None, None)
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

def _code_scramble(kind, spec, rep, ctx):
    """A scrambler taken off (and put on, transmitting): among bits a scrambler definition ("name"), among symbols the
    turns of a phase sequence ("sequence" or "phases")"""
    if _on_symbols(rep, ctx, bool({"sequence", "phases"} & set(spec))):
        return _symbol_scramble(spec)
    from ... import code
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

def _code_diversity(kind, spec, rep, ctx):
    # Copies sent apart combined: rpps.code.Diversity
    from ... import code
    _need(spec, "unit", "code diversity"), _need(spec, "step", "code diversity"), _need(spec, "copies", "code diversity")
    make = lambda: code.Diversity(**_given(spec, ("unit", "step", "copies", "weight", "fill", "lead")))
    return _pair(make(), make(), Rep.DATA)

def _code_take(kind, spec, rep, ctx):
    """Some items of every block, bits or symbols: `count` of every `every` from `first` (symbols in units of `unit`), or,
    among symbols, all but those at `drop` (`value` is sent in their place). On bits, `fill` (a scrambler) fills the rest
    on transmit and `flag` takes only the blocks whose bit `at` is `is`. `first` alone, without `every`: the items before
    it are left out once, where a code's words start"""
    if "every" not in spec and "first" in spec:
        from ... import sync
        return [(STAGE, sync.Skip(spec["first"]))], [], rep
    if _on_symbols(rep, ctx, bool({"unit", "drop"} & set(spec))):
        return _symbol_puncture(spec) if "drop" in spec else _symbol_take(spec)
    if "drop" in spec:
        raise ConfigError("code take: `drop` is for symbols; among bits give `first` and `count`")
    from ... import code
    _need(spec, "every", "code take"), _need(spec, "count", "code take")
    make = lambda: code.Take(spec["every"], spec["count"], **_given(spec, ("first", "fill", "start", "flag")))
    return _pair(make(), make(), Rep.DATA)

def _code_uncoded(kind, spec, rep, ctx):
    from ... import code
    return _pair(code.Uncoded(), code.Uncoded(), Rep.DATA)

def _code_line(kind, spec, rep, ctx):
    from ... import code
    make = lambda: code.Line(_need(spec, "name", "code line"), spec.get("words"), spec.get("check", True), spec.get("marks"))
    return _pair(make(), make(), Rep.DATA)

def _code_marker(spec):
    from ... import code
    words = int(spec.get("words", 1))
    if words > 1: # a sequence computed as bits: its words one after another
        from ... import sequence
        seq = sequence.load(_need(spec, "word", "code insert"))
        word, bits, order = seq.bits(len(seq)), None, "msb"
    else:
        word, bits, order = _word(spec, "code insert")
    tail = None
    if spec.get("tail") is not None:
        from ...sequence.word import word_bits
        tail = word_bits(*_word(spec["tail"], "code insert tail"))
    make = lambda: code.Marker(word, bits, spec.get("length"), order, spec.get("restore", False), tail, words)
    return _pair(make(), make(), Rep.DATA)

def _code_insert(kind, spec, rep, ctx):
    """What a transmitter puts in that is not data. A word before each frame (`word`; `length` a frame, or `words` of them
    in turn; `tail` a word after it) or, among symbols, known symbols (`word` naming them, or `zc`): taken off again on receive. A
    word before the first frame and after the last (`lead`, `tail`): transmit only. Or `length` alone: the soft bits
    received are part of a word of that many, placed at `offset` among erasures (receive only)"""
    if _on_symbols(rep, ctx, "zc" in spec):
        return _symbol_marker(spec)
    if "word" in spec:
        return _code_marker(spec)
    from ... import code
    if "lead" not in spec and "tail" not in spec:
        if not spec.get("length"):
            raise ConfigError(f"code insert {spec.get('id', 'insert')!r}: needs a `word`, "
                              "`lead` or `tail`, or the `length` of the word the soft bits are part of")
        place = lambda: code.Place(spec["length"], spec.get("offset", 0), spec.get("part"), spec.get("every"))
        return [(DECODE, place())], ([(ENCODE, place())] if spec.get("part") else []), Rep.CHANNEL
    from ...sequence.word import word_bits
    def ends(key):
        m = spec.get(key)
        if m is None:
            return None
        word, bits, order = _word(m, f"code insert {key}")
        return np.tile(word_bits(word, bits, order), int(m.get("repeat", 1)))
    return [], [(ENCODE, code.Surround(ends("lead"), ends("tail")))], Rep.CHANNEL

def _link_encapsulation(kind, spec, rep, ctx):
    # {"link": "encapsulation", "name": "gse"}: PDUs in packets that fill frames
    from ... import link
    ref = _need(spec, "name", "link encapsulation")
    make = lambda: link.Encapsulation(ref, spec.get("keep"), spec.get("id"))
    return _pair(make(), make(), Rep.PACKETS)

def _link_packets(kind, spec, rep, ctx):
    # Packets that cross frames: rpps.link.packets
    from ...link.packets import Packets
    make = lambda: Packets({k: v for k, v in spec.items() if k != "link"}, spec.get("id", "packets"))
    return _pair(make(), make(), Rep.PACKETS)

def _link_split(kind, spec, rep, ctx):
    # Records behind checked delimiters: rpps.link.delimited
    from ...link.delimited import Delimited
    make = lambda: Delimited(spec, spec.get("id", "split"))
    return _pair(make(), make(), Rep.PACKETS)

def _link_text(kind, spec, rep, ctx):
    # Characters by an alphabet (config/alphabet): rpps.link.text
    from ... import link
    name = _need(spec, "name", "link text")
    make = lambda: link.Text(name, **_given(spec, ("end", "max", "error", "unshift", "lead", "tail")),
                             name=spec.get("id", "text"))
    return _pair(make(), make(), Rep.PACKETS)

def _link_reassemble(kind, spec, rep, ctx):
    # Messages split across frames: rpps.link.reassemble
    from ...link.reassemble import Reassemble
    make = lambda: Reassemble({k: v for k, v in spec.items() if k != "link"}, spec.get("id", "reassemble"))
    return _pair(make(), make(), Rep.PACKETS)

def _link_crc(kind, spec, rep, ctx):
    # {"link": "compression", "name": "vj_ppp"}
    from ... import link
    name = _need(spec, "name", f"link {kind}")
    def make():
        op = link.load(f"{'frame' if kind == 'framing' else kind}/{name}", **spec.get("args", {}))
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
        if kind == "framing" and spec.get("lead"): # Transmitting, flags before the first frame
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

def _interleave_source(spec):
    name = spec.get("name")
    if not isinstance(name, str):
        return None
    return _config.find("fec", f"interleave/{name}") or _config.find("interleave", name)

def _scramble_source(spec):
    return _source("sequence", spec, "sequence") if "sequence" in spec else _source("scramble", spec)

def _code_source(spec):
    from ...code.coding import FEC
    name = spec.get("name")
    found = (_config.find("fec", f"{f}/{name}") for f in FEC) if isinstance(name, str) else ()
    return next((p for p in found if p is not None), None)

def _link_source(kind):
    return lambda spec: (None if not isinstance(spec.get("name"), str)
                         else _config.find("frame" if kind == "framing" else kind, spec["name"], "link" if kind == "header" else None))

_LOADING = {("wave", "ofdm"): ("args", lambda spec: _source("ofdm", spec, "map")),
            ("symbol", "constellation"): ("params", lambda spec: _source("constellation", spec)),
            ("symbol", "spread"): ("args", lambda spec: _source("sequence", spec, "sequence")),
            ("symbol", "keying"): ("args", lambda spec: _source("sequence", spec)),
            ("symbol", "carriers"): ("args", lambda spec: _source("ofdm", spec, "map")),
            ("symbol", "multilevel"): ("args", lambda spec: _source("multilevel", spec)),
            ("code", "scramble"): ("args", _scramble_source),
            ("code", "interleave"): ("args", _interleave_source),
            ("code", "fec"): ("args", _code_source),
            **{("link", k): ("args", _link_source(k)) for k in ("crc", "framing", "header", "compression")}}

# What builds each kind (a builder's `kind` says which, where one serves several)
_BUILDERS = {
    ("wave", "shape"): _wave_shape,
    ("wave", "stagger"): _wave_stagger,
    ("wave", "fm"): _wave_fm,
    ("wave", "am"): _wave_am,
    ("wave", "ssb"): _wave_ssb,
    ("wave", "ofdm"): _wave_ofdm,
    ("symbol", "constellation"): _symbol_constellation,
    ("symbol", "qdelay"): _symbol_qdelay,
    ("symbol", "dft"): _symbol_dft,
    ("symbol", "multilevel"): _symbol_multilevel,
    ("symbol", "differential"): _symbol_differential,
    ("symbol", "spread"): _symbol_spread,
    ("symbol", "keying"): _symbol_keying,
    ("symbol", "carriers"): _symbol_carriers,
    ("symbol", "header"): _symbol_header,
    ("symbol", "pilots"): _symbol_pilots,
    ("code", "fec"): _code_block,
    ("code", "interleave"): _code_block,
    ("code", "scramble"): _code_scramble,
    ("code", "uncoded"): _code_uncoded,
    ("code", "line"): _code_line,
    ("code", "insert"): _code_insert,
    ("code", "diversity"): _code_diversity,
    ("code", "take"): _code_take,
    ("link", "crc"): _link_crc,
    ("link", "framing"): _link_crc,
    ("link", "header"): _link_crc,
    ("link", "encapsulation"): _link_encapsulation,
    ("link", "packets"): _link_packets,
    ("link", "split"): _link_split,
    ("link", "reassemble"): _link_reassemble,
    ("link", "text"): _link_text,
    ("link", "compression"): _link_crc,
}

for (_cat, _k), _fn in _BUILDERS.items():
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
    ssb={"bw_hz": "float audio bandwidth [Hz]", "sideband": "str{usb,lsb} which", "taps": "int the filter's length"},
    ofdm={"map": "str|dict a resource map's time structure", "args": ARGS, "n_fft": "int FFT size (without a map)",
    "n_cp": "int cyclic prefix", "cps": "list prefix of each symbol of a slot",
    "covers": "list [block, signs] a sign each block of a first symbol (null: none)", "frame": "int|list symbols a frame",
    "back": "int samples the window starts into the prefix",
    "carrier": "float [Hz] the carrier phase each symbol is turned by, from the start of each carrier_period (0: none)",
    "carrier_period": "int samples a carrier phase is counted in (a subframe)",
    "shift": "float transmit: subcarriers the signal is sent up from the grid, each symbol from phase zero (what `carrier` takes off)"})

declare_steps("symbol",
    constellation={"name": "str the definition (or shape)", "shape": "str a generated shape (\"16QAM\")",
    "mapping": "any which bit map: an index or a word of its comment", "params": ARGS},
    qdelay={"length": "int! symbols a block", "delay": "int Q's cyclic delay"},
    dft={"size": "int! data symbols a block: the data cells of an OFDM symbol"},
    multilevel={"name": "str! the multilevel definition", "args": ARGS},
    differential={"lag": "int symbols apart", "on": "bool off: passes through"},
    spread={"sequence": "str! the chip sequence", "args": ARGS},
    keying={"name": "str! the waveform set", "args": ARGS, "phase": "any a constellation the sign is keyed with",
    "coherent": "bool coherent detection", "noise": "float|str noise variance for soft output, or \"estimate\"",
    "pair": "bool symbols are chip pairs", "method": "str the detector"},
    carriers={**MAP, "ports": "int transmit ports: the carriers of several antennas"},
    header={"name": "str! the physical header", "read": "bool false: only taken off"},
    pilots={**LAYOUT, "data": "int data symbols a frame", "pilots": "any whether the pilots are sent",
    "repeat": "bool the layout repeats"})

declare_steps("code",
    fec=_CODE,
    interleave=_CODE,
    scramble={"name": "str bits: the scrambler", "args": ARGS, "seed_component": "int which sequence `seed` seeds",
    "sequence": "str symbols: the phase sequence (or phases)", "phases": "list symbols: the turns, written out",
    "offsets": "list symbols: where the sequence is read", "step": "float symbols: degrees a step",
    "layout": "str|dict symbols: known symbols turned apart", "known_step": "float their degrees a step",
    "data": "int data symbols a frame",
    "recover": "any recover the seed from known bits", "length": "int bits or symbols a frame",
    "offset": "int the sequence's start (of `phases`: symbols before they start)", "seed": "any its seed",
    "clear": "int bits zeroed on transmit after scrambling, from where a control's `clear` says"},
    diversity={"unit": "int! bits a unit", "step": "int! units an item moves on", "copies": "list! each copy's offset in units",
    "weight": "any each copy's weight", "fill": "any what fills in", "lead": "int units before the first"},
    take={"every": "int out of every this many (without it, `first` alone: the items before it left out once)",
    "count": "int this many", "first": "int from this one",
    "drop": "list symbols: all but these of every block", "value": "float|list symbols: what is sent where one was dropped",
    "unit": "int symbols a unit",
    "fill": "str a scrambler filling the rest on transmit",
    "start": "list transmit: the rest's bits in a block a frame starts in (a start-of-message flag)",
    "flag": "dict only the blocks whose bit `at` is `is`"},
    uncoded={},
    line={"name": "str! invert, nrzi, nrzm, manchester, thomas..., prefix",
    "words": "list prefix: the channel bits of a 0 and of a 1, as strings",
    "check": "bool manchester, thomas: a pair of two equal halves fails its frame; prefix: a stray 1 does (default true)",
    "marks": "dict prefix: {every, at, chips}, chips sent before the word of bit `at` of every `every` bits"},
    insert={"args": ARGS, "word": "int|str the word before each frame: 0x or 0b digits, a definition's name (bits or known symbols), or a number with `bits`",
    "bits": "int its length, of a word given as a number",
    "words": "int the named word is this many words, put before successive frames in turn",
    "order": "str{msb,lsb} bit order", "zc": "dict symbols: a Zadoff-Chu word: length, root, shift",
    "length": "int bits or symbols a frame; alone: the length of the word the soft bits are part of",
    "restore": "any put back the word not sent", "offset": "int where in that word the soft bits start",
    "part": "int transmit: the bits of each such word that are sent, from `offset`",
    "every": "int transmit: words after which `offset` moves on by `part`",
    "lead": "dict transmit: a word before the first frame (word, repeat)",
    "tail": "dict transmit: a word after each frame, or with no word of its own after the last"})

declare_steps("link",
    crc={**_LINK, "scramble": "str a scrambler taken off after the check"},
    framing={**_LINK, "lead": "int|float transmit: flags before a stream's first frame (a TNC's TXDELAY; rounded up)"},
    compression=_LINK,
    header={**_LINK, "select": "dict only frames with these field values", "where": "str only frames this holds for",
    "values": "dict constants `where` names", "length": "int a framed header's frame length",
    "publish": "any also publish \"failed\" frames or the \"payload\"",
    "pad_to": "int transmit: each frame padded with zeros to a multiple of this many bits (a superframe)"},
    encapsulation={"name": "str! the packets' definition (config/encapsulation)", "keep": "dict only the PDUs with these field values"},
    packets=_whole("packets", packets.KEYS),
    split=_whole("delimited", delimited.KEYS),
    reassemble=_whole("reassemble", reassemble.KEYS),
    text={"name": "str! the alphabet (config/alphabet)", "end": "str ends a message", "max": "int the most characters",
    "error": "str shown for an unknown one", "unshift": "any space returns to letters", "lead": "int transmit",
    "tail": "int transmit"})
