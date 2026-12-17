"""sync steps (receive only) and the methods of the sync kinds that have them"""
import numpy as np

from ... import _config
from ...base.types import Rep
from ...errors import ConfigError
from ._core import STAGE, ENCODE, register_step, register_sync_method, sync_class, _by_method, _sync_method, _need, _given, _complex, _word, _one, word_name, ARGS, SPS, MAP, LAYOUT, WINDOW, BW, GATE, BURST_TX, declare, declare_steps, declare_methods, declare_merged

def _layout_source(spec):
    """The layout file of an equalizer step (its load arguments' definition), None when the step names none"""
    ref = dict.get(spec, "layout")
    return _config.find("layout", ref) if isinstance(ref, str) else None

for _kind in ("timing", "carrier", "equalize", "agc", "squelch"):
    register_step("sync", _kind, *(("args", _layout_source) if _kind == "equalize" else ()))(_by_method(_kind))

def _sps(m, ctx, where):
    sps = m.get("sps", ctx["params"].get("sps"))
    return _need({"sps": sps}, "sps", where) if sps is None else sps

@register_sync_method("timing", "preamble")
def _preamble_timing(m, rep, ctx):
    """Frames sent whenever there is one: the symbol grid placed anew at every preamble found (its `word`: its bits are the symbols' levels) and the frame's start published, as sync find_word does
    (rpps.sync.time.PreambleTiming). `pairs`: pulse position bits follow (one of each two symbols on), decided as a
    sequence over the `hold` symbols of a frame. `above`: of an on-off envelope, a find's pulses are this many times the
    receiver's quiet level, or it is noise"""
    from ... import sync
    word, bits, order = _word(m, "timing preamble")
    if bits: # inline: a number and its length
        value = int(word, 0) if isinstance(word, str) else int(word)
        word = [value >> k & 1 for k in (range(bits - 1, -1, -1) if order == "msb" else range(bits))]
    return sync.time.PreambleTiming(word, m.get("sps", ctx["params"].get("sps")), name=m.get("id", "preamble"),
                                     **_given(m, ("gate", "hold_symbols:hold", "pairs", "above")))

@register_sync_method("timing", "fixed")
def _fixed(m, rep, ctx):
    """Every `sps`-th sample from sample `offset_samples`, as symbols: instants that are known (a grid frames were cut on); a
    `sps` that is not whole reads between the samples (linearly)"""
    from ... import signal
    sps, offset = float(_sps(m, ctx, "fixed timing")), m.get("offset_samples", 0)
    if abs(sps - round(sps)) < 1e-9:
        st = signal.sample.down.Decimate(round(sps), int(round(offset)))
    else:
        st = signal.sample.down.FractionalSpline(1/sps, start=offset)
    st.GIVES = Rep.SYMBOLS
    return st

@register_sync_method("carrier", "pilots")
def _pilot_phase(m, rep, ctx):
    """Data-aided, per frame, from the known symbols of a "layout" (a definition or inline: rpps.symbol.layout, "args"); "data",
    "pilots", "lead", "repeat", "search" (rpps.sync.PilotPhase)"""
    from ... import sync
    return sync.PilotPhase(_layout(m, "carrier pilots"), **_given(m, ("data", "pilots", "lead", "id:name", "repeat", "search")))

@register_sync_method("carrier", "mpower")
def _mpower(m, rep, ctx):
    """The M-th power, block estimation tracked across windows (rpps.sync.phase.MPower)."""
    from ... import sync
    order = int(m.get("order", 4))
    offset = m.get("offset")
    if offset is None:
        from ... import symbol
        c = (symbol.load(m["constellation"]) if "constellation" in m else symbol.generate(m["shape"]) if "shape" in m
             else None) # A definition, or a generated shape, as the constellation step names them
        offset = sync.phase.offset_of(c, order) if c is not None else 0.0
    return sync.phase.MPower(order, offset, **_given(m, ("window_s:window", "min_symbols", "bw", "gate", "misses:relock", "id:name", "acquire_symbols:acquire",
                                                         "group", "max_frequency")))

@register_sync_method("carrier", "staggered")
def _staggered(m, rep, ctx):
    """Offset QPSK's carrier off before its rails are realigned. "sequence" and "index": half-sine pulses, the preamble's
    repeating symbol, its chips even on I and odd on Q (rpps.sync.phase.StaggeredCarrier). Or "word": no preamble of its
    own, matched-filtered, a unique word sent on both rails at once (rpps.sync.phase.StaggeredWordCarrier)"""
    from ... import sync, sequence
    if m.get("word"):
        bits = np.asarray(sequence.load(m["word"]).bits, float)
        return sync.phase.StaggeredWordCarrier(1 - 2*bits, name=m.get("id", "staggered"), gate=m.get("gate"),
                                               opposite=m.get("opposite", False))
    code = sequence.load(_need(m, "sequence", "carrier staggered"))
    return sync.phase.StaggeredCarrier(np.atleast_2d(code.waveforms)[int(m.get("index", 0))], name=m.get("id", "staggered"),
                                       gate=m.get("gate"))

@register_sync_method("carrier", "dd")
def _dd(m, rep, ctx):
    """From decisions on a constellation, block estimation (rpps.sync.phase.DDCarrier): "constellation" (a name),
    "window" (symbols)"""
    from ... import sync, symbol
    _need(m, "constellation", "carrier dd")
    return sync.phase.DDCarrier(symbol.load(m["constellation"]).points, **_given(m, ("window_symbols:window", "bw", "id:name")))

register_sync_method("carrier", "none")(lambda m, rep, ctx: None) # The carrier is already off, or no estimator fits yet

@register_sync_method("equalize", "ls")
def _ls(m, rep, ctx):
    """Block least squares per window (rpps.sync.equalize.BlockLS): "constellation", "taps", "window", "blind" (constant
    modulus until the eye opens); known symbols to train on: "layout" (rpps.symbol.layout; "data", "repeat", "scramble");
    "feedback" taps (decision feedback)"""
    from ... import sync, symbol
    try:
        return sync.equalize.BlockLS(symbol.load(_need(m, "constellation", "equalize ls")), scramble=_scramble(m),
                                     **_given(m, ("taps", "window_s:window", "min_symbols", "iters", "blend", "gate", "id:name",
                                                  "blind", "blind_iters", "layout", "feedback", "data", "repeat", "sps")))
    except ValueError as e:
        raise ConfigError(f"equalize ls: {e}") from None

def _layout(m, where):
    """A step's "layout" (a definition's name, or inline), loaded with its "args" when it has any"""
    ref = _need(m, "layout", where)
    if not m.get("args"):
        return ref
    from ...symbol.layout import load_layout
    return load_layout(ref, **m["args"])

def _scramble(m):
    """A step's "scramble": what an equalizer's data symbols are turned by, over a frame's positions: {"phases": [p, ...],
    "order": M} (M-PSK turns, repeated), or a phase scrambler's {"sequence", "offsets", "step", "length", "args"}"""
    s = m.get("scramble")
    if s is None:
        return None
    if "phases" in s:
        return np.exp(2j*np.pi*np.asarray(s["phases"], float)/_need(s, "order", "equalize scramble"))
    from ... import sequence, symbol
    seq = sequence.load(_need(s, "sequence", "equalize scramble"), **s.get("args", {}))
    return symbol.PhaseScramble(seq, s.get("offsets", [0]), s.get("step", 90), s.get("length"))

def _probes(m, method, make, extra):
    from ... import symbol
    where = f"equalize {method}"
    c = symbol.load(_need(m, "constellation", where), m.get("mapping"))
    try:
        layout = _layout(m, where)
        return make(layout, c, scramble=_scramble(m),
                    **_given(m, ("channel", "pre", "forward", "data", "repeat", "alone", "smooth", "noise", "ridge", "id:name", *extra)))
    except ValueError as e:
        raise ConfigError(f"{where}: {e}") from None

@register_sync_method("equalize", "dfe")
def _probe_dfe(m, rep, ctx):
    """From known probes, symbols to soft symbols (rpps.sync.equalize.ProbeDFE): "layout" ("args"), "constellation"
    ("mapping"), "channel"
    (taps), "pre", "forward", "smooth", "data", "repeat", "scramble", "noise", "ridge"; `symbol pilots` removes the probes
    after it"""
    from ... import sync
    return _probes(m, "dfe", sync.equalize.ProbeDFE, ())

@register_sync_method("equalize", "mlse")
def _probe_mlse(m, rep, ctx):
    """From known probes, symbols to channel bits (rpps.sync.equalize.ProbeDemap), instead of `symbol pilots` and the
    constellation step: the settings of "dfe", "maxlog", and "detector": "mlse" (default) or "dfe". Transmitting it
    frames the bits on the constellation with the probes"""
    from ... import sync
    def make(layout, c, **kw):
        return sync.equalize.ProbeDemap(layout, c, method=m.get("detector", "mlse"), **kw)
    return _probes(m, "mlse", make, ("maxlog",))

def _training(m):
    """An LMS's "training": the symbols its first outputs should be: a list (numbers or [re, im]), a sequence with symbols
    (its name), or {"layout": <layout>, "data": n}: the known symbols the layout's first frame starts with"""
    t = m.get("training")
    if t is None:
        return None
    if isinstance(t, str):
        from ... import sequence
        s = sequence.load(t)
        if not hasattr(s, "symbols"):
            raise ConfigError(f"equalize lms: sequence {t!r} has no symbols to train on")
        return np.asarray(s.symbols)
    if isinstance(t, dict):
        from ...symbol.layout import load_layout
        f = load_layout(_need(t, "layout", "equalize lms training")).frame(0, t.get("data"))
        if not f.blocks or f.blocks[0][0]:
            raise ConfigError("equalize lms: the training layout's frame does not start with known symbols")
        n = int(np.argmin(f.known)) if not f.known.all() else f.total
        return f.values[:n]
    return np.array([_complex(v) for v in t])

@register_sync_method("equalize", "lms")
def _lms(m, rep, ctx):
    """The LMS, per symbol (second class, rpps.sync.loops.LMS): "taps", "mu", "constellation" (decisions after training),
    "training" (what outputs 0.. should be; output k is the input taps//2 symbols before it, once the centre tap leads)"""
    from ... import sync, symbol
    pts = symbol.load(m["constellation"]).points if "constellation" in m else None
    return sync.loops.LMS(points=pts, training=_training(m), **_given(m, ("taps", "mu")))

def _sync_one(kind, tx=None):
    """A sync kind with a single way to do it: make(m, ctx) -> the stage; tx(m) -> its transmit stages ([] none)"""
    def deco(make):
        def builder(_, spec, rep, ctx):
            m = _sync_method(kind, spec, ctx)
            return [(STAGE, make(m, ctx))], (tx(m) if tx is not None else []), rep
        builder.__doc__ = make.__doc__
        register_step("sync", kind)(builder)
        return make
    return deco

@register_step("sync", "burst")
def _burst(kind, spec, rep, ctx):
    """Per-burst demodulation (rpps.profile.burst): the stream cut into its bursts, the steps after this one built anew for
    each. {"sync": "burst", "factor": 6, "window_samples": 8, "min_s": 60e-6, "max_s": 3e-3, "tail": 0, "lead": 0} (rpps.sync.Burst's settings).
    Transmitting (rpps.profile.burst.BurstTxRunner, rpps.sync.BurstTx): "gap_s" between bursts, "ramp_s" power ramps,
    "Fs" the output rate (null: the bursts' own), "hop" carrier offsets [Hz] cycled burst by burst"""
    from ... import sync
    if rep is not None and rep != Rep.SAMPLES:
        raise ConfigError(f"sync burst: cuts samples, not {rep}")
    if any(k in spec for k in ("carriers", "plan", "by", "origin")): # Many carriers, a burst time plan (rpps.sync.plan)
        return _bursts(spec)
    op = sync.Burst(**_given(spec, (*_BURST_KEYS, "lead")))
    hop = spec.get("hop")
    if hop is not None and (not isinstance(hop, list) or not hop):
        raise ConfigError("sync burst: hop is a list of carrier offsets [Hz]")
    try:
        tx = sync.BurstTx(hop=hop, **_given(spec, ("Fs", "gap_s", "ramp_s")))
    except ValueError as e:
        raise ConfigError(f"sync burst: {e}") from None
    return [(STAGE, op)], [(STAGE, tx)], Rep.SAMPLES

_BURST_KEYS = ("factor", "window_samples:win", "min_s", "max_s", "percentile", "history_samples:history", "settle", "quiet", "tail")

def _bursts(spec):
    """{"sync": "burst", "carriers": [{"freq", "width"}, ...] | "plan": "<plan>", "origin": ticks, "by": "energy" |
    "plan", "tol": s, "lock": bursts, "margin": s, "pad": s kept either side of a burst}: bursts on many carriers,
    placed in a plan (rpps.sync.Bursts);
    transmitting, a plan places them (rpps.sync.PlanTx: "origin", "cf", "Fs", "ramp_s")"""
    from ... import sync, plan as _plan
    p = spec.get("plan")
    if isinstance(p, str):
        p = _plan.load(p) if p else None # ("": no plan, detection only)
    carriers = spec.get("carriers") or None # ([]: the plan's)
    try:
        op = sync.Bursts(carriers, p, spec.get("origin"), spec.get("by", "energy"), spec.get("tol"), spec.get("lock", 8),
                         spec.get("margin"), spec.get("oversample", 3.0), sps=spec.get("sps"), pad=spec.get("pad"),
                         **_given(spec, _BURST_KEYS))
        if p is not None:
            tx = sync.PlanTx(p, spec.get("origin") or 0.0, spec.get("cf", 0.0), spec.get("Fs"), spec.get("ramp_s", 0.0))
        else:
            tx = sync.BurstTx(spec.get("Fs"), spec.get("gap_s", 0.0), spec.get("ramp_s", 0.0),
                              [c["freq"] for c in carriers] if carriers else None)
    except ValueError as e:
        raise ConfigError(f"sync burst: {e}") from None
    return [(STAGE, op)], [(STAGE, tx)], Rep.SAMPLES

@register_step("sync", "preamble")
def _preamble(kind, spec, rep, ctx):
    """A burst's preamble (rpps.sync.Preamble): by its repetition ({"repeat": 16, "window": 128}), or by its waveform, made
    from its `word`'s bits (after `lead` bits) through the profile's own transmit side, from the
    steps after this one down to the symbol mapping (the profile builds it: rpps.profile.Profile._template). Timing
    {"method": "known", "anchor": <its name>} then places the symbols on what it found.
    "attach": true transmits it (Preamble.attach_tx) before every stream (burst): for a preamble no later step sends
    (a code insert step sends a word of its own)"""
    from ... import sync
    m = spec
    named = "word" in m
    if "map" in m: # The known symbols of a resource map: their samples after the first's prefix
        if named:
            raise ConfigError("sync preamble: a `map`'s symbols or a word, one of the two")
        r = _map(m, "sync preamble")
        l = _need(m, "symbols", "sync preamble")
        l = [l] if isinstance(l, int) else list(l)
        parts = [r.waveform(j) for j in l]
        parts[0] = parts[0][r.cp_of(l[0]):]
        offset = m.get("offset_samples", -(r.offset(l[0]) + r.cp_of(l[0]))) # (from the stream's first symbol, symbol 0)
        op = sync.Preamble(np.concatenate(parts), m.get("repeat"), m.get("window_samples"), m.get("search"), m.get("gate", 0.5),
                           offset, m.get("correct", False), m.get("id", "preamble"))
        return [(STAGE, op)], [], rep # (the map's own transmit side sends them: symbol carriers)
    if not named and "repeat" not in m:
        raise ConfigError("sync preamble: needs a `word`, a `map`, or a `repeat`")
    if m.get("attach") and not named:
        raise ConfigError("sync preamble: attach sends its waveform, made from a `word` (a repeat alone has none)")
    op = sync.Preamble(None, m.get("repeat"), m.get("window_samples"), m.get("search"), m.get("gate", 0.5),
                       m.get("offset_samples", 0), m.get("correct", False), m.get("id", "preamble"), pending=named)
    return [(STAGE, op)], [(STAGE, op.attach_tx())] if m.get("attach") else [], rep

def _find_period_tx(m):
    """What a `find_period` step writes into each period on transmit, where it says `send`"""
    send = m.get("send")
    if not send:
        return []
    from ... import sync
    from ...sequence.word import word_bits
    where = "sync find_period: send"
    check = m.get("check")
    unit = int(m.get("unit", 1 if check is not None else 8))
    period = int(_need(m, "period", "find_period"))*unit
    if send is True: # What the receiver looks for, where that is bits of known value
        markers = m.get("markers")
        if markers is not None:
            first = int(markers[0] if isinstance(markers, (list, tuple)) else markers)
            writes = [(range(unit), word_bits(first, unit, "msb"))]
        else:
            parts = check.get("all", [check]) if isinstance(check, dict) else []
            if not parts or any(not isinstance(c, dict) or "word" not in c for c in parts):
                raise ConfigError(f"{where}: what to write is not known from this step's `markers` or `check`; give it, "
                                  '[{"word": "0x...", "at": bit}]')
            writes = []
            for c in parts:
                word, bits, order = _word(c, where)
                for at in c.get("at", [0]):
                    writes.append((range(at, at + bits), word_bits(word, bits, order)))
    else:
        writes = []
        for c in send if isinstance(send, list) else [send]:
            word, bits, order = _word(c, where)
            if bits is None:
                writes.append((range(c.get("at", 0), c.get("at", 0) + len(word)), word))
            else:
                writes.append((range(c.get("at", 0), c.get("at", 0) + bits), word_bits(word, bits, order)))
    return [(ENCODE, sync.AlignTx(period, writes))]

@_sync_one("find_period", tx=_find_period_tx)
def _find_period(m, ctx):
    """Frames by markers that repeat every `period` items: their values (`markers`), a pattern over several periods
    (`pattern`: a list, or {"word": a definition}), or a check that only holds in place (`check`) (rpps.sync.Align). Markers
    are bytes and may come inverted; a check's period is in bits, as they are (`unit` 1, `polarity` false), unless it says.
    Transmitting, the step writes nothing unless it says `send`: true for the known bits it looks for (the first of its
    `markers`, a check's words), or the words to write, [{"word": "0x...", "at": the bit of the period}]"""
    from ... import sync
    pattern = m.get("pattern")
    if isinstance(pattern, dict): # {"word": a definition}: its bits, `unit` of them at each period
        from ... import sequence
        w, u = sequence.load(_need(pattern, "word", "find_period pattern")), m.get("unit", 8)
        if len(w.bits) % u:
            raise ConfigError(f"sync find_period: the word {pattern['word']!r} is {len(w.bits)} bits, not whole units of {u}")
        pattern = [int("".join("1" if b else "0" for b in w.bits[i:i + u]), 2) for i in range(0, len(w.bits), u)]
    check = m.get("check") is not None
    return sync.Align(_need(m, "period", "find_period"), markers=m.get("markers"), pattern=pattern,
                      unit=m.get("unit", 1 if check else 8), polarity=m.get("polarity", not check),
                      **_given(m, ( "id:name", "start", "publish", "check", "ok", "acquire_periods:acquire", "threshold", "misses",
                                   "stride")))

def _confirm(steps, beacon):
    """The function of a beacon's `confirm`: a block's samples (its symbols with their prefixes), the cell's identity and the FFT
    size to what the profile steps (a read of the block: NR's PBCH, an OFDM demodulator and a try) say of them, as the beacon
    definition's "confirm" reads it: {"values": {name: expression of n_fft}, "$name" in the steps (beside "$n_fft" and the
    identity's, "$pci"); "needs": a field the message that counts has; "result": {"block", "half", "scs": expressions of
    its fields}}. None where nothing checks"""
    said = beacon.confirm
    if said is None:
        raise ConfigError(f"sync beacon: the definition {beacon.name} has no \"confirm\" to read the steps by")
    made = {}

    def substitute(v, values):
        if isinstance(v, dict):
            return {k: substitute(x, values) for k, x in dict.items(v)}
        if isinstance(v, list):
            return [substitute(x, values) for x in v]
        return values.get(v, v) if isinstance(v, str) else v

    def confirm(samples, ident, n_fft):
        from ..profile import Profile
        from ...base.data import Data
        key = (int(ident), int(n_fft))
        prof = made.get(key)
        if prof is None:
            if len(made) >= 64:
                made.clear()
            values = {f"${k}": int(_config.evaluate(e, {"n_fft": key[1]})) for k, e in said.get("values", {}).items()}
            values.update({f"${beacon.fields['identity']}": key[0], "$n_fft": key[1]})
            prof = made[key] = Profile("beacon confirm", {"steps": substitute(steps, values)})
        rx = prof.rx()
        rx(Data(np.asarray(samples, np.complex64), Fs=float(n_fft)*beacon.scs, flush=True))
        for m in rx.take_messages():
            if m.crc_ok is not False and said["needs"] in m.fields:
                return {k: _config.evaluate(e, dict(m.fields)) for k, e in said["result"].items()}
        return None
    return confirm

@register_step("sync", "beacon")
def _beacon(kind, spec, rep, ctx):
    """A known primary that repeats, found and followed (rpps.sync.Beacon, config/beacon): samples cut into periods (or slots)
    from a first frame of the cell, each frame's number and the cell's identity published; receive only. "confirm": the
    steps of a read that places the frame (NR's PBCH), over a block's carriers"""
    from ... import sync
    if rep is not None and rep != Rep.SAMPLES:
        raise ConfigError(f"sync beacon: takes samples, not {rep}")
    params = {"scs": spec["scs"]} if "scs" in spec else {}
    beacon = sync.load_beacon(_need(spec, "name", "sync beacon"), **params)
    confirm = _confirm(spec["confirm"], beacon) if "confirm" in spec else None
    return [(STAGE, sync.Beacon(beacon, name=spec.get("id", "cell"),
                                confirm=confirm, **_given(spec, ("offset_hz:offset", "span_hz:span", "resolution_hz:resolution", "acquire_s:acquire", "misses:lose", "gate", "ident",
                                                                  "variant", "fc", "pattern"))))], [], Rep.SAMPLES

@register_step("sync", "cancel_tones")
@_one
def _cancel_tones(spec, ctx):
    """Tones estimated and subtracted, window by window (rpps.sync.CancelTones): a jammer, a carrier leaking, a spur.
    {"sync": "cancel_tones"}, or {"count": 1, "band": [-5e3, 5e3]}"""
    from ... import sync
    return sync.CancelTones(**_given(spec, ("count", "window_samples:win", "strength", "band")), name=spec.get("id", "tones"))

@register_step("sync", "spread")
@_one
def _spread(spec, ctx):
    """Chips aligned to a spreading code's symbols (rpps.sync.SpreadSync): {"sync": "spread", "sequence", "window", "pair",
    "hold", "lock"}"""
    from ... import sync
    return sync.SpreadSync(_need(spec, "sequence", "sync spread"), window=spec.get("window_symbols"),
                           name=spec.get("id", "spread_sync"), pair=bool(spec.get("pair", False)),
                           hold=spec.get("hold_windows"), lock=spec.get("lock"))

@register_step("sync", "startstop")
def _startstop(kind, spec, rep, ctx):
    """Asynchronous start-stop characters from real levels (rpps.sync.StartStop): {"sync": "startstop", "data": 5,
    "stop": 1.5, "mark": 1}; sps samples a bit (default the profile's). Transmits too (StartStopTx: "lead", "tail")"""
    from ... import sync
    m = _sync_method(kind, spec, ctx)
    sps = _sps(m, ctx, "sync startstop")
    common = _given(m, ("data", "parity", "stop", "mark"))
    try:
        rx = sync.StartStop(sps, name=m.get("id", "startstop"), **common)
        tx = sync.StartStopTx(sps, **common, **_given(m, ("lead", "tail")))
    except ValueError as e:
        raise ConfigError(f"sync startstop: {e}") from None
    return [(STAGE, rx)], [(STAGE, tx)], Rep.SYMBOLS

@register_sync_method("timing", "runs")
def _runs(m, rep, ctx):
    """Run-length timing of on-off keying (rpps.sync.RunTiming): {"sync": "timing", "method": "runs", "unit": [shortest, longest] dot in
    seconds, "on", "off", "skew", "smooth", "window", "gate", "group", "history"}. Transmits (RunTimingTx) with "sps", samples a
    unit, "ramp" and "hold"."""
    from ... import sync
    try:
        rx = sync.RunTiming(**_given(m, ("unit", "on", "off", "skew", "lead", "smooth", "window_s:window", "gate", "group", "history_runs:history", "id:name")))
        tx = [(STAGE, sync.RunTimingTx(_sps(m, ctx, "sync timing runs"), **_given(m, ("ramp", "hold"))))]
    except ValueError as e:
        raise ConfigError(f"sync timing runs: {e}") from None
    return [(STAGE, rx)], tx, Rep.SYMBOLS

@_sync_one("puncture_phase")
def _puncture_phase(m, ctx):
    """Where a punctured convolutional code's pattern starts, and the constellation's turn, found by re-encoding
    (rpps.sync.Puncture); the depuncturing itself is the code"""
    from ... import sync, code
    c = ctx["objects"].get("constellation") # The constellation step's: its turns tried with the offsets (an M-th power
    rot = None                               # carrier leaves the M-fold phase)
    if c is not None and m.get("rotations", True):
        from ...symbol.mapping import bit_rotations
        try:
            rot = bit_rotations(c.points, c.mapping.arr, c.bits_per_symbol)
        except Exception:
            rot = None
    return sync.Puncture(code.load(f'conv/{_need(m, "conv", "puncture_phase")}'), rotations=rot,
                         **_given(m, ("window_bits:window", "rails"))) # {"sync": "puncture_phase", "conv": "k7_171_133/3_4"}

def _map(m, where):
    """The resource map a step names ("map", with "args"; rpps.symbol.resource)"""
    from ... import symbol
    return symbol.load_map(_need(m, "map", where), **(m.get("args") or {}))

@register_sync_method("equalize", "pilots")
def _pilot_eq(m, rep, ctx):
    """The channel from a resource map's pilot and training cells, taken off, with weights (rpps.sync.PilotEqualizer):
    {"sync": "equalize", "method": "pilots", "map": "dvbt/2k", "args": {...}, "span_samples": [early, late], "snr": dB, "neighbors": n}"""
    from ... import sync
    return sync.PilotEqualizer(_map(m, "sync equalize pilots"), **_given(m, ("span_samples:span", "snr", "neighbors", "id:name")))

@register_sync_method("agc", "agc")
def _agc(m, rep, ctx):
    """The level by block estimation: "target", "window" (seconds), "log" (rpps.sync.AGC)"""
    from ... import sync
    if "mu" in m:
        raise ConfigError('agc: `mu` is the loop\'s rate; the AGC is block estimation: give `window` (seconds), or name '
                          'the loop ("method": "loop")')
    return sync.AGC(**_given(m, ("target", "window_s:window", "log", "min_gain", "max_gain")))

@_sync_one("quality")
def _quality(m, ctx):
    """Es/N0, Eb/N0 and EVM of locked symbols, published to est[name] (sync.quality.Monitor); the symbols pass unchanged.
    constellation: the definition they sit on (default: the one Acquire detected)"""
    from ... import sync, symbol
    pts = m.get("constellation")
    pts = None if pts is None else symbol.load(pts).points
    return sync.quality.Monitor(pts, **_given(m, ("bits", "rate", "history_symbols:history", "minimum", "id:name")))

register_step("sync", "ofdm")(_by_method("ofdm"))

@register_sync_method("ofdm", "cp")
def _ofdm_cp(m, rep, ctx):
    """OFDM symbol timing and fractional frequency from the cyclic prefix (sync.CPSync): before a wave ofdm step.
    "n_fft", "n_cp", or a resource "map" that says them"""
    from ... import sync
    if "map" in m:
        r = _map(m, "sync ofdm")
        n_fft, n_cp = r.n_fft, r.cp
    else:
        n_fft, n_cp = m.get("n_fft", 64), m.get("n_cp", 16)
    return sync.CPSync(n_fft, n_cp, **_given(m, ("window_s:window", "min_symbols", "snr", "bw", "gate", "id:name")))

@register_sync_method("ofdm", "pilots")
def _ofdm_pilots(m, rep, ctx):
    """The offset in whole subcarriers and the pilot pattern's phase from a map's pilot cells (sync.PilotAlign), after a
    wave ofdm step: "map", "args", "shifts", "window", "gate" """
    from ... import sync
    return sync.PilotAlign(_map(m, "sync ofdm"), **_given(m, ("shifts", "window_symbols:window", "gate", "id:name")))

@register_sync_method("ofdm", "frame")
def _ofdm_frame(m, rep, ctx):
    """Frames found by a map's reference symbol, the carrier offset taken off (sync.OFDMFrameSync), before a wave ofdm
    step: "map", "args", "symbol", "shifts", "gate", "track", "bw", "misses" """
    from ... import sync
    return sync.OFDMFrameSync(_map(m, "sync ofdm"), **_given(m, ("symbol", "shifts", "gate", "track_samples:track", "bw", "misses", "id:name")))

@register_sync_method("ofdm", "word")
def _ofdm_word(m, rep, ctx):
    """Frames found by words sent differentially in time on a map's data cells (sync.OFDMWordSync), after the whole
    carrier offset: "map", "args", "words" (each frame's, in turn), "at", "frame", "gate", "start", "where", "span_symbols", "values" """
    from ... import sync
    return sync.OFDMWordSync(_map(m, "sync ofdm"), _need(m, "words", "sync ofdm word"),
                             **_given(m, ("at", "frame", "gate", "start", "id:name", "where", "span_symbols:span", "values")))

@register_sync_method("ofdm", "preamble")
def _ofdm_preamble(m, rep, ctx):
    """Frames found by the preamble a map's "gap" holds, its signalling published (sync.RepeatedPreambleSync), before a
    wave ofdm step: "map", "args", "shifts", "gate", "match", "track", "misses", "select" """
    from ... import sync
    return sync.RepeatedPreambleSync(_map(m, "sync ofdm"), **_given(m, ("shifts", "gate", "match", "track_samples:track", "misses", "select", "id:name")))

_FRAME_KEYS = ("before", "length", "segments", "scale", "polarity", "cfo", "classify", "margin", "min_symbols", "count", "overlap", "period", "slack", "first", "best",
               "search", "confirm")

def frame_words(m, where="sync find_word"):
    """The preambles of a frame step: [(name, kind, value, fields)], kind "symbols" (a complex sequence: a Zadoff-Chu
    definition, the "zc" set) or "bits" (a word the profile maps to symbols through its transmit side). name None: the
    one preamble of `word`"""
    from ... import sequence
    def one(name, spec):
        if isinstance(spec, str):
            spec = {"word": spec}
        fields = dict(spec.get("fields", {}))
        if "parts" in spec: # Symbols one after another: complex sequences, and physical headers with their field values
            parts = []
            for part in spec["parts"]:
                if "header" in part:
                    from ...symbol import load_header
                    parts.append(load_header(part["header"]).encode_fields(part.get("values", {})))
                else:
                    _, kind, v, _ = one(name, part)
                    if kind != "symbols":
                        raise ConfigError(f"{where}: `parts` are headers and sequences of symbols, not words of bits")
                    parts.append(v)
            return (name, "symbols", np.concatenate(parts), fields)
        if given := word_name(spec):
            s = sequence.load(given, **(spec.get("args") or {}))
            if hasattr(s, "symbols"):
                return (name, "symbols", np.asarray(s.symbols), {**getattr(s, "fields", {}), **fields})
            if not hasattr(s, "bits") or not hasattr(s, "value"):
                raise ConfigError(f"{where}: {given!r} is neither a word nor complex symbols")
            return (name, "bits", np.asarray(s.bits, bool), fields)
        from ...sequence.word import word_bits
        w, bits, order = _word(spec, where)
        return (name, "bits", np.asarray(word_bits(w, bits, order), bool), fields)
    out = []
    if "word" in m:
        out.append(one(None, {k: m[k] for k in ("args", "word", "bits", "order") if k in m}))
    for name, spec in (m.get("words") or {}).items():
        out.append(one(str(name), spec))
    if m.get("zc"):
        from ...sequence import zadoff_chu
        z = m["zc"]
        n = int(_need(z, "length", f"{where} zc"))
        for u in _need(z, "roots", f"{where} zc"):
            for sh in z.get("shifts", [0]):
                out.append((f"{u}_{sh}", "symbols", zadoff_chu(u, n, sh), {"root": int(u), "shift": int(sh)}))
    if "unaligned" in m:
        out = _unaligned(out, m["unaligned"], where)
    if len(out) > 1 and any(n is None for n, *_ in out):
        raise ConfigError(f"{where}: one preamble (`word`) or named alternatives (`words`, `zc`), not both")
    return out

def _unaligned(words, b, where):
    """Each word of bits as `b` alternatives, one for every bit of a symbol it can start on: the whole symbols it then
    holds, the same number for all (a shorter template for one would score higher on data)"""
    if not isinstance(b, int) or isinstance(b, bool) or b < 2:
        raise ConfigError(f"{where}: `unaligned` is the bits a symbol, 2 or more, not {b!r}")
    out = []
    for name, kind, bits, fields in words:
        n = (len(bits) - (b - 1))//b*b
        if kind != "bits" or n < b:
            raise ConfigError(f"{where}: `unaligned` is for words of bits that hold a whole symbol wherever they start")
        out += [(f"{name or 'word'}+{o}", "bits", bits[o:o + n], fields) for o in range(b)]
    return out

def _modulated(m, words):
    """The words of a frame step as the samples of a continuous-phase modulation (`cpm`, `sps`, `trim`)"""
    from ... import wave
    mod = wave.cpm.load(m["cpm"])
    sps, trim = int(_need(m, "sps", "sync find_word with cpm")), int(m.get("trim", 2))
    out = []
    for name, kind, bits, fields in words:
        if kind != "bits" or len(bits) <= 2*trim*mod.bits_per_symbol:
            raise ConfigError(f"sync find_word: `cpm` modulates words of bits longer than the {trim} symbols trimmed off each end")
        y = mod.modulate(bits, sps)
        out.append((name, "symbols", y[trim*sps:(len(bits)//mod.bits_per_symbol - trim)*sps], fields))
    if not out:
        raise ConfigError("sync find_word: `cpm` modulates a word (`word`, `words`)")
    return out

def _frame_tx(m):
    """A frame step's transmit side: the pilot its frames are found by, sent beside the channel (`pilot`)"""
    if m.get("pilot") is None:
        return []
    from ... import sync
    from ._search import _pilot
    return [(STAGE, sync.PilotTx(_pilot(m["pilot"], "sync find_word"), m.get("id", "frame")))]

def _frame(m, ctx):
    """Frames by a known preamble among symbols: the one a physical header definition starts with ("header"); a
    `word` (bits, or a definition of complex symbols: a Zadoff-Chu); or alternatives, named
    (`words`: {name: a word, or {"word", "bits", "fields"}}) or a Zadoff-Chu set (`zc`: roots,
    length, shifts), the one found published as `word` with its fields. Words given as bits become symbols through the
    profile's own transmit side, from the steps after this one down to the symbol mapping
    (rpps.profile.Profile._template), so any rotation of the constellation is resolved by the word. Also `before`,
    `length`, `overlap`, `period`, `slack`, `first`, `best`, `segments`, `scale`, `polarity`, `classify` (rpps.sync.FrameSync).
    An alternative may be `parts` one after another, each a physical header's symbols ({"header", "values"}) or a complex
    sequence. `search`, `confirm`: a long preamble far under the noise, its carrier offset searched (rpps.sync.FrameSync). `args` also give a named `word`'s params.
    `layout` (with "args"): the preamble is the known symbols the layout's first frame starts with (its `data` set), or,
    "template": "frame", the layout's whole first frame, its data unknown (zero): pilots spread over a burst whose
    preamble alone is too short; "scramble" (as an equalizer's) turns it as it is sent. With `search` and `segments`
    for a carrier offset, and `best` or a `length`.
    `cpm` (a modulation, config/cpm, with `sps`): the step runs on oversampled samples, before any timing: its words (bits)
    are modulated and `trim` symbols (default 2) cut off each end, where the pulses of the unknown neighbours reach, so
    the template starts (trim - (L + 1)/2) symbols after the first word bit's own instant (L: the pulse's symbols);
    `before`, `length` and `period` are then in samples.
    Transmitting, the step sends nothing of its own, or with `pilot` ({"sequence", "args", "sps", "level_db", "turn"}) the
    pilot its frames are found by, added beside the channel from the stream's start (rpps.sync.PilotTx: cdma2000's).
    `unaligned` (the bits a symbol): a word of bits that may start on any bit of a symbol (framing laid over a bit stream
    that the modulator pairs up as it comes), looked for from each; a find_word step on the bits then finds the frame's
    first bit (`before`: 1 keeps the symbol it may start in)"""
    from ... import sync, symbol
    if "layout" in m:
        if {"header", "word", "words", "zc", "cpm"} & set(m):
            raise ConfigError("sync find_word: a `layout` gives the preamble itself, not with a header, word or sequence")
        from ...symbol.layout import load_layout
        f = load_layout(_layout(m, "sync find_word")).frame(0)
        template = m.get("template", "preamble")
        if template not in ("preamble", "frame") or ("scramble" in m and template != "frame"):
            raise ConfigError('sync find_word: a layout\'s "template" is "preamble" or "frame" (which takes a "scramble")')
        values = f.values
        if template == "frame":
            n = f.total
            turn = _scramble(m)
            if isinstance(turn, np.ndarray):
                values = values*np.resize(turn, n)
            elif turn is not None:
                values = values*np.exp(1j*np.deg2rad(turn._turns(np.arange(n))))
        else:
            n = f.total if f.known.all() else int(f.known.argmin())
        if not n or not np.any(values[:n]):
            raise ConfigError("sync find_word: the layout's frame does not start with known symbols")
        kw = dict(threshold=m.get("threshold"), max_length=m.get("max_length"), name=m.get("id", "frame"),
                  **{k: m[k] for k in _FRAME_KEYS if k in m})
        return sync.FrameSync(values[:n], **kw)
    words = frame_words(m)
    if bool(words) == ("header" in m):
        raise ConfigError("sync find_word: a `header`, or a word (`word`, `words`, `zc`), one of the two")
    kw = dict(threshold=m.get("threshold"), max_length=m.get("max_length"), name=m.get("id", "frame"),
              **{k: m[k] for k in _FRAME_KEYS if k in m})
    if words and "segments" not in m: # A word's length says how many parts it is correlated in (rpps.sync.FrameSync)
        kw["segments"] = "auto"
    if "cpm" in m:
        words = _modulated(m, words)
    if words:
        if any(kind == "bits" for _, kind, _, _ in words):
            return sync.FrameSync(None, None, pending=True, **kw) # (the profile makes the symbols)
        if words[0][0] is None:
            return sync.FrameSync(words[0][2], **kw)
        return sync.FrameSync({n: (v, f) for n, _, v, f in words}, **kw)
    h = symbol.load_header(m["header"])
    return sync.FrameSync(h.preamble, h.words() if m.get("publish_words", True) else None, gpu=m.get("gpu", False), **kw)

@_sync_one("inversion")
def _inversion(m, ctx):
    """Spectral inversion found by known symbols that turn, and the symbols conjugated back (rpps.sync.Inversion): the
    preamble of a physical header ("header"), or a complex `word`; `window`, `threshold`, `evidence`, `hold`"""
    from ... import sync, symbol
    if ("header" in m) == ("word" in m):
        raise ConfigError("sync inversion: a `header` or the `word` of complex symbols, one of the two")
    if "header" in m:
        known = symbol.load_header(m["header"]).preamble
    else:
        (_, kind, known, _), = frame_words({"word": m["word"]}, "sync inversion")
        if kind != "symbols":
            raise ConfigError(f"sync inversion: {m['word']!r} is a word of bits; it needs complex symbols")
    return sync.Inversion(known, **_given(m, ("window_symbols:window", "threshold", "evidence", "hold_symbols:hold")),
                          name=m.get("id", "inversion"))

def _delimiter(m):
    """The operator that finds a word of bits: a link header's preamble word, a word sequence, or one given inline"""
    from ... import sync
    if "header" in m:
        from ... import link
        pre = _config.read(_config.find("header", m["header"], "link")).get("preamble") or {}
        h = link.load(f"header/{m['header']}")
        word, bits, order = pre.get("word"), pre.get("bits"), h.order
        if "sequence" in pre: # (a word as sent: the bits)
            word, bits, order = _word({"word": pre["sequence"]}, "sync find_word")
        if word is None:
            raise ConfigError(f"sync find_word: {m.get('header')} has no preamble word")
    else:
        word, bits, order = _word(m, "sync find_word")
    return sync.Delimiter(word, bits, order, name=m.get("id", "delimiter"),
                          **_given(m, ("errors", "run", "length", "keep", "polarity", "stride")))

_ON_SYMBOLS = frozenset(("header", "layout", "args", "template", "scramble", "word", "bits", "order", "words", "publish_words",
    "unaligned", "zc", "cpm", "sps", "trim", "gpu", "pilot", "threshold", "max_length", *_FRAME_KEYS))
_ON_BITS = frozenset(("header", "word", "bits", "order", "errors", "run", "length", "keep", "insert",
    "restore", "tail", "polarity", "stride"))

@register_step("sync", "find_word")
def _find_word(kind, spec, rep, ctx):
    """Frames found by a known word, among symbols or among bits: what the step is given says which.
    On symbols: a physical header's preamble ("header"), a `word` (bits, or a definition of complex symbols), alternatives (`words`, `zc`) or a `layout`'s known symbols; words given as bits become symbols through the
    profile's own transmit side, so the word also resolves the constellation's rotation. `length` (symbols a frame),
    `period`, `before`, `polarity`, `classify`, `search` for a carrier offset, `cpm` to search oversampled samples,
    `unaligned` for a word that may start on any bit of a symbol (rpps.sync.FrameSync).
    On bits: the word is found (`errors` allowed, `polarity` for an inverted stream) and taken off, `length` bits a frame
    or up to the next word; transmitting, it is put before each frame (rpps.sync.Delimiter, rpps.code.Marker; `restore`,
    `tail` as `code insert`). `keep`: the word stays in the frame and nothing is inserted; "insert": false: taken off, and
    transmitted by some other step. A `header`'s preamble word is only found, the header sends it"""
    m = _sync_method(kind, spec, ctx)
    bits = _among_bits(spec, ctx.get("known", rep))
    bad = sorted(k for k in spec if k in (_ON_SYMBOLS | _ON_BITS) - (_ON_BITS if bits else _ON_SYMBOLS))
    if bad:
        raise ConfigError(f"sync find_word: {', '.join(bad)} {'is' if len(bad) == 1 else 'are'} for a word among "
                          f"{'symbols' if bits else 'bits'}, and the step is given {'bits' if bits else str(rep).lower()}")
    if not bits:
        return [(STAGE, _frame(m, ctx))], _frame_tx(m), rep
    if split_word(spec, ctx.get("known", rep)) is None:
        return [(STAGE, _delimiter(m))], [], rep
    # Built by itself (a profile's chain builds the two steps, and tells the second where a word of no fixed length is found)
    from ._transform import _code_marker
    rx, tx, gives = _code_marker({k: m[k] for k in _INSERTED if k in m})
    return [(STAGE, _delimiter({**m, "keep": True})), *rx], tx, gives

def _among_bits(spec, rep):
    if rep is None: # (the source's: bits, unless a key only a search among symbols has says otherwise)
        h = spec.get("header")
        if isinstance(h, str) and _config.find("header", h, "link") is None:
            return False
        return not (_ON_SYMBOLS - _ON_BITS) & set(spec)
    return rep in (Rep.CHANNEL, Rep.DATA, Rep.PACKETS)

_INSERTED = ("word", "bits", "order", "length", "restore", "tail")

def split_word(spec, rep):
    """A find_word step among bits that takes its word off, as the two steps a chain builds it as: the search with the word
    kept, under the step's id, and the `code insert` after it, "<id>.word". None for any other step"""
    if spec.get("sync") != "find_word" or not _among_bits(spec, rep):
        return None
    if spec.get("keep") or "header" in spec or spec.get("insert") is False:
        return None
    sid = str(spec.get("id", "find_word"))
    find = {k: v for k, v in spec.items() if k not in ("restore", "tail", "insert")}
    word = {"code": "insert", "id": f"{sid}.word", **{k: spec[k] for k in (*_INSERTED, "per_channel") if k in spec}}
    return {**find, "id": sid, "keep": True}, word

# ---- the keys these steps take (rpps._config.Key), checked when a profile loads

_PROBES = {"constellation": "str! the data's constellation", "mapping": "any its bit map", **LAYOUT,
    "scramble": "dict what data symbols are turned by", "channel": "int channel taps", "pre": "int of them early",
    "forward": "int forward taps", "data": "int data symbols a frame", "repeat": "bool the layout repeats",
    "alone": "bool each frame on its own", "smooth": "int channel estimates averaged", "noise": "float noise variance",
    "ridge": "float regularization"}
_GAIN = {"target": "float the output level", "log": "bool track the gain in dB", "min_gain": "float smallest gain",
    "max_gain": "float largest gain"}
_WORD = {"word": "int|str the word: 0x or 0b digits, a definition's name (config/sequence), or a number with `bits`",
    "bits": "int its length, of a word given as a number",
    "order": "str{msb,lsb} bit order"}

# ---- the methods that are one class: their keys are its arguments, the defaults its own (rpps.profile.steps._core)

sync_class("timing", "oerder_meyr", "sync.time.OerderMeyr",
    """Oerder & Meyr, block estimation tracked across windows (rpps.sync.time.OerderMeyr).""",
    {"sps": SPS, **WINDOW, "bw": BW, "gate": GATE, "clock": "float|bool track the clock",
    "gpu": "bool on the GPU", "out": "int samples given a symbol (by default the \"sps\" of an equalizer right after it, else 1)", "sequence": "str a spreading code: the line is the despread power's, a code symbol long (chips filtered with no excess bandwidth have none of their own)"}, rename={"sequence": "code", "window_s": "window"})

sync_class("timing", "mm", "sync.loops.MM",
    """Mueller & Muller, a per-symbol loop (second class, rpps.sync.loops.MM): "alpha" (loop gain), "interp"
    (interpolation factor), "biphase" (Manchester symbols, timed on their mid-symbol transition: RDS)""",
    {"alpha": "float loop gain", "interp": "int interpolation", "biphase": "bool Manchester symbols"}, ted="mm")

sync_class("timing", "gardner", "sync.loops.MM",
    """Gardner, a per-symbol loop (second class, rpps.sync.loops.MM): "alpha" (loop gain)""",
    {"alpha": "float loop gain"}, ted="gardner")

sync_class("timing", "tll", "sync.loops.TLL",
    """A timing locked loop (second class, rpps.sync.loops.TLL): "bw" (of the symbol rate), "damping", "ted" (zx, el)""",
    {"sps": SPS, "loop_bw": "float loop bandwidth, of the symbol rate", "damping": "float damping",
    "ted": "str{zx,el} the detector"}, rename={"loop_bw": "bw"}, profile_sps=True)

sync_class("timing", "mat", "sync.time.MatTrack",
    """The matched filter and timing in one (rpps.sync.time.MatTrack): the profile fuses the `wave shape` step's matched
    filter into it. "gpu": true evaluates it on the GPU of rpps._accel.gpu()""",
    {"sps": SPS, **WINDOW, "bw": BW, "delta": "float the energy search's step", "grid": "int instants a symbol",
    "gate": GATE, "misses": "int windows off before it acquires again", "group": "int windows a batch",
    "gpu": "bool on the GPU"}, rename={"window_s": "window", "misses": "relock"})

sync_class("timing", "known", "sync.time.Known",
    """Known timing; `anchor`: the name of a preamble step whose find starts the symbol grid (one grid per burst)""",
    {"sps": SPS, "anchor": "str the preamble step whose find starts the grid"}, profile_sps=True)

declare("sync", "equalize", {"args": "dict the layout's params"})

for _kind in ("timing", "carrier", "agc", "ofdm", "squelch"):
    declare("sync", _kind, {})

declare_methods("timing",
    fixed={"sps": SPS, "offset_samples": "float the first sample taken"},
    preamble={"sps": SPS, "args": ARGS, "word": "int|str the preamble's word: 0x or 0b digits, a definition's name, or a number with `bits`", "bits": "int its length, of a word given as a number",
    "order": "str{msb,lsb} bit order", "gate": "float the correlation coefficient a find needs",
    "hold_symbols": "int symbols only a stronger find moves the grid (the longest frame)",
    "pairs": "bool pulse position bits follow the word, decided as a sequence",
    "above": "float a find's pulses are this many times the quiet level, of an on-off envelope (left out: not checked)"})

declare_methods("carrier",
    mpower={"order": "int the power", "offset": "float the constellation's angle in it",
    "constellation": "str the definition `offset` comes from", "shape": "str or a generated shape",
    **WINDOW, "bw": BW, "gate": GATE, "misses": "int windows off before it acquires again",
    "acquire_symbols": "int symbols the acquisition searches", "group": "int windows a batch",
    "max_frequency": "float the acquisition's search, cycles per symbol"},
    dd={"constellation": "str! the points decided on", "window_symbols": "int symbols a window", "bw": BW},
    pilots={**LAYOUT, "data": "int data symbols a frame", "pilots": "any whether the layout's pilots are sent",
    "lead": "float a position before the payload where the phase is 0", "repeat": "bool the layout repeats",
    "search": "any search for the frame start"},
    staggered={"sequence": "str the code whose symbol the preamble repeats", "index": "int that symbol's index",
    "word": "str or the unique word sent on both rails at once", "opposite": "bool the signal carries Q inverted",
    "gate": GATE},
    none={})

declare_methods("timing",
    runs={"unit": "list [shortest, longest] dot [s]", "on": "list mark lengths", "off": "list space lengths",
    "skew": "float units marks are held on past their end", "lead": "int units of silence given before the first mark", "smooth": "float smoothing", "window_s": "float seconds", "gate": GATE, "group": "int runs a step",
    "history_runs": "int runs kept", "sps": SPS, "ramp": "float transmit ramp", "hold": "float units a mark is held on, transmitting"})

declare_methods("equalize",
    ls={"constellation": "str! the points decided on", "taps": "int taps", **WINDOW, "iters": "int passes a window",
    "blend": "float how much of a new window's taps", "gate": GATE,
    "blind": "bool constant modulus until the eye opens", "blind_iters": "int its passes",
    "scramble": "dict what data symbols are turned by", "layout": "str|dict known symbols to train on",
    "args": "dict the layout's params", "feedback": "int decision feedback taps", "data": "int data symbols a frame",
    "repeat": "bool the layout repeats", "sps": "int input samples a symbol (2: T/2 taps)"},
    pilots={**MAP, "span_samples": "list [early, late] channel spread", "snr": "float assumed SNR [dB]",
    "neighbors": "int pilots a cell reads"},
    dfe=_PROBES,
    mlse={**_PROBES, "maxlog": "bool max-log soft output", "detector": "str{mlse,dfe} the detector"},
    lms={"taps": "int taps", "mu": "float step size", "constellation": "str decisions after training",
    "training": "str|list|dict the first outputs"})

declare_methods("agc",
    agc={**_GAIN, "window_s": "float seconds an estimate spans", "mu": "any refused: the loop's setting"})

declare_methods("ofdm",
    cp={"map": "str|dict the resource map (or n_fft, n_cp)", "args": ARGS, "n_fft": "int FFT size", "n_cp": "int prefix",
    **WINDOW, "snr": "float assumed SNR [dB]", "bw": BW, "gate": GATE},
    pilots={**MAP, "shifts": "int subcarriers searched either way", "window_symbols": "int symbols", "gate": GATE},
    frame={**MAP, "symbol": "int the reference symbol", "shifts": "int subcarriers searched", "gate": GATE,
    "track_samples": "int samples tracked either way", "bw": BW, "misses": "int before it searches again"},
    preamble={**MAP, "shifts": "int subcarriers searched", "gate": GATE, "match": "float the signalling's match",
    "track_samples": "int samples tracked", "misses": "int before it searches again",
    "select": "any which signalling is taken"},
    word={**MAP, "words": "any! the words sent, frame by frame", "at": "int symbol", "frame": "int symbols a frame",
    "gate": GATE, "start": "str the word frames start with", "where": "any the cells",
    "span_symbols": "int symbols a word", "values": "any the words' values"})

declare_merged(
    find_word={"errors": "int bits: bit errors allowed", "run": "int bits: right bits in a row a match also needs",
    "keep": "bool bits: the word stays in the frame", "insert": "bool bits: false when another step transmits the word",
    "restore": "any bits: put back the word not sent", "tail": "dict bits, transmitting: a word after each frame",
    "stride": "int bits between the places it may start",
    "header": "str the physical header whose preamble (bits: the link header whose preamble word)", "layout": "str|dict or a layout's known symbols",
    "args": "dict the layout or sequence params", "template": "str{preamble,frame} the layout's part",
    "scramble": "dict how the layout's frame is turned", **_WORD, "word": "int|str|list the word: 0x or 0b digits, a definition's name (bits or complex symbols), or a number with `bits`",
    "words": "dict or named alternatives, each a word", "unaligned": "int bits a symbol: the word may start on any of them", "zc": "dict or a Zadoff-Chu set: length, roots, shifts",
    "cpm": "str the modulation words are sent with", "sps": SPS, "trim": "int symbols cut off a CPM word",
    "publish_words": "bool publish the header's words", "gpu": "bool on the GPU",
    "pilot": "dict transmit: the pilot the frames are found by, beside the channel (sequence, sps, level_db, turn)",
    "threshold": "float the correlation a frame needs", "max_length": "int the longest frame",
    "before": "int|dict symbols of the frame before the word (a dict: of each of `words`)", "length": "int symbols a frame (bits: bits a frame)",
    "segments": "int|str|list parts correlated apart (\"auto\", or where each ends)", "scale": "bool scale the symbols by the word",
    "polarity": "bool match the inverted word too", "cfo": "any take off a frequency offset",
    "classify": "list constellations told apart", "margin": "float how much better the best must be",
    "min_symbols": "int to classify with", "count": "int frames published", "overlap": "bool a word inside a frame starts one",
    "period": "int symbols between words", "slack": "int around the period", "first": "int the first symbol searched",
    "best": "bool the best in each period", "search": "any carrier offsets searched", "confirm": "any frames to confirm"},
    find_period={"send": "bool|list|dict transmit: the bits written into each period (true: those it looks for)", "period": "int! items between markers", "markers": "any the markers", "pattern": "any or a pattern",
    "unit": "int items a unit", "polarity": "bool find inverted ones too",
    "start": "str which marker starts", "publish": "any publish the frames", "check": "str|dict a check instead",
    "ok": "float the share that must pass", "acquire_periods": "int periods to lock", "threshold": "float match needed",
    "misses": "int before it searches again", "stride": "int items between tries"},
    puncture_phase={"conv": "str! the punctured code", "window_bits": "int bits a decision", "rotations": "bool try the turns",
    "rails": "bool offset QPSK: try either rail a symbol late too"},
    quality={"constellation": "str the points (default: the detected)", "bits": "int bits a symbol",
    "rate": "float code rate", "history_symbols": "int symbols kept", "minimum": "int needed"},
    inversion={"header": "str a physical header's preamble", "word": "str or complex symbols, by their definition's name", "window_symbols": "int symbols",
    "threshold": "float match needed", "evidence": "float to decide", "hold_symbols": "int symbols held"},
    startstop={"sps": SPS, "data": "int data bits", "parity": "str parity", "stop": "float stop bits", "mark": "float mark level", "lead": "float transmit", "tail": "float transmit"})

declare_steps("sync",
    cancel_tones={"count": "int tones a window at most", "window_samples": "int samples a window",
                  "strength": "float a line over the floor around it", "band": "list [low, high] looked in [Hz]"},
    burst={"factor": "float detection over the floor", "window_samples": "int samples smoothed", "min_s": "float shortest [s]",
    "max_s": "float longest [s]", "percentile": "float the floor's", "history_samples": "int samples kept",
    "settle": "int samples before", "quiet": "float end of a burst", "tail": "int samples after", "lead": "int samples before the first window above the threshold",
    "hop": "list transmit: carrier offsets cycled", **BURST_TX, "carriers": "list [{freq, width}]",
    "plan": "str|dict the burst time plan", "by": "str{energy,plan} what finds bursts", "origin": "float ticks",
    "tol": "float timing tolerance [s]", "lock": "int bursts to lock", "margin": "float seconds around a slot",
    "oversample": "float rate, in widths", "sps": "float samples a symbol", "pad": "float seconds kept around",
    "cf": "float the plan's centre [Hz]"},
    preamble={"args": ARGS, "word": "int|str the word: 0x or 0b digits, a definition's name, or a number with `bits`", "bits": "int its length, of a word given as a number", "order": "str{msb,lsb} bit order",
    "lead": "list bits before it", "repeat": "int samples it repeats with", "window_samples": "int samples",
    "search": "int|list samples searched", "gate": GATE, "offset_samples": "int samples to the frame",
    "correct": "bool take off the carrier offset", "attach": "bool transmit it",
    "map": "str|dict a resource map's symbols", "args": ARGS, "symbols": "int|list which of them"},
    beacon={"name": "str! the beacon definition (config/beacon)", "offset_hz": "float carrier offset",
    "span_hz": "float searched", "resolution_hz": "float step", "acquire_s": "float seconds",
    "misses": "int misses before it searches again", "gate": "float the primary's correlation a period needs",
    "ident": "int the cell wanted (-1: the strongest)", "variant": "str the layout (auto: the secondary says)",
    "scs": "float the subcarrier spacing [Hz], where the definition takes it",
    "fc": "float the block's absolute frequency [Hz], where known", "pattern": "str the candidate blocks' pattern",
    "confirm": "list the steps of the read that places the frame (\"$pci\", \"$nfft\", \"$back\", \"$block\": the cell's identity, the FFT size, the window's start, the block's items)"},
    spread={"sequence": "str! a chip sequence or waveform set", "window_symbols": "int symbols an estimate takes",
    "pair": "bool chips even on I, odd on Q (complex chips at half rate)",
    "hold_windows": "int windows running on one offset after which it stays for the stream (else followed for ever)",
    "lock": "list the waveform indices of a frame's first symbols (preamble and delimiter): the offset is taken at each frame where they are read"})

sync_class("carrier", "ff", "sync.phase.FFCarrier",
    "",
    {"window_symbols": "int symbols"}, rename={"window_symbols": "window"})

sync_class("carrier", "costas", "sync.loops.Costas.from_bandwidth",
    """The Costas loop, per symbol (second class, rpps.sync.loops.Costas): "bw" (of the symbol rate), "order" """,
    {"loop_bw": "float loop bandwidth, of the symbol rate", "order": "int 2, 4 or 8"}, rename={"loop_bw": "bw"}, bw=0.01, order=4)

sync_class("equalize", "cma", "sync.loops.CMA",
    "",
    {"taps": "int taps", "mu": "float step size"}, mu=0.01)

sync_class("agc", "loop", "sync.loops.AGC",
    """The gain followed sample by sample, second class (rpps.sync.loops.AGC): "target", "mu", "log" """,
    {**_GAIN, "mu": "float the loop's rate"})

sync_class("agc", "peak", "sync.PeakAGC",
    """The gain from the peak, followed at once (bursts, on-off keying)""",
    {"target": "float the output level", "decay": "float how the peak falls"})

sync_class("squelch", "power", "sync.Squelch",
    """Silence while the power is under a threshold (rpps.sync.Squelch)""",
    {"threshold_db": "float opens above", "hysteresis_db": "float closes this far below", "alpha": "float smoothing",
    "relative": "bool the thresholds are under the level the signal has had", "hold_samples": "float samples that level is held", "window_samples": "int samples the relative level is averaged over"}, rename={"hold_samples": "hold", "window_samples": "window"})

sync_class("squelch", "noise", "sync.NoiseSquelch",
    """Silence an FM discriminator's output while it is noise: its power above `cutoff` [Hz] (rpps.sync.NoiseSquelch)""",
    {"cutoff": "float the level is measured above [Hz] (default: 1.5 symbol rates)",
    "threshold_db": "float opens under (dB re the deviation squared)", "hysteresis_db": "float closes this far over",
    "span_symbols": "float symbols the level is averaged over"}, rename={"span_symbols": "span"})
