"""sync steps (receive only) and the methods of the sync kinds that have them"""
import numpy as np

from ... import _config
from ...base.types import Rep
from ...errors import ConfigError
from ._core import STAGE, register_step, register_sync_method, _by_method, _sync_method, _need, _given, _complex, _word, _one, ARGS, NAME, SPS, MAP, LAYOUT, WINDOW, BW, GATE, BURST_TX, declare, declare_steps, declare_methods, declare_merged

def _layout_source(spec):
    """The layout file of an equalizer step (its load arguments' definition), None when the step names none"""
    ref = dict.get(spec, "layout")
    return _config.find("layout", ref) if isinstance(ref, str) else None

for _kind in ("timing", "carrier", "equalize", "agc", "squelch"):
    register_step("sync", _kind, *(("args", _layout_source) if _kind == "equalize" else ()))(_by_method(_kind))

def _sps(m, ctx, where):
    sps = m.get("sps", ctx["params"].get("sps"))
    return _need({"sps": sps}, "sps", where) if sps is None else sps

@register_sync_method("timing", "oerder_meyr")
def _om(m, rep, ctx):
    """Oerder & Meyr, block estimation tracked across windows (rpps.sync.time.OerderMeyr)."""
    from ... import sync
    return sync.time.OerderMeyr(m.get("sps"), m.get("window", 1e-3), m.get("min_symbols", 2048), m.get("bw", 0.25),
                                m.get("gate", 2.0), m.get("name", "timing"), m.get("clock", True),
                                m.get("gpu", False), code=m.get("sequence"))

@register_sync_method("timing", "mm")
def _mm(m, rep, ctx):
    """Mueller & Muller, a per-symbol loop (second class, rpps.sync.loops.MM): "alpha" (loop gain), "interp"
    (interpolation factor), "biphase" (Manchester symbols, timed on their mid-symbol transition: RDS)"""
    from ... import sync
    return sync.loops.MM(m.get("alpha", 0.3), interp=m.get("interp", 32), biphase=m.get("biphase", False), ted="mm")

@register_sync_method("timing", "gardner")
def _gardner(m, rep, ctx):
    """Gardner, a per-symbol loop (second class, rpps.sync.loops.MM): "alpha" (loop gain)"""
    from ... import sync
    return sync.loops.MM(m.get("alpha", 0.3), ted="gardner")

@register_sync_method("timing", "tll")
def _tll(m, rep, ctx):
    """A timing locked loop (second class, rpps.sync.loops.TLL): "bw" (of the symbol rate), "damping", "ted" (zx, el)"""
    from ... import sync
    return sync.loops.TLL(m.get("sps", ctx["params"].get("sps")), m.get("bw", 0.01), m.get("damping", 0.7071),
                          m.get("name", "timing"), m.get("ted", "zx"))

@register_sync_method("timing", "mat")
def _mat(m, rep, ctx):
    """The matched filter and timing in one (rpps.sync.time.MatTrack): the profile fuses the `wave shape` step's matched
    filter into it. "gpu": true evaluates it on the GPU of rpps._accel.gpu()"""
    from ... import sync
    return sync.time.MatTrack(m.get("sps"), m.get("window", 1e-3), m.get("min_symbols", 2048), m.get("bw", 0.25),
                              m.get("delta"), m.get("grid", 16), m.get("gate", 0.02), m.get("relock", 4), m.get("group", 16),
                              m.get("gpu", False), m.get("name", "timing"))

@register_sync_method("timing", "known")
def _known(m, rep, ctx):
    """Known timing; `anchor`: the name of a preamble step whose find starts the symbol grid (one grid per burst)"""
    from ... import sync
    return sync.time.Known(m.get("sps", ctx["params"].get("sps")), anchor=m.get("anchor"))

@register_sync_method("timing", "preamble")
def _preamble_timing(m, rep, ctx):
    """Frames sent whenever there is one: the symbol grid placed anew at every preamble found (a `sequence` word, or
    `word` + `bits`: its bits are the symbols' levels) and the frame's start published, as sync delimit does
    (rpps.sync.time.PreambleTiming). `pairs`: pulse position bits follow (one of each two symbols on), decided as a
    sequence over the `hold` symbols of a frame. `above`: of an on-off envelope, a find's pulses are this many times the
    receiver's quiet level, or it is noise"""
    from ... import sync
    word, bits, order = _word(m, "timing preamble")
    if bits: # inline: a number and its length
        value = int(word, 0) if isinstance(word, str) else int(word)
        word = [value >> k & 1 for k in (range(bits - 1, -1, -1) if order == "msb" else range(bits))]
    return sync.time.PreambleTiming(word, m.get("sps", ctx["params"].get("sps")), m.get("gate"), m.get("hold", 0),
                                     m.get("name", m.get("id", "preamble")),
                                     m.get("pairs", False), m.get("above"))

@register_sync_method("timing", "fixed")
def _fixed(m, rep, ctx):
    """Every `sps`-th sample from sample `offset`, as symbols: instants that are known (a grid frames were cut on); a
    `sps` that is not whole reads between the samples (linearly)"""
    from ... import signal
    sps, offset = float(_sps(m, ctx, "fixed timing")), m.get("offset", 0)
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
    return sync.PilotPhase(_layout(m, "carrier pilots"), **_given(m, ("data", "pilots", "lead", "name", "repeat", "search")))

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
    return sync.phase.MPower(order, offset, m.get("window", 1e-3), m.get("min_symbols", 1024), m.get("bw", 0.25),
                             m.get("gate", 3.0), m.get("relock", 4), m.get("name", "carrier"),
                             m.get("acquire", 16384), m.get("group", 16), m.get("max_frequency"))

@register_sync_method("carrier", "costas")
def _costas(m, rep, ctx):
    """The Costas loop, per symbol (second class, rpps.sync.loops.Costas): "bw" (of the symbol rate), "order" """
    from ... import sync
    return sync.loops.Costas.from_bandwidth(m.get("bw", 0.01), order=m.get("order", 4))

@register_sync_method("carrier", "dd")
def _dd(m, rep, ctx):
    """From decisions on a constellation, block estimation (rpps.sync.phase.DDCarrier): "constellation" (a name),
    "window" (symbols)"""
    from ... import sync, symbol
    _need(m, "constellation", "carrier dd")
    return sync.phase.DDCarrier(symbol.load(m["constellation"]).points, m.get("window", 32), m.get("bw", 0.25), m.get("name", "carrier"))

@register_sync_method("carrier", "ff")
def _ff(m, rep, ctx):
    from ... import sync
    return sync.phase.FFCarrier(m.get("window", 64))

register_sync_method("carrier", "none")(lambda m, rep, ctx: None) # The carrier is already off, or no estimator fits yet

@register_sync_method("equalize", "ls")
def _ls(m, rep, ctx):
    """Block least squares per window (rpps.sync.equalize.BlockLS): "constellation", "taps", "window", "blind" (constant
    modulus until the eye opens); known symbols to train on: "layout" (rpps.symbol.layout; "data", "repeat", "scramble");
    "feedback" taps (decision feedback)"""
    from ... import sync, symbol
    try:
        return sync.equalize.BlockLS(symbol.load(_need(m, "constellation", "equalize ls")), m.get("taps", 7),
                                     m.get("window", 1e-3), m.get("min_symbols", 1024), m.get("iters", 3), m.get("blend", 0.5),
                                     m.get("gate", 0.5), m.get("name", "equalizer"), m.get("blind", False),
                                     m.get("blind_iters", 8), scramble=_scramble(m),
                                     **_given(m, ("layout", "feedback", "data", "repeat", "sps")))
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
                    **_given(m, ("channel", "pre", "forward", "data", "repeat", "alone", "smooth", "noise", "ridge", "name", *extra)))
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
    return sync.loops.LMS(m.get("taps", 11), m.get("mu", 0.01), points=pts, training=_training(m))

@register_sync_method("equalize", "cma")
def _cma(m, rep, ctx):
    from ... import sync
    return sync.loops.CMA(m.get("taps", 11), m.get("mu", 0.01))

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
    each. {"sync": "burst", "factor": 6, "win": 8, "min_s": 60e-6, "max_s": 3e-3, "tail": 0, "lead": 0} (rpps.sync.Burst's settings).
    Transmitting (rpps.profile.burst.BurstTxRunner, rpps.sync.BurstTx): "gap_s" between bursts, "ramp_s" power ramps,
    "Fs" the output rate (null: the bursts' own), "hop" carrier offsets [Hz] cycled burst by burst"""
    from ... import sync
    if rep is not None and rep != Rep.SAMPLES:
        raise ConfigError(f"sync burst: cuts samples, not {rep}")
    if any(k in spec for k in ("carriers", "plan", "gate", "origin")): # Many carriers, a burst time plan (rpps.sync.plan)
        return _bursts(spec)
    op = sync.Burst(spec.get("factor", 6.0), spec.get("win", 100), spec.get("min_s", 0.0), spec.get("max_s"),
                    spec.get("percentile", 20), spec.get("history", 1 << 17), spec.get("settle", 512), spec.get("quiet", 3.0),
                    spec.get("tail", 0), spec.get("lead", 0))
    hop = spec.get("hop")
    if hop is not None and (not isinstance(hop, list) or not hop):
        raise ConfigError("sync burst: hop is a list of carrier offsets [Hz]")
    try:
        tx = sync.BurstTx(spec.get("Fs"), spec.get("gap_s", 0.0), spec.get("ramp_s", 0.0), hop)
    except ValueError as e:
        raise ConfigError(f"sync burst: {e}") from None
    return [(STAGE, op)], [(STAGE, tx)], Rep.SAMPLES

_BURST_KEYS = ("factor", "win", "min_s", "max_s", "percentile", "history", "settle", "quiet", "tail")

def _bursts(spec):
    """{"sync": "burst", "carriers": [{"freq", "width"}, ...] | "plan": "<plan>", "origin": ticks, "gate": "energy" |
    "plan", "tol": s, "lock": bursts, "margin": s, "pad": s kept either side of a burst}: bursts on many carriers,
    placed in a plan (rpps.sync.Bursts);
    transmitting, a plan places them (rpps.sync.PlanTx: "origin", "cf", "Fs", "ramp_s")"""
    from ... import sync, plan as _plan
    p = spec.get("plan")
    if isinstance(p, str):
        p = _plan.load(p) if p else None # ("": no plan, detection only)
    carriers = spec.get("carriers") or None # ([]: the plan's)
    try:
        op = sync.Bursts(carriers, p, spec.get("origin"), spec.get("gate", "energy"), spec.get("tol"), spec.get("lock", 8),
                         spec.get("margin"), spec.get("oversample", 3.0), sps=spec.get("sps"), pad=spec.get("pad"),
                         **{k: spec[k] for k in _BURST_KEYS if k in spec})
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
    from bits (a `sequence` word, or `word` + `bits`, after `lead` bits) through the profile's own transmit side, from the
    steps after this one down to the symbol mapping (the profile builds it: rpps.profile.Profile._templates). Timing
    {"method": "known", "anchor": <its name>} then places the symbols on what it found.
    "attach": true transmits it (Preamble.attach_tx) before every stream (burst): for a preamble no later step sends
    (a marker step sends a word of its own)"""
    from ... import sync
    m = spec
    named = "sequence" in m or "word" in m
    if "map" in m: # The known symbols of a resource map: their samples after the first's prefix
        if named:
            raise ConfigError("sync preamble: a `map`'s symbols or a word, one of the two")
        r = _map(m, "sync preamble")
        l = _need(m, "symbols", "sync preamble")
        l = [l] if isinstance(l, int) else list(l)
        parts = [r.waveform(j) for j in l]
        parts[0] = parts[0][r.cp_of(l[0]):]
        offset = m.get("offset", -(r.offset(l[0]) + r.cp_of(l[0]))) # (from the stream's first symbol, symbol 0)
        op = sync.Preamble(np.concatenate(parts), m.get("repeat"), m.get("window"), m.get("search"), m.get("gate", 0.5),
                           offset, m.get("correct", False), m.get("name", "preamble"))
        return [(STAGE, op)], [], rep # (the map's own transmit side sends them: symbol carriers)
    if not named and "repeat" not in m:
        raise ConfigError("sync preamble: needs a `sequence` (or `word` and `bits`), a `map`, or a `repeat`")
    if m.get("attach") and not named:
        raise ConfigError("sync preamble: attach sends its waveform, made from a `sequence` or `word` (a repeat alone has none)")
    op = sync.Preamble(None, m.get("repeat"), m.get("window"), m.get("search"), m.get("gate", 0.5),
                       m.get("offset", 0), m.get("correct", False), m.get("name", "preamble"), pending=named)
    return [(STAGE, op)], [(STAGE, op.attach_tx())] if m.get("attach") else [], rep

@_sync_one("align")
def _align(m, ctx):
    from ... import sync
    pattern = m.get("pattern")
    if isinstance(pattern, dict): # {"sequence": a word}: its bits, `unit` of them at each period
        from ... import sequence
        w, u = sequence.load(_need(pattern, "sequence", "align pattern")), m.get("unit", 8)
        if len(w.bits) % u:
            raise ConfigError(f"sync align: the word {pattern['sequence']!r} is {len(w.bits)} bits, not whole units of {u}")
        pattern = [int("".join("1" if b else "0" for b in w.bits[i:i + u]), 2) for i in range(0, len(w.bits), u)]
    return sync.Align(_need(m, "period", "align"), markers=m.get("markers"), pattern=pattern, unit=m.get("unit", 8),
                      polarity=m.get("polarity", True), name=m.get("name", "align"), start=m.get("start", "any"),
                      publish=m.get("publish", False), **_given(m, ("check", "ok", "acquire", "threshold", "misses", "stride")))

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
                                confirm=confirm, **_given(spec, ("offset", "span", "resolution", "acquire", "lose", "gate", "ident",
                                                                  "variant", "fc", "pattern"))))], [], Rep.SAMPLES

@register_step("sync", "skip")
@_one
def _skip(spec, ctx):
    """The first "count" bits left out: where a code's words start, when known (rpps.sync.Skip)"""
    from ... import sync
    return sync.Skip(_need(spec, "count", "sync skip"))

@register_step("sync", "cancel_tones")
@_one
def _cancel_tones(spec, ctx):
    """Tones estimated and subtracted, window by window (rpps.sync.CancelTones): a jammer, a carrier leaking, a spur.
    {"sync": "cancel_tones"}, or {"count": 1, "band": [-5e3, 5e3]}"""
    from ... import sync
    return sync.CancelTones(**_given(spec, ("count", "win", "strength", "band")), name=spec.get("id", "tones"))

@register_step("sync", "spread")
@_one
def _spread(spec, ctx):
    """Chips aligned to a spreading code's symbols (rpps.sync.SpreadSync): {"sync": "spread", "sequence", "window", "pair",
    "hold"}"""
    from ... import sync
    return sync.SpreadSync(_need(spec, "sequence", "sync spread"), window=spec.get("window"),
                           name=spec.get("id", "spread_sync"), pair=bool(spec.get("pair", False)),
                           hold=spec.get("hold"))

@register_step("sync", "startstop")
def _startstop(kind, spec, rep, ctx):
    """Asynchronous start-stop characters from real levels (rpps.sync.StartStop): {"sync": "startstop", "data": 5,
    "stop": 1.5, "mark": 1}; sps samples a bit (default the profile's). Transmits too (StartStopTx: "lead", "tail")"""
    from ... import sync
    m = _sync_method(kind, spec, ctx)
    sps = _sps(m, ctx, "sync startstop")
    common = _given(m, ("data", "parity", "stop", "mark"))
    try:
        rx = sync.StartStop(sps, name=m.get("name", "startstop"), **common)
        tx = sync.StartStopTx(sps, **common, **_given(m, ("lead", "tail")))
    except ValueError as e:
        raise ConfigError(f"sync startstop: {e}") from None
    return [(STAGE, rx)], [(STAGE, tx)], Rep.SYMBOLS

@register_step("sync", "runs")
def _runs(kind, spec, rep, ctx):
    """Run-length timing of on-off keying (rpps.sync.RunTiming): {"sync": "runs", "unit": [shortest, longest] dot in
    seconds, "on", "off", "smooth", "window", "gate", "group", "history"}. Transmits (RunTimingTx) with "sps", samples a
    unit, and "ramp"."""
    from ... import sync
    m = _sync_method(kind, spec, ctx)
    try:
        rx = sync.RunTiming(**_given(m, ("unit", "on", "off", "smooth", "window", "gate", "group", "history", "name")))
        tx = [(STAGE, sync.RunTimingTx(_sps(m, ctx, "sync runs"), **_given(m, ("ramp",))))]
    except ValueError as e:
        raise ConfigError(f"sync runs: {e}") from None
    return [(STAGE, rx)], tx, Rep.SYMBOLS

@_sync_one("puncture")
def _puncture(m, ctx):
    from ... import sync, code
    c = ctx["objects"].get("constellation") # The constellation step's: its turns tried with the offsets (an M-th power
    rot = None                               # carrier leaves the M-fold phase)
    if c is not None and m.get("rotations", True):
        from ...symbol.mapping import bit_rotations
        try:
            rot = bit_rotations(c.points, c.mapping.arr, c.bits_per_symbol)
        except Exception:
            rot = None
    return sync.Puncture(code.load(f'conv/{_need(m, "conv", "puncture")}'), m.get("window", 4000), rotations=rot,
                         rails=m.get("rails", False)) # {"sync": "puncture", "conv": "k7_171_133/3_4"}

def _map(m, where):
    """The resource map a step names ("map", with "args"; rpps.symbol.resource)"""
    from ... import symbol
    return symbol.load_map(_need(m, "map", where), **(m.get("args") or {}))

@_sync_one("pilots")
def _pilot_eq(m, ctx):
    """The channel from a resource map's pilot and training cells, taken off, with weights (rpps.sync.PilotEqualizer):
    {"sync": "pilots", "map": "dvbt/2k", "args": {...}, "span": [early, late], "snr": dB, "neighbors": n}"""
    from ... import sync
    return sync.PilotEqualizer(_map(m, "sync pilots"), **_given(m, ("span", "snr", "neighbors", "name")))

@register_sync_method("agc", "agc")
def _agc(m, rep, ctx):
    """The level by block estimation: "target", "window" (seconds), "log" (rpps.sync.AGC)"""
    from ... import sync
    if "mu" in m:
        raise ConfigError('agc: `mu` is the loop\'s rate; the AGC is block estimation: give `window` (seconds), or name '
                          'the loop ("method": "loop")')
    return sync.AGC(m.get("target", 1.0), **_given(m, ("window", "log", "min_gain", "max_gain")))

@register_sync_method("agc", "loop")
def _agc_loop(m, rep, ctx):
    """The gain followed sample by sample, second class (rpps.sync.loops.AGC): "target", "mu", "log" """
    from ... import sync
    return sync.loops.AGC(m.get("target", 1.0), **_given(m, ("mu", "log", "min_gain", "max_gain")))

@register_sync_method("agc", "peak")
def _peak_agc(m, rep, ctx):
    """The gain from the peak, followed at once (bursts, on-off keying)"""
    from ... import sync
    return sync.PeakAGC(m.get("target", 1.0), m.get("decay", 0.999))

@register_sync_method("squelch", "power")
def _squelch(m, rep, ctx):
    """Silence while the power is under a threshold (rpps.sync.Squelch)"""
    from ... import sync
    return sync.Squelch(**_given(m, ("threshold_db", "hysteresis_db", "alpha", "relative", "hold", "window")))

@register_sync_method("squelch", "noise")
def _noise_squelch(m, rep, ctx):
    """Silence an FM discriminator's output while it is noise: its power above `cutoff` [Hz] (rpps.sync.NoiseSquelch)"""
    from ... import sync
    return sync.NoiseSquelch(**_given(m, ("cutoff", "threshold_db", "hysteresis_db", "span")))

@_sync_one("quality")
def _quality(m, ctx):
    """Es/N0, Eb/N0 and EVM of locked symbols, published to est[name] (sync.quality.Monitor); the symbols pass unchanged.
    constellation: the definition they sit on (default: the one Acquire detected)"""
    from ... import sync, symbol
    pts = m.get("constellation")
    pts = None if pts is None else symbol.load(pts).points
    return sync.quality.Monitor(pts, **_given(m, ("bits", "rate", "history", "minimum", "name")))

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
    return sync.CPSync(n_fft, n_cp, **_given(m, ("window", "min_symbols", "snr", "bw", "gate", "name")))

@register_sync_method("ofdm", "pilots")
def _ofdm_pilots(m, rep, ctx):
    """The offset in whole subcarriers and the pilot pattern's phase from a map's pilot cells (sync.PilotAlign), after a
    wave ofdm step: "map", "args", "shifts", "window", "gate" """
    from ... import sync
    return sync.PilotAlign(_map(m, "sync ofdm"), **_given(m, ("shifts", "window", "gate", "name")))

@register_sync_method("ofdm", "frame")
def _ofdm_frame(m, rep, ctx):
    """Frames found by a map's reference symbol, the carrier offset taken off (sync.OFDMFrameSync), before a wave ofdm
    step: "map", "args", "symbol", "shifts", "gate", "track", "bw", "misses" """
    from ... import sync
    return sync.OFDMFrameSync(_map(m, "sync ofdm"), **_given(m, ("symbol", "shifts", "gate", "track", "bw", "misses", "name")))

@register_sync_method("ofdm", "word")
def _ofdm_word(m, rep, ctx):
    """Frames found by words sent differentially in time on a map's data cells (sync.OFDMWordSync), after the whole
    carrier offset: "map", "args", "words" (each frame's, in turn), "at", "frame", "gate", "start", "where", "span", "values" """
    from ... import sync
    return sync.OFDMWordSync(_map(m, "sync ofdm"), _need(m, "words", "sync ofdm word"),
                             **_given(m, ("at", "frame", "gate", "start", "name", "where", "span", "values")))

@register_sync_method("ofdm", "preamble")
def _ofdm_preamble(m, rep, ctx):
    """Frames found by the preamble a map's "gap" holds, its signalling published (sync.RepeatedPreambleSync), before a
    wave ofdm step: "map", "args", "shifts", "gate", "match", "track", "misses", "select" """
    from ... import sync
    return sync.RepeatedPreambleSync(_map(m, "sync ofdm"), **_given(m, ("shifts", "gate", "match", "track", "misses", "select", "name")))

_FRAME_KEYS = ("before", "length", "segments", "scale", "polarity", "cfo", "classify", "margin", "min_symbols", "count", "overlap", "period", "slack", "first", "best",
               "search", "confirm")

def frame_words(m, where="sync frame"):
    """The preambles of a frame step: [(name, kind, value, fields)], kind "symbols" (a complex sequence: a Zadoff-Chu
    definition, the "zc" set) or "bits" (a word the profile maps to symbols through its transmit side). name None: the
    one preamble of `sequence` / `word`"""
    from ... import sequence
    def one(name, spec):
        if isinstance(spec, str):
            spec = {"sequence": spec}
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
        if "sequence" in spec:
            s = sequence.load(spec["sequence"], **(spec.get("args") or {}))
            if hasattr(s, "symbols"):
                return (name, "symbols", np.asarray(s.symbols), {**getattr(s, "fields", {}), **fields})
            if not hasattr(s, "bits") or not hasattr(s, "value"):
                raise ConfigError(f"{where}: sequence {spec['sequence']!r} is neither a word nor complex symbols")
            return (name, "bits", np.asarray(s.bits, bool), fields)
        from ...sequence.word import word_bits
        w, bits, order = _need(spec, "word", where), _need(spec, "bits", where), spec.get("order", "msb")
        return (name, "bits", np.asarray(word_bits(w, bits, order), bool), fields)
    out = []
    if "sequence" in m or "word" in m:
        out.append(one(None, {k: m[k] for k in ("sequence", "args", "word", "bits", "order") if k in m}))
    for name, spec in (m.get("sequences") or {}).items():
        out.append(one(str(name), spec))
    if m.get("zc"):
        from ...sequence import zadoff_chu
        z = m["zc"]
        n = int(_need(z, "length", f"{where} zc"))
        for u in _need(z, "roots", f"{where} zc"):
            for sh in z.get("shifts", [0]):
                out.append((f"{u}_{sh}", "symbols", zadoff_chu(u, n, sh), {"root": int(u), "shift": int(sh)}))
    if len(out) > 1 and any(n is None for n, *_ in out):
        raise ConfigError(f"{where}: one preamble (`sequence` / `word`) or named alternatives (`sequences`, `zc`), not both")
    return out

def _modulated(m, words):
    """The words of a frame step as the samples of a continuous-phase modulation (`cpm`, `sps`, `trim`)"""
    from ... import wave
    mod = wave.cpm.load(m["cpm"])
    sps, trim = int(_need(m, "sps", "sync frame with cpm")), int(m.get("trim", 2))
    out = []
    for name, kind, bits, fields in words:
        if kind != "bits" or len(bits) <= 2*trim*mod.bits_per_symbol:
            raise ConfigError(f"sync frame: `cpm` modulates words of bits longer than the {trim} symbols trimmed off each end")
        y = mod.modulate(bits, sps)
        out.append((name, "symbols", y[trim*sps:(len(bits)//mod.bits_per_symbol - trim)*sps], fields))
    if not out:
        raise ConfigError("sync frame: `cpm` modulates a word (`sequence`, `word` and `bits`, `sequences`)")
    return out

def _frame_tx(m):
    """A frame step's transmit side: the pilot its frames are found by, sent beside the channel (`pilot`)"""
    if m.get("pilot") is None:
        return []
    from ... import sync
    from ._search import _pilot
    return [(STAGE, sync.PilotTx(_pilot(m["pilot"], "sync frame"), m.get("id", "frame")))]

@_sync_one("frame", tx=_frame_tx)
def _frame(m, ctx):
    """Frames by a known preamble among symbols: the one a physical header definition starts with ("header"); a
    `sequence` (a word, or complex symbols: a Zadoff-Chu definition) or a `word` given as bits; or alternatives, named
    (`sequences`: {name: sequence, or {"sequence" | "word" + "bits", "fields"}}) or a Zadoff-Chu set (`zc`: roots,
    length, shifts), the one found published as `word` with its fields. Words given as bits become symbols through the
    profile's own transmit side, from the steps after this one down to the symbol mapping
    (rpps.profile.Profile._template), so any rotation of the constellation is resolved by the word. Also `before`,
    `length`, `overlap`, `period`, `slack`, `first`, `best`, `segments`, `scale`, `polarity`, `classify` (rpps.sync.FrameSync).
    An alternative may be `parts` one after another, each a physical header's symbols ({"header", "values"}) or a complex
    sequence. `search`, `confirm`: a long preamble far under the noise, its carrier offset searched (rpps.sync.FrameSync). `args` also give a `sequence`'s params.
    `layout` (with "args"): the preamble is the known symbols the layout's first frame starts with (its `data` set), or,
    "template": "frame", the layout's whole first frame, its data unknown (zero): pilots spread over a burst whose
    preamble alone is too short; "scramble" (as an equalizer's) turns it as it is sent. With `search` and `segments`
    for a carrier offset, and `best` or a `length`.
    `cpm` (a modulation, config/cpm, with `sps`): the step runs on oversampled samples, before any timing: its words (bits)
    are modulated and `trim` symbols (default 2) cut off each end, where the pulses of the unknown neighbours reach, so
    the template starts (trim - (L + 1)/2) symbols after the first word bit's own instant (L: the pulse's symbols);
    `before`, `length` and `period` are then in samples.
    Transmitting, the step sends nothing of its own, or with `pilot` ({"sequence", "args", "sps", "level_db", "turn"}) the
    pilot its frames are found by, added beside the channel from the stream's start (rpps.sync.PilotTx: cdma2000's)"""
    from ... import sync, symbol
    if "layout" in m:
        if {"header", "sequence", "word", "sequences", "zc", "cpm"} & set(m):
            raise ConfigError("sync frame: a `layout` gives the preamble itself, not with a header, word or sequence")
        from ...symbol.layout import load_layout
        f = load_layout(_layout(m, "sync frame")).frame(0)
        template = m.get("template", "preamble")
        if template not in ("preamble", "frame") or ("scramble" in m and template != "frame"):
            raise ConfigError('sync frame: a layout\'s "template" is "preamble" or "frame" (which takes a "scramble")')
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
            raise ConfigError("sync frame: the layout's frame does not start with known symbols")
        kw = dict(threshold=m.get("threshold"), max_length=m.get("max_length"), name=m.get("name", "frame"),
                  **{k: m[k] for k in _FRAME_KEYS if k in m})
        return sync.FrameSync(values[:n], **kw)
    words = frame_words(m)
    if bool(words) == ("header" in m):
        raise ConfigError("sync frame: a `header`, or a word / sequence (`sequence`, `word` and `bits`, `sequences`, `zc`), one of the two")
    kw = dict(threshold=m.get("threshold"), max_length=m.get("max_length"), name=m.get("name", "frame"),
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
    return sync.FrameSync(h.preamble, h.words() if m.get("words", True) else None, gpu=m.get("gpu", False), **kw)

@_sync_one("inversion")
def _inversion(m, ctx):
    """Spectral inversion found by known symbols that turn, and the symbols conjugated back (rpps.sync.Inversion): the
    preamble of a physical header ("header"), or a complex `sequence`; `window`, `threshold`, `evidence`, `hold`"""
    from ... import sync, symbol
    if ("header" in m) == ("sequence" in m):
        raise ConfigError("sync inversion: a `header` or a complex `sequence`, one of the two")
    if "header" in m:
        known = symbol.load_header(m["header"]).preamble
    else:
        (_, kind, known, _), = frame_words({"sequence": m["sequence"]}, "sync inversion")
        if kind != "symbols":
            raise ConfigError(f"sync inversion: {m['sequence']!r} is a word of bits; it needs complex symbols")
    return sync.Inversion(known, **{k: m[k] for k in ("window", "threshold", "evidence", "hold") if k in m},
                          name=m.get("name", m.get("id", "inversion")))

@_sync_one("delimit")
def _delimit(m, ctx):
    """Frames by the word before them among bits: a link header's preamble word, a word sequence, or one given inline;
    `length` (bits per frame after the word, else until the next word or a header's control), `keep` (give the word too,
    for a code marker step to strip), `polarity` (match the inverted word too and put the frame's sense right)"""
    from ... import sync
    if "header" in m:
        from ... import link
        pre = _config.read(_config.find("header", m["header"], "link")).get("preamble") or {}
        h = link.load(f"header/{m['header']}")
        word, bits, order = pre.get("word"), pre.get("bits"), h.order
        if "sequence" in pre: # (a word as sent: the bits)
            word, bits, order = _word(pre, "sync delimit")
        if word is None:
            raise ConfigError(f"sync delimit: {m.get('header')} has no preamble word")
    else:
        word, bits, order = _word(m, "sync delimit")
    return sync.Delimiter(word, bits, order, m.get("errors", 0), m.get("name", m.get("id", "delimiter")), m.get("length"),
                          m.get("keep", False), m.get("polarity", False))

# ---- the keys these steps take (rpps._config.Key), checked when a profile loads

_PROBES = {"constellation": "str! the data's constellation", "mapping": "any its bit map", **LAYOUT,
    "scramble": "dict what data symbols are turned by", "channel": "int channel taps", "pre": "int of them early",
    "forward": "int forward taps", "data": "int data symbols a frame", "repeat": "bool the layout repeats",
    "alone": "bool each frame on its own", "smooth": "int channel estimates averaged", "noise": "float noise variance",
    "ridge": "float regularization", "name": NAME}
_GAIN = {"target": "float the output level", "log": "bool track the gain in dB", "min_gain": "float smallest gain",
    "max_gain": "float largest gain"}
_WORD = {"sequence": "str the word (config/sequence)", "word": "int|str the word inline", "bits": "int its length",
    "order": "str{msb,lsb} bit order"}

declare("sync", "equalize", {"args": "dict the layout's params"})

for _kind in ("timing", "carrier", "agc", "ofdm", "squelch"):
    declare("sync", _kind, {})

declare_methods("timing",
    oerder_meyr={"sps": SPS, **WINDOW, "bw": BW, "gate": GATE, "name": NAME, "clock": "float|bool track the clock",
    "gpu": "bool on the GPU", "sequence": "str a spreading code: the line is the despread power's, a code symbol long (chips filtered with no excess bandwidth have none of their own)"},
    mat={"sps": SPS, **WINDOW, "bw": BW, "delta": "float the energy search's step", "grid": "int instants a symbol",
    "gate": GATE, "relock": "int windows off before it acquires again", "group": "int windows a batch",
    "gpu": "bool on the GPU", "name": NAME},
    known={"sps": SPS, "anchor": "str the preamble step whose find starts the grid"},
    fixed={"sps": SPS, "offset": "float the first sample taken"},
    preamble={"sps": SPS, "sequence": "str the preamble's word", "word": "int|str or inline", "bits": "int its length",
    "order": "str{msb,lsb} bit order", "gate": "float the correlation coefficient a find needs",
    "hold": "int symbols only a stronger find moves the grid (the longest frame)", "name": NAME,
    "pairs": "bool pulse position bits follow the word, decided as a sequence",
    "above": "float a find's pulses are this many times the quiet level, of an on-off envelope (left out: not checked)"},
    mm={"alpha": "float loop gain", "interp": "int interpolation", "biphase": "bool Manchester symbols"},
    gardner={"alpha": "float loop gain"},
    tll={"sps": SPS, "bw": "float loop bandwidth, of the symbol rate", "damping": "float damping", "name": NAME,
    "ted": "str{zx,el} the detector"})

declare_methods("carrier",
    mpower={"order": "int the power", "offset": "float the constellation's angle in it",
    "constellation": "str the definition `offset` comes from", "shape": "str or a generated shape",
    **WINDOW, "bw": BW, "gate": GATE, "relock": "int windows off before it acquires again", "name": NAME,
    "acquire": "int symbols the acquisition searches", "group": "int windows a batch",
    "max_frequency": "float the acquisition's search, cycles per symbol"},
    dd={"constellation": "str! the points decided on", "window": "int symbols a window", "bw": BW, "name": NAME},
    pilots={**LAYOUT, "data": "int data symbols a frame", "pilots": "any whether the layout's pilots are sent",
    "lead": "float a position before the payload where the phase is 0", "name": NAME, "repeat": "bool the layout repeats",
    "search": "any search for the frame start"},
    ff={"window": "int symbols"},
    costas={"bw": "float loop bandwidth, of the symbol rate", "order": "int 2, 4 or 8"},
    none={})

declare_methods("equalize",
    ls={"constellation": "str! the points decided on", "taps": "int taps", **WINDOW, "iters": "int passes a window",
    "blend": "float how much of a new window's taps", "gate": GATE, "name": NAME,
    "blind": "bool constant modulus until the eye opens", "blind_iters": "int its passes",
    "scramble": "dict what data symbols are turned by", "layout": "str|dict known symbols to train on",
    "args": "dict the layout's params", "feedback": "int decision feedback taps", "data": "int data symbols a frame",
    "repeat": "bool the layout repeats", "sps": "int input samples a symbol (2: T/2 taps)"},
    dfe=_PROBES,
    mlse={**_PROBES, "maxlog": "bool max-log soft output", "detector": "str{mlse,dfe} the detector"},
    lms={"taps": "int taps", "mu": "float step size", "constellation": "str decisions after training",
    "training": "str|list|dict the first outputs"},
    cma={"taps": "int taps", "mu": "float step size"})

declare_methods("squelch",
    power={"threshold_db": "float opens above", "hysteresis_db": "float closes this far below", "alpha": "float smoothing",
    "relative": "bool the thresholds are under the level the signal has had", "hold": "float samples that level is held", "window": "int samples the relative level is averaged over"},
    noise={"cutoff": "float the level is measured above [Hz] (default: 1.5 symbol rates)",
    "threshold_db": "float opens under (dB re the deviation squared)", "hysteresis_db": "float closes this far over",
    "span": "float symbols the level is averaged over"})

declare_methods("agc",
    agc={**_GAIN, "window": "float seconds an estimate spans", "mu": "any refused: the loop's setting"},
    loop={**_GAIN, "mu": "float the loop's rate"},
    peak={"target": "float the output level", "decay": "float how the peak falls"})

declare_methods("ofdm",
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

declare_merged(
    frame={"header": "str the physical header whose preamble", "layout": "str|dict or a layout's known symbols",
    "args": "dict the layout or sequence params", "template": "str{preamble,frame} the layout's part",
    "scramble": "dict how the layout's frame is turned", **_WORD, "word": "int|str|list the word inline",
    "sequences": "dict or named alternatives", "zc": "dict or a Zadoff-Chu set: length, roots, shifts",
    "cpm": "str the modulation words are sent with", "sps": SPS, "trim": "int symbols cut off a CPM word",
    "words": "bool publish the header's words", "gpu": "bool on the GPU", "name": NAME,
    "pilot": "dict transmit: the pilot the frames are found by, beside the channel (sequence, sps, level_db, turn)",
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
    puncture={"conv": "str! the punctured code", "window": "int bits a decision", "rotations": "bool try the turns",
    "rails": "bool offset QPSK: try either rail a symbol late too"},
    pilots={**MAP, "span": "list [early, late] channel spread", "snr": "float assumed SNR [dB]",
    "neighbors": "int pilots a cell reads", "name": NAME},
    quality={"constellation": "str the points (default: the detected)", "bits": "int bits a symbol",
    "rate": "float code rate", "history": "int symbols kept", "minimum": "int needed", "name": NAME},
    inversion={"header": "str a physical header's preamble", "sequence": "str or a complex sequence", "window": "int symbols",
    "threshold": "float match needed", "evidence": "float to decide", "hold": "int symbols held", "name": NAME},
    startstop={"sps": SPS, "data": "int data bits", "parity": "str parity", "stop": "float stop bits", "mark": "float mark level",
    "name": NAME, "lead": "float transmit", "tail": "float transmit"},
    runs={"unit": "list [shortest, longest] dot [s]", "on": "list mark lengths", "off": "list space lengths",
    "smooth": "float smoothing", "window": "float seconds", "gate": GATE, "group": "int runs a step",
    "history": "int runs kept", "name": NAME, "sps": SPS, "ramp": "float transmit ramp"})

declare_steps("sync",
    cancel_tones={"count": "int tones a window at most", "win": "int samples a window",
                  "strength": "float a line over the floor around it", "band": "list [low, high] looked in [Hz]"},
    burst={"factor": "float detection over the floor", "win": "int samples smoothed", "min_s": "float shortest [s]",
    "max_s": "float longest [s]", "percentile": "float the floor's", "history": "int samples kept",
    "settle": "int samples before", "quiet": "float end of a burst", "tail": "int samples after", "lead": "int samples before the first window above the threshold",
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
    skip={"count": "int! bits left out at the start"},
    beacon={"name": "str! the beacon definition (config/beacon)", "offset": "float carrier offset [Hz]",
    "span": "float searched [Hz]", "resolution": "float step [Hz]", "acquire": "float seconds",
    "lose": "int misses before it searches again", "gate": "float the primary's correlation a period needs",
    "ident": "int the cell wanted (-1: the strongest)", "variant": "str the layout (auto: the secondary says)",
    "scs": "float the subcarrier spacing [Hz], where the definition takes it",
    "fc": "float the block's absolute frequency [Hz], where known", "pattern": "str the candidate blocks' pattern",
    "confirm": "list the steps of the read that places the frame (\"$pci\", \"$nfft\", \"$back\", \"$block\": the cell's identity, the FFT size, the window's start, the block's items)"},
    spread={"sequence": "str! a chip sequence or waveform set", "window": "int symbols an estimate takes",
    "pair": "bool chips even on I, odd on Q (complex chips at half rate)",
    "hold": "int windows running on one offset after which it stays for the stream (else followed for ever)"})
