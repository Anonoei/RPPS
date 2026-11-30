"""Steps of vestigial sideband signals and their framing: the pilot's lock, the matched filter, timing and equalization
by a periodic word and a frame's known symbols, and trellis encoders taking the symbols in turn"""
from ...base.types import Rep
from ._core import STAGE, DECODE, ENCODE, register_step, register_sync_method, _need, _given

@register_step("sync", "tone")
def _tone(kind, spec, rep, ctx):
    """{"sync": "tone", "freq": -0.25, "unit": "baud", "search": 0.005}: a pilot tone locked and moved to 0 Hz
    (rpps.sync.ToneLock): "freq" in Hz, or with "unit": "baud" in cycles a symbol, as "search" is"""
    from ... import sync
    return [(STAGE, sync.ToneLock(_need(spec, "freq", "sync tone"), **_given(
        spec, ("win", "kp", "ki", "harmonic", "unit", "search", "acquire"))))], [], rep

@register_step("wave", "vsb")
def _vsb(kind, spec, rep, ctx):
    """{"wave": "vsb", "rolloff": 0.1152, "pilot": 1.25, "sps": 2}: vestigial sideband (rpps.wave.VSB, VSBMatched)"""
    from ... import wave
    sps = spec.get("sps", ctx["params"].get("sps"))
    sps = _need({"sps": sps} if sps is not None else {}, "sps", "wave vsb")
    rx = wave.VSBMatched(**_given(spec, ("rolloff",)))
    return [(STAGE, rx)], [(STAGE, wave.VSB(sps, **_given(spec, ("rolloff", "pilot"))))], Rep.SAMPLES

@register_sync_method("timing", "word")
def _word_timing(m, rep, ctx):
    """Timing and segment alignment from a word every "period" symbols (rpps.sync.time.WordTiming)"""
    from ... import sync
    return sync.time.WordTiming(_need(m, "word", "timing word"), _need(m, "period", "timing word"),
                                **_given(m, ("sps", "window", "acquire", "clock", "bw", "gate", "relock", "name")))

@register_sync_method("equalize", "frame")
def _frame_ls(m, rep, ctx):
    """A layout's frames found and equalized to real "levels" (rpps.sync.equalize.FrameLS)"""
    from ... import sync
    return sync.equalize.FrameLS(_need(m, "layout", "equalize frame"), _need(m, "levels", "equalize frame"), **_given(
        m, ("taps", "pre", "blocks", "train", "iters", "forget", "threshold", "misses", "ignore", "data", "name")))

@register_step("code", "commutator")
def _commutator(kind, spec, rep, ctx):
    """{"code": "commutator", "name": "block/trellis/...", "ways": 12, "period": 828, "advance": 4, "unit": 4, "depth": 64}:
    `ways` trellis encoders taking the symbols in turn (rpps.code.Commutator)"""
    from ... import code
    name = _need(spec, "name", "code commutator")
    make = lambda: code.Commutator(code.load(name), _need(spec, "ways", "code commutator"),
                                   **_given(spec, ("period", "advance", "unit", "depth")))
    return [(DECODE, make())], [(ENCODE, make())], Rep.DATA
