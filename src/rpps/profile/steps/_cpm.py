"""The steps of continuous-phase modulation: `{"sync": "cpm"}` (rpps.sync.CPMSync) and `{"wave": "cpm"}` (rpps.wave.CPM on
transmit, rpps.wave.CPMDemod on receive, or with "receive": "laurent" the samples turned back by the modulation's
rotation, pi h a symbol, for a linear receiver after it: GSM's equalizers read GMSK as BPSK)"""
from ...base.types import Rep
from ...errors import ConfigError
from ._core import STAGE, register_step, _need, _given, SPS, WINDOW, BW, GATE, declare_steps

def _modulation(spec, where):
    from ... import wave
    return wave.cpm.load(_need(spec, "name", where))

@register_step("sync", "cpm")
def _sync_cpm(kind, spec, rep, ctx):
    from ... import sync
    keys = ("sps", "ns", "window_symbols:window", "bw", "frequency", "fmax", "smooth", "bandwidth")
    stage = sync.CPMSync(_modulation(spec, "sync cpm"), **_given(spec, keys), name=spec.get("id", "cpm_sync"))
    return [(STAGE, stage)], [], Rep.SAMPLES

@register_step("wave", "cpm")
def _wave_cpm(kind, spec, rep, ctx):
    from ... import wave
    mod = _modulation(spec, "wave cpm")
    sps = spec.get("sps", ctx["params"].get("sps"))
    if sps is None:
        raise ConfigError("wave cpm: needs 'sps' (the step's or the profile's): the transmitter's samples a symbol")
    tx = [(STAGE, wave.CPM(mod, int(sps)))]
    how = spec.get("receive", "trellis")
    if how == "laurent": # Read as a linear modulation after the rotation of pi h a symbol is taken off (GMSK as BPSK)
        from ... import signal
        if mod.bits_per_symbol != 1 or len(mod.h) != 1:
            raise ConfigError(f"wave cpm: \"receive\": \"laurent\" reads a binary modulation of one index, not {mod.name}")
        turn = -float(mod.h[0])/(2*int(sps))
        return [(STAGE, signal.filters.ShiftFreqIdx(turn, 0.0))], tx, rep
    if how != "trellis":
        raise ConfigError(f"wave cpm: \"receive\" is \"trellis\" or \"laurent\", not {how!r}")
    keys = ("reduce", "window_s:window", "min_symbols", "max_symbols", "tail", "phase", "offset_symbols:offset", "bw", "fmax", "gate", "misses:relock",
            "maxlog")
    rx = wave.CPMDemod(mod, **_given(spec, keys), name=spec.get("id", "cpm"))
    return [(STAGE, rx)], tx, Rep.CHANNEL

# ---- the keys these steps take (rpps._config.Key), checked when a profile loads

declare_steps("wave",
    cpm={"name": "str! the modulation (config/cpm)", "sps": SPS,
    "receive": "str{trellis,laurent} trellis: the coherent receiver's LLRs; laurent: the samples turned back pi h a "
               "symbol, for a linear receiver after it (GMSK read as BPSK)",
    "reduce": "any the receiver's reduced pulse",
    **WINDOW, "max_symbols": "int the most symbols a window holds", "tail": "int symbols held for the decision",
    "phase": "bool track the carrier phase", "offset_symbols": "float the symbol offset", "bw": BW,
    "fmax": "float the largest frequency offset, of the symbol rate", "gate": GATE,
    "misses": "int windows off before it acquires again", "maxlog": "bool max-log soft output"})

declare_steps("sync",
    cpm={"name": "str! the modulation (config/cpm)", "sps": SPS, "ns": "int samples a symbol used", "window_symbols": "int symbols",
    "bw": BW, "frequency": "bool track frequency", "fmax": "float largest offset", "smooth": "float smoothing",
    "bandwidth": "float prefilter"})
