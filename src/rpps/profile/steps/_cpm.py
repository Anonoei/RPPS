"""The steps of continuous-phase modulation: `{"sync": "cpm"}` (rpps.sync.CPMSync) and `{"wave": "cpm"}` (rpps.wave.CPM on
transmit, rpps.wave.CPMDemod on receive)"""
from ...base.types import Rep
from ...errors import ConfigError
from ._core import STAGE, register_step, _need, _given, SPS, WINDOW, BW, GATE, declare_steps

def _modulation(spec, where):
    from ... import wave
    return wave.cpm.load(_need(spec, "name", where))

@register_step("sync", "cpm")
def _sync_cpm(kind, spec, rep, ctx):
    from ... import sync
    keys = ("sps", "ns", "window", "bw", "frequency", "fmax", "smooth", "bandwidth")
    stage = sync.CPMSync(_modulation(spec, "sync cpm"), **_given(spec, keys), name=spec.get("id", "cpm_sync"))
    return [(STAGE, stage)], [], Rep.SAMPLES

@register_step("wave", "cpm")
def _wave_cpm(kind, spec, rep, ctx):
    from ... import wave
    mod = _modulation(spec, "wave cpm")
    keys = ("reduce", "window", "min_symbols", "max_symbols", "tail", "phase", "offset", "bw", "fmax", "gate", "relock",
            "maxlog")
    rx = wave.CPMDemod(mod, **_given(spec, keys), name=spec.get("id", "cpm"))
    sps = spec.get("sps", ctx["params"].get("sps"))
    if sps is None:
        raise ConfigError("wave cpm: needs 'sps' (the step's or the profile's): the transmitter's samples a symbol")
    return [(STAGE, rx)], [(STAGE, wave.CPM(mod, int(sps)))], Rep.CHANNEL

# ---- the keys these steps take (rpps._config.Key), checked when a profile loads

declare_steps("wave",
    cpm={"name": "str! the modulation (config/cpm)", "sps": SPS, "reduce": "any the receiver's reduced pulse",
    **WINDOW, "max_symbols": "int the most symbols a window holds", "tail": "int symbols held for the decision",
    "phase": "bool track the carrier phase", "offset": "float the symbol offset", "bw": BW,
    "fmax": "float the largest frequency offset, of the symbol rate", "gate": GATE,
    "relock": "int windows off before it acquires again", "maxlog": "bool max-log soft output"})

declare_steps("sync",
    cpm={"name": "str! the modulation (config/cpm)", "sps": SPS, "ns": "int samples a symbol used", "window": "int symbols",
    "bw": BW, "frequency": "bool track frequency", "fmax": "float largest offset", "smooth": "float smoothing",
    "bandwidth": "float prefilter"})
