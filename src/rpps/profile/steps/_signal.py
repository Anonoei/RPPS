"""signal steps (receive only, but a known rotation, shift by `cycles`, and a subcarrier's phase modulation)"""
from ... import _config
from ...errors import ConfigError
from ._core import STAGE, register_step, _one, _need, _given, declare_steps


@register_step("signal", "filter")
def _signal_filter(kind, spec, rep, ctx):
    from ... import signal
    return [(STAGE, signal.filters.load(_need(spec, "name", "signal filter")))], [], rep # "fir/...", "iir/..."

@register_step("signal", "decimate")
@_one
def _decimate(spec, ctx):
    from ... import signal
    return signal.sample.down.Decimate(_need(spec, "ratio", "signal decimate"), spec.get("offset", 0))

@register_step("signal", "dc_block")
@_one
def _dc_block(spec, ctx):
    from ... import signal
    return signal.DCBlock(**_given(spec, ("r",)))

@register_step("signal", "level")
@_one
def _level(spec, ctx):
    """A level taken away and a gain: the threshold of a demodulated signal made its zero"""
    from ... import signal
    return signal.Level(**_given(spec, ("level", "gain")))

@register_step("signal", "erase")
@_one
def _erase(spec, ctx):
    """Spans of the samples (positions among those it is given) muted, or with `delete` taken out"""
    from ... import signal
    return signal.Erase(_need(spec, "spans", "signal erase"), spec.get("delete", False))

@register_step("signal", "deemphasis")
@_one
def _deemphasis(spec, ctx):
    from ... import signal
    return signal.Deemphasis(**_given(spec, ("tau",)))

@register_step("signal", "shift")
def _shift(kind, spec, rep, ctx):
    """A frequency shift; one of `cycles` is a known rotation a sample (pi/2-BPSK's, whatever the rate), which the
    transmitter applies: its exact inverse, from `phase` turns at the first sample"""
    from ... import signal
    if ("freq" in spec) == ("cycles" in spec):
        raise ConfigError("signal shift: `freq` [Hz] or `cycles` (turns a sample), one of the two")
    phase = spec.get("phase", 0.0)
    if "cycles" in spec:
        c = spec["cycles"]
        return [(STAGE, signal.filters.ShiftFreqIdx(c, phase))], [(STAGE, signal.filters.ShiftFreqIdx(-c, -phase))], rep
    return [(STAGE, signal.filters.ShiftFreq(spec["freq"], phase))], [], rep

@register_step("signal", "subcarrier")
def _subcarrier(kind, spec, rep, ctx):
    """A sine subcarrier phase modulating the carrier (PCM/PSK/PM): receiving, its upper sideband shifted to 0 (a
    lowpass after it keeps the data); transmitting, the data (real NRZ) on the subcarrier at `index` radians peak"""
    from ... import signal
    f, phase = _need(spec, "freq", "signal subcarrier"), spec.get("phase", 0.0)
    return ([(STAGE, signal.filters.ShiftFreq(-f, -phase))],
            [(STAGE, signal.Subcarrier(f, spec.get("index", 1.0), phase))], rep)

@register_step("signal", "conjugate")
@_one
def _conjugate(spec, ctx):
    """Spectral inversion of the capture (I and Q swapped, a lower-sideband mixer)"""
    from ... import signal
    return signal.Conjugate()

@register_step("signal", "resample")
@_one
def _resample(spec, ctx):
    """Rational resampling by up/down (a capture at 2.5 MS/s to 4 samples a symbol at 500 kBd: up 4, down 5)"""
    from ... import signal
    return signal.sample.re.Polyphase(_need(spec, "up", "signal resample"), _need(spec, "down", "signal resample"), spec.get("taps"))

@register_step("signal", "channelize")
@_one
def _channelize(spec, ctx):
    """One channel of a wider capture to baseband at about `oversample` times its width: {"signal": "channelize", "freq": -250e3,
    "width": 200e3}. The stages are designed from the stream's sample rate when it starts"""
    from ... import signal
    return signal.Channelize(spec.get("freq", 0.0), _need(spec, "width", "signal channelize"), spec.get("oversample", 3.0))

def _designed_fir(kind, spec, rep, ctx):
    """A windowed FIR designed in Hz from the stream's sample rate: {"signal": "lowpass", "cutoff": 100e3, "taps": 101} or
    {"signal": "bandpass", "cutoff": [50e3, 150e3], "transition": 20e3, "atten_db": 60} (a Kaiser window meeting that)"""
    from ...signal.filters.serial import windowed_taps, Designed
    obj = _config.Keys({k: v for k, v in dict.items(spec) if k != "signal"}, read=getattr(spec, "read", None)) # (what the
    obj["pass"], obj["units"] = kind, "hz"                                                                         # design reads is the step's)
    _need(obj, "cutoff", f"signal {kind}")
    return [(STAGE, Designed(kind, windowed_taps(kind, obj)))], [], rep

for _k in ("lowpass", "highpass", "bandpass", "bandstop"):
    register_step("signal", _k)(_designed_fir)

# ---- the keys these steps take (rpps._config.Key), checked when a profile loads

_FIR = {"cutoff": "float|list! the cutoff [Hz], [low, high] for a band", "taps": "int the filter's length",
    "window": "str|dict the window `taps` are designed with", "transition": "float transition width [Hz] (with atten_db)",
    "atten_db": "float stopband attenuation [dB] (with transition)", "normalize": "str \"dc\": unit gain at 0 Hz",
    "gain": "float gain"}

declare_steps("signal",
    filter={"name": "str! the filter definition (\"fir/...\", \"iir/...\")"},
    lowpass=_FIR,
    highpass=_FIR,
    bandpass=_FIR,
    bandstop=_FIR,
    decimate={"ratio": "int! keep one sample in this many", "offset": "int the first kept"},
    resample={"up": "int! interpolation", "down": "int! decimation", "taps": "int|list the polyphase filter"},
    channelize={"freq": "float the channel's centre [Hz]", "width": "float! its width [Hz]",
    "oversample": "float output rate, in widths"},
    shift={"freq": "float frequency shift [Hz] (or cycles)", "cycles": "float turns a sample (or freq): transmitted too",
           "phase": "float turns at the first sample"},
    subcarrier={"freq": "float! the subcarrier [Hz]", "index": "float transmitting: the peak phase deviation [rad]",
                "phase": "float the subcarrier's turns at the first sample"},
    conjugate={},
    dc_block={"r": "float the pole's radius"},
    level={"level": "float the value taken away (a slicer's threshold)", "gain": "float the factor after it"},
    erase={"spans": "list! [first, stop] positions among the samples it is given (stop null: the end)",
           "delete": "bool take them out instead of setting them to zero"},
    deemphasis={"tau": "float time constant [s]"})
