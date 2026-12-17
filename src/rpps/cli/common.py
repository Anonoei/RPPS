"""What several commands share: arguments, parameters, sources (rpps.cli)"""
import contextlib
import json
import sys
import textwrap

# name -> (title, function of the rpps module giving {group: [names]}). Static, so --help needs no import of rpps
CATEGORIES = {
    "constellation": ('Constellations  (rp.symbol.load("<group>/<name>"[, "<mapping>"]); shapes: rp.symbol.generate("16QAM"))', lambda rp: rp.symbol.ls()),
    "pulse": ('Pulses  (rp.signal.filters.load("pulse/<family>/<name>"))', lambda rp: rp._config.ls("pulse")),
    "filter": ('Filters  (rp.signal.filters.load("<kind>/<family>/<name>"))', lambda rp: rp._config.ls("filter")),
    "cpm": ('Continuous-phase modulations and precoders  (rp.wave.cpm.load("<group>/<name>"))', lambda rp: rp._config.ls("cpm")),
    "sequence": ('Sequences  (rp.sequence.load("<name>"))', lambda rp: rp.sequence.ls()),
    "scramble": ('Scramblers  (rp.code.scram.load("<name>"))', lambda rp: rp.code.scram.ls()),
    "fec": ('FEC  (rp.code.load("<kind>/<family>/<name>"))', lambda rp: rp._config.ls("fec")),
    "multilevel": ('Multilevel coded modulations  (rp.symbol.load_multilevel("<group>/<name>", ...))', lambda rp: rp._config.ls("multilevel")),
    "interleave": ('Interleavers  (rp.code.load("interleave/<type>/<name>"))', lambda rp: rp._config.ls("interleave")),
    "crc": ('CRCs  (rp.link.load("crc/<name>"))', lambda rp: rp._config.ls("crc")),
    "frame": ('Frames  (rp.link.load("frame/<name>"))', lambda rp: rp._config.ls("frame")),
    "encapsulation": ('Encapsulations  (rp.link.load_encapsulation(<name>), {"link": "encapsulation"})', lambda rp: rp._config.ls("encapsulation")),
    "compression": ('Packet compression  (rp.link.load("compression/<name>"), {"link": "compression"})', lambda rp: rp._config.ls("compression")),
    "ofdm": ('OFDM resource maps  (rp.symbol.load_map("<group>/<name>"))', lambda rp: rp._config.ls("ofdm")),
    "layout": ('Known-symbol layouts  (rp.symbol.load_layout("<group>/<name>"))', lambda rp: rp._config.ls("layout")),
    "spacetime": ('Space-time block codes  (rp.symbol.load_spacetime("<name>"))', lambda rp: rp._config.ls("spacetime")),
    "layers": ('Layer maps  (rp.symbol.load_layers("<name>"))', lambda rp: rp._config.ls("layers")),
    "header": ('Headers  (rp.symbol.load_header("<name>"), rp.link.load("header/<name>"))', lambda rp: rp._config.ls("header")),
    "alphabet": ('Alphabets  (rp.link.alphabet("<name>"): character codes, {"link": "text"})', lambda rp: rp._config.ls("alphabet")),
    "table": ('Tables  (rp.profile.table("<family>/<name>"))', lambda rp: rp._config.ls("table")),
    "profile": ('Profiles  (rp.profile.load("<family>/<mode>"))', lambda rp: rp.profile.ls()),
    "plan": ('Burst time plans  (rp.plan.load("<family>/<name>"); builders, "base": "builder": rp.plan.builder("<family>/<name>"))', lambda rp: rp.plan.ls()),
    "linktype": ("Link types  (rp.link.linktype(<name>): packets for Wireshark and interfaces, a profile's \"capture\")",
                 lambda rp: rp._config.ls("linktype")),
    "filename": ("File namings  (rp.source.formats.recorded(<path>): the rate, frequency and format a recording's name says)",
                 lambda rp: rp._config.ls("filename")),
    "system": ('Systems  (rp.analysis.catalogue.systems(): what catalogue.match scores against)', lambda rp: rp._config.ls("system")),
    "windows": ("Built-in Windows  (rp.signal.filters.Window.get(<name>))", lambda rp: {"windows": rp.signal.filters.Window.s()}),
}

def _units():
    """pysdrlib.units, imported when a value is parsed or printed (not at the top, so `--help` stays quick)"""
    from pysdrlib import units
    return units

def _quantity(parser):
    """An argparse type: pysdrlib.units' parser of that name, or the Quantity `parser()` makes"""
    def parse(text):
        return (getattr(_units(), parser) if isinstance(parser, str) else parser(_units()))(text)
    return parse

_hz = _quantity("parse_hz")       # "433.92M", 2e6
_time = _quantity("parse_time")   # "500ms", "5min", 10
_count = _quantity("parse_count") # "1M", 65536
_size = _quantity("parse_size")   # "4KiB", 4096
_rate = _quantity(lambda u: u.Quantity("a rate such as 250k", minimum=0))
_baud = _quantity(lambda u: u.Quantity("a symbol rate such as 50k", unit="Bd", minimum=0))
_hold = _quantity(lambda u: u.Quantity("a time such as 2 or 500ms, -1 for good", prefixes={},
                                       suffixes=u.parse_time.suffixes)) # (negative allowed)

def _gain(text):
    """--gain, as pysdrlib.units.parse_gain reads it: a fraction 0-1, decibels ("30dB"), "auto",
    "auto-clip", or a mode kept"""
    return _units().parse_gain(text)

def _show(title, groups, width):
    """Print a title, then one wrapped, aligned line per group"""
    print(f"\n{title}")
    if not groups:
        print("  (none)")
        return
    pad = max(len(k) for k in groups)
    for k, names in groups.items():
        lead = f"  {k:<{pad}}  "
        print(textwrap.fill(", ".join(names), width - len(lead), initial_indent=lead, subsequent_indent=" " * len(lead)))

def _params(pairs):
    """NAME=VALUE pairs: values as JSON where they parse (numbers, lists, true / false), else as names"""
    out = {}
    for kv in pairs:
        k, v = kv.split("=", 1)
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out

def _configured(rp, args):
    """Take up --config, --effort, --only and --tags: a context to run the command in (rp.selecting where --only or
    --tags narrow). ValueError: --only without --config"""
    only = getattr(args, "only", False)
    if only and not args.config:
        raise ValueError("--only takes the directories --config names")
    for d in args.config or ():
        rp.add_config_path(d)
    if args.effort:
        rp.set_effort(args.effort)
    narrow = {}
    if only:
        from rpps.analysis.identify.capture import config_path_name
        narrow["paths"] = [config_path_name(d) for d in args.config]
    if getattr(args, "tags", None):
        narrow["tags"] = args.tags.split(",")
    return rp.selecting(**narrow) if narrow else contextlib.nullcontext()

def _json_line(path, obj):
    """--json: one more line"""
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(obj, default=str) + "\n")

def _capture_args(p, optional=False, radio=False):
    """The options of a command that reads a capture; radio: or a radio instead (--device)"""
    p.add_argument("file", **({"nargs": "?"} if optional or radio else {}),
                   help="capture: raw samples, .npy, .wav (2 channels: I and Q), or a SigMF recording" + (" (or --device)" if radio else ""))
    p.add_argument("--fs", type=_hz, help="sample rate [Hz], as 2.4M (default: what a SigMF recording or the file's name says, as x_2.4Msps.cs16 or a gqrx or rtl_433 name)")
    p.add_argument("--fmt", help="sample format of a raw file or a tcpiq:// or udpiq:// stream, see rp.source.formats.ls() (default: "
                   "what the extension names, such as .cs16 or .cu8, else cf32)")
    p.add_argument("--cf", type=_hz, default=0.0, help="centre frequency [Hz], as 433.92M (default: what the file's name says, else 0)")
    if radio:
        _radio_args(p, "read a radio instead")

def _bits_format_arg(p, default="by what it holds"):
    """--format: how a file of bits holds them (rp.source.read_bits); default: what the command takes without it"""
    p.add_argument("--format", choices=("bits", "bytes", "npy"), help="how a file of bits holds them: bits (one a byte), "
                   f"bytes (packed) or npy (default: {default})")

def _lo(text):
    """--lo-offset: "auto", or a frequency"""
    return "auto" if text == "auto" else _hz(text)

def _notch(text):
    """--notch: FREQ, or FREQ:WIDTH"""
    return tuple(_hz(part) for part in text.split(":", 1))

def _radio_args(p, what, gain="receive gain: a fraction 0-1 of its range, decibels (30dB), auto or auto-clip (set once), or track, track-clip or agc (kept adjusting)", receive=True):
    """--device and pysdrlib's options that choose the radio (--remote, --serial, --label, --init, --arg), and --gain;
    receive: --lo-offset and --notch too"""
    from pysdrlib import options
    options.add_device_args(p, flag="--device", help=f"{what}: a pysdrlib driver or target (hackrf, hackrf@SERIAL, "
                            "HOST/DRIVER, HOST/: the server picks, HOST,HOST/: the best of theirs), tcpiq://HOST:PORT (a sender of raw I/Q to connect "
                            "to), tcpiq://:PORT (listen for one) or udpiq://:PORT (datagrams)")
    p.add_argument("--gain", type=_gain, default=None, help=f"--device: {gain}")
    if receive:
        p.add_argument("--lo-offset", type=_lo, default=None, help="--device: tune the LO this far off (Hz, or auto) "
                       "and shift back in software, so the radio's DC leakage is outside the band; it must have room "
                       "to run faster")
        p.add_argument("--notch", type=_notch, action="append", default=[], metavar="FREQ[:WIDTH]",
                       help="--device: take a strong signal at this frequency out of the stream (repeatable; Hz, width 10k)")

def _radio(args, want=None):
    """The radio --device and pysdrlib's options name, opened (`pysdrlib.options.request`); --fmt: a stream's sample format, and of nothing else. ValueError: what is wrong"""
    from pysdrlib import err, options, targets
    from rpps.source.source import program_name
    req = options.request(args, args.device)
    stream = targets.is_stream(args.device)
    if getattr(args, "fmt", None) is not None:
        if stream:
            req.open_args.setdefault("sample_format", args.fmt)
        else:
            raise ValueError(f"--fmt is not for {args.device} (only a file or a tcpiq:// or udpiq:// stream has a sample "
                             "format to say)")
    try:
        return req.open(program=program_name(), **({} if stream or not want else {"want": want}))
    except (OSError, err.Error) as e: # (no such radio, busy, a server of another version...: said, not a traceback)
        raise ValueError(f"{args.device}: {e}") from None

def _param_arg(p, what="a profile parameter"):
    """--param NAME=VALUE (repeatable): `what` it sets, in the help"""
    p.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help=f"{what} (repeatable)")

def _options(p, search=False):
    """The options every command that loads definitions takes; search: it also looks through them"""
    p.add_argument("--config", action="append", metavar="DIR", help="a directory of definitions of your own (repeatable)")
    if search:
        p.add_argument("--only", action="store_true", help="try only --config's definitions (what they use is still found)")
        p.add_argument("--tags", help="try only definitions with these tags, and untagged ones: dvb-s2,ccsds")
    p.add_argument("--effort", choices=("fast", "balanced", "max"),
                   help="speed against recovered SNR (default: $RPPS_EFFORT, else balanced; see rpps._effort)")

def _source(rp, args):
    """The source of a command: a radio (--device) or the capture file"""
    if args.device is None:
        return _capture(rp, args)
    if args.file is not None:
        raise ValueError("a capture file or --device, one of them")
    u = _units()
    src = _device(rp, args)
    return src, f"{args.device}: {u.format(args.fs, 'S/s')} at {u.format(src.cf or 0.0, 'Hz')}"

def _device(rp, args, **kw):
    """The radio --device names (`_radio`), as a source. ValueError: what is wrong, a device that can't be opened too"""
    if args.fs is None:
        raise ValueError("--device needs --fs")
    from rpps.source import formats
    pysdrlib = formats.pysdrlib()
    err = pysdrlib.err
    cf = args.cf or None # (not given: where the radio or stream is, as one published in shared memory has its own)
    try:
        want = {"rate": args.fs, **({} if cf is None else {"freq": cf})}
        src = rp.source.Device(_radio(args, want), cf=cf, Fs=args.fs, rx_gain=args.gain,
                               lo_offset=getattr(args, "lo_offset", None), **kw)
    except (OSError, err.Error) as e:
        raise ValueError(f"{args.device}: {e}") from None
    if pysdrlib.targets.is_stream(args.device) and pysdrlib.targets.parse_stream(args.device)[1].get("listen"):
        print(f"listening on port {src.sdr.port} for {args.fmt or 'cf32'} samples", file=sys.stderr)
    return src

def _sample_sink(rp, path, fmt):
    """Where a command writes samples: a .wav (complex samples as I and Q in two channels, at half scale) or a raw file"""
    if str(path).lower().endswith(".wav") and fmt is None:
        return _WavSamples(rp, path)
    return rp.source.Sink(fmt, path)

class _WavSamples:
    """Transmitted samples as a 16-bit WAV. Complex ones are I and Q at half scale (a constant-envelope signal of amplitude 1
    with filter overshoot fits); what still clips is counted and said when the file is closed"""
    def __init__(self, rp, path):
        self.rp, self.path, self._w, self.clipped = rp, path, None, 0

    def write(self, data):
        import numpy as np
        x = np.asarray(getattr(data, "data", data)).reshape(-1)
        if self._w is None:
            self._w = self.rp.source.WavSink(self.path, rate=data.meta.Fs, channels=2 if x.dtype.kind == "c" else 1)
        y = 0.5*(np.stack((x.real, x.imag), axis=1) if x.dtype.kind == "c" else x.astype(np.float64))
        self.clipped += int(np.count_nonzero(np.abs(y) >= 1))
        self._w.write(y)
        return self

    def close(self):
        if self._w is not None:
            self._w.close()
        if self.clipped:
            print(f"{self.path}: {self.clipped} values clipped at full scale", file=sys.stderr)

def _front_args(p):
    """--freq and --baud, the same on every command that brings a capture's signal to a profile (rp.profile.Decoder)"""
    p.add_argument("--freq", type=_hz, help="the signal's centre from the capture's [Hz], as 250k (0: it is centred): it is shifted and "
                   "resampled to the profile's rate (rp.profile.Decoder)")
    p.add_argument("--baud", type=_baud, help="the symbol rate [Bd], as 42.667k, for a profile that leaves it open: the "
                   "capture is resampled to it")

def _rate_hint(rp, profile, Fs, params):
    """What to say where a capture is not at the rate its profile takes and nothing resamples it, or None"""
    try:
        want = rp.profile.info(profile, **params).requires.get("Fs")
    except Exception: # (the run itself says what is wrong with the profile or its params)
        return None
    if not want or not Fs or abs(Fs/want - 1) < 0.02:
        return None
    u = _units()
    return (f"this capture is at {u.format(Fs, 'S/s')} and {profile} expects {u.format(want, 'S/s')}: add --freq 0 to resample it "
            "(or the signal's offset from the capture's centre, as --freq 250k)")

def _capture(rp, args, sps=0.0):
    """The source `rpps survey`, `profile` and `rx` read from a file, and what it took it to be, in words"""
    if args.file is None:
        raise ValueError("a capture file or --device, one of them")
    name = str(args.file)
    from pysdrlib.file.sigmf import is_sigmf
    u = _units()
    if is_sigmf(name):
        src = rp.source.SigMF(name, sps=sps)
        return src, f"{name}: SigMF, {u.format(src.Fs, 'S/s')} at {u.format(src.cf, 'Hz')}, {src.datatype} (its metadata)"
    said = rp.source.formats.recorded(name)
    fs, cf = args.fs or said.get("Fs"), args.cf or said.get("cf", 0.0)
    if name.lower().endswith(".wav") and args.fmt is None:
        import wave
        try:
            src = rp.source.Wav(name, cf=cf, sps=sps)
        except (wave.Error, EOFError) as e:
            raise ValueError(f"{name}: not a PCM WAV file ({e or 'it is empty'})") from None
        if args.fs: # (a file whose header says another rate than it was sampled at)
            src.Fs = src.stream.src_Fs = float(args.fs)
        kind = "I and Q" if src.iq else "real" if src.channels == 1 else f"the first of {src.channels} channels"
        return src, f"{name}: WAV, {kind}, {u.format(src.Fs, 'S/s')} ({'--fs' if args.fs else 'its header'}) at {u.format(cf, 'Hz')}"
    if fs is None:
        raise ValueError(f"{name}: give --fs (it isn't SigMF, and no naming in config/filename reads a sample rate from its name)")
    how = "--fs" if args.fs else "its name"
    if name.endswith(".npy"):
        import numpy as np
        src = rp.source.Memory(np.load(name), Fs=fs, cf=cf, sps=sps)
        return src, (f"{name}: {len(src.samples)} {src.samples.dtype} samples, {u.format(fs, 'S/s')} ({how}) at "
                     f"{u.format(cf, 'Hz')}")
    fmt = rp.source.formats.of(name, args.fmt).name
    where = "--cf" if args.cf or "cf" not in said else "its name"
    return (rp.source.File(fmt, name, Fs=fs, cf=cf, sps=sps),
            f"{name}: {fmt} ({'--fmt' if args.fmt else 'by its name'}), {u.format(fs, 'S/s')} ({how}) at "
            f"{u.format(cf, 'Hz')} ({where})")
