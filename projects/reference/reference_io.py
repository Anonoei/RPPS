"""What the reference tools share: a capture from a file or the radio, with its receive context"""
from pysdrlib import units


def add_source_args(ap, fs=15.36, seconds=0.6, gain=0.45, freq_required=True):
    """The arguments `source` reads: --freq, --fs, --file, --fmt, --seconds, --gain (fs: the default in MS/s)"""
    from quantities import mhz, seconds as time
    ap.add_argument("--freq", type=mhz, required=freq_required, help="centre frequency over the air [Hz, as 409M]")
    ap.add_argument("--fs", type=mhz, default=fs, help=f"sample rate [samples/s] (default {fs:g}M)")
    ap.add_argument("--file", help="a capture instead of the radio (a .sigmf brings its receive context)")
    ap.add_argument("--fmt", help="the capture's pysdrlib format (default: what its extension names, else cf32; not for .sigmf)")
    ap.add_argument("--seconds", type=time, default=seconds, help=f"how long to capture (default {seconds:g})")
    ap.add_argument("--gain", type=units.parse_gain, default=gain, help=f"receive gain: a fraction of the radio's range, decibels (30dB) or auto (default {gain:g})")


def add_save_arg(ap):
    """`--save FILE`, for a tool that measures something of the radio (`save`)"""
    ap.add_argument("--save", help="put what was measured into this pysdrlib frontends file (JSON), in the radio's entry; a server's "
                    "radio: the file its server reads (--frontends)")

def save(src, path, **figures):
    """`pysdrlib.frontends.save` for the radio `src` was captured from (`--save`); SystemExit: it was a file"""
    import pysdrlib
    radio = getattr(src, "radio", None)
    if radio is None:
        raise SystemExit("--save: measure with the radio (a capture file does not say which radio made it)")
    try:
        pysdrlib.frontends.save(path, radio, **figures)
    finally:
        radio.close()
    print(f"saved in {path}; the radio takes it at its next open")

def source(a, file=None):
    """A source with `peek` from the parsed arguments: the file (`file` overrides --file), else `seconds` of the radio
    (radio_io: $PYSDRLIB_RADIO) captured into memory with its receive context"""
    import rpps as rp
    Fs, cf = a.fs*1e6, (a.freq or 0.0)*1e6
    path = file or a.file
    if path:
        from pysdrlib.file.sigmf import is_sigmf
        if is_sigmf(path):
            return rp.source.SigMF(path)
        return rp.source.File(rp.source.formats.of(path, a.fmt).name, path, Fs=Fs, cf=cf)
    import radio_io
    dev = radio_io.device(want={"freq": cf, "rate": Fs})
    held = False
    try:
        live = rp.source.Device(dev, cf=cf, Fs=Fs, rx_gain=a.gain)
        got = rp.source.Memory.capture(live, int(a.seconds*Fs), skip=int(0.45*Fs)) # (a retuned radio delivers the old frequency a while)
        if getattr(a, "save", None):
            got.radio, held = dev, True # (`save` asks it which radio it is, and closes it)
        return got
    finally:
        if not held:
            dev.close()
