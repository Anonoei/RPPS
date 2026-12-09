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
    try:
        live = rp.source.Device(dev, cf=cf, Fs=Fs, rx_gain=a.gain)
        return rp.source.Memory.capture(live, int(a.seconds*Fs), skip=int(0.45*Fs)) # (a retuned radio delivers the old frequency a while)
    finally:
        dev.close()
