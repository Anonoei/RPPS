"""Argument types for the project scripts: values as pysdrlib.units reads them, in Hz and seconds ("409M", "12.5k",
"500ms", "5min"), given to a script in the unit its code works in

    ap.add_argument("--cf", type=mhz)     # --cf 407.6125M -> 407.6125

Centre frequencies and sample rates (`mhz`) below 1 kHz are refused: "--fs 4" is a mistake, not 4 Hz."""
from pysdrlib import units

_tuned = units.Quantity("a frequency or rate in Hz of at least 1k, such as 409M or 2.4M", "Hz", minimum=1e3)

def mhz(text):
    """A centre frequency or sample rate, in MHz"""
    return _tuned(text)/1e6

def mhz_span(text):
    """A width, which may be under 1 kHz or 0, in MHz"""
    return units.parse_hz(text)/1e6

def khz(text):
    """A width or offset, in kHz"""
    return units.parse_hz(text)/1e3

def mhz_range(text):
    """"118M-174M" -> (118.0, 174.0)"""
    lo, hi = text.split("-")
    return mhz(lo), mhz(hi)

seconds = units.parse_time                 # "20", "500ms", "5min"
count = units.parse_count                  # "1M"
db = units.parse_db                        # "10", "10dB"
dbm = units.Quantity("a level such as -30 or -30dBm", "dBm", prefixes={})

def milliseconds(text):
    """A duration, in ms"""
    return units.parse_time(text)*1e3

def microseconds(text):
    """A duration, in us"""
    return units.parse_time(text)*1e6
