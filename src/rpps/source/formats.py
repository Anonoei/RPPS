"""Sample file formats: pysdrlib's (`pysdrlib.Formats`), the common names; a complex format is named by the bits of its
I (or Q) alone, as in SigMF

    ci8 ci16 ci32      complex two's complement integers (8, 16 and 32 bit I and Q)
    cu8 cu16 cu32      complex unsigned integers
    cf16 cf32 cf64     complex floats (cf32 is two float32: numpy's complex64; cf64 is complex128)
    i8 u8 f32 ...      real samples
`rp.source.formats.ls()` lists them.

A recording's name often says how it was made, which a raw file has nowhere else to: `recorded` reads it.
"""
import re
from pathlib import Path

from .. import _config, _pysdrlib
from .. import _strings
_s = _strings.of(__name__)

_SI = {"k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}

class Naming:
    """A way recordings are named (config/filename), so a raw file's name gives what the file itself cannot

        {"match": "^site-(?P<cf>\\d+)-(?P<Fs>\\d+)\\.dat$", "scale": {"cf": 1e6, "Fs": 1e3}, "fmt": "ci16"}

    match: a regular expression searched for in the file's name (not its folders). Its named groups `Fs` (sample rate, Hz),
        `cf` (centre frequency, Hz) and `fmt` (sample format) are what the name says; any may be left out. A number may end
        in k, M or G
    scale: what a group's number is multiplied by, where the name is not in Hz: {"cf": 1e6} for MHz
    fmt: the sample format of every file that matches, where the name has no group for it
    priority: within a config folder, higher is tried first (default 0)
    """
    def __init__(self, name, match, scale=None, fmt=None, priority=0):
        self.name, self.fmt, self.scale, self.priority = name, fmt, dict(scale or {}), priority
        try:
            self.match = re.compile(match)
        except re.error as e:
            raise _config.ConfigError(_s.filename_match_is_not_a_regular(name=name, e=e)) from None
        if unknown := set(self.match.groupindex) - {"Fs", "cf", "fmt"}:
            raise _config.ConfigError(_s.filename_match_has_groups_a_name(name=name, sorted_unknown=sorted(unknown)))

    def read(self, filename):
        """{"Fs", "cf", "fmt"}: what `filename` says by this naming, {} when it is not named this way"""
        m = self.match.search(filename)
        if not m:
            return {}
        out = {"fmt": self.fmt} if self.fmt else {}
        for k, v in m.groupdict().items():
            if v is None:
                continue
            if k == "fmt":
                out[k] = v
                continue
            unit = _SI.get(v[-1:], 1.0)
            try:
                x = float(v[:-1] if v[-1:] in _SI else v)*unit*self.scale.get(k, 1.0)
            except ValueError:
                raise _config.ConfigError(_s.filename_read_from_not_a_number(name=self.name, k=k, v=v, filename=filename)) from None
            if x > 0 or k == "cf":
                out[k] = round(x, 3)
        return out

    @staticmethod
    def load(name, obj):
        keys = ("match", "scale", "fmt", "priority")
        return Naming(name.split("/")[-1], **{k: obj[k] for k in keys if k in obj})

_config.declare_definition("filename", {"match": "str! a regular expression, groups Fs, cf, fmt", "scale": "dict a group's multiplier",
    "fmt": "str the sample format of every file that matches", "priority": "int higher first"})
DOMAIN = _config.register_domain("filename", {"filename": Naming.load})

def namings():
    """Every `Naming`, in the order they are tried: a config folder's before those of the folders after it (yours before
    the shipped ones), then by priority"""
    out, seen = [], set()
    for d in _config.layers("filename"):
        here = [_config.load("filename", n) for names in _config.ls("filename", path=d).values() for n in names if n not in seen]
        seen |= {n.name for n in here}
        out += sorted(here, key=lambda n: (-n.priority, n.name))
    return out

def recorded(path):
    """What a capture's file name says it was recorded with: {"Fs": Hz, "cf": Hz, "fmt": name}, each only when the name says
    it. The namings are config/filename's (`namings`), each giving what none before it has: shipped are gqrx's and
    rtl_433's names, a rate or frequency with its unit (x_2.4Msps_915MHz.cs16) and <cf>_<Fs> last (x_915000000_2400000.cs16).
    Another is a file in the filename/ folder of one of your config directories (`Naming` says what it holds)"""
    name, out = Path(str(path)).name, {}
    for naming in namings():
        said = naming.read(name)
        if naming.priority < 0 and ("Fs" in out or "cf" in out):
            continue # (a last resort: for a name nothing else read)
        out = {**said, **out}
    return out

def pysdrlib():
    """The pysdrlib module, refused (ImportError) when it is older than `rpps._pysdrlib.NEED`"""
    return _pysdrlib.check()

def ls():
    """The format names pysdrlib knows"""
    return pysdrlib().Formats.ls()

def of(path, fmt=None):
    """The format of a raw file: `fmt` when given, else what its name says (`recorded`), else what its extension names (".cs16", ".cu8", ".ci16"...), else cf32"""
    return get(fmt or recorded(path).get("fmt") or pysdrlib().Formats.from_extension(path) or "cf32")

def get(fmt):
    """A pysdrlib Formats member from its name, its SigMF datatype ("ci16_le"), or a member"""
    Formats = pysdrlib().Formats
    try:
        return Formats.get(fmt)
    except KeyError:
        raise ValueError(_s.unknown_format_have(fmt=fmt, ls=ls())) from None
