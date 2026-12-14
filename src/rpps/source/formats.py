"""Sample file formats: pysdrlib's (`pysdrlib.Formats`), the common names; a complex format is named by the bits of its
I (or Q) alone, as in SigMF

    ci8 ci16 ci32      complex two's complement integers (8, 16 and 32 bit I and Q)
    cu8 cu16 cu32      complex unsigned integers
    cf16 cf32 cf64     complex floats (cf32 is two float32: numpy's complex64; cf64 is complex128)
    i8 u8 f32 ...      real samples
`rp.source.formats.ls()` lists them.
"""

from .. import _pysdrlib

def pysdrlib():
    """The pysdrlib module, refused (ImportError) when it is older than `rpps._pysdrlib.NEED`"""
    return _pysdrlib.check()

def ls():
    """The format names pysdrlib knows"""
    return pysdrlib().Formats.ls()

def of(path, fmt=None):
    """The format of a raw file: `fmt` when given, else what its extension names (".cs16", ".cu8", ".ci16"...), else cf32"""
    return get(fmt or pysdrlib().Formats.from_extension(path) or "cf32")

def get(fmt):
    """A pysdrlib Formats member from its name, its SigMF datatype ("ci16_le"), or a member"""
    Formats = pysdrlib().Formats
    try:
        return Formats.get(fmt)
    except KeyError:
        raise ValueError(f"Unknown format {fmt!r}, have {ls()}") from None
