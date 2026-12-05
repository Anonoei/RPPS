"""The projects' sample files, read and written by RPPS (`rp.source`, on pysdrlib): the format is what the extension
says (".cf32", ".cs16", ".cu8"...), else cf32; a SigMF recording's comes from its metadata. Samples are complex64 with
full scale at +-1."""
import numpy as np

from pysdrlib import Formats
from pysdrlib.file import sigmf

import rpps as rp

def source(path, fmt=None):
    """The file as an `rp.source.File` (SigMF: `rp.source.SigMF`)"""
    if fmt is None and sigmf.is_sigmf(path):
        return rp.source.SigMF(path)
    if fmt is None and Formats.from_extension(path) is None:
        fmt = "cf32"
    return rp.source.File(fmt, path)

def length(path, fmt=None):
    """Samples in the file"""
    return source(path, fmt).max_samp

def load(path, seconds=None, fs=None, count=None, start=0, fmt=None):
    """Samples from `start` on: all of them, `count`, or `seconds` at `fs` (fewer where the file ends first)"""
    src = source(path, fmt)
    if seconds is not None:
        count = int(seconds*fs)
    left = max(0, src.max_samp - int(start))
    count = left if count is None else min(int(count), left)
    if not count:
        return np.zeros(0, np.complex64)
    return np.asarray(src.peek(count, int(start)), np.complex64)

def save(path, x, fs=None, cf=None):
    """Write samples (cf32 unless the extension says otherwise); a SigMF recording also keeps `fs` and `cf`"""
    fmt = None if sigmf.is_sigmf(path) or Formats.from_extension(path) else "cf32"
    with rp.source.Sink(fmt, path, Fs=fs, cf=cf) as sink:
        sink.write(np.asarray(x, np.complex64))
