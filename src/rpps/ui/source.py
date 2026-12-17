"""The file a workbench looks into: bits, symbols (one complex value a symbol) or I/Q samples"""
from pathlib import Path

import numpy as np

from .. import _strings
from ..analysis.chain import INPUTS, Input, Kind
from ..source import read_bits
from . import settings

_s = _strings.of(__name__)

def read(path, kind=None, format=None, fmt=None, fs=None, sps=None, start=0, count=None):
    """The Input a file holds. kind: None: by what it is, as `rpps identify` reads it: a SigMF recording, a file named
    as a sample format (.cf32, .cs16, .cu8 ...), or one with `fmt` or `fs` given, is samples; a complex .npy is symbols;
    anything else is bits. format: how bits are held (`read_bits`); fmt: the sample format of a raw file; fs: the sample
    rate [Hz] (a SigMF recording says its own); sps: samples a symbol; start, count: the part of a file of samples or
    symbols to take (settings.workbench.SAMPLES of them at most)"""
    from pysdrlib.file.sigmf import is_sigmf
    path = Path(path)
    if kind not in (None, *INPUTS):
        raise ValueError(_s.s_as(kind=kind, join_inputs=', '.join(INPUTS)))
    kind = None if kind is None else Kind(kind)
    npy = path.suffix == ".npy"
    array = np.load(path, mmap_mode="r", allow_pickle=False) if npy and path.is_file() else None
    if kind is None:
        if format is not None:
            kind = Kind.BITS
        elif array is not None:
            kind = (Kind.SAMPLES if fs is not None else Kind.SYMBOLS) if np.iscomplexobj(array) else Kind.BITS
        else:
            kind = Kind.SAMPLES if is_sigmf(str(path)) or fmt or fs is not None or _named(path) else Kind.BITS
    if kind == "bits":
        return Input(Kind.BITS, read_bits(path, format, settings.workbench.BITS))
    if array is not None:
        if not np.iscomplexobj(array):
            raise ValueError(_s.are_complex_values(path=path, kind=kind))
        whole = array.reshape(-1)
        total = len(whole)
        at = lambda a, n: np.array(whole[a:a + n], np.complex64)
    else:
        from .. import source
        if is_sigmf(str(path)):
            src = source.SigMF(str(path))
            fs = src.Fs if fs is None else fs
        else:
            src = source.File(source.formats.of(str(path), fmt), str(path))
        total = int(src.max_samp)
        def at(a, n):
            x = np.asarray(src.peek(max(0, min(int(n), total - int(a))), int(a)))
            if not np.iscomplexobj(x):
                raise ValueError(_s.are_complex_values_an_i_q(path=path, kind=kind))
            return x.reshape(-1).astype(np.complex64)
    start = max(0, min(int(start), max(0, total - 1)))
    count = settings.workbench.SAMPLES if count is None else max(1, min(int(count), settings.workbench.SAMPLES))
    x = at(start, count)
    Fs = float(settings.workbench.FS if fs is None else fs)
    sps = float((1 if kind == Kind.SYMBOLS else settings.workbench.SPS) if sps is None else sps)
    if kind == "symbols":
        sps = 1.0
    if not Fs > 0 or not sps > 0:
        raise ValueError(_s.the_sample_rate_and_the_samples())
    return Input(kind, x, Fs, sps, start, total, at, settings.workbench.SAMPLES)

def center(path):
    """The center frequency [Hz] of what a file holds, None: it says none"""
    from pysdrlib.file.sigmf import is_sigmf

    from .. import source
    return (source.SigMF(str(path)).cf or None) if is_sigmf(str(path)) else None

def _named(path):
    """Whether the file's name says an I/Q sample format"""
    from pysdrlib import Formats
    layout = Formats.from_extension(str(path))
    return layout is not None and layout.value.cplx
