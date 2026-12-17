"""The bits of a file"""
from pathlib import Path

import numpy as np

from .. import _strings

_s = _strings.of(__name__)

def read_bits(path, format=None, most=None):
    """The bits of a file (0/1, uint8). format: "bits" (one a byte), "bytes" (packed, first bit the most significant),
    "npy"; None: by what it holds. most: of a file, that many bytes from its start (None: all)"""
    path = Path(path)
    if format == "npy" or (format is None and path.suffix == ".npy"):
        x = np.load(path, allow_pickle=False).ravel()
        if np.iscomplexobj(x):
            raise ValueError(_s.complex_values_are_symbols_or_samples(path=path))
        if x.size and not np.isin(x, (0, 1)).all():
            raise ValueError(_s.bits_are_0_and(path=path))
        return x.astype(np.uint8)
    with open(path, "rb") as f:
        raw = np.frombuffer(f.read(-1 if most is None else most), np.uint8)
    if format is None:
        format = "bits" if raw.size and raw.max() <= 1 else "bytes"
    if format == "bits":
        if raw.size and raw.max() > 1:
            raise ValueError(_s.not_one_bit_a_byte_format(path=path))
        return raw.copy()
    if format != "bytes":
        raise ValueError(_s.format_bits_bytes_or_npy(format=format))
    return np.unpackbits(raw)
