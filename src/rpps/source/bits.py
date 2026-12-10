"""The bits of a file"""
from pathlib import Path

import numpy as np

def read_bits(path, format=None, most=None):
    """The bits of a file (0/1, uint8). format: "bits" (one a byte), "bytes" (packed, first bit the most significant),
    "npy"; None: by what it holds. most: of a file, that many bytes from its start (None: all)"""
    path = Path(path)
    if format == "npy" or (format is None and path.suffix == ".npy"):
        x = np.load(path, allow_pickle=False).ravel()
        if np.iscomplexobj(x):
            raise ValueError(f"{path}: complex values are symbols or samples, not bits")
        if x.size and not np.isin(x, (0, 1)).all():
            raise ValueError(f"{path}: bits are 0 and 1")
        return x.astype(np.uint8)
    with open(path, "rb") as f:
        raw = np.frombuffer(f.read(-1 if most is None else most), np.uint8)
    if format is None:
        format = "bits" if raw.size and raw.max() <= 1 else "bytes"
    if format == "bits":
        if raw.size and raw.max() > 1:
            raise ValueError(f"{path}: not one bit a byte (--format bytes for packed ones)")
        return raw.copy()
    if format != "bytes":
        raise ValueError(f"format {format!r}: bits, bytes or npy")
    return np.unpackbits(raw)
