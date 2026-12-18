"""Hash of the C++ kernel sources, so a dev checkout can tell when rpps._native was built from other sources

setup.py loads this file by path (it imports nothing from rpps) and compiles the hash into the extension as
`_native.SRC_HASH`; rpps._accel compares it with the sources in the checkout on import.
"""
import hashlib
from pathlib import Path


def source_hash(src_dir, *headers):
    """First 16 hex digits of the SHA-256 over the paths and contents of the .cpp, .hpp and .inl files under src_dir, and
    under each of `headers` (the directories of libraries' headers built into the kernels: pysdrlib's FFT)"""
    h = hashlib.sha256()
    for root in (Path(src_dir), *map(Path, headers)):
        for name, p in sorted((p.relative_to(root).as_posix(), p) for p in root.rglob("*")):
            if p.suffix in (".cpp", ".hpp", ".inl"):
                h.update(name.encode())
                h.update(p.read_bytes().replace(b"\r\n", b"\n")) # The same hash for a CRLF checkout (Windows)
    return h.hexdigest()[:16]
