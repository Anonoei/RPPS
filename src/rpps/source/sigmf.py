"""SigMF recordings: the samples and what they were recorded with (sigmf.org, the core namespace)

    src = rp.source.SigMF("capture.sigmf-meta")          # or the .sigmf-data path: Fs, cf and the format from the metadata
    for out in src(65536) + rx: ...
    src.annotations                                        # [{"core:sample_start": ..., "core:label": ...}, ...]

    with rp.source.SigMFSink("out", Fs=2e6, cf=915e6, datatype="cf32_le") as sink:
        blocks >> sink                                     # out.sigmf-data, and out.sigmf-meta when it is closed

Datatypes: complex or real, float (f32, f64) or integer (i8, i16, i32, u8, u16, u32), little or big endian
("cf32_le", "ci16_be", "ri8"). Integers are scaled to [-1, 1) as File's are. Blocks start at the recording's
`core:sample_start` of its first capture (sample numbers in `captures` and `annotations` count from the data file's
first: `core:offset` is taken off, as pysdrlib does); a capture's `core:frequency` sets cf (the first; later captures
are listed in `captures`). numpy and json only: no sigmf package needed. How the radio received (pysdrlib's
`pysdrlib:rx`: the chain and its LO, whether it inverts, the reference) is the source's `context` (see
rp.source.Source: an inverting chain is undone as the samples are read).
"""
import dataclasses
import datetime
import json
from pathlib import Path

import numpy as np

from .source import Source

def dtype_of(datatype):
    """numpy dtype of the real components, and whether samples are complex, from a SigMF core:datatype"""
    d = datatype.lower()
    cplx = d.startswith("c")
    if not (cplx or d.startswith("r")):
        raise ValueError(f"SigMF datatype {datatype!r}: starts with c (complex) or r (real)")
    body, _, endian = d[1:].partition("_")
    kind, bits = body[0], int(body[1:])
    if kind not in "fiu" or bits not in (8, 16, 32, 64) or (kind == "f" and bits not in (32, 64)):
        raise ValueError(f"SigMF datatype {datatype!r}: not a supported type")
    order = "<" if endian in ("", "le") else ">" if endian == "be" else None
    if order is None:
        raise ValueError(f"SigMF datatype {datatype!r}: endianness le or be")
    return np.dtype(f"{order}{kind}{bits//8}"), cplx

def _paths(path):
    p = Path(path)
    stem = p.with_suffix("") if p.suffix in (".sigmf-meta", ".sigmf-data", ".sigmf") else p
    return Path(str(stem) + ".sigmf-meta"), Path(str(stem) + ".sigmf-data")

def _captures(captures, offset):
    """The captures with their samples counted from the data file's first (`core:offset` taken off); one that another
    has replaced by then is left out"""
    starts = [int(c.get("core:sample_start", 0)) - offset for c in captures]
    return [{**c, "core:sample_start": max(0, start)} for k, (start, c) in enumerate(zip(starts, captures))
            if not (start < 0 and k + 1 < len(starts) and starts[k + 1] <= 0)]

def _annotations(annotations, offset):
    """The annotations counted likewise, cut to what is in the file; those wholly before it are left out"""
    out = []
    for a in annotations:
        start, count = int(a.get("core:sample_start", 0)) - offset, a.get("core:sample_count")
        if start < 0:
            if count is None or start + count <= 0:
                continue
            a = {**a, "core:sample_count": start + count}
        out.append({**a, "core:sample_start": max(0, start)})
    return out

def now():
    """The time now as a SigMF core:datetime"""
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")

class Followed:
    """What the blocks written to a recording say of it, block by block: Fs, cf and the receive context from the first,
    a retune, samples missing between two"""
    def __init__(self):
        self.Fs = self.cf = self.context = None
        self._next = None # (the stream's generation, the position the next block starts at)

    def take(self, data):
        """A block -> (its cf when that is another than the one before's, else None; samples missing before it)"""
        m = data.meta
        if self.Fs is None:
            self.Fs = m.Fs
        elif m.Fs and self.Fs and abs(m.Fs - self.Fs) > 1e-9*self.Fs:
            raise ValueError(f"a recording has one sample rate, {self.Fs:g} Hz, and this block is at {m.Fs:g} Hz")
        st = m.stream
        if self.context is None and st.rx is not None: # How the source received: kept, and whether its samples were put right
            self.context = st.rx
            if st.rx_conjugated and not getattr(st.rx, "undone", False):
                self.context = dataclasses.replace(st.rx, undone=True)
        retuned = None
        if self.cf is None:
            self.cf = data.cf
        elif data.cf != self.cf:
            retuned = self.cf = data.cf
        missing = 0
        if self._next is not None and self._next[0] == st.gen:
            missing = max(0, int(round(m.pos - self._next[1])))
        self._next = (st.gen, m.pos + len(data))
        return retuned, missing

def missing_note(sample, n):
    """The annotation where samples were lost (as pysdrlib's FileSink words it)"""
    return {"core:sample_start": sample, "core:comment": f"{n} samples missing before"}

def _context(glob):
    """The recording's pysdrlib RxContext (`pysdrlib:rx`), None when it has none (or pysdrlib can't read it)"""
    obj = glob.get("pysdrlib:rx")
    if obj is None:
        return None
    try:
        from pysdrlib.base.stream import RxContext
    except ImportError: # pysdrlib before 0.5.1, or none: the samples are read as they are
        return None
    return RxContext.from_json(obj)

class SigMF(Source):
    """A SigMF recording (the -meta or -data path, or their stem): Fs, cf and the datatype from its metadata

    The data file stays memory mapped until `close()` (or the end of a `with` block): close it before the file is deleted
    or overwritten, which Windows refuses while it is mapped"""
    def __init__(self, path, sps=0.0, scale=True, correct=True):
        self.meta_path, self.data_path = _paths(path)
        self.meta = json.loads(self.meta_path.read_text())
        g = self.meta.get("global", {})
        offset = int(g.get("core:offset", 0))
        self.captures = _captures(self.meta.get("captures", []), offset)
        self.annotations = _annotations(self.meta.get("annotations", []), offset)
        first = self.captures[0] if self.captures else {}
        super().__init__(float(g.get("core:sample_rate", 1.0)), float(first.get("core:frequency", 0.0)), sps,
                         context=_context(g), correct=correct)
        self.datatype = g["core:datatype"]
        self.dtype, self.complex = dtype_of(self.datatype)
        self.scale = (1.0/float(2**(8*self.dtype.itemsize - 1))) if (scale and self.dtype.kind in "iu") else 1.0
        self.start = int(first.get("core:sample_start", 0))
        self._map = None
        self.open()

    @property
    def data(self):
        """The recording's raw values, memory mapped (mapped again if the source was closed)"""
        self.open()
        return self._map

    def open(self):
        if self._map is None:
            self._map = np.memmap(self.data_path, dtype=self.dtype, mode="r")

    def close(self):
        """Unmap the data file. Windows can't delete or replace a file while it is mapped; reading again maps it again"""
        self._map = None # The blocks are copies, so this was the only reference

    def __getstate__(self):
        return {**self.__dict__, "_map": None} # Pickled without the data: it is mapped again where it is read

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *a):
        self.close()

    def __str__(self):
        return f"SigMF({self.data_path.name}, {self.datatype}, {self.Fs/1e6:g} MS/s, cf {self.cf/1e6:g} MHz)"

    def __len__(self):
        return len(self.data)//(2 if self.complex else 1) - self.start

    def _read(self, a, b):
        """Samples a .. b (from the first capture's start) as floats"""
        w = 2 if self.complex else 1
        raw = np.asarray(self.data[(self.start + a)*w:(self.start + b)*w], dtype=np.float64)
        if self.dtype.kind == "u":
            raw = raw - float(2**(8*self.dtype.itemsize - 1))
        raw = raw*self.scale
        if self.complex:
            return (raw[0::2] + 1j*raw[1::2]).astype(np.complex64 if self.dtype.itemsize < 8 else np.complex128)
        return raw.astype(np.float32 if self.dtype.itemsize < 8 else np.float64)

    def peek(self, count, start=0):
        return self._sense(self._read(int(start), min(int(start) + int(count), len(self))))

    def _samples(self, count):
        count, n = int(count), len(self)
        for i in range(0, n, count):
            yield self._block(self._read(i, min(i + count, n)), flush=i + count >= n)

class SigMFSink:
    """Blocks written as a SigMF recording: `path`.sigmf-data as they come, `path`.sigmf-meta when closed

    datatype: the SigMF core:datatype written ("cf32_le" default; integer types are scaled from [-1, 1) and clipped).
    Fs, cf: the recording's; else the first block's. annotations: added to the metadata. context: how the samples were
    received (a pysdrlib RxContext, kept as `pysdrlib:rx`); else the first block's stream's (`stream.rx`), marked undone
    when its source conjugated them. From blocks (rp.Data) also: a capture where cf changes (a retune), an annotation
    where samples are missing (a radio's overrun); another sample rate is refused. core:datetime: when the first block
    was written"""
    def __init__(self, path, Fs=None, cf=None, datatype="cf32_le", description=None, annotations=(), context=None):
        self.meta_path, self.data_path = _paths(path)
        self.datatype, self.Fs, self.cf, self.description = datatype, Fs, cf, description
        self.context = context
        self.dtype, self.complex = dtype_of(datatype)
        self.annotations = list(annotations)
        self.captures = [] # past the first: (first sample, cf)
        self.count = 0
        self._followed, self._datetime = Followed(), None
        self._f = open(self.data_path, "wb")

    def write(self, data):
        from ..base.data import _Data
        if self._datetime is None:
            self._datetime = now()
        if isinstance(data, _Data):
            retuned, missing = self._followed.take(data)
            self.Fs = self._followed.Fs if self.Fs is None else self.Fs
            self.cf = self._followed.cf if self.cf is None else self.cf
            self.context = self._followed.context if self.context is None else self.context
            if retuned is not None:
                self.captures.append((self.count, retuned))
            if missing:
                self.annotations.append(missing_note(self.count, missing))
        x = np.asarray(data.data if isinstance(data, _Data) else data)
        parts = np.stack((x.real, x.imag), axis=-1).reshape(-1) if self.complex else np.real(x).reshape(-1)
        if self.dtype.kind in "iu":
            full = float(2**(8*self.dtype.itemsize - 1))
            parts = np.clip(np.round(parts*full + (full if self.dtype.kind == "u" else 0.0)), np.iinfo(self.dtype).min, np.iinfo(self.dtype).max)
        self._f.write(parts.astype(self.dtype).tobytes())
        self.count += len(x)
        return self

    def close(self):
        if self._f is None:
            return
        self._f.close()
        self._f = None
        g = {"core:datatype": self.datatype, "core:sample_rate": float(self.Fs or 1.0), "core:version": "1.0.0",
             "core:recorder": "rpps"}
        if self.description:
            g["core:description"] = self.description
        if self.context is not None:
            from pysdrlib.file.sigmf import EXTENSION_VERSION
            g["core:extensions"] = [{"name": "pysdrlib", "version": EXTENSION_VERSION, "optional": True}]
            g["pysdrlib:rx"] = self.context.json()
        first = {"core:sample_start": 0, "core:frequency": float(self.cf or 0.0)}
        if self._datetime is not None:
            first["core:datetime"] = self._datetime
        captures = [first] + [{"core:sample_start": at, "core:frequency": float(cf)} for at, cf in self.captures]
        meta = {"global": g, "captures": captures,
                "annotations": sorted(self.annotations, key=lambda a: a["core:sample_start"])}
        self.meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
