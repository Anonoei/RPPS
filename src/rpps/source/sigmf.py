"""SigMF recordings (sigmf.org), read and written by pysdrlib

    src = rp.source.SigMF("capture.sigmf-meta")          # or the .sigmf-data path: Fs, cf and the format from the metadata
    for out in src(65536) + rx: ...
    src.annotations                                        # [{"core:sample_start": ..., "core:label": ...}, ...]

    with rp.source.Sink("cf32", "out.sigmf", Fs=2e6, cf=915e6) as sink:
        blocks >> sink                                     # out.sigmf-data, and out.sigmf-meta

The metadata is pysdrlib's (`pysdrlib.file.sigmf`): its datatypes, `core:offset` (sample numbers in `captures` and
`annotations` count from the data file's first), its `pysdrlib:gain` (divided out when scaled) and `pysdrlib:rx` (the
source's `context`, see rp.source.Source: an inverting chain is undone as the samples are read). Blocks start at the
first capture's `core:sample_start` and take its `core:frequency` as cf; later captures are listed in `captures`.
"""
import dataclasses

from .. import _strings
from . import formats as fmts
from .source import File

_s = _strings.of(__name__)

class Followed:
    """What the blocks written to a recording say of it, block by block: Fs, cf and the receive context from the first,
    a retune, samples missing between two"""
    def __init__(self):
        self.Fs = self.cf = self.context = None
        self._next = None # (the stream's generation, the position the next block starts at)
        self._said = 0     # (the stream's unlocked ranges said so far, counting each start and each end)

    def take(self, data):
        """A block -> (its cf when that is another than the one before's, else None; samples missing before it; what
        the radio said of its lock as this block was read, [(sample in the block, label, comment)])"""
        m = data.meta
        if self.Fs is None:
            self.Fs = m.Fs
        elif m.Fs and self.Fs and abs(m.Fs - self.Fs) > 1e-9*self.Fs:
            from pysdrlib import units
            raise ValueError(_s.a_recording_has_one_sample_rate(units_format_fs=units.format(self.Fs, 'Hz'), units_format_m=units.format(m.Fs, 'Hz')))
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
        notes = []
        said = 0
        for first, last in st.unlocked:
            for at, label, comment in ((first, "unlocked", "the reference or an oscillator lost lock from here"),
                                       (last, "locked", "locked again here")):
                if at is not None:
                    said += 1
                    if said > self._said:
                        notes.append((max(0, int(at - m.pos)), label, comment))
        self._said = max(self._said, said)
        return retuned, missing, notes

class SigMF(File):
    """A SigMF recording (the -meta or -data path, or their stem): a File whose format, Fs, cf and context come from the
    metadata. meta: pysdrlib's `Meta`; captures: [(first sample, frequency or None)]; annotations: SigMF's dicts

    scale: samples in [-1, 1), with a recording's `pysdrlib:gain` divided out. The data file stays open until `close()`
    (or the end of a `with` block), which Windows needs before it is deleted or overwritten"""
    def __init__(self, path, sps=0.0, scale=True, correct=True):
        fmts.pysdrlib()
        from pysdrlib.file import sigmf
        data, self.meta_path = sigmf.paths(path)
        self.meta = sigmf.read(self.meta_path)
        start, cf = self.meta.captures[0] if self.meta.captures else (0, None)
        super().__init__(self.meta.fmt, data, self.meta.rate or 1.0, cf or 0.0, sps, scale, context=self.meta.context,
                         correct=correct)
        self.data_path = self.path
        self.datatype = self.meta.raw["global"]["core:datatype"]
        self.captures, self.annotations = self.meta.captures, self.meta.annotations
        self._start = start
        self.seek(0)

    def __str__(self):
        from pysdrlib import units
        return (f"SigMF({self.data_path.name}, {self.datatype}, {units.format(self.Fs, 'S/s')}, "
                f"cf {units.format(self.cf, 'Hz')})")

    def __len__(self):
        return self.max_samp

    def _samples(self, count):
        self.seek(0) # (the recording from its start, each time)
        yield from super()._samples(count)
