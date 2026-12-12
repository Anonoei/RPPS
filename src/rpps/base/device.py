"""An operator's form over rows on a GPU (rpps._gpu): for rpps.parallel.Channels

An operator that has one declares it beside its host code:

    def device_form(self, i, gpu, rows):   # i: DeviceIn, gpu: the backend, rows: channels
        ...                                # -> DeviceForm, or None

None where the device's stage would not do what the host's does with these settings: the host runs that step, and
everything after it. A stage's form is of `data + op`, a pipe's of `data / op`."""
from dataclasses import dataclass, replace

SAMPLES, SYMBOLS, SOFT, BITS = "samples", "symbols", "soft", "bits"

@dataclass
class DeviceIn:
    """What comes into a step: its kind, the most items a row a push brings, the rate and samples a symbol"""
    kind: str
    cap: int
    Fs: float
    sps: float

@dataclass
class DeviceForm:
    """push(x, flush) -> what the next form takes: x is the device's rows (the first form: samples (rows, n)), None where
    nothing came and the stream may be ending. backlog(): whether it holds output back for another push. checks: its
    bits say which words failed (bit 1). stage: what keeps the rows between pushes (None: nothing does):
    restart(row) has that row as at the start of a stream, kept() gives [(buffer, bytes a row)] of what a row keeps, and
    counters() and set_counters(), where it has them, where its rows are all together. slices: it gives bits where the
    host's step gives LLRs: taken only if nothing after it could have used them (a later form checks its words, so
    decides hard itself, or every step is on the device)"""
    push: object
    out: DeviceIn
    backlog: object = None
    checks: bool = False
    stage: object = None
    slices: bool = False

def streamed(stage, out, **kw):
    """The form of a device stage with push(rows or None, flush): called when something came, or at the end"""
    return DeviceForm(lambda x, flush: None if x is None and not flush else stage.push(x, flush), out,
                      stage=stage, **kw)

def after_hard(form, gpu):
    """A form of bits, taking LLRs: they are sliced first (DeviceForm.slices)"""
    push = form.push
    return replace(form, push=lambda x, flush: push(None if x is None else gpu.hard_rows(x), flush), slices=True)

def bits_of(stage, i, **kw):
    """The form of a device stage from bits to bits at the same rate"""
    return streamed(stage, DeviceIn(BITS, stage.cap, i.Fs, 1), **kw)
