"""The control path, as operators see it (rpps.profile.control)

A header step (a physical header, a link header) and a frame sync publish what they decoded, with the absolute stream
position it applies from; a step that drops or inserts items anchors positions. They live on `meta.stream.control`.
What a profile does with them (tables, controls, runners) is rpps.profile.control.

Both directions:

    publish(meta, op, {"modcod": 12, "pilots": 1}, at=<input position>, out=<index in this call's output>, span=None,
            group=None)
        at: absolute position in the op's input from which the fields apply. out: where that is in what the op gives in
        this call (None: nothing it gives is affected). span: input items the fields hold for, after which they go back
        to the controls' defaults (a PLCP rate holds for its payload only; 0, as None, never goes back). group: publications made from one header
        share it (default: `at`), so a runner that re-runs keeps them together
    anchor(meta, op, at, out, rate=None, back=False)
        a step that drops or inserts items says which output item an input position became, so positions translate
        exactly through it. back: used only to take output positions back to the input (where a message started), not to
        carry changes forward: for what a step learns only as it reads on (a sync that lost its lock and found it again)
    emit(meta, op, kind, fields, bits=None, ok=None, at=<input position>, frame=None, parts=None)
        a decoded frame, for whoever reads the profile's messages (rpps.profile.message): its fields, its payload bits,
        whether its check passed, from absolute position `at` in the op's input (where the frame starts). frame: the
        whole frame's bits as received (header, payload, FCS) when the op has more than the payload; parts: where each
        part is in them, {"header" | "payload" | "fcs" | ...: (first bit, bits)}. The op's `check_name`, when it has
        one, names the check behind `ok`
"""

from . import settings


class Log(list):
    """A list that forgets its oldest entries; `dropped` counts them, so entry i is the stream's dropped + i"""
    dropped = 0

    def trim(self, keep):
        """Down to `keep` entries, once there are twice that"""
        n = len(self) - keep
        if n > keep:
            del self[:n]
            self.dropped += n

class Control:
    """The control path of one stream (`stream.control`)

    published, anchors, messages: what operators reported since the runner last collected them (the runner empties these)
    log: the changes the runner accepted, in order (the newest `rpps.profile.settings.runner.LOG`; `log.dropped` counts
        those forgotten): {"step", "fields", "at"}, and "group" (where the header the fields
        were read from starts) when that is not "at"
    reports: what did not go as announced: late changes re-run or dropped, restarts, fields with no table row, values a
        step refused
    rerun: re-runs done; buffer: the re-run buffer's current size, in items at its first step
    """
    __slots__ = ("published", "anchors", "messages", "log", "reports", "rerun", "buffer", "managed")
    def __init__(self):
        self.published, self.anchors, self.messages = [], [], []
        self.log, self.reports = Log(), Log()
        self.rerun, self.buffer = 0, 0
        self.managed = False # A profile runner empties the three lists above

    def add(self, queue, item):
        """Append to `published`, `anchors` or `messages`; with no runner to read them, only the newest are kept"""
        queue.append(item)
        keep = settings.control.QUEUE
        if not self.managed and len(queue) > 2*keep:
            del queue[:-keep]

    def fields(self, step=None):
        """The field sets published so far, oldest first: [(step id, fields, position)]"""
        return [(e["step"], e["fields"], e["at"]) for e in self.log if step is None or e["step"] == step]

def of(stream):
    """The stream's Control, made on first use"""
    if stream.control is None:
        stream.control = Control()
    return stream.control

def publish(meta, op, fields, at, out=None, span=None, group=None):
    """Fields an op decoded (or was given, transmitting), applying from absolute input position `at` onward (see module)"""
    c = of(meta.stream)
    c.add(c.published, (op, dict(fields), int(at), None if out is None else int(out),
                        None if span is None else int(span), int(at) if group is None else group))

def cut_short(data, op, ctx, enc, also=()):
    """A frame starts at `data`: drop the item `op` held in `ctx` for the frame before (its partial block or codeword, under
    (op, enc), and the keys of `also`), say it was cut short if it held any, and anchor the output at the frame's start"""
    held = ctx.pop((op, enc), None)
    for key in also:
        ctx.pop(key, None)
    if held is not None and len(held):
        of(data.meta.stream).reports.append({"what": "cut short", "step": str(op.name), "items": int(len(held)),
                                             "at": int(data.meta.pos)})
    anchor(data.meta, op, data.meta.pos, 0)

def anchor(meta, op, at, out, rate=None, back=False):
    """Absolute input position `at` became item `out` of this call's output (a step that drops or inserts items)"""
    c = of(meta.stream)
    c.add(c.anchors, (op, int(at), int(out), rate, bool(back)))

def emit(meta, op, kind, fields, bits=None, ok=None, at=0, frame=None, parts=None):
    """A decoded frame (see module): kind None takes the profile step's id"""
    c = of(meta.stream)
    c.add(c.messages, (op, kind, dict(fields or {}), None if bits is None else bits, ok, int(at),
                       None if frame is None else (frame, dict(parts or {}))))
