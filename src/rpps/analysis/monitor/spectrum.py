"""The spectrum of a monitored stream, as it goes, in a file for a display (`rpps monitor --spectrum`)

    for row in map(json.loads, open("out/spectrum.jsonl")):
        mean, peak = powers(row)       # dB, from -Fs/2 up; row["time"]: the stream's seconds

A line a row, the newest settings.monitor.SPECTRUM_ROWS of them at least and never more than twice as many: the file is
written again without the oldest, so it stays small however long the run."""
import base64
import json
from collections import deque
from pathlib import Path

import numpy as np

from .. import settings


def powers(row):
    """-> (mean, peak) [dB] of a row"""
    lo, step = row["lo"], (row["hi"] - row["lo"])/255
    return tuple(lo + step*np.frombuffer(base64.b64decode(row[k]), np.uint8) for k in ("mean", "peak"))

class SpectrumLog:
    def __init__(self, path):
        self.path = Path(path)
        self._rows = deque(maxlen=settings.monitor.SPECTRUM_ROWS) # the lines a rewrite keeps
        self._lines = 0
        self.path.write_text("")

    def add(self, time, mean, peak):
        """A row: the powers [dB] of the stream up to `time` seconds"""
        lo, hi = float(np.min(mean)), float(np.max(peak))
        scale = 255/max(hi - lo, 1e-9)
        pack = lambda v: base64.b64encode(np.clip((v - lo)*scale + 0.5, 0, 255).astype(np.uint8)).decode()
        line = json.dumps({"time": round(time, 3), "lo": round(lo, 2), "hi": round(hi, 2), "mean": pack(mean), "peak": pack(peak)}) + "\n"
        self._rows.append(line)
        if self._lines + 1 < 2*self._rows.maxlen:
            with open(self.path, "a") as f:
                f.write(line)
            self._lines += 1
            return
        part = self.path.with_suffix(".part")
        part.write_text("".join(self._rows))
        part.replace(self.path)
        self._lines = len(self._rows)
