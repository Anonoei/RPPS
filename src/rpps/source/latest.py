"""The newest samples of a source that does not stop, for what looks as often as it can

    with rp.source.Latest(rp.source.Device("hackrf", cf=433.92e6, Fs=2e6), count=1_000_000) as live:
        while got := live.read(timeout=2):
            x, position = got          # the newest `count` samples, and where they end in the stream
            ...                        # however long this takes, the radio is still read
"""
import threading
from collections import deque

import numpy as np

from .. import _strings
from .source import Device

_s = _strings.of(__name__)

class Latest:
    """The newest `count` samples of `source`, read in a thread of its own from the start (see the module). ended: the
    source gave its last (a recording's end, a radio lost: `source.lost`, or `error`, what it raised)"""
    def __init__(self, source, count, block=1 << 14):
        if count < 1:
            raise ValueError(_s.latest_1_sample_or_more_not(count=count))
        self.source, self.count, self.block = source, int(count), int(block)
        self.position = 0 # samples read so far
        self.ended, self.error = False, None
        self._pieces, self._held = deque(), 0
        self._seen = 0    # the position the last `read` gave
        self._stop = False
        self._new = threading.Condition()
        self._thread = threading.Thread(target=self._run, name="rpps-latest", daemon=True)
        self._thread.start()

    def _run(self):
        try:
            blocks = self.source(self.block)
            try:
                for blk in blocks:
                    x = np.array(blk.data) # (a radio's block is used again)
                    with self._new:
                        self._pieces.append(x)
                        self._held += len(x)
                        self.position += len(x)
                        while self._held - len(self._pieces[0]) >= self.count:
                            self._held -= len(self._pieces.popleft())
                        self._new.notify_all()
                    if self._stop:
                        break
            finally:
                blocks.close()
        except Exception as e: # (the caller's thread says it)
            self.error = e
        finally:
            with self._new:
                self.ended = True
                self._new.notify_all()

    def read(self, timeout=0.0):
        """(the newest `count` samples, the position they end at), once `count` have come and more since the last `read`,
        waiting up to `timeout` seconds for that; else None. An ended source gives what it had, once"""
        ready = lambda: self.ended or (self._held >= self.count and self.position != self._seen)
        with self._new:
            if not self._new.wait_for(ready, timeout) or self.position == self._seen:
                return None
            self._seen = self.position
            pieces = list(self._pieces)
        return np.concatenate(pieces)[-self.count:], self._seen

    def close(self):
        """Stop reading (the source is the caller's to close)"""
        self._stop = True
        if isinstance(self.source, Device) and self._thread.is_alive():
            self.source.stop() # (one that is silent gives no block to stop at)
        self._thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
