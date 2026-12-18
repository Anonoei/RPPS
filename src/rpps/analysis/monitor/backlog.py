"""The samples held of a stream, for what starts late"""
from collections import deque

import numpy as np


class Backlog:
    """The last `keep` samples fed, at least (whole blocks). fill: the longest gap held as zeros"""
    def __init__(self, keep, fill=0):
        self.keep, self.fill = int(keep), int(fill)
        self._blocks, self._held, self._end = deque(), 0, 0

    def add(self, x, start=None):
        """start: the stream position of x[0] (None: right after the last). A gap of up to `fill` samples is held as
        zeros; at a longer one, or a step back, what was held goes"""
        if start is not None and start != self._end:
            if 0 < start - self._end <= self.fill and self._blocks:
                self.add(np.zeros(start - self._end, np.complex64))
            else:
                self._blocks.clear()
                self._held, self._end = 0, int(start)
        self._blocks.append(x)
        self._held += len(x)
        self._end += len(x)
        while self._blocks and self._held - len(self._blocks[0]) >= self.keep:
            self._held -= len(self._blocks.popleft())

    def count(self, position):
        """How many samples from stream position `position` on are held"""
        return max(min(self._held, self._end - position), 0)

    def since(self, position):
        """The samples from stream position `position` on (what is still held of them); only their blocks are copied"""
        n = max(min(self._held, self._end - position), 0)
        blocks, have = [], 0
        for x in reversed(self._blocks):
            if have >= n:
                break
            blocks.append(x)
            have += len(x)
        if not blocks:
            return np.zeros(0, np.complex64)
        return np.concatenate(blocks[::-1])[have - n:]

    def pieces(self, position):
        """[the blocks] that hold the samples from stream position `position` on, in order, the first cut at it (nothing joined, nothing
        copied: a list to work on while the stream goes on)"""
        n = max(min(self._held, self._end - position), 0)
        blocks, have = [], 0
        for x in reversed(self._blocks):
            if have >= n:
                break
            blocks.append(x)
            have += len(x)
        blocks = blocks[::-1]
        if blocks:
            blocks[0] = blocks[0][have - n:]
        return blocks
