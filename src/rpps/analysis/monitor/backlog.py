"""The samples held of a stream, for what starts late"""
from collections import deque

import numpy as np

class Backlog:
    """The last `keep` samples fed, at least (whole blocks)"""
    def __init__(self, keep):
        self.keep, self._blocks, self._held, self._end = int(keep), deque(), 0, 0

    def add(self, x):
        self._blocks.append(x)
        self._held += len(x)
        self._end += len(x)
        while self._blocks and self._held - len(self._blocks[0]) >= self.keep:
            self._held -= len(self._blocks.popleft())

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
