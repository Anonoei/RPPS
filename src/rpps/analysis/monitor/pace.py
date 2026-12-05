"""How many signals a radio's host keeps up with"""
from .. import settings

class Pace:
    """`cap`: the most to receive for now (None: no limit), lowered while receivers drop samples and raised again once
    they have kept up. (The stream itself runs before them: one fewer received would not read it faster.)"""
    def __init__(self):
        self.cap = None
        self._mark = None      # (time, {id: samples dropped}) at the last check
        self._behind = 0       # checks in a row with drops
        self._resume = settings.monitor.RESUME
        self._steady = self._raised = float("-inf") # since it has kept up, and when the cap was last raised

    def check(self, now, dropped):
        """now: the clock [s]; dropped: {id: samples dropped} of the receivers running -> whether `cap` was raised"""
        s = settings.monitor
        if self._mark is None:
            self._mark, self._steady = (now, dropped), now
            return False
        then, had = self._mark
        if now - then < s.PACE:
            return False
        self._mark = (now, dropped)
        if any(n > had.get(k, 0) for k, n in dropped.items()):
            self._behind += 1
            self._steady = now
            if self._behind >= s.BEHIND and len(dropped) > 1: # (the last one stays: nothing is left to give)
                if now - self._raised < self._resume: # (let back too soon: longer next time)
                    self._resume *= 2
                    self._raised = float("-inf")
                self.cap, self._behind = len(dropped) - 1, 0
            return False
        self._behind = 0
        if self.cap is None or now - self._steady < self._resume:
            return False
        self.cap, self._steady, self._raised = self.cap + 1, now, now
        return True
