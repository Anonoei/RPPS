"""How many signals the host keeps up with (a radio's), and holds in memory"""
from .. import settings


class Pace:
    """`cap`: the most to receive for now (None: no limit), lowered while a receiver goes on losing much of the stream
    (LOSS of it, BEHIND checks running: a stall of a second or two is not that, and one fewer received would lose more
    than it did), or at once when memory is nearly gone, and raised again once they have kept up. (The stream itself runs before them: one fewer received
    would not read it faster.) `memory`: whether the cap was last lowered for memory"""
    def __init__(self):
        self.cap, self.memory = None, False
        self.losing = None     # the receiver that lost most when the cap was last lowered for losses
        self._mark = None      # (time, {id: samples dropped}) at the last check
        self._behind = 0       # checks in a row with drops
        self._resume = settings.monitor.RESUME
        self._steady = self._raised = float("-inf") # since it has kept up, and when the cap was last raised

    def check(self, now, dropped, short=None):
        """now: the clock [s]; dropped: {id: seconds of the stream dropped} of the receivers running; short: asked at each
        check whether memory is nearly gone (rp.profile.Receiver.short) -> whether `cap` was raised"""
        s = settings.monitor
        if self._mark is None:
            self._mark, self._steady = (now, dropped), now
            return False
        then, had = self._mark
        if now - then < s.PACE:
            return False
        self._mark = (now, dropped)
        if len(dropped) > 1 and short is not None and short():
            self.cap, self.memory, self._behind, self._steady = len(dropped) - 1, True, 0, now
            self.losing = None
            return False
        if any(n - had.get(k, 0) > s.LOSS*(now - then) for k, n in dropped.items()):
            self._behind += 1
            self._steady = now
            if self._behind >= s.BEHIND and len(dropped) > 1: # (the last one stays: nothing is left to give)
                if now - self._raised < self._resume: # (let back too soon: longer next time)
                    self._resume *= 2
                    self._raised = float("-inf")
                self.cap, self.memory, self._behind = len(dropped) - 1, False, 0
                self.losing = max(dropped, key=lambda k: dropped[k] - had.get(k, 0))
            return False
        self._behind = 0
        if self.cap is None or now - self._steady < self._resume:
            return False
        self.cap, self._steady, self._raised, self.losing = self.cap + 1, now, now, None
        return True
