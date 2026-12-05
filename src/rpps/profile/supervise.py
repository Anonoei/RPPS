"""Keeping a Receiver running what is wanted, within the memory free (rp.profile.Supervisor)

    watch = rp.profile.Supervisor(rp.profile.Receiver(Fs, cf=cf), tell=print_event)
    watch.follow({"ch1": demod1, "ch2": demod2})     # add, remove and change signals until that is what runs
    for block in source(n):
        watch.feed(block.data, start=block.meta.pos)
        watch.check()                                # once a second or so
    watch.close()
"""

class Supervisor:
    """rx: a rp.profile.Receiver. tell(event, key, status): "added", "removed", "waiting" (memory has no room), "pruned"
    (stopped for memory, it waits), "end" or "failed". packets(found): what the receiver gave, [(key, packets)], when
    packets are wanted. least(running) -> the key that matters least, stopped first when memory is nearly gone (default:
    the last added)

    running: {key: demod}; waiting: keys memory has no room for"""
    def __init__(self, rx, tell, packets=None, least=None):
        self.rx, self.tell, self.packets, self.least = rx, tell, packets, least
        self.running, self.waiting, self.want = {}, set(), {}
        self._done, self._failed = set(), set()

    def follow(self, want=None):
        """Add and remove signals until what runs is `want`, {key: demod} (None: what was last asked for)"""
        if want is not None:
            self.want = dict(want)
        rx = self.rx
        for key in [k for k in self.running if self.want.get(k) != self.running[k]]:
            self._stop(key, "removed")
        for key, demod in self.want.items():
            if key not in self.running and key not in self._done:
                if not rx.holds(demod):
                    if key not in self.waiting:
                        self.waiting.add(key)
                        self.tell("waiting", key, None)
                    continue
                self.waiting.discard(key)
                rx.add(key, demod)
                self.running[key] = demod
                self.tell("added", key, rx.status[key])

    def feed(self, samples, start=None):
        self._give(self.rx.feed(samples, start=start))
        self.failures()

    def check(self):
        """When memory is nearly gone, stop the signal that matters least; try those waiting again"""
        if self.rx.short():
            key = self.least(self.running) if self.least is not None else list(self.running)[-1]
            self._stop(key, "pruned")
            self.waiting.add(key)
        if self.waiting:
            self.follow()

    def failures(self):
        """Tell of the signals that have failed since the last call"""
        for key, st in self.rx.status.items():
            if st["state"] == "failed" and key not in self._failed:
                self._failed.add(key)
                self.tell("failed", key, st)

    def again(self):
        """For a source that can be read again: end what runs (it stays ended) and start what waited, from position 0.
        Returns the samples the pass read"""
        read = self.rx.position
        for key in list(self.running):
            self._done.add(key)
            self._stop(key, "end")
        self.waiting.clear()
        self.rx.position = 0
        return read

    def close(self):
        """Close the receiver: what it still gave. `running` stays, with their last status in rx.status"""
        return self.rx.close()

    def _give(self, found):
        if self.packets is not None:
            self.packets(found)

    def _stop(self, key, event):
        self._give(self.rx.remove(key))
        del self.running[key]
        self.tell(event, key, self.rx.status[key])
