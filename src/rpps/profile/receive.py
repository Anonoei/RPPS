"""Many signals of one stream of samples at once, each a process with its own rp.profile.Decoder

    with rp.profile.Receiver(Fs, cf=cf, out="out") as rx:
        rx.add(1, {"profile": "dvbs/qpsk", "offset": -2e6, "baud": 1e6}) # (SignalFile.demod, SignalID.demod)
        for block in blocks:
            for key, packets in rx.feed(block):                           # capture packets, as they come
                ...
        rx.remove(1)                                                      # any time: its frames come out, its files close
    rx.status                                                             # {key: counts, or why it failed}

Each signal writes into out/<key>_<MHz>_<profile>/: bits.bin (the data bits, most significant first) and messages.jsonl
(a message a line, positions in the stream fed). A signal added later starts at the block after. One that fails (a
profile that can't run at this rate, an error) says so in its status; the others go on. `signals.json` and its changes:
`rpps rx`.

Processes start by forkserver where there is one, else spawn (a script needs its `if __name__ == "__main__"` guard).
"""
import json
import multiprocessing
import os
import queue
import signal
import traceback
from pathlib import Path

import numpy as np

from . import settings

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

class _Bits:
    """Data bits to a file as they come, MSB first, the last byte padded"""
    def __init__(self, path, mode="wb"):
        self.f, self.rest, self.count = open(path, mode), np.zeros(0, bool), 0

    def __call__(self, bits):
        self.count += len(bits)
        bits = np.concatenate((self.rest, bits))
        whole = len(bits)//8*8
        self.f.write(np.packbits(bits[:whole]).tobytes())
        self.rest = bits[whole:]

    def close(self):
        if len(self.rest):
            self.f.write(np.packbits(self.rest).tobytes())
        self.f.close()

def _work(key, demod, Fs, cf, folder, again, packets, paths, effort, nice, inbox, outbox):
    """A signal's process: blocks from inbox until None, its files written, packets and status to outbox"""
    signal.signal(signal.SIGINT, signal.SIG_IGN) # (Ctrl-C is the parent's: it ends the signals, their frames out)
    bits = log = None
    try:
        if nice and hasattr(os, "nice"):
            os.nice(nice)
        import rpps as rp
        for d in paths:
            rp.add_config_path(d)
        rp.set_effort(effort)
        data = None
        if folder is not None:
            Path(folder).mkdir(parents=True, exist_ok=True)
            data = bits = _Bits(Path(folder)/"bits.bin", "ab" if again else "wb")
            log = open(Path(folder)/"messages.jsonl", "a" if again else "w")
        dec = rp.profile.Decoder.from_demod(demod, Fs, cf=cf, data=data)
        rules, sent = None, 0

        def take(msgs):
            nonlocal rules
            if log is not None and msgs:
                log.write("".join(json.dumps(m.to_dict()) + "\n" for m in msgs))
                log.flush()
            if packets and msgs:
                if rules is None:
                    rules = rp.profile.load(dec.name, **dec.params).capture
                if out := rules.packets(msgs):
                    outbox.put(("packets", key, out))

        def counts():
            s = dec.status
            return {k: s[k] for k in ("state", "why", "messages", "good", "failed", "load")} | \
                {"bits": 0 if bits is None else bits.count}

        while (item := inbox.get()) is not None:
            start, x = item
            take(dec.feed(x, start=start))
            sent += 1
            if sent % settings.receive.STATUS_BLOCKS == 0:
                outbox.put(("status", key, counts()))
        take(dec.close())
        outbox.put(("done", key, counts()))
    except Exception as e:
        outbox.put(("failed", key, {"state": "failed", "why": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}))
    finally:
        for f in (bits, log):
            if f is not None:
                f.close()

def folder_name(key, demod, cf):
    mhz = ((cf or 0.0) + demod.get("offset", 0.0))/1e6
    return f"{key}_{mhz:+.4f}MHz_{demod['profile'].replace('/', '-')}"

class Receiver:
    """Receive many signals of a stream (see the module)

    Fs, cf: the samples'; out: the directory the signals write into (None: nothing written); packets: give the signals'
    capture packets back from `feed`; drop: a signal that is behind loses the block (counted in its status "dropped": a
    radio), instead of `feed` waiting for it (a file), and runs below this process (settings.receive.NICE: the stream is
    read first)"""
    def __init__(self, Fs, cf=None, out=None, packets=False, drop=False):
        self.Fs, self.cf, self.packets, self.drop = float(Fs), cf, bool(packets), bool(drop)
        self.out = None if out is None else Path(out)
        method = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
        self._mp = multiprocessing.get_context(method)
        self._results = self._mp.Queue()
        self._signals, self.status, self._found = {}, {}, []
        self._closing = {} # key: [process, inbox, whether the end is still to be sent] of one removed without waiting
        self.position = 0
        self._folders = set() # (written in: a signal added again adds to its files)

    def add(self, key, demod, backlog=None):
        """Start receiving a signal from the next block on. demod: what rp.profile.Decoder.from_demod takes; backlog:
        the samples fed just before, which it is given first (one found late)"""
        from .._config import current
        from .._effort import level
        if key in self._closing: # (its files are still being written)
            self._wait(key)
        if key in self._signals:
            raise ValueError(f"signal {key} is being received: remove it first")
        folder = None if self.out is None else str(self.out/folder_name(key, demod, self.cf))
        # (a radio's: room for what comes while a receiver works through its backlog)
        inbox = self._mp.Queue(max(settings.receive.QUEUE, int(settings.receive.LIVE_SECONDS*self.Fs/65536))
                               if self.drop else settings.receive.QUEUE)
        paths = [str(d) for d in reversed(current._EXTRA)] # (added in code: the workers add them again, in order)
        p = self._mp.Process(target=_work, daemon=True, args=(key, dict(demod), self.Fs, self.cf, folder,
                                                              folder in self._folders, self.packets,
                                                              paths, level(),
                                                              settings.receive.NICE if self.drop else 0, inbox, self._results))
        had = {v: os.environ.get(v) for v in THREADS}
        try:
            for v in THREADS: # (a worker a signal: a BLAS thread each. Set where the user has not)
                os.environ.setdefault(v, "1")
            p.start()
        finally:
            for v, value in had.items():
                if value is None:
                    os.environ.pop(v, None)
        self._folders.add(folder)
        self._signals[key] = (p, inbox)
        n = 0 if backlog is None else len(backlog)
        self.status[key] = {"state": "starting", "profile": demod["profile"], "folder": folder, "from": self.position - n,
                            "dropped": 0}
        if n:
            self._put(key, p, inbox, (self.position - n, np.asarray(backlog, np.complex64)))

    def __contains__(self, key):
        return key in self._signals

    def __len__(self):
        return len(self._signals)

    def feed(self, samples):
        """The next block to every signal -> [(key, [capture packets])] that have come since the last call"""
        x = np.asarray(samples, np.complex64)
        item = (self.position, x)
        for key, (p, inbox) in list(self._signals.items()):
            if self.drop:
                try:
                    inbox.put_nowait(item)
                except queue.Full:
                    self.status[key]["dropped"] += len(x)
            else:
                self._put(key, p, inbox, item)
        self.position += len(x)
        return self.poll()

    def _put(self, key, p, inbox, item):
        while key in self._signals:
            try:
                inbox.put(item, timeout=0.05)
                return
            except queue.Full:
                self._read()
                if not p.is_alive() and key in self._signals:
                    self._read()
                    self._gone(key)

    def _gone(self, key):
        """A process that ended without saying why"""
        if key in self._signals:
            p, inbox = self._signals.pop(key)
            inbox.cancel_join_thread()
            self.status[key].update(state="failed", why=f"its process ended ({p.exitcode})")

    def _read(self, wait=None):
        """Take what the signals have said"""
        while True:
            try:
                kind, key, value = self._results.get_nowait() if wait is None else self._results.get(timeout=wait)
            except queue.Empty:
                return
            wait = None
            if kind == "packets":
                self._found.append((key, value))
                continue
            self.status[key].update(value)
            if kind == "failed" and key in self._signals:
                p, inbox = self._signals.pop(key)
                inbox.cancel_join_thread()
                p.join()
            elif kind == "done":
                self.status[key]["state"] = "done"

    def poll(self):
        """[(key, [capture packets])] that have come since the last call"""
        self._read()
        for key in list(self._closing):
            self._reap(key)
        out, self._found = self._found, []
        return out

    def remove(self, key, wait=True):
        """Stop a signal: what its profile holds comes out, its files close. -> its last packets, as `feed` gives them.
        wait False: don't wait for it (a radio's loop): its packets and last status come with later calls"""
        if key in self._signals:
            p, inbox = self._signals.pop(key)
            self._closing[key] = [p, inbox, True]
        if wait and key in self._closing:
            self._wait(key)
        return self.poll()

    def _reap(self, key, timeout=0.0):
        """Move a removed signal's end on: send it, and drop the process once it has said it is done"""
        p, inbox, unsent = self._closing[key]
        if unsent:
            try:
                inbox.put(None, timeout=timeout) if timeout else inbox.put_nowait(None)
                self._closing[key][2] = False
            except queue.Full:
                pass
        if self.status[key]["state"] not in ("done", "failed") and not p.is_alive():
            self._read(wait=0.2)
            if self.status[key]["state"] not in ("done", "failed"):
                inbox.cancel_join_thread()
                self.status[key].update(state="failed", why=f"its process ended ({p.exitcode})")
        if self.status[key]["state"] in ("done", "failed"):
            p.join()
            del self._closing[key]

    def _wait(self, key):
        while key in self._closing:
            self._reap(key, timeout=0.05)
            if key in self._closing:
                self._read(wait=0.05)

    def close(self):
        """Stop every signal -> the last packets"""
        for key in list(self._signals):
            p, inbox = self._signals.pop(key)
            self._closing[key] = [p, inbox, True]
        for key in list(self._closing):
            self._wait(key)
        return self.poll()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
