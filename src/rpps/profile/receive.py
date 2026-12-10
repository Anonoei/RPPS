"""Many signals of one stream of samples at once, each a process with its own rp.profile.Decoder, or in groups on a GPU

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

gpu=True: signals that can be grouped (rp.profile.group: their demod says everything and every step of the profile
runs on a device) are received together, a process a group; the others as before. A signal's status says which:
"gpu" the group's number, or "host" why not. gpu="require": `add` refuses a signal that can't be grouped. A grouped
signal differs from one of its own: its messages' positions are those of the pass that gave them, and a backlog reaches
back no further than its group has been receiving (a new group: all of it).

A stream is split once (rpps.profile.shared): one filter bank (signal.PFBank) cuts it into channels, and each signal's
process is sent those it lies in and puts them together; its status says "decimated". Only a signal too wide for that is
sent the stream itself. A banked signal's messages' samples are still of the stream fed, on a grid of that many; its
filtering differs a little from a Decoder's own.

A block is written to shared memory once for every process (rpps.profile.ring).

No more processes are started than memory holds (the free memory, a control group's limit, or RPPS_MAX_MEMORY): `holds`
says whether a signal has room, `add` raises rp.errors.OutOfMemory where not. One signal always has. `short` says when
memory is nearly gone all the same: remove one (`rpps monitor` and `rpps rx` do, the least by priority).

Processes start by forkserver where there is one, else spawn (a script needs its `if __name__ == "__main__"` guard).
"""
import re
import json
import multiprocessing
import os
import queue
import signal
import time
import traceback
from pathlib import Path

import numpy as np

from .. import _memory
from ..errors import OutOfMemory
from . import settings
from .ring import InPieces, Reader, Ring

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

class _Output:
    """What one signal gives: its files, its capture packets, its counts"""
    def __init__(self, key, folder, again, packets, outbox):
        self.key, self.packets, self.outbox = key, packets, outbox
        self.bits = self.log = self.rules = None
        if folder is not None:
            Path(folder).mkdir(parents=True, exist_ok=True)
            self.bits = _Bits(Path(folder)/"bits.bin", "ab" if again else "wb")
            self.log = open(Path(folder)/"messages.jsonl", "a" if again else "w")

    def take(self, msgs, name, params):
        if self.log is not None and msgs:
            self.log.write("".join(json.dumps(m.to_dict()) + "\n" for m in msgs))
            self.log.flush()
        if self.packets and msgs:
            if self.rules is None:
                from .profile import load
                self.rules = load(name, **params).capture
            if out := self.rules.packets(msgs):
                self.outbox.put(("packets", self.key, out))

    def say(self, kind, counts):
        self.outbox.put((kind, self.key, counts | {"bits": 0 if self.bits is None else self.bits.count}))

    def close(self):
        for f in (self.bits, self.log):
            if f is not None:
                f.close()

def _setup(paths, effort, nice):
    """A worker process before its work -> rpps"""
    signal.signal(signal.SIGINT, signal.SIG_IGN) # (Ctrl-C is the parent's: it ends the signals, their frames out)
    if nice and hasattr(os, "nice"):
        os.nice(nice)
    import rpps as rp
    for d in paths:
        rp.add_config_path(d)
    rp.set_effort(effort)
    return rp

def _why(e):
    return {"state": "failed", "why": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}

def _work(key, demod, Fs, cf, cut, folder, again, packets, paths, effort, nice, inbox, outbox, done, stop):
    """A signal's process: blocks from inbox until None, its files written, packets and status to outbox. done: its
    counter of the ring's blocks; stop: once set, the blocks still waiting are left unread. cut: None where the blocks are the stream's; else frames of its channels
    (rpps.profile.shared), those of what came before first"""
    out, read = None, Reader(done)
    try:
        rp = _setup(paths, effort, nice)
        out = _Output(key, folder, again, packets, outbox)
        D, own = 1, None
        if cut is not None: # The bank's channels the signal lies in, put together here
            from . import shared
            D, rate = cut.D, Fs
            own = shared.Receiving(rate, cut)
            Fs, cf = Fs/D, None if cf is None else cf + own.centre
            demod = demod | {"offset": own.offset}
        dec = rp.profile.Decoder.from_demod(demod, Fs, cf=cf, data=out.bits, gather=settings.receive.BLOCK)
        said, taken, span = 0, 0, 0 # (span: samples fed since it last said)

        def take(msgs):
            for m in msgs: # (placed in the stream fed, not the channel)
                m.sample *= D
            out.take(msgs, dec.name, dec.params)

        def counts():
            s = dec.status
            return {k: s[k] for k in ("state", "why", "messages", "good", "failed", "load")}

        while (item := inbox.get()) is not None:
            if stop.value:
                continue
            start, x = item
            if isinstance(x, tuple):
                x = read(x)
            if own is not None: # (frames of its channels)
                start, x = own(start, x)
                if not len(x):
                    continue
            take(dec.feed(x, start=start)) # (what was lost before it is the decoder's to see)
            taken += 1
            span += len(x)
            if taken - said >= settings.receive.STATUS_BLOCKS or span >= settings.receive.STATUS_SECONDS*Fs:
                said, span = taken, 0
                out.say("status", counts())
        take(dec.close())
        out.say("done", counts())
    except Exception as e:
        outbox.put(("failed", key, _why(e)))
    finally:
        if out is not None:
            out.close()

def _work_group(plan, Fs, cf, paths, effort, nice, inbox, outbox, done, stop):
    """A group's process: from inbox ("add", key, folder, again, packets, offset, start, backlog or None),
    ("remove", key), (start, samples) and None for the end"""
    rows, members = {}, {} # {key: row}, {row: [_Output, counts]}
    read = Reader(done)
    try:
        _setup(paths, effort, nice)
        from .group import Group
        group = Group(plan, Fs, cf=cf)
        load, sent = None, 0

        def counts(c):
            state = "locked" if c["good"] or (not c["messages"] and c["any"]) else "searching"
            return {"state": state, "why": None, **{k: c[k] for k in ("messages", "good", "failed")}, "load": load}

        def take(got):
            for r, (bits, msgs) in got.items():
                out, c = members[r]
                if out.bits is not None:
                    out.bits(bits)
                c["any"] |= bool(len(bits))
                c["messages"] += len(msgs)
                c["good"] += sum(m.crc_ok is True for m in msgs)
                c["failed"] += sum(m.crc_ok is False for m in msgs)
                out.take(msgs, plan.profile, dict(plan.params))

        def finish(key):
            r = rows.pop(key)
            out, c = members.pop(r)
            group.remove(r)
            out.say("done", counts(c))
            out.close()

        while (item := inbox.get()) is not None:
            if item[0] == "add":
                _, key, folder, again, packets, offset, start, backlog = item
                r = group.free()
                rows[key] = r
                members[r] = [_Output(key, folder, again, packets, outbox),
                              {"messages": 0, "good": 0, "failed": 0, "any": False}]
                take(group.add(r, offset, backlog, start))
            elif item[0] == "remove":
                finish(item[1])
            elif not stop.value:
                start, x = item
                if isinstance(x, tuple):
                    x = read(x)
                t = time.perf_counter()
                take(group.feed(x, start=start))
                span = len(x)/Fs
                load = (time.perf_counter() - t)/span if load is None else 0.9*load + 0.1*(time.perf_counter() - t)/span
                sent += 1
                if sent % settings.receive.STATUS_BLOCKS == 0:
                    for out, c in members.values():
                        out.say("status", counts(c))
        take(group.close())
        for key in list(rows):
            finish(key)
    except Exception as e:
        for key in rows:
            outbox.put(("failed", key, _why(e)))
        outbox.put(("group failed", None, _why(e)))
    finally:
        for out, _ in members.values():
            out.close()

class _Group:
    """The parent's side of a group's process"""
    def __init__(self, plan, number, process, inbox):
        self.plan, self.number, self.process, self.inbox = plan, number, process, inbox
        self.keys = set()

_NOT_IN_A_NAME = re.compile(r'[<>:"/\\|?*]') # (what a Windows file name can't have)

def folder_name(key, demod, cf):
    mhz = ((cf or 0.0) + demod.get("offset", 0.0))/1e6
    return f"{key}_{mhz:+.4f}MHz_{_NOT_IN_A_NAME.sub('-', demod['profile'])}"

class Receiver:
    """Receive many signals of a stream (see the module)

    Fs, cf: the samples'; out: the directory the signals write into (None: nothing written); packets: give the signals'
    capture packets back from `feed`; drop: a signal that is behind loses the block (counted in its status "dropped": a
    radio), instead of `feed` waiting for it (a file), and runs below this process (settings.receive.NICE: the stream is
    read first); gpu: True, group what can be on a GPU; "require", and refuse what can't (see the module)"""
    def __init__(self, Fs, cf=None, out=None, packets=False, drop=False, gpu=False):
        if gpu not in (False, True, "require"):
            raise ValueError(f'gpu: True, False or "require", not {gpu!r}')
        self.Fs, self.cf, self.packets, self.drop = float(Fs), cf, bool(packets), bool(drop)
        self.gpu = gpu
        self._groups, self._numbers = [], 0
        self.out = None if out is None else Path(out)
        method = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
        self._mp = multiprocessing.get_context(method)
        self._results = self._mp.Queue()
        self._signals, self.status, self._found = {}, {}, []
        self._closing = {} # key: [process, inbox, whether the end is still to be sent] of one removed without waiting
        self.position = 0
        self._ring = None
        self._stop = None # (shared with the processes: set, they read no more)
        self._bank = None # rpps.profile.shared.Shared, once a signal's channel is cut out here
        self._read_by = {} # {inbox: (its process's counter of the ring's blocks, the process)}
        self._folders = set() # (written in: a signal added again adds to its files)

    def holds(self, demod):
        """Whether memory has room to receive this signal too (a process of its own, or a row of a group running); one
        signal always is. `add` raises rp.errors.OutOfMemory where not"""
        return self._fits_process() or self._joins(self._plan(demod)) is not None

    def _fits_process(self):
        """Whether memory holds another process, with those that have not said anything yet still to take theirs"""
        if not self._signals:
            return True
        of = {} # {inbox: whether none of its signals has said anything}
        for key, (_, inbox) in self._signals.items():
            of[inbox] = of.get(inbox, True) and self.status[key]["state"] == "starting"
        s = settings.receive
        return _memory.holds(s.PROCESS_BYTES, used=s.PROCESS_BYTES*(len(of) + len(self._closing)),
                             coming=s.PROCESS_BYTES*sum(of.values()), spare=s.LEFT_BYTES)

    def short(self):
        """Whether memory is nearly gone with more than one signal being received: processes grew past what was taken
        for them, or something else took it. Remove the one that matters least, or the system picks one to kill"""
        return len(self._signals) > 1 and not _memory.holds(0, spare=settings.receive.LEFT_BYTES//2)

    def _plan(self, demod):
        """With `gpu`: the signal's group plan, or why it has none; else None"""
        if not self.gpu:
            return None
        from .group import plan
        return plan(demod, self.Fs, cf=self.cf)

    def _joins(self, plan):
        """A running group with a row for a signal of this plan, or None"""
        if plan is None or isinstance(plan, str):
            return None
        return next((g for g in self._groups
                     if g.plan.joins(plan) and len(g.keys) < settings.group.ROWS and g.process.is_alive()), None)

    def add(self, key, demod, backlog=None):
        """Start receiving a signal from the next block on. demod: what rp.profile.Decoder.from_demod takes; backlog:
        the samples fed just before, which it is given first (one found late)"""
        if key in self._closing: # (its files are still being written)
            self._wait(key)
        if key in self._signals:
            raise ValueError(f"signal {key} is being received: remove it first")
        plan = self._plan(demod)
        if isinstance(plan, str) and self.gpu == "require":
            raise ValueError(f"signal {key} can't be received on a GPU: {plan}")
        if self._joins(plan) is None and not self._fits_process():
            raise OutOfMemory(f"signal {key}: memory holds no more than the {len(self._signals)} received; remove one, "
                              "or see RPPS_MAX_MEMORY")
        folder = None if self.out is None else str(self.out/folder_name(key, demod, self.cf))
        again = folder in self._folders
        self._folders.add(folder)
        self.status[key] = {"state": "starting", "profile": demod["profile"], "folder": folder, "from": self.position,
                            "dropped": 0}
        n = 0 if backlog is None else len(backlog)
        held = None if not n else InPieces(np.asarray(backlog, np.complex64))
        if plan is not None and not isinstance(plan, str):
            g = self._group(plan)
            g.keys.add(key)
            self._signals[key] = (g.process, g.inbox)
            self.status[key]["gpu"] = g.number
            self.status[key]["from"] = self.position - n
            self._put(key, g.process, g.inbox, ("add", key, folder, again, self.packets, float(demod.get("offset", 0.0)),
                                                self.position - n, held))
            return
        if plan is not None:
            self.status[key]["host"] = plan
        from . import shared
        cut = shared.cut(demod, self.Fs)
        s = settings.receive # (a channel's blocks are settings.receive.BLOCK long: so many fewer wait)
        inbox = self._inbox(None if cut is None or not self.drop else max(s.QUEUE, int(s.LIVE_SECONDS/s.BLOCK)))
        p = self._start(_work, inbox, key, dict(demod), self.Fs, self.cf, cut, folder, again, self.packets)
        self._signals[key] = (p, inbox)
        self.status[key]["from"] = self.position - n
        if cut is not None:
            if self._bank is None or not len(self._bank): # (nothing was fed to it while it had no signal)
                if self._bank is None: # (one with no signals is as false as none)
                    self._bank = shared.Banked(self.Fs)
                self._bank._start(self.position, None if not n else np.asarray(backlog, np.complex64))
            self._bank.add(key, cut, np.asarray(backlog, np.complex64) if n else None, self.position - n)
            self.status[key]["decimated"] = cut.D
        elif n:
            self._put(key, p, inbox, (self.position - n, held))

    @property
    def _depth(self):
        """Items a process's queue holds at most (a radio's: room for what comes while a receiver works through its
        backlog; its blocks of the stream are counted in the ring, `_blocks`)"""
        s = settings.receive
        return max(s.QUEUE, int(s.LIVE_SECONDS*self.Fs/s.SLOT)) if self.drop else s.QUEUE

    def _blocks(self, size):
        """Blocks of `size` samples a process may be behind by"""
        s = settings.receive
        if not self.drop:
            return s.QUEUE
        return max(s.QUEUE, min(int(s.LIVE_SECONDS*self.Fs/size), s.RING_BYTES//(8*size)))

    def _inbox(self, depth=None):
        return self._mp.Queue(depth or self._depth)

    def _start(self, work, inbox, *args):
        """A worker process: work(*args, paths, effort, nice, inbox, outbox)"""
        from .._config import current
        from .._effort import level
        paths = [str(d) for d in reversed(current._EXTRA)] # (added in code: the workers add them again, in order)
        done = self._mp.RawValue("q", 0)
        if self._stop is None:
            self._stop = self._mp.RawValue("b", 0)
        p = self._mp.Process(target=work, daemon=True, args=(*args, paths, level(),
                                                             settings.receive.NICE if self.drop else 0, inbox,
                                                             self._results, done, self._stop))
        had = {v: os.environ.get(v) for v in THREADS}
        try:
            for v in THREADS: # (a worker a signal: a BLAS thread each. Set where the user has not)
                os.environ.setdefault(v, "1")
            p.start()
        finally:
            for v, value in had.items():
                if value is None:
                    os.environ.pop(v, None)
        self._read_by[inbox] = (done, p)
        return p

    def _group(self, plan):
        """A group with a row for a signal of this plan: one running, else a new one"""
        if (g := self._joins(plan)) is not None:
            return g
        inbox = self._inbox()
        self._numbers += 1
        g = _Group(plan, self._numbers, self._start(_work_group, inbox, plan, self.Fs, self.cf), inbox)
        self._groups.append(g)
        return g

    def _grouped(self, key):
        return next((g for g in self._groups if key in g.keys), None)

    def __contains__(self, key):
        return key in self._signals

    def __len__(self):
        return len(self._signals)

    def feed(self, samples, start=None):
        """The next block to every signal -> [(key, [capture packets])] that have come since the last call. start: the
        stream index of samples[0] (a source's `meta.pos`; None: right after the last): what was lost before it is a gap
        to each signal, as rp.profile.Decoder takes one"""
        x = np.asarray(samples, np.complex64)
        if start is not None:
            self.position = int(start)
        to = {} # {inbox: (process, its signals)}: a group's gets the block once
        banked = self._bank is not None and len(self._bank)
        if banked:
            for key in self._bank.keys():
                if key not in self._signals: # (one that failed)
                    self._bank.remove(key)
            items, lost = self._bank.feed(x, self.position, drop=self.drop)
            for key, item in items:
                self._channel(key, item)
            if lost: # (a radio's: the bank is behind; its signals lose the block, and the bank starts over where it goes on)
                self._dropped(self._bank.keys(), len(x))
        for key, (p, inbox) in self._signals.items():
            if banked and key in self._bank:
                continue
            to.setdefault(inbox, (p, []))[1].append(key)
        # (a radio's reader that is behind gets nothing: it holds no slot)
        if self.drop:
            for inbox, (p, keys) in list(to.items()):
                if inbox.full() or (self._ring is not None
                                    and self._ring.held(self._read_by[inbox][0]) >= self._blocks(self._ring.size)):
                    del to[inbox]
                    self._dropped(keys, len(x))
        item = (self.position, self._shared(x, to))
        for inbox, (p, keys) in to.items():
            if item[1] is None: # (a radio's, and every slot is being read)
                self._dropped(keys, len(x))
            elif self.drop:
                try:
                    inbox.put_nowait(item)
                except queue.Full:
                    self._dropped(keys, len(x))
            else:
                self._put(keys[0], p, inbox, item)
        self.position += len(x)
        return self.poll()

    def _channel(self, key, item):
        """Frames of its channels (frame, Y) to a signal's process"""
        if key not in self._signals:
            return
        p, inbox = self._signals[key]
        if self.drop:
            try:
                inbox.put_nowait(item)
            except queue.Full:
                self._dropped([key], len(item[1])*self._bank.hop)
        else:
            self._put(key, p, inbox, item)

    def _dropped(self, keys, n):
        for key in keys:
            self.status[key]["dropped"] += n

    def _shared(self, x, to):
        """x as it is sent to the processes of `to`: a Ref to its place in the ring; itself where it is longer than the
        ring's slots; None where a radio's finds no slot free (a file's waits for one)"""
        if not to or not len(x):
            return x
        if self._ring is None:
            size = max(len(x), settings.receive.SLOT)
            # (as many as a process may be behind by, and some for those that keep up)
            self._ring = Ring(self._blocks(size) + settings.receive.SPARE, size)
        if len(x) > self._ring.size:
            return x
        while True:
            ref = self._ring.put(x, [self._read_by[inbox] for inbox in to])
            if ref is not None or self.drop:
                return ref
            self._read()
            time.sleep(0.001)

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
            self._forget(inbox)
            self.status[key].update(state="failed", why=f"its process ended ({p.exitcode})")
            if (g := self._grouped(key)) is not None: # (the others of its group with it)
                self._groups.remove(g)
                for other in g.keys - {key}:
                    self._gone(other)

    def _forget(self, inbox):
        """A process that has ended: its queue goes (with its pipe and thread), and what it never took"""
        inbox.cancel_join_thread()
        self._read_by.pop(inbox, None)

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
            if kind == "group failed":
                continue
            self.status[key].update(value)
            if kind == "failed" and key in self._signals:
                p, inbox = self._signals.pop(key)
                inbox.cancel_join_thread()
                if (g := self._grouped(key)) is not None:
                    g.keys.discard(key)
                    if g.keys:
                        continue
                    self._groups.remove(g)
                p.join()
                self._forget(inbox)
            elif kind == "done":
                self.status[key]["state"] = "done"

    def poll(self):
        """[(key, [capture packets])] that have come since the last call"""
        if self._bank is not None: # (what the bank has finished since the last block goes on now)
            for key, item in self._bank.ready():
                self._channel(key, item)
        self._read()
        for key in list(self._closing):
            self._reap(key)
        out, self._found = self._found, []
        return out

    def remove(self, key, wait=True):
        """Stop a signal: what its profile holds comes out, its files close (a grouped one's is dropped). -> its last
        packets, as `feed` gives them. wait False: don't wait for it (a radio's loop): its packets and last status come
        with later calls"""
        if key in self._signals:
            self._end(key)
        if wait and key in self._closing:
            self._wait(key)
        return self.poll()

    def _end(self, key):
        if self._bank is not None and key in self._bank:
            for item in self._bank.remove(key):
                self._channel(key, item)
        if key not in self._signals: # (its process ended just now)
            return
        p, inbox = self._signals.pop(key)
        g = self._grouped(key)
        self._closing[key] = [p, inbox, [None] if g is None else [("remove", key)], g]
        if g is not None:
            g.keys.discard(key)
            if not g.keys: # (its last: the process ends)
                self._groups.remove(g)
                self._closing[key][2:] = [[("remove", key), None], None]

    def _reap(self, key, timeout=0.0):
        """Move a removed signal's end on: send it, and drop the process once it has said it is done"""
        p, inbox, unsent, group = self._closing[key]
        while unsent:
            try:
                inbox.put(unsent[0], timeout=timeout) if timeout else inbox.put_nowait(unsent[0])
                unsent.pop(0)
            except queue.Full:
                break
        if self.status[key]["state"] not in ("done", "failed") and not p.is_alive():
            self._read(wait=0.2)
            if self.status[key]["state"] not in ("done", "failed"):
                inbox.cancel_join_thread()
                self.status[key].update(state="failed", why=f"its process ended ({p.exitcode})")
        if self.status[key]["state"] in ("done", "failed"):
            if group is None: # (its process was this signal's own, or ends with it)
                p.join()
                self._read_by.pop(inbox, None)
            del self._closing[key]

    def _wait(self, key):
        while key in self._closing:
            self._reap(key, timeout=0.05)
            if key in self._closing:
                self._read(wait=0.05)

    def close(self, timeout=None):
        """Stop every signal -> the last packets (grouped ones too give out what they hold). timeout: seconds to be done
        in: what a signal has not read yet is left unread (what its decoder holds still comes out), and a process not
        done by then is killed (its status says why)"""
        end = None if timeout is None else time.monotonic() + timeout
        if end is not None and self._stop is not None:
            self._stop.value = 1
        for g in list(self._groups):
            keys = [k for k in self._signals if k in g.keys]
            for i, key in enumerate(keys):
                p, inbox = self._signals.pop(key)
                self._closing[key] = [p, inbox, [None] if i == 0 else [], None]
            self._groups.remove(g)
        if self._bank is not None:
            if end is None:
                for key, item in self._bank.flush():
                    self._channel(key, item)
            self._bank.close()
            self._bank = None
        for key in list(self._signals):
            self._end(key)
        killed = False
        while self._closing:
            for key in list(self._closing):
                self._reap(key, timeout=0.01)
            if self._closing:
                self._read(wait=0.01)
                if end is not None and time.monotonic() >= end:
                    self._kill()
                    killed = True
        if self._ring is not None:
            self._ring.close()
            self._ring = None
        if self._stop is not None:
            self._stop.value = 0 # (one added later reads)
        if not killed:
            return self.poll()
        out, self._found = self._found, [] # (what a killed process was saying may be cut short: not read)
        return out

    def _kill(self):
        """End the processes still closing: their files are as far as they got"""
        for key, (p, inbox, _, _) in self._closing.items():
            p.kill()
            p.join()
            self._forget(inbox)
            self.status[key].update(state="done", why="stopped before it had finished")
        self._closing.clear()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
