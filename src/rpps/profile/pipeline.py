"""A branching receiver in several processes: `profile.rx(workers=...)`

The steps before the branch step (the trunk) run in this process, and each group of branches in a process of its own, one
after another, so the receiver goes as fast as its slowest part instead of their sum. Python runs one thread of a process
at a time, which is why these are processes.

    rx = p.rx(workers=3)                                     # the branches in 3 consecutive groups
    rx = p.rx(workers=[["pbch", "pcfich"], ["pdcch"], ["pdsch"]])   # or as named, in the profile's order
    with rx:
        for out in source(65536) + rx:
            for m in rx.take_messages(): ...

The decoded frames are those of `profile.rx()`. What differs:

  * output lags the input: a call returns what is done by then ({branch: Data}, a branch with nothing is absent). The
    block that ends the stream (flush) waits for everything; a source that ends without one wants `drain()`;
  * the workers load the profile again by its name and parameters, so it must be one `rp.profile.load` finds, and a script
    starts them under `if __name__ == "__main__":` (they are spawned);
  * estimates and reports of the branches' steps stay in their processes, and `progress` is not reported;
  * `close()` it (or use `with`) to end the processes.

Branches drive only branches after them, so everything goes one way: the trunk's output, the changes its controls and a
branch's headers make to later steps, the fields a later branch's `select` or `take` reads, and what was decoded. Arrays
go through shared memory.
"""
import copy
import pickle
import queue
import time
import traceback
import weakref
import multiprocessing as mp
from multiprocessing import shared_memory

import numpy as np

from .. import _config
from ..base import control
from ..base.control import Log
from ..base.rpps import FLUSH
from ..errors import ConfigError
from . import settings

def _since(log, at):
    """(the entries from the stream's entry `at` on, the stream's entries so far): a log forgets its oldest"""
    i = min(max(at - log.dropped, 0), len(log)) # (a re-run rewrites the log's end)
    return log[i:], log.dropped + len(log)

class _Link:
    """One direction between two processes: objects, their arrays through shared memory"""
    def __init__(self, ctx):
        n, size = settings.pipeline.SLOTS, settings.pipeline.SLOT_BYTES
        self.shms = [shared_memory.SharedMemory(create=True, size=size) for _ in range(n)]
        self.work, self.free = ctx.Queue(), ctx.Queue()
        for i in range(n):
            self.free.put(i)

    def put(self, obj, waiting):
        """waiting() is called while every slot is in use"""
        while True:
            try:
                slot = self.free.get(timeout=settings.pipeline.POLL)
                break
            except queue.Empty:
                waiting()
        buffers = []
        data = pickle.dumps(obj, 5, buffer_callback=buffers.append)
        raws = [b.raw() for b in buffers]
        if sum(r.nbytes for r in raws) > self.shms[slot].size: # (rare: the first block after an acquisition)
            self.work.put((slot, pickle.dumps(obj, 5), None))
            return
        sizes, at = [], 0
        for r in raws:
            self.shms[slot].buf[at:at + r.nbytes] = r
            sizes.append(r.nbytes)
            at += r.nbytes
        self.work.put((slot, data, sizes))

    def get(self, timeout=None):
        """The next object; raises queue.Empty when none comes in `timeout` s"""
        slot, data, sizes = self.work.get(timeout=timeout) if timeout != 0 else self.work.get_nowait()
        if sizes is None:
            obj = pickle.loads(data)
        else:
            buffers, at = [], 0
            for n in sizes:
                buffers.append(bytearray(self.shms[slot].buf[at:at + n]))
                at += n
            obj = pickle.loads(data, buffers=buffers)
        self.free.put(slot)
        return obj

def _pack(d):
    """A block of data without its stream"""
    m = d.meta
    return (type(d), d.CAT, d.DT, d.REP, np.ascontiguousarray(d.data), bool(d.ctx.get(FLUSH)), m.state, m.delay, m.pos,
            m.flush, d.csi, d.weights, d.failed)

def _unpack(packed, stream):
    from .. import Data
    cls, cat, dt, rep, x, ctx_flush, state, delay, pos, flush, csi, weights, failed = packed
    meta = Data(np.zeros(0, np.complex64), Fs=state.Fs or 1.0, stream=stream).meta
    meta.state, meta.op, meta.delay, meta.pos, meta.flush = state, state.copy(), delay, pos, flush
    d = cls(x, cat, dt, {FLUSH: ctx_flush}, meta, rep)
    d.csi, d.weights, d.failed = csi, weights, failed
    return d

def _tails(slots, since):
    """[(map, in_end)] of the trunk's steps, each map only as far back as output position `since` needs: they grow with
    the stream, and a block asks about its own positions alone"""
    from .control import PosMap
    out = []
    for slot in reversed(slots):
        m = slot.map
        k = len(m.a)
        while k > 1 and m.a[k - 1][1] > since: # (the anchor at or before `since` and all after it)
            k -= 1
        k = max(k - 1, 0)
        g = len(m.gaps)
        while g > 0 and m.gaps[g - 1][1] > since:
            g -= 1
        out.append((PosMap(m.a[k:], m.r0, m.gaps[max(g - 1, 0):]), slot.in_end))
        since = m.back(since)
    return out[::-1]

class _Item:
    """What BranchRunner._read takes"""
    def __init__(self, data, exits, input_):
        self.data, self.exits, self.input = data, exits, input_

def _needs(rx):
    """(trunk step ids a branch's select or take reads, {(source branch, step id): [reading branches]})"""
    trunk, branches = set(), {}
    for b, rules in rx.select.items():
        for j, rule in enumerate(rules):
            src = rx.select_from.get((b, j))
            if src is None:
                trunk.add(rule["step"])
            else:
                branches.setdefault((src, rule["step"]), []).append(b)
    for b, rule in rx.take_rules.items():
        for sid in rule.steps:
            src = rx.take_from.get(b, {}).get(sid)
            if src is None:
                trunk.add(sid)
            else:
                branches.setdefault((src, sid), []).append(b)
    return trunk, branches

def _load(spec):
    from .profile import load
    name, sync, given, how = spec
    return load(name, sync, **given).rx(**how)

class _Worker:
    """A group of branches: packets in, the same packets with what they added out"""
    def __init__(self, rx, group):
        from .. import Data
        self.rx, self.group = rx, group
        rx.group = group
        rx.bus.sent = []
        _, needs = _needs(rx)
        self.reads = {sid for (src, sid), readers in needs.items() if src not in group and set(readers) & set(group)}
        self.says = [(src, sid) for (src, sid), readers in needs.items() if src in group and set(readers) - set(group)]
        self.stream = Data(np.zeros(0, np.complex64), Fs=1.0).stream
        self.at = {}

    def reset(self):
        from .. import Data
        self.rx.reset()
        self.rx.bus.sent = []
        self.stream = Data(np.zeros(0, np.complex64), Fs=1.0).stream
        self.at = {}

    def __call__(self, packet):
        rx, bus = self.rx, self.rx.bus
        src_Fs, t0 = packet["stream"]
        self.stream.src_Fs, self.stream.t0 = src_Fs, t0
        for sid in self.reads:
            said = rx.upstream.setdefault(sid, Log())
            said.trim(settings.runner.LOG)
            said.extend(packet["said"].get(sid, ()))
        for targets, header, fields, pos, key, frm in packet["changes"]:
            if targets & set(self.group):
                bus.queue.append((targets, bus.entries[header], fields, pos, key, frm))
        log, maps = packet["trunk"]
        mine = control.of(self.stream).log
        mine.trim(settings.runner.LOG)
        mine.extend(log)
        if maps is not None:
            for slot, (m, in_end) in zip(rx.trunk.slots, maps):
                slot.map, slot.in_end = m, in_end
        data = _unpack(packet["data"], self.stream)
        with rx._block:
            out = rx._read(_Item(data, packet["exits"], packet["input"]))
        packet["changes"] += [(targets, entry.header, fields, pos, key, frm) for targets, entry, fields, pos, key, frm in bus.sent]
        bus.sent.clear()
        subs = data.meta.stream.states.get(rx)
        for branch, sid in self.says:
            ctl = subs[branch].control
            entries, self.at[branch, sid] = _since(ctl.log if ctl is not None else Log(), self.at.get((branch, sid), 0))
            new = [rx._placed(rx.chains[branch], sid, e) for e in entries if e["step"] == sid]
            packet["said"].setdefault(sid, []).extend(new)
        for name, d in out.items():
            packet["out"][name] = _pack(d)
        for name in self.group:
            for m in rx.chains[name].take_messages():
                m = rx.chains[name].trunk_message(m, rx.frame_at)
                packet["messages"].setdefault(name, []).append(m)
        return packet

_STOP = (None, pickle.dumps(None), None) # What ends a process: no slot, no arrays

def _serve(spec, group, last, into, out, state):
    """A worker process: until None comes. What goes wrong is passed along to the caller. last: its packets go back to
    the caller, which needs only what was decoded"""
    parent = mp.parent_process()

    def waiting():
        if not parent.is_alive():
            raise SystemExit(1)
    try:
        _config.restore(state)
        worker = _Worker(_load(spec), group)
    except BaseException:
        worker = None
        failed = traceback.format_exc()
    while True:
        try:
            packet = into.get(timeout=settings.pipeline.POLL)
        except queue.Empty:
            waiting()
            continue
        if packet is None:
            if not last: # (the next one's turn, behind everything this one passed on)
                out.work.put(_STOP)
            return
        if worker is None:
            packet = {"error": failed}
        elif "error" not in packet:
            try:
                if packet.get("reset"):
                    worker.reset()
                else:
                    packet = worker(packet)
            except BaseException:
                packet = {"error": f"in the process of {group}:\n{traceback.format_exc()}"}
        if last and "out" in packet:
            packet = {"out": packet["out"], "messages": packet["messages"]}
        out.put(packet, waiting)

def _end(processes, links):
    """End the processes and give back the shared memory"""
    if processes and processes[0].is_alive():
        try:
            links[0].work.put(_STOP)
        except (OSError, ValueError):
            pass
    until = time.monotonic() + 2
    while any(p.is_alive() for p in processes) and time.monotonic() < until:
        try: # (what nobody will take: its slot back, for a process waiting for one)
            links[-1].free.put(links[-1].work.get(timeout=0.01)[0])
        except queue.Empty:
            pass
        except (OSError, ValueError):
            break
    for p in processes:
        if p.pid is not None:
            p.join(timeout=0.1)
        if p.is_alive():
            p.kill()
            p.join()
    for link in links:
        for s in link.shms:
            s.close()
            s.unlink()

def _groups(order, workers, built):
    """The branches of `built` (in order) as `workers` says: a number of groups, or the groups' names"""
    if isinstance(workers, int) and not isinstance(workers, bool):
        n = min(workers, len(built))
        if n < 1:
            raise ConfigError("rx(workers=): 1 process of branches or more")
        cut = [round(i*len(built)/n) for i in range(n + 1)]
        return [built[a:b] for a, b in zip(cut, cut[1:])]
    groups = [list(g) for g in workers]
    if [b for g in groups for b in g] != list(order):
        raise ConfigError(f"rx(workers=): groups of the branches, each once and in order {list(order)}, not {groups}")
    return [g for g in ([b for b in g if b in built] for g in groups) if g]

class PipelineRx:
    """A branching receiver over several processes (see the module)"""
    def __init__(self, profile, workers, how):
        from .branch import BranchRunner
        rx = profile.rx(**how)
        if not isinstance(rx, BranchRunner) or rx.trunk is None:
            raise ConfigError(f"profile {profile.name}: rx(workers=) takes a receiver with steps and then branches")
        self.rx, self.order = rx, list(rx.order)
        full = profile.rx(**{**how, "kinds": None}).order if how.get("kinds") is not None else rx.order
        self.groups = _groups(full, workers, self.order)
        self._trunk_reads, _ = _needs(rx)
        rx.group = [] # (this process runs the trunk alone)
        spec = (profile.name, {k: dict(dict.items(v)) for k, v in profile._sync.items()}, dict(profile.given), how)
        ctx = mp.get_context("spawn")
        self._links = [_Link(ctx) for _ in range(len(self.groups) + 1)]
        n = len(self.groups)
        self._processes = [ctx.Process(target=_serve, args=(spec, g, i == n - 1, self._links[i], self._links[i + 1], _config.state()), daemon=True)
                           for i, g in enumerate(self.groups)]
        self._finalizer = weakref.finalize(self, _end, self._processes, self._links)
        for p in self._processes:
            p.start()
        self._clear()

    def _clear(self):
        from .. import Data
        self._sent, self._back, self._logged = 0, 0, 0
        self._done, self._messages, self._kept = [], {}, []
        self._streams = {name: Data(np.zeros(0, np.complex64), Fs=1.0).stream for name in self.order}

    def __repr__(self):
        return f"<PipelineRx {self.rx.name}: trunk | " + " | ".join(" ".join(g) for g in self.groups) + ">"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """End the processes. The receiver can't be used again"""
        self._finalizer()

    def _alive(self):
        for p, g in zip(self._processes, self.groups):
            if not p.is_alive():
                raise RuntimeError(f"{self!r}: the process of {g} ended (exit code {p.exitcode}; -9: killed, as when "
                                   f"memory runs out)")

    def _take(self, timeout):
        """One packet back from the last process; False when none came"""
        try:
            packet = self._links[-1].get(timeout)
        except queue.Empty:
            return False
        if "error" in packet:
            self.close()
            raise RuntimeError(packet["error"])
        self._back += 1
        if not packet.get("reset"):
            self._done.append(packet["out"])
            for name, found in packet["messages"].items():
                held = self._messages.setdefault(name, [])
                held.extend(found)
                del held[:-settings.runner.MESSAGES] # (not taken: the oldest go, as a runner's do)
        return True

    def _waiting(self):
        self._alive()
        while self._take(0):
            pass

    def _send(self, packet):
        if not self._finalizer.alive:
            raise RuntimeError(f"{self!r} is closed")
        self._links[0].put(packet, self._waiting)
        self._sent += 1

    def _drain(self):
        while self._back < self._sent:
            if not self._take(settings.pipeline.POLL):
                self._alive()

    def __call__(self, data, fields=None):
        if fields is not None:
            raise ConfigError(f"{self.rx.name}: fields are for transmitting")
        flush = data.meta.flush
        if self.rx.gap(data):
            self._start_over(data.meta.stream)
        item = self.rx._trunk(data)
        d = item.data
        entries, self._logged = _since(control.of(d.meta.stream).log, self._logged)
        log = [e for e in entries if e["step"] in self._trunk_reads]
        since = d.meta.pos - 2*max(len(d.data), self.rx.frame or 0) - settings.pipeline.BACK
        maps = _tails(self.rx.trunk.slots, since) if self._trunk_reads else None
        self._send({"stream": (d.meta.stream.src_Fs, d.meta.stream.t0), "data": _pack(d), "exits": item.exits,
                    "input": item.input, "trunk": (log, maps), "changes": [], "said": {}, "out": {}, "messages": {}})
        self.rx._input = item.input
        if flush:
            self._drain()
        while self._take(0):
            pass
        return self._outputs()

    def _start_over(self, stream):
        """Samples were lost (BranchRunner.start_over): what is on its way is finished and its frames kept, then every
        process starts again"""
        self._drain()
        self._kept = self.take_messages()
        self._send({"reset": True})
        self._drain()
        self.rx.start_over(stream)
        self.rx.group = []
        self._logged = 0

    def __radd__(self, data):
        return self(data)

    def drain(self):
        """Wait for every block given: what they gave, as a call's. For a stream that ends without a flush"""
        self._drain()
        return self._outputs()

    def _outputs(self):
        """{branch: Data} of what came back since the last call"""
        done, self._done = self._done, []
        out = {}
        for name in self.order:
            parts = [p[name] for p in done if name in p]
            if not parts:
                continue
            x = np.concatenate([p[4] for p in parts]) if len(parts) > 1 else parts[0][4]
            last = parts[-1]
            mask = (np.concatenate([np.zeros(len(p[4]), bool) if p[12] is None else p[12] for p in parts])
                    if any(p[12] is not None for p in parts) else None)
            joined = (*parts[0][:4], x, any(p[5] for p in parts), *parts[0][6:9], any(p[9] for p in parts), None, None, mask)
            if len(parts) == 1:
                joined = last
            out[name] = _unpack(joined, self._streams[name])
        return out

    def take_messages(self):
        """The frames decoded since the last call that have come back, by position"""
        while self._take(0):
            pass
        Fs, cf, t0 = self.rx._input
        trunk = self.rx.trunk
        with self.rx._tlock:
            kept, self._kept = self._kept, []
            out = kept + list(trunk.take_messages())
            found, self._messages = self._messages, {}
            for name in self.order:
                out += [m.placed(trunk.to_input(m.sample), Fs, cf, t0, start=None if m.start is None else trunk.to_input(m.start))
                        for m in found.get(name, ())]
        kinds = self.rx.kinds
        return sorted((m for m in out if kinds is None or m.kind in kinds), key=lambda m: m.sample)

    def reset(self):
        """Ready for a new stream: what is on its way is finished first, and its messages dropped"""
        self._drain()
        self._send({"reset": True})
        self._drain()
        self.rx.reset()
        self.rx.group = []
        self._clear()
        return self
