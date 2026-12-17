"""The device and what every operation needs of it: pipelines compiled once, buffers kept and grown

Buffers are kept by name (an operation's own), so a stream of batches of one size allocates once. Threads share a device:
each has working buffers, bind groups and a staging buffer of its own, so one waiting for the device holds up no other.
`lock` guards what they do share (pipelines, constants, uniform blocks), never a wait. Whether their operations
overlap or take turns is by adapter type (`operation`).

A submission costs far more than the work of a small dispatch, and so does a wait: what an operation reads goes in the
submission of its dispatches (`run(steps, reads=...)`), never in one of its own
"""
import itertools
import re
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path

import numpy as np

from ... import events
from .. import settings
from ... import _strings
_s = _strings.of(__name__)

_DIR = Path(__file__).resolve().parent


def _code(source):
    """The WGSL of `source`.wgsl, a line `//#include name` of it replaced by name.wgsl's"""
    read = lambda name: (_DIR / f"{name}.wgsl").read_text(encoding="utf-8")
    return re.sub(r"(?m)^//#include (\w+)$", lambda m: read(m[1]), read(source))


def operation(fn):
    """An operation of a backend, or of a stage of one (its `core`): in turn with the other threads' on the adapter types
    of `settings.webgpu.ONE_AT_A_TIME`"""
    @wraps(fn)
    def run(self, *args, **kw):
        with getattr(self, "core", self).turn():
            return fn(self, *args, **kw)
    return run


def kernels():
    """[(file, entry point)] of every kernel of the backend"""
    entry = re.compile(r"@compute\s*@workgroup_size\([^)]*\)\s*fn\s+(\w+)")
    return [(f.stem, e) for f in sorted(_DIR.glob("*.wgsl")) for e in entry.findall(_code(f.stem))]

class _Slot(threading.local):
    """A thread's own: working buffers by name, bind groups, where reads are mapped (dropped when the thread ends)"""
    def __init__(self):
        self.buffers, self.binds, self.kept, self.staging, self.generation = {}, {}, {}, None, 0


class Profile:
    """What the operations cost while `Core.profile()` is on, all threads together. submits, waits (reads of the
    device) and wait_s (the time in them), bytes up and down, and kernels {name: [dispatches, ns on the device]} (ns 0
    on an adapter without timestamps). str(profile): a table"""
    def __init__(self, timed):
        self.timed = timed
        self.submits = self.waits = self.up = self.down = 0
        self.wait_s = 0.0
        self.kernels = {}

    def __str__(self):
        total = sum(ns for _, ns in self.kernels.values())
        lines = [f"{self.submits} submissions, {self.waits} waits of {1000*self.wait_s:.1f} ms, "
                 f"{self.up/1e6:.1f} MB up, {self.down/1e6:.1f} MB down"
                 + (f", {total/1e6:.1f} ms in kernels" if self.timed else ", no timestamps")]
        for name, (n, ns) in sorted(self.kernels.items(), key=lambda k: (-k[1][1], -k[1][0])):
            share = f"{ns/1e6:9.2f} ms {100*ns/total:5.1f}%" if total else ""
            lines.append(f"  {name:32s} {n:7d} x {share}")
        return "\n".join(lines)


class DeviceArray:
    """Rows left on the device for the next operation: a [rows, L] array in `buffer`, with the dispatches that make it
    (`steps`, after zeroing `clear`) not yet submitted: they go with the next operation's, in its submission. The buffers
    are the thread's working ones, so it is used by the next operation that takes it, on the same thread, and no later"""
    def __init__(self, core, buffer, shape, dtype, steps, clear=()):
        self.core, self.buffer, self.shape, self.dtype = core, buffer, tuple(shape), np.dtype(dtype)
        self.steps, self.clear = list(steps), list(clear)

    def __len__(self):
        return self.shape[0]

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return int(np.prod(self.shape))

    def reshape(self, *shape):
        rest = self.size//int(np.prod([n for n in shape if n != -1]))
        return DeviceArray(self.core, self.buffer, [rest if n == -1 else n for n in shape], self.dtype, self.steps,
                           self.clear)

    def numpy(self):
        """The array, on the host"""
        return self.core.fetch(self)


class Core:
    def __init__(self, wgpu, adapter):
        self._wgpu = wgpu
        self.adapter = dict(adapter.info)
        # (the adapter's own buffer limits: the defaults stop at 128 MiB a binding, a large batch of long codes)
        want = ("max-buffer-size", "max-storage-buffer-binding-size", "max-compute-workgroup-storage-size")
        self._timed = "timestamp-query" in adapter.features
        self.device = adapter.request_device_sync(required_limits={k: adapter.limits[k] for k in want},
                                                  required_features=["timestamp-query"] if self._timed else [])
        self.queue = self.device.queue
        self._tick = self._period() if self._timed else 0.0
        self.max_groups = self.device.limits["max-compute-workgroups-per-dimension"]
        self.max_binding = self.device.limits["max-storage-buffer-binding-size"]
        self.lock = threading.RLock()
        self._turn = threading.RLock()
        self._pipelines, self._constants, self._uniforms = {}, {}, {}
        self._graphs = {}
        self._slot, self._thread = _Slot(), None
        self._kept = {} # {id: buffer} of the shared ones kept (a thread's are in its slot). Only the bind groups of kept
        self._generation = 0 # buffers are cached (an id is reused once freed); a drop makes every thread's stale
        self._prof, self._names = None, {} # (a Profile while one is taken; {id(pipeline): its name})
        self._serials = itertools.count() # (a buffer's own number: what a bind group is kept by, never used again)

    def _period(self):
        """Nanoseconds a timestamp tick (wgpu-native gives the device's ticks; wgpu-py has no call for their length)"""
        try:
            from wgpu.backends.wgpu_native._ffi import lib
            return float(lib.wgpuQueueGetTimestampPeriod(self.queue._internal))
        except (ImportError, AttributeError):
            return 1.0

    @contextmanager
    def profile(self):
        """`with gpu.profile() as p:` counts what runs inside (a Profile). It times each dispatch in a pass of its own
        and reads the times back, so what runs inside is slower than outside: time a run without it"""
        prof, before = Profile(self._timed), self._prof
        self._prof = prof
        try:
            yield prof
        finally:
            self._prof = before

    def turn(self):
        """Held while an operation runs: nothing on the adapter types whose threads' operations may overlap"""
        return self._turn if self.adapter.get("adapter_type") in settings.webgpu.ONE_AT_A_TIME else nullcontext()

    def _count(self, **counts):
        prof = self._prof
        if prof is not None:
            with self.lock:
                for name, n in counts.items():
                    setattr(prof, name, getattr(prof, name) + n)

    def pipeline(self, source, entry):
        """The compute pipeline of `entry` in the file `source`.wgsl, compiled once"""
        p = self._pipelines.get((source, entry))
        if p is None:
            with self.lock:
                p = self._pipelines.get((source, entry))
                if p is None:
                    events.report("setup", f"compiling the GPU kernel {source}.{entry}")
                    module = self.device.create_shader_module(
                        code=_code(source))
                    p = self._pipelines[(source, entry)] = self.device.create_compute_pipeline(
                        layout="auto", compute={"module": module, "entry_point": entry})
                    self._names[id(p)] = f"{source}.{entry}"
        return p

    def prewarm(self):
        """Compile every kernel on a thread of its own, returned: under half a second once, so that none waits for its first
        use. It stops early where the program ends first"""
        def run():
            for source, entry in kernels():
                if not threading.main_thread().is_alive():
                    return
                try:
                    self.pipeline(source, entry)
                except Exception: # (its first use says what is wrong with it)
                    pass
        thread = threading.Thread(target=run, name="rpps-gpu-prewarm")
        thread.start()
        return thread

    def new_buffer(self, nbytes, uniform=False):
        U = self._wgpu.BufferUsage
        usage = U.UNIFORM | U.COPY_DST if uniform else U.STORAGE | U.COPY_SRC | U.COPY_DST | U.INDIRECT
        b = self.device.create_buffer(size=max(16, (int(nbytes) + 3)//4*4), usage=usage)
        b.serial = next(self._serials)
        return b

    def _keep(self, b):
        self._kept[id(b)] = b
        return b

    def _drop(self, cache):
        """Forget every buffer of `cache` (not destroyed: a step not yet submitted may hold one)"""
        for b in cache.values():
            del self._kept[id(b)]
        cache.clear()
        self._generation += 1

    def on_own_thread(self, fn, *args):
        """fn(*args) on a thread the backend keeps: for work asked by short-lived threads (a batcher's tasks), as buffers
        are a thread's own and one thread keeps one set"""
        with self.lock:
            if self._thread is None:
                self._thread = ThreadPoolExecutor(1)
        return self._thread.submit(fn, *args).result()

    def buffer(self, name, nbytes):
        """This thread's kept buffer `name`, at least `nbytes` long"""
        slot = self._slot
        b = slot.buffers.get(name)
        if b is None or b.size < nbytes:
            size = max(nbytes, 0 if b is None else 2*b.size)
            if b is not None:
                slot.binds.clear()  # (bind groups hold the old one)
                del slot.kept[id(b)]
                b.destroy()
            b = slot.buffers[name] = self.new_buffer(size)
            slot.kept[id(b)] = b
        return b

    def upload(self, name, a):
        a = np.ascontiguousarray(a)
        b = self.buffer(name, a.nbytes)
        if a.nbytes:
            self.write(b, a)
        return b

    def write(self, b, a):
        a = np.ascontiguousarray(a)
        if a.nbytes % 4:
            a = np.concatenate((a.reshape(-1).view(np.uint8), np.zeros(4 - a.nbytes % 4, np.uint8)))
        self.queue.write_buffer(b, 0, a)
        self._count(up=a.nbytes)

    def constant(self, key, make):
        """`make()` on the device, once per key"""
        with self.lock:
            return self._constant(key, make)

    def _constant(self, key, make):
        b = self._constants.get(key)
        if b is None:
            if len(self._constants) >= settings.webgpu.CONSTANTS_KEPT:
                self._drop(self._constants)
                self._graphs.clear()
            a = np.ascontiguousarray(make())
            b = self._constants[key] = self._keep(self.new_buffer(a.nbytes))
            self.write(b, a)
        return b

    def uniform(self, *values):
        """A uniform block of u32 (ints) and f32 (floats), made once per content"""
        with self.lock:
            return self._uniform(self.uniform_words(values))

    @staticmethod
    def uniform_words(values):
        """The bytes of a uniform block of `values`, padded to whole vectors"""
        form = "".join("f" if isinstance(v, (float, np.floating)) else "I" for v in values)
        return struct.pack("<" + form, *values).ljust(max(16, (4*len(values) + 15)//16*16), b"\0")

    def _uniform(self, words):
        b = self._uniforms.get(words)
        if b is None:
            if len(self._uniforms) >= settings.webgpu.BINDS_KEPT:
                self._drop(self._uniforms)
            b = self._uniforms[words] = self._keep(self.new_buffer(len(words), uniform=True))
            self.queue.write_buffer(b, 0, words)
        return b

    def step(self, source, entry, bindings, groups, cache=None):
        """One dispatch for `run`: bindings {binding number: buffer, or (buffer, offset, size) for a part of one}, groups
        an int, (x, y), or (buffer, byte offset) for a size the device wrote. cache: where the bind group is kept (a
        stage's, gone with it); None: this thread's, for kept buffers only (others would be held on to)"""
        p = self.pipeline(source, entry)
        slot = self._slot
        if slot.generation != self._generation:
            slot.binds.clear()
            slot.generation = self._generation
        parts = [(i, *(b if isinstance(b, tuple) else (b, 0, None))) for i, b in bindings.items()]
        if cache is None:
            keep = all(self._kept.get(id(b)) is b or slot.kept.get(id(b)) is b for _, b, _, _ in parts)
            cache, most = slot.binds if keep else None, settings.webgpu.BINDS_KEPT
        else:
            most = settings.webgpu.STAGE_BINDS
        key = (source, entry, tuple((i, b.serial, at, size) for i, b, at, size in parts))
        bg = None if cache is None else cache.get(key)
        if bg is None:
            bg = self.device.create_bind_group(layout=p.get_bind_group_layout(0), entries=[
                {"binding": i, "resource": {"buffer": b} if size is None else {"buffer": b, "offset": at, "size": size}}
                for i, b, at, size in parts])
            if cache is not None:
                if len(cache) >= most:
                    cache.clear()
                cache[key] = bg
        return p, bg, (groups, 1) if isinstance(groups, int) else groups

    @operation
    def fetch(self, a):
        """A DeviceArray on the host: what makes it run, then one read"""
        got, = self.run(a.steps, clear=a.clear, reads=[(a.buffer, a.dtype, a.size)])
        a.steps, a.clear = [], []
        return got.reshape(a.shape)

    def groups(self, items):
        """Workgroups of 256 invocations each over `items` in two dimensions"""
        n = (items + 255)//256
        x = max(1, min(n, self.max_groups))
        return (x, max(1, -(-n//x)))

    def grid(self, groups):
        """Workgroups as a dispatch of (x, y)"""
        x = min(groups, self.max_groups)
        return (x, (groups + x - 1)//x)

    def clear_row(self, b, row, size, value=None):
        """Row `row` of a buffer of rows of `size` bytes: zeros, or `value` (a row's array)"""
        a = np.zeros(size//4, np.uint32) if value is None else np.ascontiguousarray(value)
        if a.nbytes:
            self.queue.write_buffer(b, row*size, a)

    def copy(self, source, source_at, dest, dest_at, nbytes):
        """`nbytes` of a buffer into another, after what has been submitted"""
        enc = self.device.create_command_encoder()
        enc.copy_buffer_to_buffer(source, source_at, dest, dest_at, nbytes)
        self.queue.submit([enc.finish()])
        self._count(submits=1)

    def take_rows(self, stage, row, other, from_row):
        """What `other`'s row `from_row` keeps (its kept()), into `stage`'s row `row`"""
        for (dest, n), (source, m) in zip(stage.kept(), other.kept(), strict=True):
            if n != m:
                raise ValueError(_s.rows_of_bytes_into_rows_of(m=m, n=n, type_stage_name=type(stage).__name__))
            if n:
                self.copy(source, from_row*n, dest, row*n, n)

    def run(self, steps, clear=(), reads=()):
        """The dispatches of `steps` in order, after zeroing the buffers of `clear`, as one submission. reads: (buffer,
        dtype, count) of what to give back, the first `count` items of each as they are after the dispatches (a list of
        arrays; (buffer, dtype, count, at): from item `at`. Waits for the device when there is anything to read)"""
        slot = self._slot
        enc = self.device.create_command_encoder()
        for b in clear:
            enc.clear_buffer(b)
        times = None
        if steps:
            if self._prof is None:
                self._pass(enc, steps)
            else:
                times = self._timed_passes(enc, steps)
        sizes = [int(r[2])*np.dtype(r[1]).itemsize for r in reads]
        at = np.cumsum([0] + [(n + 7)//8*8 for n in sizes]).tolist()
        total = at[-1]
        if total:
            if slot.staging is None or slot.staging.size < total:
                U = self._wgpu.BufferUsage
                size = max(total, 0 if slot.staging is None else 2*slot.staging.size)
                slot.staging = self.device.create_buffer(size=size, usage=U.MAP_READ | U.COPY_DST)
            for (b, dtype, _, *start), n, a in zip(reads, sizes, at):
                if n:
                    enc.copy_buffer_to_buffer(b, int(start[0])*np.dtype(dtype).itemsize if start else 0, slot.staging, a,
                                              (n + 3)//4*4)
        self.queue.submit([enc.finish()])
        self._count(submits=1)
        if not total:
            if times is not None:
                self._add_times(times)
            return [np.zeros(0, r[1]) for r in reads]
        t = time.perf_counter()
        slot.staging.map_sync(self._wgpu.MapMode.READ, 0, total)
        self._count(waits=1, wait_s=time.perf_counter() - t, down=total)
        if times is not None: # (after the wait, so that it is counted as this read's)
            self._add_times(times)
        try:
            raw = np.frombuffer(slot.staging.read_mapped(0, total, copy=False), np.uint8)
            return [raw[a:a + n].view(r[1]).copy() for r, n, a in zip(reads, sizes, at)]
        finally:
            raw = None
            slot.staging.unmap()

    def _pass(self, enc, steps, **kw):
        cp = enc.begin_compute_pass(**kw)
        last = None
        for p, bg, groups in steps:
            if p is not last: # (each call gives up the GIL, to be won back from the other threads)
                cp.set_pipeline(p)
                last = p
            cp.set_bind_group(0, bg)
            if isinstance(groups[0], int):
                cp.dispatch_workgroups(*groups)
            else: # (a size the device wrote: (buffer, byte offset))
                cp.dispatch_workgroups_indirect(*groups)
        cp.end()

    def _timed_passes(self, enc, steps):
        """A pass a dispatch, its start and end written: the buffer they are resolved into, or None without timestamps"""
        if not self._timed:
            self._pass(enc, steps)
            prof = self._prof
            with self.lock:
                for p, *_ in steps:
                    prof.kernels.setdefault(self._names[id(p)], [0, 0])[0] += 1
            return None
        out = []
        for a in range(0, len(steps), 2048): # (a query set holds 4096)
            part = steps[a:a + 2048]
            queries = self.device.create_query_set(type="timestamp", count=2*len(part))
            U = self._wgpu.BufferUsage
            times = self.device.create_buffer(size=16*len(part), usage=U.QUERY_RESOLVE | U.COPY_SRC)
            for k, step in enumerate(part):
                self._pass(enc, [step], timestamp_writes={"query_set": queries, "beginning_of_pass_write_index": 2*k,
                                                          "end_of_pass_write_index": 2*k + 1})
            enc.resolve_query_set(queries, 0, 2*len(part), times, 0)
            out.append((part, times))
        return out

    def _add_times(self, times):
        prof = self._prof
        for part, buffer in times:
            t = np.frombuffer(self.queue.read_buffer(buffer), np.uint64).astype(np.int64)
            with self.lock:
                for k, (p, *_) in enumerate(part):
                    kernel = prof.kernels.setdefault(self._names[id(p)], [0, 0])
                    kernel[0] += 1
                    kernel[1] += max(0, int(t[2*k + 1] - t[2*k]))*self._tick
