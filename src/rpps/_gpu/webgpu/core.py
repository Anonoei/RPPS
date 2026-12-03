"""The device and what every operation needs of it: pipelines compiled once, buffers kept and grown, one lock

Buffers are kept by name (an operation's own), so a stream of batches of one size allocates once. The thread executor
shares a device: an operation holds `lock` from its upload to its download.
"""
import threading
from pathlib import Path

import numpy as np

from ... import events

_DIR = Path(__file__).resolve().parent


class Core:
    def __init__(self, wgpu, adapter):
        self._wgpu = wgpu
        self.adapter = dict(adapter.info)
        # (the adapter's own buffer limits: the defaults stop at 128 MiB a binding, a large batch of long codes)
        want = ("max-buffer-size", "max-storage-buffer-binding-size", "max-compute-workgroup-storage-size")
        self.device = adapter.request_device_sync(required_limits={k: adapter.limits[k] for k in want})
        self.queue = self.device.queue
        self.max_groups = self.device.limits["max-compute-workgroups-per-dimension"]
        self.max_binding = self.device.limits["max-storage-buffer-binding-size"]
        self.lock = threading.RLock()
        self._pipelines, self._buffers, self._binds, self._constants, self._uniforms = {}, {}, {}, {}, {}
        self._graphs = {}
        self._kept = {} # {id: buffer} of those kept here: only their bind groups are cached (an id is reused once freed)

    def pipeline(self, source, entry):
        """The compute pipeline of `entry` in the file `source`.wgsl, compiled once"""
        p = self._pipelines.get((source, entry))
        if p is None:
            events.report("setup", f"compiling the GPU kernel {source}.{entry}")
            module = self.device.create_shader_module(code=(_DIR / f"{source}.wgsl").read_text(encoding="utf-8"))
            p = self._pipelines[(source, entry)] = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": entry})
        return p

    def _new(self, nbytes, uniform=False):
        U = self._wgpu.BufferUsage
        usage = U.UNIFORM | U.COPY_DST if uniform else U.STORAGE | U.COPY_SRC | U.COPY_DST
        return self.device.create_buffer(size=max(16, (int(nbytes) + 3)//4*4), usage=usage)

    def _keep(self, b):
        self._kept[id(b)] = b
        return b

    def buffer(self, name, nbytes):
        """The kept buffer `name`, at least `nbytes` long"""
        b = self._buffers.get(name)
        if b is None or b.size < nbytes:
            if b is not None:
                self._binds.clear()  # (bind groups hold the old one)
                del self._kept[id(b)]
                b.destroy()
            b = self._buffers[name] = self._keep(self._new(max(nbytes, 0 if b is None else 2*b.size)))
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

    def constant(self, key, make):
        """`make()` on the device, once per key"""
        b = self._constants.get(key)
        if b is None:
            a = np.ascontiguousarray(make())
            b = self._constants[key] = self._keep(self._new(a.nbytes))
            self.write(b, a)
        return b

    def uniform(self, *values):
        """A uniform block of u32 (ints) and f32 (floats), made once per content"""
        words = np.zeros(max(4, (len(values) + 3)//4*4), np.uint32)
        for i, v in enumerate(values):
            words[i] = np.float32(v).view(np.uint32) if isinstance(v, (float, np.floating)) else np.uint32(v)
        key = words.tobytes()
        b = self._uniforms.get(key)
        if b is None:
            if len(self._uniforms) >= 4096:
                for old in self._uniforms.values():
                    del self._kept[id(old)]
                self._uniforms.clear()
                self._binds.clear()
            b = self._uniforms[key] = self._keep(self._new(words.nbytes, uniform=True))
            self.queue.write_buffer(b, 0, words)
        return b

    def step(self, source, entry, bindings, groups):
        """One dispatch for `run`: bindings {binding number: buffer}, groups an int or (x, y)"""
        p = self.pipeline(source, entry)
        keep = all(self._kept.get(id(b)) is b for b in bindings.values())
        key = (source, entry, tuple((i, id(b)) for i, b in bindings.items()))
        bg = self._binds.get(key) if keep else None
        if bg is None:
            bg = self.device.create_bind_group(layout=p.get_bind_group_layout(0), entries=[
                {"binding": i, "resource": {"buffer": b}} for i, b in bindings.items()])
            if keep:
                if len(self._binds) >= 4096:
                    self._binds.clear()
                self._binds[key] = bg
        return p, bg, (groups, 1) if isinstance(groups, int) else groups

    def run(self, steps, clear=()):
        """The dispatches of `steps` in order, after zeroing the buffers of `clear`, as one submission"""
        enc = self.device.create_command_encoder()
        for b in clear:
            enc.clear_buffer(b)
        cp = enc.begin_compute_pass()
        for p, bg, groups in steps:
            cp.set_pipeline(p)
            cp.set_bind_group(0, bg)
            cp.dispatch_workgroups(*groups)
        cp.end()
        self.queue.submit([enc.finish()])

    def read(self, b, dtype, count):
        """The first `count` items of a buffer, on the host (waits for the work before it)"""
        n = int(count)*np.dtype(dtype).itemsize
        if not n:
            return np.zeros(0, dtype)
        return np.frombuffer(self.queue.read_buffer(b, 0, (n + 3)//4*4), np.uint8)[:n].view(dtype).copy()
