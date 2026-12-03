"""`python -m rpps optimize`: measure this machine and choose the tuning values (rpps._optimized keeps and applies them)

compute: each GPU against the CPU, operation by operation (from which size it pays, or never) and which GPU to use; then
the block a parallel runner cuts a long call into, on the CPU and on that GPU, on the DVB-S2 receiver.
precision: complex64 against complex128 on the CPU (reported, nothing to set: RPPS works in complex64)
storage: what a drive reads and writes (reported, nothing to set)
"""
import os
import time
from types import SimpleNamespace

import numpy as np

from . import _accel, _optimized
from ._gpu import settings as gpu_settings

NEVER = 1 << 62 # a cutoff nothing reaches: the GPU does not pay for this operation at any size


def _best(fn, repeat=None):
    repeat = gpu_settings.optimize.REPEAT if repeat is None else repeat
    fn() # (compiles, constants, buffers)
    t = 1e9
    for _ in range(repeat):
        a = time.perf_counter()
        fn()
        t = min(t, time.perf_counter() - a)
    return t


def crossover(sizes, host, device, margin=1.1):
    """The smallest size from which the device is `margin` times faster at every size measured, or NEVER"""
    from_ = NEVER
    for n, h, d in zip(reversed(sizes), reversed(host), reversed(device)):
        if h < margin*d:
            break
        from_ = n
    return from_


def _noise(rng, n):
    return (rng.normal(size=n) + 1j*rng.normal(size=n)).astype(np.complex64)


def choose(sizes, host, device, default, clear=None):
    """The cutoff to set instead of `default` (the size the device is used from), or None to keep it. A measurement moves
    it only where it is clearly wrong: at some size at least `default` the host is `clear` times faster, or under it the
    device is (settings.optimize.CLEAR). Then: the smallest size from which the device is that much faster at every size
    measured, or NEVER"""
    clear = gpu_settings.optimize.CLEAR if clear is None else clear
    if not any((h*clear < d) if n >= default else (d*clear < h) for n, h, d in zip(sizes, host, device)):
        return None
    return crossover(sizes, host, device, clear)

def operations(say):
    """{name: (sizes, size -> (host call, device call(gpu)), setting keys)} of the operations that have a cutoff"""
    import rpps as rp
    from .base.data import Mod
    from .base.kernel import Batch, Form
    from .parallel.kernel import kernel_of
    from .profile.steps import DECODE
    rng = np.random.default_rng(0)

    const = rp.symbol.load("psk/8psk", "dvb-s2")
    demap = kernel_of(SimpleNamespace(id="demap", rx=[(DECODE, const)], tx=[], controls={}), {})
    form = Form(Mod, rp.Category.SYMBOL, rp.dtype.SYMBOLS, rp.Rep.SYMBOLS, 1e6, 1, 0.0, 0.0)

    def demap_case(n):
        x = (np.asarray(const.points)[rng.integers(0, 8, (1, n))] + 0.1*_noise(rng, n)[None, :]).astype(np.complex64)
        mk = lambda: Batch(x.copy(), form, [0], n)
        return (lambda: demap.run(mk())), (lambda g: g.demap(x, demap.points, demap.labels, False, demap.iters,
                                                             demap.floor, max(1, n//4096)))

    channels = [(f, 200e3) for f in np.linspace(-8e6, 8e6, 8)]

    def fft_case(samples):
        host = rp.signal.FFTBank(20e6, channels)
        hops = max(1, samples//host.n)
        segs, starts = _noise(rng, hops*host.n).reshape(hops, -1), np.arange(hops)*host.hop - host.overlap

        def device(g):
            bank = rp.signal.FFTBank(20e6, channels)
            bank.gpu = g
            return bank._hops(segs, starts, range(8))

        return (lambda: host._hops(segs, starts, range(8))), device

    pre = _noise(rng, 90)
    energy = float(np.sum(np.abs(pre)**2))

    def preamble_case(n):
        y = _noise(rng, n)
        y128, p128 = y.astype(np.complex128), pre.astype(np.complex128)
        host = (lambda: _accel.native.preamble_metric(y128, p128, energy)) if _accel.native is not None else None
        return host, (lambda g: g.preamble_metric(y, pre, energy))

    return {
        "demap": ((1024, 4096, 16384, 65536), demap_case,
                  ("rpps.symbol.settings.gpu.DEMAP_MIN_ROW", "rpps.symbol.settings.gpu.DEMAP_MIN_SYMBOLS")),
        "fftbank": ((1 << 16, 1 << 18, 1 << 19, 1 << 20, 1 << 21), fft_case, ("rpps.signal.settings.fftbank.GPU_MIN",)),
        "frame sync": ((8192, 32768, 131072, 524288), preamble_case, ("rpps.sync.settings.frame.GPU_MIN",)),
    }


def ldpc_times(gpu, frames=16):
    """(host seconds, device seconds) of a batch of long LDPC codewords a little above threshold"""
    import rpps as rp
    from .base.data import Mod
    from .base.kernel import Batch, Form
    from .code import settings
    from .parallel.kernel import kernel_of
    from .profile.steps import DECODE
    code = rp.code.load("block/ldpc/dvbs2_64800_1_2")
    rng = np.random.default_rng(1)
    X = []
    for _ in range(frames):
        cw = np.asarray((rp.Data(rng.integers(0, 2, code.e_num).astype(bool), flush=True)*code).data).astype(bool)
        X.append((2.0/0.7**2*((1 - 2.0*cw) + 0.7*rng.normal(size=len(cw)))).astype(np.float32))
    X = np.array(X)
    kernel = kernel_of(SimpleNamespace(id="ldpc", rx=[(DECODE, code)], tx=[], controls={}), {})
    form = Form(Mod, rp.Category.SYMBOL, rp.dtype.LLR, rp.Rep.CHANNEL, 1e6, 1, 0.0, 0.0)
    mk = lambda: Batch(X.copy(), form, [0]*frames, X.shape[1])
    keep, settings.gpu.LDPC_MIN_N = settings.gpu.LDPC_MIN_N, 0
    try:
        return _best(lambda: kernel.run(mk()), 2), _best(lambda: kernel.run(mk(), gpu), 2)
    finally:
        settings.gpu.LDPC_MIN_N = keep


def _gpus():
    """The GPUs there are, each once, the preferred API of each"""
    try:
        import wgpu
        from ._gpu.webgpu import Backend
    except ImportError:
        return []
    seen, out = set(), []
    adapters = [a for a in wgpu.gpu.enumerate_adapters_sync()
                if a.info["backend_type"] in _accel._APIS and a.info["adapter_type"] != "CPU"]
    for a in sorted(adapters, key=lambda a: _accel._APIS.index(a.info["backend_type"])):
        if a.info["device"] not in seen:
            seen.add(a.info["device"])
            out.append((a.info["device"], a.info["adapter_type"], Backend(wgpu, a)))
    return out


def precision(say=print, size=1 << 18):
    """What double precision costs here: {operation: {"complex64", "complex128" (Msamples/s)}} on one CPU core"""
    import rpps as rp
    x = _noise(np.random.default_rng(2), size)
    taps = x[:127].real.copy()
    out = {}
    for t in (np.complex64, np.complex128):
        a, h = x.astype(t), taps.astype(np.dtype(t).char.lower())
        for name, fn in (("multiply", lambda: a*a), ("FFT 4096", lambda: np.fft.fft(a.reshape(-1, 4096), axis=1)),
                         ("filter, 127 taps", lambda: rp.signal.filters.convolve(a, h))):
            out.setdefault(name, {})[t.__name__] = round(size/_best(fn)/1e6, 1)
    for name, r in out.items():
        say(f"{name}: complex64 {r['complex64']:.0f} Msamples/s, complex128 {r['complex128']:.0f} "
            f"({r['complex64']/r['complex128']:.1f}x)")
    return out


def _chain(frames=None):
    """rate(block, device) of the DVB-S2 receiver given one long call: samples a second"""
    import rpps as rp
    frames = gpu_settings.optimize.CHAIN_FRAMES if frames is None else frames
    p = rp.profile.load("dvbs2/normal", sync={"timing": {"method": "known"}, "carrier": {"method": "mpower"}})
    t = rp.profile.table("dvbs2/modcod")
    fields = [{"modcod": (4, 12)[i % 2], "pilots": 1} for i in range(frames)]
    n = sum(t.row({**f, "short": 0})["kbch"] - 80 for f in fields)
    o = p.tx()(rp.Data(np.random.default_rng(1).integers(0, 2, n).astype(bool), Fs=1e6, sps=1, flush=True), fields=fields)
    x = np.concatenate((o.data, np.zeros(200, np.complex64))).astype(np.complex64)

    receivers = {} # {device: one receiver, reset for each run: its codes are built once}

    def rate(block, device):
        if device not in receivers:
            receivers[device] = p.rx(parallel=rp.parallel.Parallel("thread", device=device))
        rx = receivers[device]
        rx.block = block
        times = []
        for _ in range(gpu_settings.optimize.CHAIN_REPEAT + 1): # (the first: compiles, constants, buffers)
            data = rp.Data(x, Fs=o.Fs, sps=4, delay=o.delay, flush=True)
            rx.reset()
            a = time.perf_counter()
            rx(data)
            times.append(time.perf_counter() - a)
        return len(x)/min(times[1:])

    return rate


def compute(say=print, chain=True):
    """Measure the GPUs and the runner's blocks: {"adapter", "settings", "defaults", "measured"}"""
    gpus = _gpus()
    settings, measured = {}, {"precision": precision(say)}
    chosen = None
    if not gpus:
        say("No GPU (pip install rpps[gpu], and a driver): the CPU only")
    else:
        scores = []
        for name, kind, gpu in gpus:
            host, dev = ldpc_times(gpu)
            say(f"{name} ({kind}): LDPC {host/dev:.1f}x the CPU")
            scores.append((host/dev, name, gpu))
        ratio, chosen, gpu = max(scores, key=lambda s: s[0])
        measured["gpus"] = {name: {"ldpc": round(r, 2)} for r, name, _ in scores}
        say(f"Using {chosen}")
        settings["rpps.code.settings.gpu.LDPC_MIN_N"] = None if ratio >= 1.1 else NEVER
        for name, (sizes, case, keys) in operations(say).items():
            pairs = [case(n) for n in sizes]
            if pairs[0][0] is None:
                continue
            host = [_best(h) for h, _ in pairs]
            dev = [_best(lambda d=d: d(gpu)) for _, d in pairs]
            measured[name] = {str(n): round(h/d, 2) for n, h, d in zip(sizes, host, dev)}
            cls, attr = _optimized.target(keys[-1]) # (the last: the size of what is measured, a batch's)
            at = choose(sizes, host, dev, getattr(cls, attr))
            say(f"{name}: " + ("no clear difference from the default, kept" if at is None else
                               "the CPU at every size" if at == NEVER else f"the GPU from {at}"))
            if at is not None:
                for key in keys:
                    settings[key] = at
    if chain:
        rate = _chain()
        for key, device in (("rpps.parallel.settings.runner.BLOCK", False),
                            ("rpps.parallel.settings.runner.DEVICE_BLOCK", True)):
            if device and chosen is None:
                continue
            if device:
                _accel._DEVICE.clear()
                os.environ.pop("RPPS_DEVICE", None)
                want, keep = chosen, _accel._adapter
                _accel._adapter = lambda w: next(a for a in w.gpu.enumerate_adapters_sync() if a.info["device"] == want
                                                 and a.info["backend_type"] in _accel._APIS)
            cls, attr = _optimized.target(key)
            default = getattr(cls, attr)
            rates = {block: rate(block, device) for block in sorted({default, 1 << 16, 1 << 17, 1 << 18, 1 << 19, 1 << 20})}
            if device:
                _accel._adapter = keep
                _accel._DEVICE.clear()
            best = max(rates, key=rates.get)
            if rates[best] >= gpu_settings.optimize.CLEAR*rates[default]:
                settings[key] = best
            measured["chain " + ("GPU" if device else "CPU")] = {str(b): round(r/1e6, 2) for b, r in rates.items()}
            say(f"DVB-S2 receiver, {'GPU' if device else 'CPU'}: " + (f"blocks of {best} samples" if key in settings else
                f"no block clearly better than the default {default}, kept") +
                f", {rates[settings.get(key, default)]/1e6:.1f} Msamples/s")
        if chosen and measured["chain GPU"] and max(measured["chain GPU"].values()) < max(measured["chain CPU"].values()):
            say("Note: the whole receiver is faster on the CPU; Parallel(device=True) is not worth it for this chain")
    defaults = {}
    for key in list(settings):
        cls, name = _optimized.target(key)
        defaults[key] = getattr(cls, name)
        if settings[key] is None:
            del settings[key], defaults[key]
    return {"adapter": chosen, "settings": settings, "defaults": defaults, "measured": measured}


def storage(directory, say=print, size=1 << 28):
    """Write then read a file of `size` bytes in `directory`: {"write", "read" (MB/s), "cached": the read may have come
    from memory}"""
    from pathlib import Path
    f = Path(directory)/f".rpps-optimize-{os.getpid()}"
    block = np.random.default_rng(0).integers(0, 255, 1 << 22, np.uint8).tobytes()
    count = size//len(block)
    try:
        t = time.perf_counter()
        with open(f, "wb", buffering=0) as out:
            for _ in range(count):
                out.write(block)
            os.fsync(out.fileno())
        write = count*len(block)/(time.perf_counter() - t)/1e6
        cached = True
        with open(f, "rb", buffering=0) as src:
            if hasattr(os, "posix_fadvise"): # (drop it from the page cache, so the drive is read)
                os.posix_fadvise(src.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                cached = False
            t = time.perf_counter()
            while src.read(len(block)):
                pass
            read = count*len(block)/(time.perf_counter() - t)/1e6
    finally:
        f.unlink(missing_ok=True)
    say(f"Storage at {directory}: writes {write:.0f} MB/s ({write/8:.0f} Msps of cf32), reads {read:.0f} MB/s"
        + (" (maybe from memory)" if cached else ""))
    return {"directory": str(directory), "write": round(write), "read": round(read), "cached": cached}
