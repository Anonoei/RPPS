"""`python -m rpps bench`: measure this machine and report. Nothing is saved or changed

compute: the CPU's vector extensions, complex64 against complex128 and each I/Q file format to and from complex64 on the CPU, then each GPU against
the CPU, operation by operation and size by size
storage: what a drive writes and reads
"""
import os
import time
from types import SimpleNamespace

import numpy as np

from . import _accel
from ._gpu import settings as gpu_settings
from . import _env

def _best(fn, repeat=None):
    repeat = gpu_settings.bench.REPEAT if repeat is None else repeat
    fn() # (compiles, constants, buffers)
    t = 1e9
    for _ in range(repeat):
        a = time.perf_counter()
        fn()
        t = min(t, time.perf_counter() - a)
    return t


def _noise(rng, n):
    return (rng.normal(size=n) + 1j*rng.normal(size=n)).astype(np.complex64)


def operations():
    """{name: (sizes, size -> (host call, device call(gpu)))} of the operations a GPU takes besides LDPC"""
    import rpps as rp
    from .base.data import Mod
    from .base.kernel import Batch, Form
    from .parallel.kernel import kernel_of
    from .profile.steps import DECODE
    from .signal.filters.convolve import correlate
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

    pre = _noise(rng, 512) # (a short preamble is correlated on the host: rpps.sync.settings.frame)
    energy = float(np.sum(np.abs(pre)**2))

    def preamble_case(n):
        y = _noise(rng, n)
        def host(): # (as FrameSync: by FFT, then normalised by the energy of each window)
            c = correlate(y, pre)
            cs = np.concatenate(([0.0], np.cumsum(y.real**2 + y.imag**2)))
            return np.abs(c)/np.sqrt(np.maximum(cs[len(pre):] - cs[:len(c)], 1e-30)*energy)
        return host, (lambda g: g.preamble_metric(y, pre, energy))

    return {
        "demap": ((1024, 4096, 16384, 65536), demap_case),
        "channel bank": ((1 << 16, 1 << 18, 1 << 19, 1 << 20, 1 << 21), fft_case),
        "frame sync": ((8192, 32768, 131072, 524288), preamble_case),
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


def formats(say=print, size=1 << 20):
    """How fast each I/Q file format is read into and written from complex64: {format: {"bytes" (a sample), "read",
    "write" (Msamples/s)}}; {} where pysdrlib is too old for sources"""
    try:
        from .source.formats import pysdrlib
        pysdrlib()
        from pysdrlib.base.convert import sample_format
    except ImportError:
        return {}
    x = (_noise(np.random.default_rng(3), size)*np.float32(0.2)).astype(np.complex64)
    out = {}
    for name in ("ci8t", "ci16t", "ci32t", "cf16", "cf32", "cf64"):
        f = sample_format(name)
        raw = f.from_complex64(x)
        read, write = _best(lambda: f.to_complex64(raw)), _best(lambda: f.from_complex64(x))
        out[name] = {"bytes": f.bytes_per_sample, "read": round(size/read/1e6), "write": round(size/write/1e6)}
        say(f"{name}: {f.bytes_per_sample} bytes a sample, into complex64 at {out[name]['read']} Msamples/s, "
            f"from it at {out[name]['write']}")
    return out


# The vector extensions the C++ kernels have paths for (rpps._native.cpu()), and what each speeds up
EXTENSIONS = {
    "avx2": "shared hot loops; Viterbi, LDPC min-sum and SISO several words side by side",
    "fma": "the resampler's reads (the hot loops' AVX2 build needs it)",
    "avx512f": "batch Viterbi, 8 sequences to a vector",
    "gfni": "the blind Reed-Solomon search",
}


def extensions(say=print):
    """Report the kernels' vector level and which CPU extensions that speed them up are there: {"level", "extensions":
    {name: available}}, level None without the kernels"""
    if _accel.native is None:
        say("C++ kernels: not loaded (the Python loops; no CPU extension is used)")
        return {"level": None, "extensions": {}}
    level, has = _accel.native.simd(), _accel.native.cpu()
    capped = f" (capped by RPPS_SIMD={_env.get('RPPS_SIMD')})" if _env.get("RPPS_SIMD") else ""
    say(f"C++ kernels: {level} vector paths{capped}")
    if not has:
        say("  no x86-64 extensions here: the kernels are as the compiler vectorizes them")
    for name, found in has.items():
        say(f"  {name:8s} {'available' if found else 'not available':14s} {EXTENSIONS[name]}")
    return {"level": level, "extensions": dict(has)}


def compute(say=print):
    """Report the CPU's extensions, types and formats, then every GPU against the CPU: {"kernels", "precision", "formats",
    "gpus": {name:
    {operation: {size: times the CPU's speed}}}}"""
    out = {"kernels": extensions(say), "precision": precision(say), "formats": formats(say), "gpus": {}}
    gpus = _gpus()
    if not gpus:
        say("No GPU (pip install rpps[gpu], and a driver)")
        return out
    used = (getattr(_accel.gpu(), "adapter", None) or {}).get("device") # (the backend keeps its adapter's info)
    for name, kind, gpu in gpus:
        host, dev = ldpc_times(gpu)
        say(f"{name} ({kind}{', the one RPPS uses' if name == used else ''}), times the CPU's speed:")
        say(f"  LDPC, 64800 bits: {host/dev:.1f}x")
        got = out["gpus"][name] = {"ldpc": {"64800": round(host/dev, 2)}}
        for op, (sizes, case) in operations().items():
            pairs = [case(n) for n in sizes]
            if pairs[0][0] is None:
                continue
            got[op] = {str(n): round(_best(h)/_best(lambda: d(gpu)), 2) for n, (h, d) in zip(sizes, pairs)}
            say(f"  {op}: " + ", ".join(f"{r:.1f}x at {n}" for n, r in got[op].items()))
    return out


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
