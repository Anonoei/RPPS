"""The optional C++ kernels (rpps._native), or None

Stages look `native` up when they run, so it can be switched off at any time:

    RPPS_NO_NATIVE=1 python ...        # never load the kernels
    rpps._accel.native = None          # use the Python loops from now on (tests compare the two)

Every kernel has a Python reference loop in the stage that calls it; the two agree to rounding.

`device()` is a GPU backend (rpps._gpu) or None: WebGPU through wgpu-py (`pip install rpps[gpu]`), which runs on the
graphics driver: Vulkan, else Metal or Direct3D 12, so nothing here names a vendor. Nothing uses it unless asked:

    gpu = rpps._accel.gpu()                 # None without wgpu or a GPU
    profile.rx(parallel=rp.parallel.Parallel("thread", gpu=True))
    RPPS_GPU=none | wgpu                    # none: the host only; wgpu: that backend or an error (a software
                                               # adapter, such as lavapipe, is taken only then), its kernels compiled ahead
"""
import os
import threading

from . import _env
from . import _strings
_s = _strings.of(__name__)

def _load():
    """rpps._native, or None: silently when it was never built, with a warning saying why when it is there and fails to
    load (another Python or numpy, a missing runtime library), as everything would run many times slower"""
    try:
        from . import _native
        return _native
    except ImportError as e:
        from importlib.util import find_spec
        if find_spec(f"{__package__}._native") is not None:
            import warnings
            warnings.warn(_s.rpps_native_did_not_load_rpps(e=e), RuntimeWarning)
        return None

native = None if _env.get("RPPS_NO_NATIVE") else _load()

def stale(native, src_dir, *headers):
    """Why `native` was not built from the C++ sources in src_dir and the headers in `headers`, or None when it was (or
    there are no sources: an installed package)"""
    if native is None or not src_dir.is_dir():
        return None
    from ._srchash import source_hash
    built = getattr(native, "SRC_HASH", None)
    if built is None:
        return "it predates source hashes"
    if built != source_hash(src_dir, *headers):
        return "csrc/rpps_native or the headers of pysdrlib changed since it was built"
    return None

def _check_checkout():
    """In a source checkout (csrc/ next to src/), warn when the in-place build is older than the C++ sources: the
    kernels would silently run old code"""
    import warnings
    from pathlib import Path

    import pysdrlib
    why = stale(native, Path(__file__).resolve().parents[2] / "csrc" / "rpps_native", pysdrlib.get_include())
    if why:
        warnings.warn(_s.rpps_native_is_stale_rebuild_it(why=why), RuntimeWarning)

_check_checkout()

# What the per-sample loop kernels (squelch, dc_block, one_pole, am_demod: the loops packages) take: anything else runs the Python loop
NATIVE_DTYPES = ("float32", "float64", "complex64", "complex128")

def available():
    """True when the C++ kernels are loaded and enabled"""
    return native is not None

_GPU = {} # {process id: backend or None}: a GPU does not survive a fork
_GPU_LOCK = threading.Lock()

def gpu():
    """The GPU backend of this process (rpps._gpu), or None. RPPS_GPU=none: None; RPPS_GPU=wgpu: that backend, a
    software adapter too, or RuntimeError"""
    want = _env.get("RPPS_GPU", "").strip().lower()
    if want == "none":
        return None
    if want not in ("", "wgpu"):
        raise RuntimeError(_s.rpps_gpu_none_or_wgpu(want=want))
    key = (os.getpid(), want)
    with _GPU_LOCK:
        if key not in _GPU:
            _GPU[key] = _open(want)
        return _GPU[key]

_KINDS = ("DiscreteGPU", "IntegratedGPU", "Unknown", "CPU") # best first
_APIS = ("Vulkan", "Metal", "D3D12") # preferred first: D3D12 where there is no Vulkan driver

def _adapter(wgpu):
    """The adapter to use: a discrete GPU before an integrated one, and of each Vulkan before Metal and Direct3D 12
    (WGPU_BACKEND_TYPE names a backend, WGPUPY_WGPU_ADAPTER_NAME an adapter: wgpu's own variables)"""
    if not os.environ.get("WGPU_BACKEND_TYPE") and not os.environ.get("WGPUPY_WGPU_ADAPTER_NAME"):
        found = [a for a in wgpu.gpu.enumerate_adapters_sync() if a.info["backend_type"] in _APIS]
        if found:
            return min(found, key=lambda a: (_KINDS.index(a.info["adapter_type"]) if a.info["adapter_type"] in _KINDS
                                             else len(_KINDS), _APIS.index(a.info["backend_type"])))
    return wgpu.gpu.request_adapter_sync(power_preference="high-performance")

def _open(want):
    try:
        import wgpu
        from ._gpu.webgpu import Backend
        adapter = _adapter(wgpu)
        if adapter is None or (adapter.info["adapter_type"] == "CPU" and not want):
            raise RuntimeError(_s.no_gpu_adapter())
        backend = Backend(wgpu, adapter)
        if want: # (asked for: it will be used, so its kernels are compiled ahead)
            backend.prewarm()
        return backend
    except Exception as e: # not installed, or no driver or device: the host, unless a backend was asked for
        if want:
            raise RuntimeError(_s.rpps_gpu_no_usable_gpu(want=want, type_e_name=type(e).__name__, e=e)) from None
        return None
