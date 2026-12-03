"""The optional C++ kernels (rpps._native), or None

Stages look `native` up when they run, so it can be switched off at any time:

    RPPS_NO_NATIVE=1 python ...        # never load the kernels
    rpps._accel.native = None          # use the Python loops from now on (tests compare the two)

Every kernel has a Python reference loop in the stage that calls it; the two agree to rounding.

`device()` is a GPU backend (rpps._gpu) or None: WebGPU through wgpu-py (`pip install rpps[gpu]`), which runs on the
graphics driver: Vulkan, else Metal or Direct3D 12, so nothing here names a vendor. Nothing uses it unless asked:

    gpu = rpps._accel.device()                 # None without wgpu or a GPU
    profile.rx(parallel=rp.parallel.Parallel("thread", device=True))
    RPPS_DEVICE=none | wgpu                    # none: the host only; wgpu: that backend or an error (a software
                                               # adapter, such as lavapipe, is taken only then)
"""
import os
import threading

native = None
if not os.environ.get("RPPS_NO_NATIVE"):
    try:
        from . import _native as native
    except ImportError:
        native = None

def stale(native, src_dir):
    """Why `native` was not built from the C++ sources in src_dir, or None when it was (or there are no sources: an
    installed package)"""
    if native is None or not src_dir.is_dir():
        return None
    from ._srchash import source_hash
    built = getattr(native, "SRC_HASH", None)
    if built is None:
        return "it predates source hashes"
    if built != source_hash(src_dir):
        return "csrc/rpps_native changed since it was built"
    return None

def _check_checkout():
    """In a source checkout (csrc/ next to src/), warn when the in-place build is older than the C++ sources: the
    kernels would silently run old code"""
    import warnings
    from pathlib import Path
    why = stale(native, Path(__file__).resolve().parents[2] / "csrc" / "rpps_native")
    if why:
        warnings.warn(f"rpps._native is stale ({why}): rebuild it with `python tools/builder.py -c`", RuntimeWarning)

_check_checkout()

# What the per-sample loop kernels (squelch, dc_block, one_pole, am_demod: the loops packages) take: anything else runs the Python loop
NATIVE_DTYPES = ("float32", "float64", "complex64", "complex128")

def available():
    """True when the C++ kernels are loaded and enabled"""
    return native is not None

_DEVICE = {} # {process id: backend or None}: a GPU does not survive a fork
_DEVICE_LOCK = threading.Lock()

def device():
    """The GPU backend of this process (rpps._gpu), or None. RPPS_DEVICE=none: None; RPPS_DEVICE=wgpu: that backend, a
    software adapter too, or RuntimeError"""
    want = os.environ.get("RPPS_DEVICE", "").strip().lower()
    if want == "none":
        return None
    if want not in ("", "wgpu"):
        raise RuntimeError(f"RPPS_DEVICE={want!r}: none or wgpu")
    key = (os.getpid(), want)
    with _DEVICE_LOCK:
        if key not in _DEVICE:
            _DEVICE[key] = _open(want)
        return _DEVICE[key]

_KINDS = ("DiscreteGPU", "IntegratedGPU", "Unknown", "CPU") # best first
_APIS = ("Vulkan", "Metal", "D3D12") # preferred first: D3D12 where there is no Vulkan driver

def _chosen(wgpu):
    """The adapter `python -m rpps optimize` chose, or None"""
    from . import _optimized
    name = _optimized.adapter_name()
    if name is None or os.environ.get("WGPU_BACKEND_TYPE") or os.environ.get("WGPUPY_WGPU_ADAPTER_NAME"):
        return None
    found = [a for a in wgpu.gpu.enumerate_adapters_sync() if a.info["device"] == name and a.info["backend_type"] in _APIS]
    return min(found, key=lambda a: _APIS.index(a.info["backend_type"])) if found else None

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
        adapter = _chosen(wgpu) or _adapter(wgpu)
        if adapter is None or (adapter.info["adapter_type"] == "CPU" and not want):
            raise RuntimeError("no GPU adapter")
        return Backend(wgpu, adapter)
    except Exception as e: # not installed, or no driver or device: the host, unless a backend was asked for
        if want:
            raise RuntimeError(f"RPPS_DEVICE={want}: no usable GPU ({type(e).__name__}: {e})") from None
        return None
