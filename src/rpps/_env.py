"""The environment: the only module of the package that touches os.environ (tests/unit/policy/test_env.py)

RPPS's own variables are read and written with `get` and `put`, and a new one is listed in VARIABLES first; those of the system
and of other programs with `outside`, `default` and `one_thread`; a child process's environment is made with `child`. Each reader
parses its own value. The kernels read RPPS_SIMD and RPPS_NO_LANES themselves, and setup.py RPPS_SKIP_NATIVE, RPPS_REQUIRE_NATIVE and
RPPS_BUILD_JOBS.
"""
import os
from contextlib import contextmanager

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS") # how many threads a BLAS starts, read when numpy loads

VARIABLES = {
    "RPPS_BUILD_PROGRESS": "setup.py prints the files it compiles, for the progress `rpps build` shows",
    "RPPS_BUILD_JOBS": "files compiled at once when building the kernels (default: a job a CPU)",
    "RPPS_CACHE_DIR": "where the built config is kept (rpps cache; default: the user's cache directory)",
    "RPPS_CONFIG": "extra config directories, each \"path\" or \"name=path\"",
    "RPPS_CONFIG_CACHE": "keep what was read of the config: 0, 1 (in memory) or disk (memory and disk)",
    "RPPS_CONFIG_SHIPPED": "0: leave the shipped definitions out",
    "RPPS_EFFORT": "the effort level at start: fast, balanced or max",
    "RPPS_GPU": "none: never use a GPU; wgpu: require one, a software adapter too, and compile its kernels ahead when it is "
                "first opened",
    "RPPS_LANG": "the locale of RPPS's messages: a folder of rpps/_strings (default: en)",
    "RPPS_MAX_MEMORY": "the most one large read, capture or collect() may take, and what the processes of identify (jobs) and of "
                       "rp.profile.Receiver must fit together: bytes, or with K, M, G (default: the free physical memory, never "
                       "swap; 0: don't check)",
    "RPPS_NO_LANES": "any value: batch Viterbi, LDPC min-sum and max-log SISO one word at a time (for finding a fault)",
    "RPPS_NO_NATIVE": "any value: never load the C++ kernels (for finding a fault)",
    "RPPS_SKIP_NATIVE": "any value: the kernels are not built (setup.py; CI jobs that never run them)",
    "RPPS_REQUIRE_NATIVE": "any value: a kernel build that fails is an error (setup.py; set by rpps build)",
    "RPPS_SELECT_PATHS": "searches try only these config paths and what they use, comma separated (rp.select_paths)",
    "RPPS_SELECT_TAGS": "searches try only definitions with these tags, comma separated (rp.select_tags)",
    "RPPS_SIMD": "generic, avx2 or avx512: cap the kernels' vector paths (default: the widest the CPU has)",
    "RPPS_THREADS": "threads for kernels and executors that spread work (default: every CPU for kernels and FFTs, half of "
                    "them for executors' workers)",
}

def get(name, default=None):
    """The variable's value, or `default` when it is not set"""
    if name not in VARIABLES:
        raise KeyError(f"{name} is not listed in rpps._env.VARIABLES")
    return os.environ.get(name, default)

def put(name, value):
    """Set it, for the processes started from here on"""
    if name not in VARIABLES:
        raise KeyError(f"{name} is not listed in rpps._env.VARIABLES")
    os.environ[name] = str(value)

def outside(name, default=None):
    """A variable of the system or of another program (XDG_CACHE_HOME, APPDATA...): its value, or `default`"""
    if name.startswith("RPPS_"):
        raise KeyError(f"{name} is RPPS's own: read it with get")
    return os.environ.get(name, default)

def default(name, value):
    """Set another program's variable where it is not set, for this process and those it starts"""
    os.environ.setdefault(name, str(value))

def child(**changes):
    """The environment for a child process: this one's, with `changes`"""
    return {**os.environ, **changes}

@contextmanager
def one_thread():
    """Processes started inside have one BLAS thread each, where the user has not said otherwise"""
    unset = [v for v in THREADS if v not in os.environ]
    os.environ.update(dict.fromkeys(unset, "1"))
    try:
        yield
    finally:
        for v in unset:
            os.environ.pop(v, None)
