"""Every environment variable of RPPS's own that the library reads, in one place

They are read and written through here, and a new one is listed here first (tests/unit/policy/test_env.py). Each reader
parses its own value. The kernels read RPPS_SIMD and RPPS_NO_LANES themselves, and setup.py RPPS_REQUIRE_NATIVE and
RPPS_BUILD_JOBS.
"""
import os

VARIABLES = {
    "RPPS_CACHE_DIR": "where the built config is kept (rpps cache)",
    "RPPS_CONFIG": "extra config directories, each \"path\" or \"name=path\"",
    "RPPS_CONFIG_CACHE": "keep what was read of the config: 0, 1 or disk",
    "RPPS_CONFIG_SHIPPED": "0: leave the shipped config out",
    "RPPS_EFFORT": "fast, balanced or max (rpps._effort)",
    "RPPS_GPU": "none or wgpu (rpps._accel)",
    "RPPS_MAX_MEMORY": "bytes, or with K, M, G (rpps._memory)",
    "RPPS_NO_NATIVE": "any value: never load the C++ kernels",
    "RPPS_REQUIRE_NATIVE": "any value: a kernel build that fails is an error (setup.py; set by rpps build)",
    "RPPS_SELECT_PATHS": "the config paths blind tools try, comma separated",
    "RPPS_SELECT_TAGS": "the tags selected, comma separated",
    "RPPS_SIMD": "generic, avx2 or avx512: the vector paths' cap",
    "RPPS_THREADS": "threads for kernels and executors that spread work",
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
