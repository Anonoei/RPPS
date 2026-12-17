"""config/, docs/guide/ and examples/ stay at the root of the repo; the built package carries copies (rpps/config...) so
`pip install` has the definitions, the guides and the examples

The C++ kernels (csrc/rpps_native -> rpps._native) are optional: without pybind11 or a compiler the build warns and
rpps runs its pure Python loops. Build them in place with `python setup.py build_ext -i` (tools/builder.py -c).
RPPS_BUILD_JOBS: files compiled at once (default: a job a CPU).
"""
import importlib.util
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from setuptools import setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent

# What the package carries from the repository's root: the definitions, and what `rpps docs` reads
CARRIED = ("config", "docs/guide", "examples")

class BuildWithConfig(build_py):
    def run(self):
        super().run()
        for name in CARRIED:
            dst = Path(self.build_lib) / "rpps" / name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(ROOT / name, dst, ignore=shutil.ignore_patterns("__pycache__"))

def _progress(*what):
    """A line for `rpps build`'s progress bar, when it is the one building"""
    if os.environ.get("RPPS_BUILD_PROGRESS"):
        print("@rpps-build", *what, flush=True)

AVX2_FILES = ("loops_avx2.cpp", "fft_avx2.cpp") # (csrc/rpps_native/simd: each includes the loops, or the FFT kernel, for one build)

class OptionalBuildExt(build_ext):
    """A failed native build is a warning, not an error: rpps works without rpps._native"""
    def run(self):
        try:
            super().run()
        except Exception as e:
            self._skip(e)

    def build_extension(self, ext):
        compiler = self.compiler
        compile_all, avx2 = compiler.compile, self._avx2_flags()
        threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        # A job a CPU: there are only a few files
        jobs = max(1, int(os.environ.get("RPPS_BUILD_JOBS") or min(threads, len(ext.sources))))
        if compiler.compiler_type == "msvc" and not getattr(compiler, "initialized", True):
            compiler.initialize() # (the first compile would, from several threads at once)
        def compile_each(sources, **kw): # A file a job; the AVX2 files alone get the AVX2 flag
            def one(src):
                extra = avx2 if Path(src).name in AVX2_FILES else []
                _progress("start", Path(src).name)
                objects = compile_all([src], **{**kw, "extra_postargs": list(kw.get("extra_postargs") or []) + extra})
                _progress("done", Path(src).name)
                return objects
            _progress("files", len(sources), jobs)
            with ThreadPoolExecutor(jobs) as pool:
                objects = [o for made in pool.map(one, sources) for o in made]
            _progress("link")
            return objects
        compiler.compile = compile_each
        if compiler.compiler_type != "msvc":
            # 32-byte vectors pass only between simd/loops.inl's inlined helpers: GCC's note that their calling convention
            # changed in 4.6 is about none of ours, and a #pragma does not reach it
            ext.extra_compile_args = [*ext.extra_compile_args, "-Wno-psabi"]
        if compiler.compiler_type != "msvc" and self.plat_name.lower().endswith(("x86_64", "amd64")):
            # No multiply fused with an add, whatever the compiler targets by default (Ubuntu 26.04's, -march=native):
            # the kernels' paths give the same bits. FMA only where simd/loops.inl asks for it
            ext.extra_compile_args = [*ext.extra_compile_args, "-ffp-contract=off"]
        try:
            super().build_extension(ext)
        except Exception as e:
            self._skip(e)
        finally:
            compiler.compile = compile_all

    def _avx2_flags(self):
        """The flags that build for AVX2, when the target is x86-64 only (a universal macOS build has an ARM half too)"""
        if not self.plat_name.lower().endswith(("x86_64", "amd64")):
            return []
        # (FMA only where simd/loops.inl asks for it: the resampler's reads)
        return ["/arch:AVX2"] if self.compiler.compiler_type == "msvc" else ["-mavx2", "-mfma", "-ffp-contract=off"]

    @staticmethod
    def _skip(e):
        if os.environ.get("RPPS_REQUIRE_NATIVE"): # CI and wheel builds: a wheel without the kernels is an error
            raise e
        print(f"WARNING: rpps._native was not built ({e}); rpps will use its Python loops", file=sys.stderr)

def native_extensions():
    if os.environ.get("RPPS_SKIP_NATIVE"): # CI jobs that never run the kernels: the docs, the tests without them
        return []
    try:
        from pybind11.setup_helpers import Pybind11Extension
    except ImportError:
        if os.environ.get("RPPS_REQUIRE_NATIVE"):
            raise
        print("WARNING: pybind11 is not installed; rpps._native is not built", file=sys.stderr)
        return []
    src_dir = ROOT / "csrc" / "rpps_native"
    # The kernel files are compiled through units/ (each includes several); the hot loops need their own flags
    srcs = sorted(str(p.relative_to(ROOT)) for pattern in ("units/*.cpp", "simd/loops_*.cpp", "simd/fft_*.cpp") for p in src_dir.glob(pattern))
    args = ["/O2"] if sys.platform == "win32" else ["-O3"]
    macros = [("RPPS_SRC_HASH", source_hash(src_dir, pysdrlib_include()))] # rpps._accel warns when the sources have moved on since
    return [Pybind11Extension("rpps._native", srcs, include_dirs=["csrc/rpps_native", pysdrlib_include()], cxx_std=17, extra_compile_args=args,
                              define_macros=macros, depends=sorted(str(p.relative_to(ROOT)) for p in src_dir.rglob("*")
                                              if p.suffix in (".cpp", ".hpp", ".inl")))]

def pysdrlib_include():
    """pysdrlib's C++ headers (its FFT, built into rpps._native)"""
    import pysdrlib
    return pysdrlib.get_include()

def source_hash(src_dir, *headers):
    """rpps._srchash.source_hash, loaded by path: setup.py cannot import rpps"""
    spec = importlib.util.spec_from_file_location("_rpps_srchash", ROOT / "src" / "rpps" / "_srchash.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.source_hash(src_dir, *headers)

setup(
    name="rpps",
    include_package_data=True,
    cmdclass={"build_py": BuildWithConfig, "build_ext": OptionalBuildExt},
    ext_modules=native_extensions(),
)
