"""numpy 2.3.0 to 2.3.4 leak the array passed as `out=` to a reduction or an accumulation: it is never freed, and a process that runs
for hours (`rpps monitor`) grows until it is killed. Assign the result instead: `c[1:] = np.cumsum(x)`, `m = x.max(axis=0)`.

Leaking: sum, prod, mean, max, min, any, all, median, their nan- forms, cumsum, cumprod, and every ufunc's reduce, reduceat and
accumulate, as functions and as methods. Not leaking: elementwise ufuncs (add, multiply...), matmul, dot, fft, take, clip,
concatenate. It has been found twice, so the rule is checked here rather than remembered"""
import ast
import gc
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

import rpps
from rpps.math.rolling import box_mean

SRC = Path(rpps.__file__).resolve().parent
NAMES = set("""sum prod mean max min amax amin any all median std var ptp nansum nanprod nanmean nanmax nanmin nanmedian nanstd nanvar
cumsum cumprod nancumsum nancumprod cumulative_sum cumulative_prod reduce reduceat accumulate""".split())

@pytest.mark.parametrize("path", sorted(SRC.rglob("*.py")), ids=lambda p: p.relative_to(SRC).as_posix())
def test_no_reduction_or_accumulation_takes_out(path):
    bad = [f"line {n.lineno}: {ast.unparse(n)[:90]}" for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
           if isinstance(n, ast.Call) and getattr(n.func, "attr", None) in NAMES and any(k.arg == "out" for k in n.keywords)]
    assert not bad, "out= leaks the array on numpy 2.3.0-2.3.4; assign the result:\n" + "\n".join(bad)

def test_box_mean_keeps_nothing():
    x = np.random.default_rng(0).random(4096)
    box_mean(x, 16)
    gc.collect()
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for _ in range(500):
            box_mean(x, 16)
        gc.collect()
        assert tracemalloc.get_traced_memory()[0] - before < 2**21 # (leaking, 16 MB)
    finally:
        if not tracing:
            tracemalloc.stop()
