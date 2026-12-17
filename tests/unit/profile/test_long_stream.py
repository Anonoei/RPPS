"""Nothing a receiver holds grows with the length of its stream: a signal repeated, over and over, to each profile
tools/bench_profile.py makes one for. With the history limits made small, whatever still grows has no limit"""
import sys
from pathlib import Path

import numpy as np
import pytest

import rpps as rp
from support.held import grown, held

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"tools"))
import bench_profile as pb  # noqa: E402

BLOCK, KEEP, SECONDS = 65536, 8, 0.1
# What counts as growing, in each third: by LEAST items (or bytes) and by SHARE of its size (less is what a block leaves
# over, more or less of it each time)
LEAST, SHARE = 64, 0.1
# Limited by a number this test doesn't make small: sync.Burst's `history`, a header's remembered values (4096)
CAPPED = (".hist.base", ".hist", "._values")

@pytest.fixture
def small(monkeypatch):
    for name in ("KEYS", "LOG", "ANCHORS", "FRAMES", "MESSAGES"):
        monkeypatch.setattr(rp.profile.settings.runner, name, KEEP)
    monkeypatch.setattr(rp.base.settings.control, "QUEUE", KEEP)
    monkeypatch.setattr(rp.profile.runner.Runner, "HANDED", KEEP)

@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(pb.SIGNALS))
def test_what_is_held_stops_growing(small, name):
    p, x, Fs, sps, _ = pb.SIGNALS[name](name, np.random.default_rng(1), SECONDS)
    x = pb.impair(x, Fs, sps, max(15.0, pb.ESN0_MIN.get(name, 15.0)), 1)
    rx, stream, seen = p.rx(), None, []
    for part in range(3):
        for _ in range(3):
            for a in range(0, len(x), BLOCK):
                d = rp.Data(x[a:a + BLOCK], Fs=Fs, sps=sps or 0.0, stream=stream)
                stream = d.stream
                rx(d)
                rx.take_messages()
        seen.append(held((rx, stream)))
    def more(a, b):
        return [r for r in grown(a, b, LEAST) if r[2] - r[1] >= SHARE*r[1] and not r[0].endswith(CAPPED)]
    first = {k for k, *_ in more(seen[0], seen[1])}
    still = [r for r in more(seen[1], seen[2]) if r[0] in first]
    assert not still, f"grows with the stream (path, before, after): {still[:8]}"
