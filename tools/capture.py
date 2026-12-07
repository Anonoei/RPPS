"""Write a test transmitter's samples to a capture file, to run the CLI on (`rpps trace`, `identify`, `rx`).

    python tools/capture.py support.bluetooth:acl --arg packet=dh3 --arg bytes=9 --fs 4e6 --out /tmp/x.npy [--snr 25]

`module:function` is imported with `tests/` on the path (`support.` is tests/support); each `--arg name=value` (JSON, else
text) goes to it as a keyword. The result (complex samples, or a tuple whose first item they are) is written as .npy
(complex64), or as raw interleaved float32 for any other suffix. `--snr` adds noise (dB, over the signal's power).
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def value(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("func", help="module:function")
    ap.add_argument("--arg", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--out", required=True)
    ap.add_argument("--snr", type=float, help="noise, dB below the signal's power")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fs", type=float, help="the sample rate, printed for the commands that follow")
    a = ap.parse_args(argv)
    for p in (ROOT / "tests", ROOT / "src"):
        sys.path.insert(0, str(p))
    mod, _, name = a.func.partition(":")
    fn = getattr(importlib.import_module(mod), name)
    kw = {k: value(v) for k, _, v in (s.partition("=") for s in a.arg)}
    x = fn(**kw)
    x = np.asarray(x[0] if isinstance(x, tuple) else x)
    if a.snr is not None:
        rng = np.random.default_rng(a.seed)
        sigma = np.sqrt(np.mean(np.abs(x) ** 2) / 10 ** (a.snr / 10) / 2)
        x = x + sigma * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    out = Path(a.out)
    x = x.astype(np.complex64)
    if out.suffix == ".npy":
        np.save(out, x)
    else:
        x.view(np.float32).tofile(out)
    print(f"{out}: {len(x)} samples" + (f" at {a.fs:g} Hz" if a.fs else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
