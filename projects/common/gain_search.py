"""Choose the receive gain (a fraction 0-1 of the radio's range, on any radio) for one band: its signal highest over an
empty band beside it, without the lines that gain itself makes

    python projects/common/gain_search.py 507M --sig 500.5M 505.5M --vac 507.5M 512M     # tune at 507 MHz, signal 500.5-505.5, empty 507.5-512
    python projects/common/gain_search.py 98M --fs 2.4M --sig 97.4M 97.6M --vac 98.2M 98.6M

The search is pysdrlib's `find_gain(signal=, empty=)`: of gains up to the highest that doesn't clip, the least of those
that score best (the signal over the empty band, less a line there that only some gains show: overload or
intermodulation). A script that knows its bands calls that; this prints what it measured. Any pysdrlib radio (see
radio_io.py).
"""
import argparse
import sys

from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import _paths  # noqa: E402,F401
from quantities import mhz  # noqa: E402
import radio_io

SAMPLES = 2**21 # looked at, at each gain tried

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("freq", type=mhz, help="Tune to this [Hz, as 409M]")
    ap.add_argument("--fs", type=mhz, default=20.0, help="Sample rate [samples/s, as 8M] (default 20)")
    ap.add_argument("--sig", type=mhz, nargs=2, required=True, metavar=("LO", "HI"), help="The signal's band [Hz, as 409M]")
    ap.add_argument("--vac", type=mhz, nargs=2, required=True, metavar=("LO", "HI"), help="An empty band near it [Hz, as 409M]")
    ap.add_argument("--quiet", action="store_true", help="Only print the answer")
    radio_io.add_radio_args(ap)
    a = ap.parse_args()
    sdr = radio_io.open_radio(cf=a.freq*1e6, fs=a.fs*1e6, **radio_io.chosen(a))
    try:
        got = sdr.find_gain(signal=[v*1e6 for v in a.sig], empty=[v*1e6 for v in a.vac], count=SAMPLES, report=True)
    finally:
        sdr.close()
    if not a.quiet:
        for db, floor in got.floor_db.items():
            print(f"{db:5.1f} dB: empty band {floor:6.1f} dB a bin")
    print(f"Best: gain {got.gain:.2f} ({got.gain_db:.0f} dB; clips above {got.clip_db:.0f} dB)")
    print(f"  flag: --gain {got.gain:.2f}")

if __name__ == "__main__":
    sys.exit(main())
