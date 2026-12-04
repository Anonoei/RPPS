"""Signal fuzzer: valid signals damaged at random, given to the blind and receive tools, which must answer or say why not

    python tools/fuzz.py                          # every target, 100 cases each
    python tools/fuzz.py --targets bursts --cases 2000 --jobs 8
    python tools/fuzz.py --targets bursts --seed 1234          # one case again, with its traceback

A case is (target, seed): both decide it entirely. It draws a framed or bursted signal, damages it (cut short, a stretch
silent or swapped for noise, clipped, NaN, a wrong rate or modulation told, odd block lengths) and calls the target. It
passes when the call returns, or raises an rpps error or a ValueError that rpps raises itself. Anything else (an
IndexError, numpy's own ValueError, a case over --timeout seconds where the system has SIGALRM) is a failure, printed
with the seed that brings it back. Numpy only. The kernels' memory safety is not covered (that takes a sanitizer build).
"""
import argparse
import linecache
import signal
import sys
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import rpps as rp
from rpps.signal.filters.shaping import rrc_pulse

FS = 1e6
MODS = ("bpsk", "qpsk", "8psk", "16qam")
SRC = Path(rp.__file__).resolve().parent

def _shape(s, sps, rng, beta=0.35):
    n = int(len(s)*sps)
    t = np.arange(n)/(sps*(1 + rng.uniform(-2e-4, 2e-4))) - rng.random()
    k0 = np.floor(t).astype(int)
    x = np.zeros(n, complex)
    for d in range(-8, 9):
        k = k0 + d
        ok = (k >= 0) & (k < len(s))
        x[ok] += s[k[ok]]*rrc_pulse(t[ok] - k[ok], beta)
    return x/np.sqrt(sps)

def draw(rng):
    """(samples, what was sent): bursts sharing a preamble, or one stream"""
    mod = str(rng.choice(MODS))
    pts = np.asarray(rp.symbol.load(mod).points)
    pts = pts/np.sqrt(np.mean(np.abs(pts)**2))
    sps = float(rng.choice((2.0, 4.0, rng.uniform(1.6, 9.0))))
    esn0 = rng.uniform(0, 25)
    bursts = int(rng.integers(1, 6))
    length = int(2**rng.uniform(5, 11.5))
    pre = pts[rng.integers(0, len(pts), int(rng.integers(4, 64)))]
    parts = []
    for _ in range(bursts):
        s = np.concatenate((pre, pts[rng.integers(0, len(pts), length)]))
        gap = int(rng.integers(0, 800)*sps) if bursts > 1 else 0
        cfo = rng.uniform(-0.02, 0.02)/sps
        w = _shape(s, sps, rng)
        parts += [np.zeros(gap), w*np.exp(2j*np.pi*(rng.random() + cfo*np.arange(len(w))))]
    x = np.concatenate(parts)
    x = x + 10**(-esn0/20)*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))/np.sqrt(2)
    return x.astype(np.complex64), dict(mod=mod, baud=FS/sps, sps=sps)

def damage(x, rng):
    """x with up to three faults"""
    x = x.copy()
    for _ in range(int(rng.integers(0, 4))):
        n = len(x)
        if n == 0:
            break
        a = int(rng.integers(0, n))
        b = min(n, a + int(2**rng.uniform(0, np.log2(n + 1))))
        fault = int(rng.integers(0, 9))
        if fault == 0:
            x = x[:a]                                   # ends early
        elif fault == 1:
            x = x[a:]                                   # starts late
        elif fault == 2:
            x[a:b] = 0                                  # silence
        elif fault == 3:                                # noise at the signal's power
            level = np.sqrt(np.mean(np.abs(x)**2)/2)
            x[a:b] = level*(rng.standard_normal(b - a) + 1j*rng.standard_normal(b - a))
        elif fault == 4:
            x[a:b] *= 10**rng.uniform(-3, 3)            # a level step
        elif fault == 5:
            x = np.concatenate((x[:a], x[b:]))          # samples lost
        elif fault == 6:
            x[a:b] = x[a] if rng.random() < 0.5 else x[a:b].real.clip(-0.1, 0.1) # stuck, or clipped and real
        elif fault == 7:
            x[a:b] += 3*np.exp(2j*np.pi*rng.random()*np.arange(b - a)) # a loud tone
        elif rng.random() < 0.2:
            x[a] = rng.choice((np.nan, np.inf))
    return x

def _told(sent, rng):
    """What a caller says of the signal: nothing, the truth, or something wrong"""
    kw = {}
    if rng.random() < 0.5:
        kw["mod"] = sent["mod"] if rng.random() < 0.8 else str(rng.choice(MODS))
    if rng.random() < 0.5:
        kw["baud"] = sent["baud"]*(1 if rng.random() < 0.8 else rng.uniform(0.3, 3))
    return kw

def bursts(rng):
    x, sent = draw(rng)
    kw = _told(sent, rng)
    if rng.random() < 0.3:
        kw["beta"] = 0.35
    rp.analysis.burst.demodulate(damage(x, rng), FS, **kw)

def detect(rng):
    x, sent = draw(rng)
    kw = _told(sent, rng)
    rp.sync.detect(damage(x, rng), FS, names=[kw["mod"]] if "mod" in kw else None, baud=kw.get("baud"))

def lock(rng):
    x, sent = draw(rng)
    x = damage(x, rng)
    cut = int(rng.integers(0, len(x) + 1))
    lk = rp.sync.Lock.find(x[:cut], FS, baud=_told(sent, rng).get("baud"))
    step = int(2**rng.uniform(0, 13))
    for a in range(cut, min(len(x), cut + 8*step), step):
        lk = (lk.follow if rng.random() < 0.5 else lk.update)(x[a:a + step])
        lk.matched(int(rng.integers(1, 5)))
        lk.reference()

def survey(rng):
    x, _ = draw(rng)
    rp.analysis.survey(damage(x, rng), FS, baud=False)

def features(rng):
    x, _ = draw(rng)
    x = damage(x, rng)
    rp.analysis.spectrum.cyclic.features(x, FS)
    rp.analysis.spectrum.waveform.classify(x, FS)
    rp.analysis.modulation.fsk.analyze(x, FS)

TARGETS = {f.__name__: f for f in (bursts, detect, lock, survey, features)}

def deliberate(e):
    """An error rpps means to give: its own, or a ValueError raised by a `raise` in rpps"""
    if isinstance(e, rp.errors.RPPSError):
        return True
    if not isinstance(e, ValueError):
        return False
    last = traceback.extract_tb(e.__traceback__)[-1]
    return Path(last.filename).resolve().is_relative_to(SRC) and linecache.getline(last.filename, last.lineno).lstrip().startswith("raise")

class _Timeout(BaseException):
    pass

def _alarm(*_):
    raise _Timeout

def run(target, seed, timeout=60):
    """None when the case passes, else its traceback"""
    alarm = hasattr(signal, "SIGALRM")
    if alarm:
        old = signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(timeout)
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            TARGETS[target](np.random.default_rng(seed))
    except _Timeout:
        return f"over {timeout} s\n"
    except Exception as e:
        return None if deliberate(e) else traceback.format_exc()
    finally:
        if alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    return None

def _job(job):
    return job, run(*job)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    ap.add_argument("--cases", type=int, default=100, help="cases a target")
    ap.add_argument("--start", type=int, default=0, help="the first seed")
    ap.add_argument("--seed", type=int, help="one case again")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=60, help="seconds a case")
    a = ap.parse_args(argv)
    seeds = [a.seed] if a.seed is not None else range(a.start, a.start + a.cases)
    jobs = [(t, s, a.timeout) for t in a.targets for s in seeds]
    found = {} # (target, error line, where) -> (count, first seed, traceback)
    if a.jobs > 1:
        ex = ProcessPoolExecutor(a.jobs)
        results = ex.map(_job, jobs)
    else:
        results = map(_job, jobs)
    for (target, seed, _), tb in results:
        if tb is not None:
            lines = tb.rstrip().split("\n")
            where = next((l.strip() for l in reversed(lines) if l.lstrip().startswith("File ") and str(SRC) in l), "")
            key = (target, lines[-1], where)
            count, first, text = found.get(key, (0, seed, tb))
            found[key] = (count + 1, first, text)
    for (target, error, where), (count, first, text) in found.items():
        print(f"\n{target}: {error}\n  {where}\n  {count} case(s); again: python tools/fuzz.py --targets {target} --seed {first}")
        if a.seed is not None:
            print(text)
    print(f"\n{len(jobs)} cases, {sum(v[0] for v in found.values())} failed, {len(found)} different")
    return 1 if found else 0

if __name__ == "__main__":
    sys.exit(main())
