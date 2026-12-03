"""Every kernel of rpps._native on fixed inputs: its run time, and a hash of what it gives

    python tools/bench_kernels.py                     # time every kernel (best of --repeat)
    python tools/bench_kernels.py --update-baseline   # keep this machine's times and hashes (.benchmarks/kernels/)
    python tools/bench_kernels.py --check             # exit 1 on a slower kernel or a changed output
    python tools/bench_kernels.py ldpc siso           # the cases whose names hold one of these

A hash is of the output bytes, so it says a change of the kernels' code kept every bit. Hashes are kept per vector level
(`_native.simd()`; RPPS_SIMD picks it), in hashes-<level>.json: the AVX2 build's resampler reads use FMA and differ from
the plain build's in the last bits. --no-time only hashes.
"""
import argparse
import hashlib
import json
import sys
import time

import numpy as np

from rpps import _accel

import _bench

CASES = {} # {name: setup() -> (call, ...)}


def case(fn):
    CASES[fn.__name__] = fn
    return fn


def rng(seed=0):
    return np.random.default_rng(seed)


def cnoise(n, seed=0, dtype=np.complex64):
    r = rng(seed)
    return (r.standard_normal(n) + 1j*r.standard_normal(n)).astype(dtype)


def k():
    return _accel.native


# ---- signal

@case
def sos_filter():
    x = rng().standard_normal((20000, 2)).astype(np.float32)
    sos = np.array([[0.2, 0.4, 0.2, 1.0, -0.5, 0.2]]*3)
    z = np.zeros((3, 2, 2))
    return lambda: k().sos_filter(x, sos, z)


@case
def fir_decimate():
    x, h = cnoise(100000), np.hanning(65)
    return lambda: k().fir_decimate(x, h, 64, 3, 30000, 1)


@case
def fir_interpolate():
    x, ph = cnoise(20000), rng().standard_normal((4, 24))
    return lambda: k().fir_interpolate(x, ph, 32, 19000, 1)


@case
def polyphase_read():
    x = cnoise(40000)
    table = np.ascontiguousarray(rng().standard_normal((33, 26))/8, dtype=np.float32)
    return lambda: (k().polyphase_read(x, table, 20.0, 0.61, 60000, 1),
                    k().polyphase_read(x.real.copy(), table, 20.0, 0.61, 60000, 1))


@case
def rotate_into():
    x = cnoise(100000)
    out = np.empty_like(x)
    return lambda: (k().rotate_into(x, out, 0.3, 0.01, 1), out)


@case
def fractional_read():
    x = cnoise(40000)
    t = np.arange(10, 39000, 1.37)
    table = rng().standard_normal((33, 8))/4
    return lambda: k().fractional_read(x, t, table, -3, 1)


@case
def cubic_read():
    x = cnoise(40000)
    t = np.arange(10, 39000, 1.37)
    return lambda: (k().cubic_read(x, t, 1), k().cubic_read(x.astype(np.complex128), t, 1))


# ---- loops

@case
def am_demod():
    env = np.abs(cnoise(100000))
    return lambda: k().am_demod(env, 0.0, False, 0.01)


@case
def squelch():
    x = cnoise(100000)
    return lambda: k().squelch(x, 0.0, False, False, 0.5, 1.5, 0.05)


@case
def dc_block():
    x = cnoise(100000)
    return lambda: k().dc_block(x, 0j, 0j, 0.995)


@case
def one_pole():
    x = cnoise(100000)
    return lambda: k().one_pole(x, 0j, 0.1)


@case
def costas():
    x = cnoise(40000)
    return lambda: (k().costas(x, 0.1, 0.0, 0.05, 0.001, 2, 0.0), k().costas(x, 0.1, 0.0, 0.05, 0.001, 4, 0.0),
                    k().costas(x, 0.1, 0.0, 0.05, 0.001, 8, 0.0))


@case
def agc():
    x = cnoise(100000)
    return lambda: (k().agc(x, 1.0, 0.01, 1.0, 0.01, 100.0, False), k().agc(x, 1.0, 0.01, 1.0, 0.01, 100.0, True))


@case
def symbol_timing():
    x = cnoise(20000)
    pulse = np.sinc(np.linspace(-8, 8, 129))*np.hanning(129)
    z = np.zeros(3, np.complex64)
    return lambda: tuple(k().symbol_timing(x, pulse, 40, 0.0, 0, 0.0, 0.0, z, z, 8, 4, 0.05, 8, ted, biphase)
                         for ted, biphase in ((0, False), (1, False), (0, True)))


@case
def equalize():
    buf, w = cnoise(20000), np.zeros(11, np.complex64)
    w[5] = 1
    points = np.exp(2j*np.pi*(np.arange(4) + 0.5)/4).astype(np.complex64)
    train = points[rng().integers(0, 4, 100)]
    return lambda: (k().equalize(buf, w, 10, 2, 1e-3, 0, 1.0, points, False, train, False, 0),
                    k().equalize(buf, w, 10, 2, 1e-3, 1, 1.0, points, True, train, True, 0))


# ---- sync

@case
def oerder_meyr_sums():
    x = cnoise(100000)
    return lambda: k().oerder_meyr_sums(x, 0.2, 1.5, 50000)


@case
def matrix_mf():
    x = cnoise(20000)
    centres = np.arange(100, 19000, 3.9)
    return lambda: k().matrix_mf(x, centres, 4.0, 0.35, 10)


@case
def mth_power_sum():
    y = cnoise(50000)
    return lambda: k().mth_power_sum(y, 0.2, 0.01, 4)


@case
def rotate_line():
    y = cnoise(100000)
    return lambda: k().rotate_line(y, 0.2, 0.01)


@case
def preamble_metric():
    y, pre = cnoise(50000), np.exp(2j*np.pi*rng(1).random(26)).astype(np.complex64)
    return lambda: k().preamble_metric(y, pre, 26.0, 1)


@case
def header_word_metric():
    y = cnoise(20000, dtype=np.complex128)
    c = cnoise(19000, 1, np.complex128)*4
    m = rng(2).random(19000)
    words = rng(3).standard_normal((7, 128)).astype(np.float32)
    return lambda: k().header_word_metric(y, c, m, 26, words, 0.5, 1)


# ---- math

@case
def mixture_fit():
    y = cnoise(5000, dtype=np.complex128)
    p = np.exp(2j*np.pi*np.arange(8)/8)
    return lambda: k().mixture_fit(y, p, 8, 0.0, 1e-6)


@case
def bit_distance():
    bits = rng().integers(0, 2, 200000).astype(np.uint8)
    word = rng(1).integers(0, 2, 32).astype(np.uint8)
    return lambda: k().bit_distance(bits, word)


@case
def bit_unstuff():
    bits = rng().integers(0, 2, 100000).astype(np.uint8)
    starts = np.arange(0, 99000, 97)
    ends = starts + 8*(1 + rng(1).integers(0, 10, len(starts)))
    return lambda: k().bit_unstuff(bits, starts, ends, 5)


@case
def gf2_eliminate():
    a = rng().integers(0, 2**63, (600, 10)).astype(np.uint64)

    def call():
        m = a.copy()
        return k().gf2_eliminate(m, 640, 1), m
    return call


# ---- symbol, wave

def _psk8():
    return np.exp(2j*np.pi*np.arange(8)/8), (np.arange(8)[:, None] >> np.arange(3) & 1).astype(np.uint8)


@case
def demap_llr():
    pts, lab = _psk8()
    y = cnoise(4*4999, dtype=np.complex128).reshape(4, 4999)
    w = rng(1).random((4, 4999, 2))
    none = np.zeros(0)
    return lambda: (k().demap_llr(y, pts, lab, none, False, 8, 1e-6, 1e-3, 4096, 1),
                    k().demap_llr(y, pts, lab, none, True, 8, 1e-6, 1e-3, 4096, 1),
                    k().demap_llr(y, pts, lab, none, False, 8, 1e-6, 1e-3, 4096, 1, w))


@case
def despread():
    x = cnoise(16*32*2*200)
    chips = rng(1).choice([-1.0, 1.0], (16, 32))
    return lambda: k().despread(x, chips, 2)


@case
def cpm_correlate():
    x = cnoise(2000*8, dtype=np.complex128).reshape(2000, 8)
    waves = cnoise(16*8, 1, np.complex128).reshape(16, 8)
    derot = np.exp(0.1j*np.arange(2000))
    return lambda: k().cpm_correlate(x, waves, derot)


def _labels():
    corr = cnoise(2000*16, dtype=np.complex128).reshape(2000, 16)
    wave_of = rng(1).integers(0, 16, 64).astype(np.int32)
    return corr, wave_of, np.exp(2j*np.pi*rng(2).random(64))


@case
def cpm_metrics():
    corr, wave_of, turn = _labels()
    return lambda: k().cpm_metrics(corr, wave_of, turn, 0.5)


@case
def cpm_reference():
    corr, wave_of, turn = _labels()
    logp = -60*rng(3).random((2000, 64))
    return lambda: k().cpm_reference(corr, wave_of, turn, logp)


# ---- code

def _conv(K=7, polys=(0o171, 0o133)):
    S = 1 << (K - 1)
    nxt, lab = np.zeros((1, S, 2), np.int32), np.zeros((1, S, 2), np.int32)
    pred, pat, pred_in = np.zeros((S, 2), np.int32), np.zeros((S, 2), np.int32), np.zeros((S, 2), np.int32)
    count = [0]*S
    for s in range(S):
        for u in range(2):
            reg = (u << (K - 1)) | s
            c = 0
            for p in polys:
                c = 2*c + bin(reg & p).count("1") % 2
            d = reg >> 1
            nxt[0, s, u], lab[0, s, u] = d, c
            pred[d, count[d]], pat[d, count[d]], pred_in[d, count[d]] = s, c, u
            count[d] += 1
    n = len(polys)
    tab = ((np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(float)
    return S, tab, nxt, lab, pred, pat, pred_in


@case
def viterbi_forward():
    S, tab, _, _, pred, pat, _ = _conv()
    x = rng().standard_normal((4000, 2))
    return lambda: k().viterbi_forward(x, tab, 1, pred, pat, np.zeros(S))


@case
def viterbi_traceback():
    S, tab, _, _, pred, pat, _ = _conv()
    dec, _ = k().viterbi_forward(rng().standard_normal((20000, 2)), tab, 1, pred, pat, np.zeros(S))
    return lambda: k().viterbi_traceback(dec, pred, 0)


@case
def viterbi_batch():
    S, tab, _, _, pred, pat, _ = _conv()
    x = rng().standard_normal((19, 1000, 2))
    end = np.where(np.arange(19) % 2, -1, 0)
    return lambda: (k().viterbi_batch(x, tab, 1, pred, pat, np.zeros(S), end, 1),
                    k().viterbi_batch(x, tab, 0, pred, pat, np.zeros(S), end, 1),
                    k().viterbi_batch(x[:1], tab, 1, pred, pat, np.zeros(S), end[:1], 1))


@case
def siso():
    S, tab, nxt, lab, pred, _, pred_in = _conv(4, (0o13, 0o15))
    pred, pred_in = pred[None], pred_in[None]
    x = rng().standard_normal((19, 600, 2))
    none = np.zeros(0)
    alpha = np.full((19, S), -np.inf)
    alpha[:, 0] = 0
    beta = np.zeros((19, S))
    prior = 0.3*rng(1).standard_normal((19, 600, 2))

    def run(maxlog, prior, labels, wrap):
        return k().siso(x, tab, 1, 0.5, nxt, lab, 4, pred, pred_in, prior, alpha, beta, wrap, maxlog, labels, 1)
    return lambda: (run(True, none, False, 0), run(False, none, False, 0), run(True, prior, False, 0),
                    run(True, none, True, 32))


def _ldpc(n=1296, m=648, d=7, seed=0):
    r = rng(seed)
    idx = np.stack([np.sort(r.choice(n, d, replace=False)) for _ in range(m)]).astype(np.int64)
    deg = np.full(m, d, np.int64)
    return idx, deg, idx.ravel(), np.arange(m, dtype=np.int64)*d, np.arange(m, dtype=np.int64)


def _llrs(B, n, sigma=0.75, seed=1):
    return 2*(1 + sigma*rng(seed).standard_normal((B, n)))/sigma**2 # the all-zero codeword


@case
def ldpc_flood():
    idx, deg, *_ = _ldpc()
    llr = _llrs(9, 1296)
    return lambda: k().ldpc_flood(llr, idx, deg, 8, 0.8, 1)


@case
def ldpc_minsum():
    _, deg, var, cstart, rows = _ldpc(d=6)
    llr = np.concatenate([_llrs(9, 1296, 0.6), _llrs(8, 1296, 1.1, 2)]) # some converge early, some never
    return lambda: k().ldpc_minsum(llr, var, cstart, deg, rows, 12, 0.8, 1)


@case
def ldpc_sumproduct():
    _, deg, var, cstart, rows = _ldpc(d=6)
    llr = np.concatenate([_llrs(9, 1296, 0.6), _llrs(8, 1296, 1.1, 2)])
    return lambda: k().ldpc_sumproduct(llr, var, cstart, deg, rows, 12, 1)


def _gf256():
    exp, log = np.zeros(512, np.int64), np.zeros(256, np.int64)
    v = 1
    for i in range(255):
        exp[i], log[v] = v, i
        v <<= 1
        if v & 256:
            v ^= 0x11d
    exp[255:] = exp[np.arange(255, 512) % 255]
    return exp, log


def _words(W, N, errors, seed=0):
    """Words of a code with the all-zero codeword, `errors[w % len]` symbol errors each"""
    r = rng(seed)
    w = np.zeros((W, N), np.int64)
    for i in range(W):
        at = r.choice(N, errors[i % len(errors)], replace=False)
        w[i, at] = r.integers(1, 256, len(at))
    return w


@case
def gf_syndromes():
    exp, log = _gf256()
    words = _words(64, 255, (0, 3, 20))
    return lambda: k().gf_syndromes(words, exp, log, 32, 1, 1, 1)


@case
def cyclic_correct():
    exp, log = _gf256()
    S = k().gf_syndromes(_words(1, 255, (7,)), exp, log, 32, 1, 1, 1)[0]
    return lambda: k().cyclic_correct(S, exp, log, 255, 32, 16, 1, 1, False, [3, 9])


@case
def cyclic_decode():
    exp, log = _gf256()
    words = _words(64, 255, (0, 0, 3, 16, 40))
    bits = (_words(64, 255, (0, 0, 1, 2, 9), 1) > 0).astype(np.int64)
    none = np.zeros(0, np.uint8)
    erased = (rng(2).random((64, 255)) < 0.02).astype(np.uint8)
    return lambda: (k().cyclic_decode(words, none, exp, log, 32, 16, 1, 1, False, True, 1),
                    k().cyclic_decode(words, erased, exp, log, 32, 16, 1, 1, False, True, 1),
                    k().cyclic_decode(bits, none, exp, log, 4, 2, 1, 1, True, False, 1),
                    k().cyclic_decode(words[:, 51:], none, exp, log, 16, 8, 0, 1, False, True, 1))


@case
def rs_decode_counts():
    exp, log = _gf256()
    seg = _words(1, 204*20, (30,)).ravel()
    phases = np.arange(0, 204, 3)
    none = np.zeros(0, np.int64)
    return lambda: tuple(k().rs_decode_counts(seg, phases, 0, 12, 0, 204, 255, 51, none, exp, log, 16, 8, 0, 1, 1, zero)
                         for zero in (False, True))


@case
def polar_scl():
    llr = _llrs(8, 256, 0.8)
    frozen = np.zeros(256, bool)
    frozen[np.argsort(rng(2).random(256) + np.arange(256)/128)[:128]] = True
    return lambda: (k().polar_scl(llr, frozen, 8, 1), k().polar_scl(llr, frozen, 1, 1))


@case
def osd_search():
    B, K, n = 6, 64, 128
    r = rng()
    rows = r.integers(0, 2, (B, K, n)).astype(np.uint8)
    differ = (r.random((B, n)) < 0.1).astype(np.uint8)
    weights = r.integers(1, 100, (B, n))
    pivots = np.stack([r.permutation(n)[:K] for _ in range(B)])
    return lambda: k().osd_search(rows, differ, weights, pivots, 2, 1)


@case
def stack_decode():
    metrics = rng().integers(-20, 10, (6, 200, 4))
    taps = np.array([0o171, 0o133], np.uint64)
    return lambda: k().stack_decode(metrics, taps, 7, 194, 3000, 1)


# ---- analysis

@case
def cpm_mlse():
    r = cnoise(300*4, dtype=np.complex128)
    Q = rng(1).random((3, 4))
    atab = rng(2).choice(np.array([-1, 1], np.int8), (2, 8))
    return lambda: k().cpm_mlse(r, Q, atab, 4, 0, 0.01, 0.001)


@case
def occupied_bins():
    Z = rng().exponential(1.0, (4, 8192))
    Z[:, 1000:1400] *= 6
    hi = 1 + 8/np.sqrt(1 << np.arange(10))
    lo = 1 + 3/np.sqrt(1 << np.arange(10))
    return lambda: k().occupied_bins(Z, hi, lo, 16, 128)


@case
def rs_zero_counts():
    r = rng()
    V = r.integers(0, 256, (9, 204*8)).astype(np.uint8)
    M1 = r.integers(0, 256, (1, 255, 256)).astype(np.uint8)
    # (multiplication tables, so the vector path's affine form of them is exact)
    exp, log = _gf256()
    x = np.arange(256)
    for j in range(255):
        M1[0, j] = np.where(x > 0, exp[(log[x] + j) % 255], 0)
    MN = M1[:, (np.arange(255)*204) % 255]
    Q = r.integers(0, 256, (1, 255)).astype(np.uint8)
    return lambda: k().rs_zero_counts(V, 204, M1.ravel(), MN.ravel(), Q, 7, 1)


def digest(value, h):
    """Feed a kernel's result (arrays, numbers, tuples, None) into the hash"""
    if isinstance(value, (tuple, list)):
        for v in value:
            digest(v, h)
        return
    a = np.asarray(value)
    h.update(f"{a.dtype}{a.shape}".encode())
    h.update(repr(value).encode() if a.dtype == object else np.ascontiguousarray(a).tobytes())


def best_time(call, repeat, min_time=0.005):
    n = 1
    while True:
        t = time.perf_counter()
        for _ in range(n):
            call()
        if time.perf_counter() - t >= min_time:
            break
        n *= 2
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        for _ in range(n):
            call()
        best = min(best, (time.perf_counter() - t)/n)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cases", nargs="*", help="only the cases whose names hold one of these")
    ap.add_argument("--repeat", type=int, default=7, help="timings a case; the best counts")
    ap.add_argument("--no-time", action="store_true", help="hashes only")
    _bench.add_args(ap)
    a = ap.parse_args(argv)
    if _accel.native is None:
        sys.exit("rpps._native is not built")
    level = _accel.native.simd()
    rec = _bench.Record("kernels")
    hashes = {}
    for name, setup in CASES.items():
        if a.cases and not any(c in name for c in a.cases):
            continue
        call = setup()
        h = hashlib.sha256()
        digest(call(), h)
        hashes[name] = h.hexdigest()[:16]
        if a.no_time:
            print(f"{name:24s} {hashes[name]}")
            continue
        t = best_time(call, a.repeat)*1e6
        print(f"{name:24s} {t:11.1f} us   {hashes[name]}", flush=True)
        rec.add(name, t, "us", "lower")
    code = 0 if a.no_time else _bench.finish(a, rec) # (hashes alone must not replace the times)
    path = _bench.DIR / "kernels" / f"hashes-{level}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    if a.update_baseline:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**old, **hashes}, indent=1))
        print(f"hashes written: {path}")
    elif a.check:
        changed = [n for n, v in hashes.items() if old.get(n, v) != v]
        print(f"{level}: {len(hashes)} hashes, {len(changed)} changed{': ' + ', '.join(changed) if changed else ''}")
        code = code or int(bool(changed))
    return code


if __name__ == "__main__":
    sys.exit(main())
