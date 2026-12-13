// The FFTs rpps.math.fft has beside pysdrlib.fft's (hops of one signal, a filter bank's channels): pysdrlib's kernel (pysdrlib/fft/fft.hpp, built twice: simd/fft_generic.cpp and
// simd/fft_avx2.cpp), rows on several threads
#include "core/common.hpp"
#include "core/parallel.hpp"
#include "simd/cpu.hpp"

#include "pysdrlib/fft/fft.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace rpps::fft {

namespace {

// The kernel of the build this CPU runs (RPPS_SIMD caps it, as for the hot loops)
const pysdrlib::fft::Kernels &kernels() {
#ifdef RPPS_X86
    if (simd_level() >= Simd::avx2) return pysdrlib::fft::kernels_avx2;
#endif
    return pysdrlib::fft::kernels_generic;
}

template <class T> const T *flat(const std::complex<T> *x) { return reinterpret_cast<const T *>(x); }
template <class T> T *flat(std::complex<T> *x) { return reinterpret_cast<T *>(x); }

// One transform: the inverse is scaled 1/n, as numpy's
template <class T> void run(const pysdrlib::fft::Plan<T> &plan, const std::complex<T> *x, bool inverse, T *work, std::complex<T> *out) {
    pysdrlib::fft::transform(kernels(), plan, flat(x), inverse, inverse ? static_cast<T>(1.0/plan.size()) : T(1), work, flat(out));
}

// This thread's scratch of at least `size` numbers, from a cache line's start
template <class T> T *scratch(long long size) {
    static thread_local std::vector<T> work;
    if (static_cast<long long>(work.size()) < size + 16) work.resize(size + 16);
    const auto at = reinterpret_cast<std::uintptr_t>(work.data());
    return work.data() + ((64 - at % 64) % 64)/sizeof(T);
}

template <class T> std::shared_ptr<const pysdrlib::fft::Plan<T>> plan(long long n) {
    static std::mutex lock;
    static std::map<long long, std::shared_ptr<const pysdrlib::fft::Plan<T>>> made; // (a few dozen lengths at most)
    std::lock_guard<std::mutex> g(lock);
    auto &p = made[n];
    if (!p) p = std::make_shared<const pysdrlib::fft::Plan<T>>(n);
    return p;
}

// The (rows, n) array a result goes into: `out` itself (C order, writeable, of the result's type and shape), or a new one
template <class T> py::array_t<std::complex<T>> into(const py::object &out, long long rows, long long n) {
    using A = py::array_t<std::complex<T>, py::array::c_style>;
    if (out.is_none()) return py::array_t<std::complex<T>>({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(n)});
    if (!py::isinstance<A>(out)) throw std::invalid_argument("fft: out of another type or not in C order");
    auto a = py::reinterpret_borrow<py::array_t<std::complex<T>>>(out);
    if (!a.writeable() || a.size() != rows*n || a.ndim() != 2 || a.shape(0) != rows)
        throw std::invalid_argument("fft: out of another shape, or read only");
    return a;
}

// Long transforms side by side contend for memory: past 2^16 points more threads are slower, so unasked they are capped
// to this many points in flight (measured on three machines, Zen 3 to Zen 5)
constexpr long long IN_FLIGHT = 1LL << 19;

int fft_threads(long long rows, long long n, int threads) {
    if (threads > 0) return threads;
    return static_cast<int>(std::min<long long>(thread_count(rows, 0), std::max(1LL, IN_FLIGHT/n)));
}

// The transforms of the hops of x: row r is x[r hop .. r hop + n), read where it lies
py::array_t<cf32> fft_hops(carray<cf32> x_a, long long n, long long hop, long long rows, int threads, py::object out_o) {
    if (!pysdrlib::fft::fits(n)) throw std::invalid_argument("fft_hops: n 8 times a number of no prime factors but 2, 3 and 5");
    if (rows < 0 || hop < 1 || (rows && (rows - 1)*hop + n > x_a.size())) throw std::invalid_argument("fft_hops: hops outside the signal");
    auto out = into<float>(out_o, rows, n);
    cf32 *o = out.mutable_data();
    const cf32 *x = x_a.data();
    {
        py::gil_scoped_release nogil;
        const auto p = plan<float>(n);
        parallel_chunks(rows, std::max(1LL, (1LL << 16)/n), fft_threads(rows, n, threads), [&](long long a, long long b) {
            float *work = scratch<float>(4*n);
            for (long long r = a; r < b; r++)
                run(*p, x + r*hop, false, work, o + r*n);
        });
    }
    return out;
}

// A channel of a filter bank from the hops' transforms X (rows, n): row r of the result is turn[r] ramp[j] y[first + j],
// j < ramp's length, y the inverse transform (scaled 1/m) of X[r][bins] mask
py::array_t<cf32> ifft_bins(carray<cf32> X_a, carray<std::int64_t> bins_a, carray<float> mask_a, long long first,
                            carray<cf32> ramp_a, carray<cf32> turn_a, int threads, py::object out_o) {
    if (X_a.ndim() != 2) throw std::invalid_argument("ifft_bins: X of (rows, n)");
    const long long rows = X_a.shape(0), n = X_a.shape(1), m = bins_a.size(), keep = ramp_a.size();
    if (!pysdrlib::fft::fits(m) || mask_a.size() != m || turn_a.size() != rows || first < 0 || first + keep > m)
        throw std::invalid_argument("ifft_bins: bad bins, mask, ramp or turn");
    const std::int64_t *bins = bins_a.data();
    for (long long j = 0; j < m; j++)
        if (bins[j] < 0 || bins[j] >= n) throw std::invalid_argument("ifft_bins: a bin outside the transform");
    auto out = into<float>(out_o, rows, keep);
    cf32 *o = out.mutable_data();
    const cf32 *X = X_a.data(), *ramp = ramp_a.data(), *turn = turn_a.data();
    const float *mask = mask_a.data();
    {
        py::gil_scoped_release nogil;
        const auto p = plan<float>(m);
        parallel_chunks(rows, std::max(1LL, (1LL << 15)/m), fft_threads(rows, m, threads), [&](long long a, long long b) {
            float *work = scratch<float>(4*m);
            static thread_local std::vector<cf32> in, y;
            if (static_cast<long long>(in.size()) < m) { in.resize(m); y.resize(m); }
            for (long long r = a; r < b; r++) {
                for (long long j = 0; j < m; j++) in[j] = X[r*n + bins[j]]*mask[j];
                run(*p, in.data(), true, work, y.data());
                const float tr = turn[r].real(), ti = turn[r].imag();
                for (long long j = 0; j < keep; j++) {
                    const float cr = ramp[j].real()*tr - ramp[j].imag()*ti, ci = ramp[j].real()*ti + ramp[j].imag()*tr;
                    const float yr = y[first + j].real(), yi = y[first + j].imag();
                    o[r*keep + j] = cf32(yr*cr - yi*ci, yr*ci + yi*cr);
                }
            }
        });
    }
    return out;
}

// The strongest line of z = unit(y)^M over each window y[starts[w] .. + n), zero padded to N points: what a carrier's
// acquisition is made of (rpps/sync/phase/mpower.py). -> (frequency in cycles a symbol, within 1/(2M); sum_i z_i turned back
// by that line about the window's centre; sum |z|). The power is by squaring, a zero stays zero, the peak a parabola's
template <typename C>
py::tuple mth_power_peaks(carray<C> y_a, carray<std::int64_t> starts_a, long long n, int M, long long N, double max_frequency,
                          int threads) {
    const long long W = starts_a.size(), total = y_a.size();
    if (M < 1 || n < 1 || n > N || !pysdrlib::fft::fits(N)) throw std::invalid_argument("mth_power_peaks: order, n or N");
    const std::int64_t *starts = starts_a.data();
    for (long long w = 0; w < W; w++)
        if (starts[w] < 0 || starts[w] + n > total) throw std::invalid_argument("mth_power_peaks: a window outside the signal");
    auto freq = empty<double>(static_cast<std::size_t>(W)), mags = empty<double>(static_cast<std::size_t>(W));
    auto sums = empty<cf64>(static_cast<std::size_t>(W));
    double *fo = freq.mutable_data(), *go = mags.mutable_data();
    cf64 *so = sums.mutable_data();
    const C *y = y_a.data();
    {
        py::gil_scoped_release nogil;
        const auto p = plan<double>(N);
        const long long kept = max_frequency >= 0 ? static_cast<long long>(std::floor(max_frequency*M*static_cast<double>(N))) : N;
        parallel_for(W, fft_threads(W, N, threads), [&](long long w) {
            double *work = scratch<double>(4*N);
            static thread_local std::vector<cf64> z, Z;
            static thread_local std::vector<double> mag;
            if (static_cast<long long>(z.size()) < N) { z.resize(N); Z.resize(N); mag.resize(N); }
            const C *x = y + starts[w];
            double total_mag = 0.0;
            for (long long i = 0; i < n; i++) {
                const double yr = x[i].real(), yi = x[i].imag();
                const double a = std::sqrt(yr*yr + yi*yi), inv = 1.0/std::max(a, 1e-30);
                double ur = yr*inv, ui = yi*inv, rr = 1.0, ri = 0.0, um = a*inv, rm = 1.0; // um: |u|
                for (int m = M; m; m >>= 1) {
                    if (m & 1) { const double t = rr*ur - ri*ui; ri = rr*ui + ri*ur; rr = t; rm *= um; }
                    const double t = ur*ur - ui*ui; ui = 2*ur*ui; ur = t; um *= um;
                }
                z[i] = cf64(rr, ri);
                total_mag += rm;
            }
            std::fill(z.begin() + n, z.begin() + N, cf64(0.0, 0.0));
            run(*p, z.data(), false, work, Z.data());
            long long k = 0;
            double best = -1.0;
            for (long long i = 0; i < N; i++) {
                const long long bin = i < (N + 1)/2 ? i : i - N; // (np.fft.fftfreq's order)
                const double v = std::llabs(bin) > kept ? 0.0 : std::sqrt(Z[i].real()*Z[i].real() + Z[i].imag()*Z[i].imag());
                mag[i] = v;
                if (v > best) { best = v; k = i; }
            }
            const double a = mag[(k + N - 1) % N], b = mag[k], c = mag[(k + 1) % N], den = a - 2*b + c;
            const double d = den == 0 ? 0.0 : 0.5*(a - c)/den;
            double at = (static_cast<double>(k) + d)/static_cast<double>(N) + 0.5;
            at -= std::floor(at);
            const double f = (at - 0.5)/M, rate = 2*3.14159265358979323846*M*f;
            const double sr = std::cos(rate), si = -std::sin(rate);
            double tr = 0.0, ti = 0.0;
            for (long long a0 = 0; a0 < n; a0 += 64) { // (a phasor, started exactly every 64 symbols)
                const double ph = rate*(static_cast<double>(a0) - 0.5*static_cast<double>(n));
                double wr = std::cos(ph), wi = -std::sin(ph);
                for (long long i = a0, end = std::min(n, a0 + 64); i < end; i++) {
                    tr += z[i].real()*wr - z[i].imag()*wi;
                    ti += z[i].real()*wi + z[i].imag()*wr;
                    const double t = wr*sr - wi*si;
                    wi = wr*si + wi*sr;
                    wr = t;
                }
            }
            fo[w] = f;
            so[w] = cf64(tr, ti);
            go[w] = total_mag;
        });
    }
    return py::make_tuple(freq, sums, mags);
}

} // namespace

void bind(py::module_ &m) {
    const char *pdoc = "mth_power_peaks(y complex64/128, starts int64, n, M, N, max_frequency (under 0: all), threads) -> "
                       "(frequencies, sums, magnitudes): the strongest line of unit(y)^M over each window y[start:start + n]";
    m.def("mth_power_peaks", &mth_power_peaks<cf32>, pdoc, py::arg("y").noconvert(), py::arg("starts"), py::arg("n"),
          py::arg("order"), py::arg("N"), py::arg("max_frequency") = -1.0, py::arg("threads") = 0);
    m.def("mth_power_peaks", &mth_power_peaks<cf64>, pdoc, py::arg("y"), py::arg("starts"), py::arg("n"),
          py::arg("order"), py::arg("N"), py::arg("max_frequency") = -1.0, py::arg("threads") = 0);
    m.def("fft_fits", &pysdrlib::fft::fits, "fft_fits(n): whether the kernel transforms n points", py::arg("n"));
    m.def("fft_hops", &fft_hops, "fft_hops(x complex64, n, hop, rows, threads) -> the transforms of x[r hop .. r hop + n)",
          py::arg("x"), py::arg("n"), py::arg("hop"), py::arg("rows"), py::arg("threads") = 0, py::arg("out") = py::none());
    m.def("ifft_bins", &ifft_bins,
          "ifft_bins(X (rows, n), bins int64 (m), mask float32 (m), first, ramp complex64 (keep), turn complex64 (rows), threads)"
          " -> (rows, keep): turn x ramp x ifft(X[:, bins] mask)[:, first:first + keep]",
          py::arg("X"), py::arg("bins"), py::arg("mask"), py::arg("first"), py::arg("ramp"), py::arg("turn"), py::arg("threads") = 0,
          py::arg("out") = py::none());
}

} // namespace rpps::fft
