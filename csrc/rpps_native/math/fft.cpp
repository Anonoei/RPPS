// FFTs of rows, single or double precision (rpps.math.fft): pysdrlib's kernel (pysdrlib/fft/fft.hpp, built twice: simd/fft_generic.cpp and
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

template <class T> std::shared_ptr<const pysdrlib::fft::RealPlan<T>> real_plan(long long n) {
    static std::mutex lock;
    static std::map<long long, std::shared_ptr<const pysdrlib::fft::RealPlan<T>>> made;
    std::lock_guard<std::mutex> g(lock);
    auto &p = made[n];
    if (!p) p = std::make_shared<const pysdrlib::fft::RealPlan<T>>(n);
    return p;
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

template <class T>
py::array_t<std::complex<T>> fft_rows(carray<std::complex<T>> x_a, bool inverse, int threads, py::object out_o) {
    if (x_a.ndim() != 2) throw std::invalid_argument("fft_rows: x of (rows, n)");
    const long long rows = x_a.shape(0), n = x_a.shape(1);
    if (!pysdrlib::fft::fits(n)) throw std::invalid_argument("fft_rows: n 8 times a number of no prime factors but 2, 3 and 5");
    auto out = into<T>(out_o, rows, n);
    std::complex<T> *o = out.mutable_data();
    const std::complex<T> *x = x_a.data();
    {
        py::gil_scoped_release nogil;
        const auto p = plan<T>(n);
        // (rows enough for about 64k points a thread's turn: a thread costs more than a short row)
        parallel_chunks(rows, std::max(1LL, (1LL << 16)/n), fft_threads(rows, n, threads), [&](long long a, long long b) {
            T *work = scratch<T>(4*n);
            for (long long r = a; r < b; r++)
                run(*p, x + r*n, inverse, work, o + r*n);
        });
    }
    return out;
}

// The transforms of the rows of real x (rows, n): (rows, n/2 + 1) bins from 0 Hz to half the sample rate, as numpy's rfft
template <class T>
py::array_t<std::complex<T>> rfft_rows(carray<T> x_a, int threads, py::object out_o) {
    if (x_a.ndim() != 2) throw std::invalid_argument("rfft_rows: x of (rows, n)");
    const long long rows = x_a.shape(0), n = x_a.shape(1);
    if (!pysdrlib::fft::fits_real(n)) throw std::invalid_argument("rfft_rows: n 16 times a number of no prime factors but 2, 3 and 5");
    auto out = into<T>(out_o, rows, n/2 + 1);
    std::complex<T> *o = out.mutable_data();
    const T *x = x_a.data();
    {
        py::gil_scoped_release nogil;
        const auto p = real_plan<T>(n);
        parallel_chunks(rows, std::max(1LL, (1LL << 16)/n), fft_threads(rows, n, threads), [&](long long a, long long b) {
            T *work = scratch<T>(3*n);
            for (long long r = a; r < b; r++)
                pysdrlib::fft::transform_real(kernels(), *p, x + r*n, T(1), work, flat(o + r*(n/2 + 1)));
        });
    }
    return out;
}

// fft_rows of the hops of x: row r is x[r hop .. r hop + n), read where it lies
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

} // namespace

void bind(py::module_ &m) {
    m.def("fft_fits", &pysdrlib::fft::fits, "fft_fits(n): whether the kernel transforms n points", py::arg("n"));
    m.def("fft_rows", &fft_rows<float>, "fft_rows(x complex64 (rows, n = 8 x 2^a 3^b 5^c), inverse, threads, out) -> each row's transform (inverse: scaled 1/n),"
          " in `out` (rows, n; not x) when given",
          py::arg("x"), py::arg("inverse") = false, py::arg("threads") = 0, py::arg("out") = py::none());
    m.def("fft_rows_d", &fft_rows<double>, "fft_rows in double precision (complex128)", py::arg("x"), py::arg("inverse") = false,
          py::arg("threads") = 0, py::arg("out") = py::none());
    m.def("rfft_rows", &rfft_rows<float>, "rfft_rows(x float32 (rows, n = 16 x 2^a 3^b 5^c), threads, out) -> (rows, n/2 + 1) complex64 bins, as numpy's rfft",
          py::arg("x"), py::arg("threads") = 0, py::arg("out") = py::none());
    m.def("rfft_rows_d", &rfft_rows<double>, "rfft_rows in double precision (float64, complex128)", py::arg("x"), py::arg("threads") = 0,
          py::arg("out") = py::none());
    m.def("rfft_fits", &pysdrlib::fft::fits_real, "rfft_fits(n): whether the kernel transforms n real points", py::arg("n"));
    m.def("fft_hops", &fft_hops, "fft_hops(x complex64, n, hop, rows, threads) -> fft_rows of x[r hop .. r hop + n)",
          py::arg("x"), py::arg("n"), py::arg("hop"), py::arg("rows"), py::arg("threads") = 0, py::arg("out") = py::none());
    m.def("ifft_bins", &ifft_bins,
          "ifft_bins(X (rows, n), bins int64 (m), mask float32 (m), first, ramp complex64 (keep), turn complex64 (rows), threads)"
          " -> (rows, keep): turn x ramp x ifft(X[:, bins] mask)[:, first:first + keep]",
          py::arg("X"), py::arg("bins"), py::arg("mask"), py::arg("first"), py::arg("ramp"), py::arg("turn"), py::arg("threads") = 0,
          py::arg("out") = py::none());
}

} // namespace rpps::fft
