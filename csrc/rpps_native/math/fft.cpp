// FFTs of rows, single or double precision (rpps.math.fft): each row in eight SIMD lanes (simd/loops.inl fft_lanes), rows on several
// threads
#include "core/common.hpp"
#include "core/parallel.hpp"
#include "simd/dispatch.hpp"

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

// The twiddles of a length, made once
template <class T> struct Plan {
    std::vector<T> tw, join;
    explicit Plan(long long n) {
        const long long M = n/8;
        const double turn = -6.283185307179586;
        for (long long m = M; m > 8; m /= 4)
            for (long long p = 0; p < m/4; p++)
                for (int k = 1; k <= 3; k++) {
                    const double a = turn*static_cast<double>(k*p)/static_cast<double>(m);
                    tw.push_back(static_cast<T>(std::cos(a)));
                    tw.push_back(static_cast<T>(std::sin(a)));
                }
        join.resize(14*M);
        T *j = join.data();
        for (long long k = 0; k < M; k += 8)
            for (long long l = 1; l < 8; l++, j += 16)
                for (int v = 0; v < 8; v++) {
                    const double a = turn*static_cast<double>(l*(k + v))/static_cast<double>(n);
                    j[v] = static_cast<T>(std::cos(a));
                    j[8 + v] = static_cast<T>(std::sin(a));
                }
    }
};

// This thread's scratch of at least `size` numbers, from a cache line's start
template <class T> T *scratch(long long size) {
    static thread_local std::vector<T> work;
    if (static_cast<long long>(work.size()) < size + 16) work.resize(size + 16);
    const auto at = reinterpret_cast<std::uintptr_t>(work.data());
    return work.data() + ((64 - at % 64) % 64)/sizeof(T);
}

template <class T> std::shared_ptr<const Plan<T>> plan(long long n) {
    static std::mutex lock;
    static std::map<long long, std::shared_ptr<const Plan<T>>> made; // (a dozen lengths at most: powers of two)
    std::lock_guard<std::mutex> g(lock);
    auto &p = made[n];
    if (!p) p = std::make_shared<const Plan<T>>(n);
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
    if (n < 64 || (n & (n - 1))) throw std::invalid_argument("fft_rows: n a power of two, 64 or more");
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
                fft_lanes(x + r*n, n, p->tw.data(), p->join.data(), inverse, work, o + r*n);
        });
    }
    return out;
}

// fft_rows of the hops of x: row r is x[r hop .. r hop + n), read where it lies
py::array_t<cf32> fft_hops(carray<cf32> x_a, long long n, long long hop, long long rows, int threads, py::object out_o) {
    if (n < 64 || (n & (n - 1))) throw std::invalid_argument("fft_hops: n a power of two, 64 or more");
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
                fft_lanes(x + r*hop, n, p->tw.data(), p->join.data(), false, work, o + r*n);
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
    if (m < 64 || (m & (m - 1)) || mask_a.size() != m || turn_a.size() != rows || first < 0 || first + keep > m)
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
                fft_lanes(in.data(), m, p->tw.data(), p->join.data(), true, work, y.data());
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
    m.def("fft_rows", &fft_rows<float>, "fft_rows(x complex64 (rows, n = 2^k >= 64), inverse, threads, out) -> each row's transform (inverse: scaled 1/n),"
          " in `out` (rows, n; not x) when given",
          py::arg("x"), py::arg("inverse") = false, py::arg("threads") = 0, py::arg("out") = py::none());
    m.def("fft_rows_d", &fft_rows<double>, "fft_rows in double precision (complex128)", py::arg("x"), py::arg("inverse") = false,
          py::arg("threads") = 0, py::arg("out") = py::none());
    m.def("fft_hops", &fft_hops, "fft_hops(x complex64, n, hop, rows, threads) -> fft_rows of x[r hop .. r hop + n)",
          py::arg("x"), py::arg("n"), py::arg("hop"), py::arg("rows"), py::arg("threads") = 0, py::arg("out") = py::none());
    m.def("ifft_bins", &ifft_bins,
          "ifft_bins(X (rows, n), bins int64 (m), mask float32 (m), first, ramp complex64 (keep), turn complex64 (rows), threads)"
          " -> (rows, keep): turn x ramp x ifft(X[:, bins] mask)[:, first:first + keep]",
          py::arg("X"), py::arg("bins"), py::arg("mask"), py::arg("first"), py::arg("ramp"), py::arg("turn"), py::arg("threads") = 0,
          py::arg("out") = py::none());
}

} // namespace rpps::fft
