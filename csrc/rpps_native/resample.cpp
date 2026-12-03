// Fractional polyphase resampling (rpps/signal/sample/fractional.py): a table of interpolation kernels, one per fraction of a sample,
// read at positions pos0 + k*step; and the frequency shift that goes in front of it.
//
// polyphase_read: out[k] = sum_j table[ph(k)][j] * buf[i0(k) - half + 1 + j], i0 = floor(pos0 + k*step), ph = the nearest row to
// the fraction. Outputs are independent, so they run on several threads. rotate_into: out[i] = x[i] exp(j (phase0 + w i)), the
// chunks of a block on several threads, each starting from an exact phase.
#include "common.hpp"
#include "hot.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

namespace rpps {

namespace {

// Dispatch on the CPU's features, not its model: `arch=x86-64-v3` (AVX2 + FMA + BMI) is chosen on any CPU that has them. `arch=haswell` and the other
// named CPUs are matched by model, and on an AMD CPU the resolver falls through to the SSE2 clone (measured: 2.5x slower on a Zen 5)
template <typename E>
py::array_t<E> polyphase_read(py::array_t<E, py::array::c_style> buf_a, carray<float> table_a, double pos0, double step, long long nout, int threads) {
    if (table_a.ndim() != 2 || table_a.shape(0) < 2 || table_a.shape(1) < 2 || table_a.shape(1) % 2)
        throw std::invalid_argument("polyphase_read: table must be (phases + 1, taps), taps even");
    if (nout < 0 || !(step > 0) || pos0 < 0)
        throw std::invalid_argument("polyphase_read: bad position, step or count");
    const int taps = static_cast<int>(table_a.shape(1)), nph = static_cast<int>(table_a.shape(0)) - 1, half = taps/2;
    const long long S = buf_a.size();
    // The first output reads from i0 - half + 1 >= 0 and the last up to i0 + half <= S - 1
    if (nout > 0 && (static_cast<long long>(pos0) - half + 1 < 0 || static_cast<long long>(pos0 + static_cast<double>(nout - 1)*step) + half > S - 1))
        throw std::invalid_argument("polyphase_read: the kernels reach outside the buffer");
    py::array_t<E> out(static_cast<py::ssize_t>(nout));
    const float *buf = reinterpret_cast<const float *>(buf_a.data());
    std::vector<float> doubled; // the complex read wants each tap twice (see read_complex)
    const float *tab = table_a.data();
    if constexpr (std::is_same_v<E, cf32>) {
        doubled.resize(2*static_cast<std::size_t>(table_a.size()));
        for (py::ssize_t i = 0; i < table_a.size(); i++) doubled[2*i] = doubled[2*i + 1] = tab[i];
        tab = doubled.data();
    }
    float *o = reinterpret_cast<float *>(out.mutable_data());
    constexpr long long CHUNK = 4096;
    {
        py::gil_scoped_release nogil;
        parallel_for((nout + CHUNK - 1)/CHUNK, threads, [&](long long blk) {
            if constexpr (std::is_same_v<E, cf32>) read_complex(buf, tab, taps, nph, pos0, step, blk*CHUNK, std::min(nout, (blk + 1)*CHUNK), o);
            else read_real(buf, tab, taps, nph, pos0, step, blk*CHUNK, std::min(nout, (blk + 1)*CHUNK), o);
        });
    }
    return out;
}

double rotate_into(carray<cf32> x_a, py::array_t<cf32, py::array::c_style> out_a, double phase0, double w, int threads) {
    const long long n = x_a.size();
    if (out_a.size() != n || !out_a.writeable())
        throw std::invalid_argument("rotate_into: out must be a writeable array as long as x");
    const cf32 *x = x_a.data();
    cf32 *o = out_a.mutable_data();
    constexpr long long CHUNK = 8192;
    constexpr double TWO_PI = 6.283185307179586;
    {
        py::gil_scoped_release nogil;
        parallel_for((n + CHUNK - 1)/CHUNK, threads, [&](long long blk) {
            const long long a = blk*CHUNK, b = std::min(n, a + CHUNK);
            const double ph = std::fmod(phase0 + w*static_cast<double>(a), TWO_PI); // the chunk's own start: no drift between chunks
            double pr = std::cos(ph), pi = std::sin(ph);
            const double rr = std::cos(w), ri = std::sin(w);
            for (long long i = a; i < b; i++) {
                const float xr = x[i].real(), xi = x[i].imag();
                o[i] = cf32(static_cast<float>(xr*pr - xi*pi), static_cast<float>(xr*pi + xi*pr));
                const double nr = pr*rr - pi*ri, ni = pr*ri + pi*rr;
                pr = nr; pi = ni;
            }
        });
    }
    double end = std::fmod(phase0 + w*static_cast<double>(n), TWO_PI);
    return end < 0 ? end + TWO_PI : end; // as Python's %, in [0, 2 pi)
}

// x at fractional positions t by a table of fractional delay filters: row k of `table` (phases + 1, taps) delays by k/phases,
// rows blended linearly; out[k] = sum_j h[j] x[floor(t) + n0 + j]. The per-symbol interpolation of the timing stages
py::array_t<cf32> fractional_read(carray<cf32> x_a, carray<double> t_a, carray<double> tab_a, long long n0, int threads) {
    check_shape(tab_a, {-1, -1}, "table");
    const long long S = x_a.size(), K = t_a.size(), P = tab_a.shape(0) - 1, N = tab_a.shape(1);
    if (P < 1) throw std::invalid_argument("fractional_read: the table needs two rows at least");
    const cf32 *x = x_a.data();
    const double *t = t_a.data(), *tab = tab_a.data();
    for (long long k = 0; k < K; k++) {
        const long long i = static_cast<long long>(std::floor(t[k]));
        if (!(t[k] == t[k]) || i + n0 < 0 || i + n0 + N > S) throw std::invalid_argument("fractional_read: a position outside the signal");
    }
    py::array_t<cf32> out(static_cast<py::ssize_t>(K));
    cf32 *o = out.mutable_data();
    constexpr long long CHUNK = 4096;
    {
        py::gil_scoped_release nogil;
        parallel_for((K + CHUNK - 1)/CHUNK, threads, [&](long long blk) {
            const long long end = std::min(K, (blk + 1)*CHUNK);
            for (long long k = blk*CHUNK; k < end; k++) {
                const double fl = std::floor(t[k]), p = (t[k] - fl)*static_cast<double>(P);
                long long r = static_cast<long long>(p);
                if (r > P - 1) r = P - 1;
                const double a = p - static_cast<double>(r);
                const double *h0 = tab + r*N, *h1 = h0 + N;
                const cf32 *xp = x + static_cast<long long>(fl) + n0;
                double sr = 0.0, si = 0.0;
                for (long long j = 0; j < N; j++) {
                    const double h = (1.0 - a)*h0[j] + a*h1[j];
                    sr += h*xp[j].real();
                    si += h*xp[j].imag();
                }
                o[k] = cf32(static_cast<float>(sr), static_cast<float>(si));
            }
        });
    }
    return out;
}

// x at fractional positions t by cubic Lagrange through x[i-1 .. i+2], i = floor(t) (rpps.math.interp.fractional, taps 4),
// in double; every position must have its four samples inside x
template <typename C>
py::array_t<std::complex<double>> cubic_read(carray<C> x_a, carray<double> t_a, int threads) {
    const long long S = x_a.size(), K = t_a.size();
    const C *x = x_a.data();
    const double *t = t_a.data();
    for (long long k = 0; k < K; k++) {
        const long long i = static_cast<long long>(std::floor(t[k]));
        if (!(t[k] == t[k]) || i - 1 < 0 || i + 2 >= S) throw std::invalid_argument("cubic_read: a position outside the signal");
    }
    py::array_t<std::complex<double>> out(static_cast<py::ssize_t>(K));
    std::complex<double> *o = out.mutable_data();
    constexpr long long CHUNK = 8192;
    {
        py::gil_scoped_release nogil;
        parallel_for((K + CHUNK - 1)/CHUNK, threads, [&](long long blk) {
            const long long end = std::min(K, (blk + 1)*CHUNK);
            for (long long k = blk*CHUNK; k < end; k++) {
                const double fl = std::floor(t[k]), u = t[k] - fl;
                const long long i = static_cast<long long>(fl);
                const double c0 = -u*(u - 1)*(u - 2)/6, c1 = (u + 1)*(u - 1)*(u - 2)/2, c2 = -(u + 1)*u*(u - 2)/2,
                             c3 = (u + 1)*u*(u - 1)/6;
                const C &a = x[i - 1], &b = x[i], &c = x[i + 1], &d = x[i + 2];
                o[k] = std::complex<double>(c0*a.real() + c1*b.real() + c2*c.real() + c3*d.real(),
                                            c0*a.imag() + c1*b.imag() + c2*c.imag() + c3*d.imag());
            }
        });
    }
    return out;
}

} // namespace

void register_resample(py::module_ &m) {
    const char *doc = "polyphase_read(buf, table float32 (phases + 1, taps), pos0, step, count, threads) -> out[k] = sum_j table[nearest phase][j] buf[floor(pos0 + k step) - taps/2 + 1 + j]";
    m.def("polyphase_read", &polyphase_read<float>, doc, py::arg("buf").noconvert(), py::arg("table"), py::arg("pos0"), py::arg("step"), py::arg("count"), py::arg("threads") = 0);
    m.def("polyphase_read", &polyphase_read<cf32>, doc, py::arg("buf").noconvert(), py::arg("table"), py::arg("pos0"), py::arg("step"), py::arg("count"), py::arg("threads") = 0);
    const char *cubic_doc = "cubic_read(x complex, t float64, threads) -> x at t (complex128), cubic Lagrange through x[i-1 .. i+2]";
    m.def("cubic_read", &cubic_read<cf32>, cubic_doc, py::arg("x").noconvert(), py::arg("t"), py::arg("threads") = 0);
    m.def("cubic_read", &cubic_read<cf64>, cubic_doc, py::arg("x"), py::arg("t"), py::arg("threads") = 0);
    m.def("fractional_read", &fractional_read, "fractional_read(x complex64, t float64, table (phases + 1, taps), n0, threads) -> x at t (complex64)",
          py::arg("x").noconvert(), py::arg("t"), py::arg("table"), py::arg("n0"), py::arg("threads") = 0);
    m.def("rotate_into", &rotate_into, "rotate_into(x complex64, out complex64, phase0, w, threads) -> phase after len(x): out = x exp(j (phase0 + w i))",
          py::arg("x"), py::arg("out").noconvert(), py::arg("phase0"), py::arg("w"), py::arg("threads") = 0);
}

} // namespace rpps
