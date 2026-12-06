// Block timing: the matrix matched filter (rpps/sync/time/mat.py) and Oerder & Meyr's sums (rpps.sync.time.OerderMeyr)
#include "core/common.hpp"
#include "core/math.hpp"
#include "core/parallel.hpp"
#include "simd/dispatch.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace rpps::timing {

namespace {

// ---------------------------------------------------------------- Matrix matched filter (rpps/sync/time/mat.py)
// y[i] = sum_l w[i, l] x[j0_i + l], j0_i = ceil(c_i - span sps), w[i, l] = rrc((j0_i - c_i + l)/sps) scaled to unit
// energy: matrix_mf and _rrc_rows fused, a row at a time (never the whole matrix). The sines and cosines come by angle
// addition from tables of the lags, as _rrc_rows does; the limits t = 0 and |t| = 1/(4 beta) take rrc_pulse's values.
// Double arithmetic (numpy's float64 weights times the samples). A row's weights are one branch-free loop (vectorised),
// then the few lags that can sit on a limit point are checked.
inline double rrc_limit(double t, double beta) {
    if (std::abs(t) < 1e-9)
        return 1.0 + beta*(4.0/PI - 1.0);
    return beta/std::sqrt(2.0)*((1.0 + 2.0/PI)*std::sin(PI/(4.0*beta)) + (1.0 - 2.0/PI)*std::cos(PI/(4.0*beta)));
}

template <typename T>
py::array_t<cf64> matrix_mf(carray<std::complex<T>> x_a, carray<double> cen_a, double sps, double beta, double span, int threads) {
    const long long n = x_a.size(), N = cen_a.size();
    const T *x = reinterpret_cast<const T *>(x_a.data());
    const double *c = cen_a.data();
    const double S = span*sps;
    const long long L = static_cast<long long>(std::ceil(2.0*S)) + 2;
    auto out = empty<cf64>(static_cast<std::size_t>(N));
    cf64 *o = out.mutable_data();
    std::atomic<bool> bad_index{false};
    {
        py::gil_scoped_release nogil;
        const double a = PI*(1.0 - beta)/sps, b = PI*(1.0 + beta)/sps, q = beta == 0.0 ? 0.0 : 1.0/(4.0*beta);
        std::vector<double> lag(L), ca(L), sa(L), cb(L), sb(L);
        for (long long l = 0; l < L; l++) {
            lag[l] = static_cast<double>(l);
            ca[l] = std::cos(a*l); sa[l] = std::sin(a*l);
            cb[l] = std::cos(b*l); sb[l] = std::sin(b*l);
        }
        const long long CHUNK = std::max(64LL, (1LL << 15)/L); // rows are independent: several threads for long blocks
        parallel_chunks(N, CHUNK, threads, [&](long long first, long long end) {
        std::vector<double> w(L);
        for (long long i = first; i < end; i++) {
            const double j0d = std::ceil(c[i] - S);
            const long long j0 = static_cast<long long>(j0d);
            if (j0 < 0 || j0 + L > n) {
                bad_index = true;
                break;
            }
            const double off = j0d - c[i];
            if (beta == 0.0) { // np.sinc
                for (long long l = 0; l < L; l++) {
                    const double t = (off + static_cast<double>(l))/sps;
                    w[l] = t == 0.0 ? 1.0 : std::sin(PI*t)/(PI*t);
                }
            } else {
                hot().mmf_row(off, sps, beta, lag.data(), ca.data(), sa.data(), cb.data(), sb.data(), std::sin(a*off), std::cos(a*off),
                        std::sin(b*off), std::cos(b*off), L, w.data());
                // Only the lags nearest t = 0 and t = +-1/(4 beta) can be within 1e-9 of them (lags are 1/sps apart)
                for (const double lc : {-off, q*sps - off, -q*sps - off}) {
                    const long long l = std::llround(lc);
                    if (l < 0 || l >= L)
                        continue;
                    const double t = (off + static_cast<double>(l))/sps;
                    if (std::abs(t) < 1e-9 || std::abs(std::abs(t) - q) < 1e-9)
                        w[l] = rrc_limit(t, beta);
                }
            }
            double e, re, im;
            mmf_dot(x + 2*j0, w.data(), L, &e, &re, &im);
            const double g = 1.0/std::sqrt(e);
            o[i] = cf64(re*g, im*g);
        }
        });
    }
    if (bad_index)
        throw py::index_error("matrix_mf: a symbol's support runs outside x");
    return out;
}

// Oerder & Meyr's sums over a window (rpps.sync.time.OerderMeyr._sums): p = |x|^2 e^{-j (phi0 + rate n)}, the sum over the
// first half, over the second, and the energy sum |x|^2, in double. The phasor steps by e^{-j rate} and starts again from an
// exact exponential every BLOCK items (as track.line_phasor does), so it agrees with the exponential to about 1e-13.
template <typename C>
py::tuple oerder_meyr_sums(carray<C> x_a, double phi0, double rate, long long half) {
    const long long n = x_a.size();
    const C *x = x_a.data();
    constexpr long long BLOCK = 1024;
    double fr = 0.0, fi = 0.0, sr = 0.0, si = 0.0, en = 0.0;
    {
        py::gil_scoped_release nogil;
        const double cr = std::cos(rate), ci = -std::sin(rate); // e^{-j rate}
        for (long long a = 0; a < n; a += BLOCK) {
            const long long z = std::min(n, a + BLOCK);
            double pr = std::cos(phi0 + rate*a), pi = -std::sin(phi0 + rate*a);
            for (long long k = a; k < z; k++) {
                const double xr = x[k].real(), xi = x[k].imag(), e = xr*xr + xi*xi;
                en += e;
                if (k < half) { fr += e*pr; fi += e*pi; } else { sr += e*pr; si += e*pi; }
                const double nr = pr*cr - pi*ci;
                pi = pr*ci + pi*cr;
                pr = nr;
            }
        }
    }
    return py::make_tuple(std::complex<double>(fr, fi), std::complex<double>(sr, si), en);
}

} // namespace

// rpps.sync.SpreadSync's correlations: at every lag of x, the strongest row's energy (the Python loop is _energies there).
// w: (rows, length), what each chip is multiplied by
py::array_t<float> spread_power(carray<cf32> x_a, carray<cf32> w_a) {
    if (w_a.ndim() != 2 || w_a.shape(0) < 1 || w_a.shape(1) < 1)
        throw std::invalid_argument("spread_power: w must be (rows, length)");
    const long long M = w_a.shape(0), N = w_a.shape(1), total = x_a.size(), n = std::max(0LL, total - N + 1);
    auto out = empty<float>(static_cast<std::size_t>(n));
    float *o = out.mutable_data();
    const cf32 *x = x_a.data(), *w = w_a.data();
    {
        py::gil_scoped_release nogil;
        std::vector<float> xr(total), xi(total), wr(M*N), wi(M*N);
        bool real = true;
        for (long long k = 0; k < total; k++) { xr[k] = x[k].real(); xi[k] = x[k].imag(); }
        for (long long k = 0; k < M*N; k++) { wr[k] = w[k].real(); wi[k] = w[k].imag(); real = real && wi[k] == 0.0f; }
        if (n)
            hot().despread_power(xr.data(), xi.data(), wr.data(), real ? nullptr : wi.data(), M, N, n, o);
    }
    return out;
}

void bind(py::module_ &m) {
    m.def("spread_power", &spread_power, "spread_power(x, w) -> max over the rows of |sum_j x[l+j] w[row, j]|^2 at every lag l", py::arg("x"), py::arg("w"));
    const char *om_doc = "oerder_meyr_sums(x, phi0, rate, half) -> (sum of |x|^2 e^-j(phi0 + rate n) over n < half, over the rest, sum |x|^2)";
    m.def("oerder_meyr_sums", &oerder_meyr_sums<cf32>, om_doc, py::arg("x").noconvert(), py::arg("phi0"), py::arg("rate"), py::arg("half"));
    m.def("oerder_meyr_sums", &oerder_meyr_sums<cf64>, om_doc, py::arg("x"), py::arg("phi0"), py::arg("rate"), py::arg("half"));
    const char *mmf_doc = "matrix_mf(x, centres, sps, beta, span, threads) -> y (complex128): rpps.sync.time.mat.matrix_mf";
    m.def("matrix_mf", &matrix_mf<float>, mmf_doc, py::arg("x").noconvert(), py::arg("centres"), py::arg("sps"), py::arg("beta"), py::arg("span"), py::arg("threads") = 0);
    m.def("matrix_mf", &matrix_mf<double>, mmf_doc, py::arg("x").noconvert(), py::arg("centres"), py::arg("sps"), py::arg("beta"), py::arg("span"), py::arg("threads") = 0);
}

} // namespace rpps::timing
