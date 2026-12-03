// Block carrier estimation helpers (rpps/sync/phase/mpower.py). The windows are short, so what costs in numpy is the dozen
// array operations per window; here each window is one call, and the phase line is a rotating phasor (one exact start per
// 64 samples, a multiplication per sample between), not an exponential per sample.
#include "core/common.hpp"

#include <algorithm>
#include <cmath>

namespace rpps::carrier {

namespace {

constexpr long long RESTART = 64; // samples between exact phasor starts

// e^{-j (phi0 + rate i)}, i = 0 .. n-1, handed to f(i, wr, wi). Plain real arithmetic throughout: std::complex products and
// std::abs are far slower (NaN handling, hypot).
template <typename F>
static RPPS_FORCE_INLINE void line(double phi0, double rate, long long n, F f) {
    const double sr = std::cos(rate), si = -std::sin(rate);
    for (long long a = 0; a < n; a += RESTART) {
        const double ph = phi0 + rate*static_cast<double>(a);
        double wr = std::cos(ph), wi = -std::sin(ph);
        const long long end = std::min(n, a + RESTART);
        for (long long i = a; i < end; i++) {
            f(i, wr, wi);
            const double t = wr*sr - wi*si;
            wi = wr*si + wi*sr;
            wr = t;
        }
    }
}

// (sum_i z_i, sum_i |z_i|) of z_i = unit(y_i e^{-j(phi0 + rate i)})^M: what a window's carrier measurement is made of.
// unit(y) = y / max(|y|, 1e-30), so a zero stays zero; the power is by squaring
template <typename C>
py::tuple mth_power_sum(carray<C> y_a, double phi0, double rate, int M) {
    const long long n = y_a.size();
    const C *y = y_a.data();
    double sr = 0.0, si = 0.0, mag = 0.0;
    py::gil_scoped_release nogil;
    line(phi0, rate, n, [&](long long i, double wr, double wi) {
        const double yr = y[i].real()*wr - y[i].imag()*wi, yi = y[i].real()*wi + y[i].imag()*wr;
        const double a = std::sqrt(yr*yr + yi*yi), inv = 1.0/std::max(a, 1e-30);
        double ur = yr*inv, ui = yi*inv, rr = 1.0, ri = 0.0, um = a*inv, rm = 1.0; // um: |u|
        for (int m = M; m; m >>= 1) {
            if (m & 1) { const double t = rr*ur - ri*ui; ri = rr*ui + ri*ur; rr = t; rm *= um; }
            const double t = ur*ur - ui*ui; ui = 2*ur*ui; ur = t; um *= um;
        }
        sr += rr; si += ri; mag += rm;
    });
    py::gil_scoped_acquire gil;
    return py::make_tuple(cf64(sr, si), mag);
}

// y turned back by the phase line, as single precision
template <typename C>
py::array_t<cf32> rotate_line(carray<C> y_a, double phi0, double rate) {
    const long long n = y_a.size();
    py::array_t<cf32> out(static_cast<py::ssize_t>(n));
    cf32 *o = out.mutable_data();
    const C *y = y_a.data();
    py::gil_scoped_release nogil;
    line(phi0, rate, n, [&](long long i, double wr, double wi) {
        const double yr = y[i].real(), yi = y[i].imag();
        o[i] = cf32(static_cast<float>(yr*wr - yi*wi), static_cast<float>(yr*wi + yi*wr));
    });
    return out;
}

} // namespace

void bind(py::module_ &m) {
    // complex64 first and without conversion, so single precision input is read as it is (the sums are in double either way)
    const char *mdoc = "mth_power_sum(y complex64/128, phi0, rate, M) -> (sum z, sum |z|), z = unit(y e^{-j(phi0 + rate i)})^M";
    m.def("mth_power_sum", &mth_power_sum<cf32>, mdoc, py::arg("y").noconvert(), py::arg("phi0"), py::arg("rate"), py::arg("order"));
    m.def("mth_power_sum", &mth_power_sum<cf64>, mdoc, py::arg("y"), py::arg("phi0"), py::arg("rate"), py::arg("order"));
    const char *rdoc = "rotate_line(y complex64/128, phi0, rate) -> y e^{-j(phi0 + rate i)} (complex64)";
    m.def("rotate_line", &rotate_line<cf32>, rdoc, py::arg("y").noconvert(), py::arg("phi0"), py::arg("rate"));
    m.def("rotate_line", &rotate_line<cf64>, rdoc, py::arg("y"), py::arg("phi0"), py::arg("rate"));
}

} // namespace rpps::carrier
