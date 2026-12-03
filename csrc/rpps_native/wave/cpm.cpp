// The loops of the coherent CPM receiver (rpps/wave/cpm/trellis.py, whose numpy is the reference): the correlator bank,
// the branch metrics of a trellis's labels, and the correlation with what was sent, averaged over the labels' posteriors.
// The trellis itself is decoded by `siso` (code/siso.cpp). Complex products are written on real and imaginary parts: the
// library's operator* checks for infinities.
#include "core/common.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace rpps::cpm_rx {

namespace {

// x (T, n): the samples of each symbol; waves (W, n); derot (T): each symbol's rotation. (T, W): derot[t] sum_i x conj(w)
py::array_t<cf64> cpm_correlate(carray<cf64> x, carray<cf64> waves, carray<cf64> derot) {
    check_shape(x, {-1, -1}, "x");
    const long long T = x.shape(0), n = x.shape(1);
    check_shape(waves, {-1, n}, "waves");
    check_shape(derot, {T}, "derot");
    const long long W = waves.shape(0);
    py::array_t<cf64> out({T, W});
    const cf64 *xs = x.data(), *ws = waves.data(), *ds = derot.data();
    cf64 *o = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        for (long long t = 0; t < T; t++) {
            const double *s = reinterpret_cast<const double *>(xs + t*n);
            const double dr = ds[t].real(), di = ds[t].imag();
            for (long long w = 0; w < W; w++) {
                const double *r = reinterpret_cast<const double *>(ws + w*n);
                double re = 0.0, im = 0.0;
                for (long long i = 0; i < n; i++) {
                    re += s[2*i]*r[2*i] + s[2*i + 1]*r[2*i + 1];
                    im += s[2*i + 1]*r[2*i] - s[2*i]*r[2*i + 1];
                }
                o[t*W + w] = cf64(re*dr - im*di, re*di + im*dr);
            }
        }
    }
    return out;
}

void check_labels(const carray<int32_t> &wave_of, const carray<cf64> &turn, long long W) {
    check_shape(wave_of, {-1}, "wave_of");
    check_shape(turn, {wave_of.shape(0)}, "turn");
    for (py::ssize_t l = 0; l < wave_of.size(); l++)
        if (wave_of.data()[l] < 0 || wave_of.data()[l] >= W) throw std::invalid_argument("wave_of out of range");
}

// (T, C): gain Re(corr[t, wave_of[l]] conj(turn[l]))
py::array_t<double> cpm_metrics(carray<cf64> corr, carray<int32_t> wave_of, carray<cf64> turn, double gain) {
    check_shape(corr, {-1, -1}, "corr");
    const long long T = corr.shape(0), W = corr.shape(1);
    check_labels(wave_of, turn, W);
    const long long C = wave_of.shape(0);
    py::array_t<double> out({T, C});
    const cf64 *c = corr.data(), *u = turn.data();
    const int32_t *w = wave_of.data();
    double *o = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        for (long long t = 0; t < T; t++)
            for (long long l = 0; l < C; l++) {
                const cf64 v = c[t*W + w[l]];
                o[t*C + l] = gain*(v.real()*u[l].real() + v.imag()*u[l].imag());
            }
    }
    return out;
}

// (T,): sum_l p(l) conj(turn[l]) corr[t, wave_of[l]] / sum_l p(l), with p = exp(logp[t, l])
py::array_t<cf64> cpm_reference(carray<cf64> corr, carray<int32_t> wave_of, carray<cf64> turn, carray<double> logp) {
    check_shape(corr, {-1, -1}, "corr");
    const long long T = corr.shape(0), W = corr.shape(1);
    check_labels(wave_of, turn, W);
    const long long C = wave_of.shape(0);
    check_shape(logp, {T, C}, "logp");
    py::array_t<cf64> out(static_cast<py::ssize_t>(T));
    const cf64 *c = corr.data(), *u = turn.data();
    const int32_t *w = wave_of.data();
    const double *lp = logp.data();
    cf64 *o = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        for (long long t = 0; t < T; t++) {
            double re = 0.0, im = 0.0, sum = 0.0;
            for (long long l = 0; l < C; l++) {
                const double m = lp[t*C + l];
                if (m < -40.0) continue; // (a label's posterior is at most e^-40 of the likeliest, which is 1)
                const double p = std::exp(m);
                const cf64 v = c[t*W + w[l]];
                re += p*(v.real()*u[l].real() + v.imag()*u[l].imag());
                im += p*(v.imag()*u[l].real() - v.real()*u[l].imag());
                sum += p;
            }
            o[t] = sum > 0.0 ? cf64(re/sum, im/sum) : cf64(0.0, 0.0);
        }
    }
    return out;
}

} // namespace

void bind(py::module_ &m) {
    m.def("cpm_correlate", &cpm_correlate, "cpm_correlate(x (T, n), waves (W, n), derot (T)) -> (T, W)",
          py::arg("x"), py::arg("waves"), py::arg("derot"));
    m.def("cpm_metrics", &cpm_metrics, "cpm_metrics(corr (T, W), wave_of (C), turn (C), gain) -> (T, C)",
          py::arg("corr"), py::arg("wave_of"), py::arg("turn"), py::arg("gain"));
    m.def("cpm_reference", &cpm_reference, "cpm_reference(corr (T, W), wave_of (C), turn (C), logp (T, C)) -> (T)",
          py::arg("corr"), py::arg("wave_of"), py::arg("turn"), py::arg("logp"));
}

} // namespace rpps::cpm_rx
