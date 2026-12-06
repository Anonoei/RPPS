// A decimating FIR: the filter evaluated only at the output instants (rpps/profile/steps.py KnownTiming with a matched filter
// fused in). out[k] = sum_j h[j] x[idx[k] - j]: one dot product of the taps with the signal a symbol at a time, where filtering
// every sample and keeping every sps-th computes sps times as much. Outputs are independent: they run on several threads.
#include "core/common.hpp"
#include "core/parallel.hpp"
#include "simd/dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rpps::fir {

namespace {

py::array_t<cf32> fir_decimate(carray<cf32> x_a, carray<double> h_a, long long start, long long step, long long count, int threads) {
    const long long S = x_a.size(), nh = h_a.size();
    if (nh < 1 || step < 1 || count < 0) throw std::invalid_argument("fir_decimate: bad taps, step or count");
    // Output k is at x[start + k*step]; the filter reaches back nh-1 samples from it
    if (count > 0 && (start - (nh - 1) < 0 || start + (count - 1)*step >= S)) throw std::invalid_argument("fir_decimate: instants outside the signal");
    py::array_t<cf32> out(static_cast<py::ssize_t>(count));
    cf32 *o = out.mutable_data();
    const cf32 *x = x_a.data();
    const double *h = h_a.data();
    // About 128k multiply-adds a chunk: a long filter spreads a short block over more threads
    const long long CHUNK = std::max(64LL, std::min(2048LL, (1LL << 17)/nh));
    {
        py::gil_scoped_release nogil;
        parallel_chunks(count, CHUNK, threads, [&](long long a, long long end) {
            fir_run(x + start + a*step, h, nh, end - a, step, o + a, 1);
        });
    }
    return out;
}

// fir_decimate of x exp(j (phase0 + w i)), without a rotated copy of the whole block: a piece the cache holds is turned and
// filtered at a time (what ShiftFreq and FIRDecimate give)
py::array_t<cf32> shift_decimate(carray<cf32> x_a, carray<double> h_a, double phase0, double w, long long start, long long step,
                                 long long count, int threads) {
    const long long S = x_a.size(), nh = h_a.size();
    if (nh < 1 || step < 1 || count < 0) throw std::invalid_argument("shift_decimate: bad taps, step or count");
    if (count > 0 && (start - (nh - 1) < 0 || start + (count - 1)*step >= S))
        throw std::invalid_argument("shift_decimate: instants outside the signal");
    py::array_t<cf32> out(static_cast<py::ssize_t>(count));
    cf32 *o = out.mutable_data();
    const cf32 *x = x_a.data();
    const double *h = h_a.data();
    const long long SPAN = std::max(4096LL, 8*nh), CHUNK = std::max(1LL, SPAN/step);
    {
        py::gil_scoped_release nogil;
        parallel_chunks(count, CHUNK, threads, [&](long long a, long long end) {
            static thread_local std::vector<cf32> turned;
            const long long lo = start + a*step - (nh - 1), n = start + (end - 1)*step + 1 - lo;
            if (static_cast<long long>(turned.size()) < n) turned.resize(n);
            rotate_run(x + lo, n, std::fmod(phase0 + w*static_cast<double>(lo), 6.283185307179586), w, turned.data());
            fir_run(turned.data() + nh - 1, h, nh, end - a, step, o + a, 1);
        });
    }
    return out;
}

// Polyphase interpolation: out[k*R + p] = sum_j phases[p][j] x[start + k - j], every phase of an input sample in one pass
// (what zero stuffing by R and filtering gives, without the zeros)
py::array_t<cf32> fir_interpolate(carray<cf32> x_a, carray<double> ph_a, long long start, long long count, int threads) {
    check_shape(ph_a, {-1, -1}, "phases");
    const long long S = x_a.size(), R = ph_a.shape(0), L = ph_a.shape(1);
    if (R < 1 || L < 1 || count < 0) throw std::invalid_argument("fir_interpolate: bad phases or count");
    if (count > 0 && (start - (L - 1) < 0 || start + count - 1 >= S)) throw std::invalid_argument("fir_interpolate: outputs outside the signal");
    py::array_t<cf32> out(static_cast<py::ssize_t>(count*R));
    cf32 *o = out.mutable_data();
    const cf32 *x = x_a.data();
    const double *h = ph_a.data();
    const long long CHUNK = std::max(16LL, std::min(2048LL, (1LL << 17)/(L*R)));
    {
        py::gil_scoped_release nogil;
        parallel_chunks(count, CHUNK, threads, [&](long long a, long long end) {
            for (long long p = 0; p < R; p++) // a phase at a time
                fir_run(x + start + a, h + p*L, L, end - a, 1, o + a*R + p, R);
        });
    }
    return out;
}

} // namespace

void bind(py::module_ &m) {
    m.def("fir_decimate", &fir_decimate,
          "fir_decimate(x complex64, taps float64, start, step, count, threads) -> out[k] = sum_j taps[j] x[start + k*step - j] (complex64)",
          py::arg("x"), py::arg("taps"), py::arg("start"), py::arg("step"), py::arg("count"), py::arg("threads") = 0);
    m.def("shift_decimate", &shift_decimate,
          "shift_decimate(x complex64, taps float64, phase0, w, start, step, count, threads) -> fir_decimate of x exp(j (phase0 + w i))",
          py::arg("x"), py::arg("taps"), py::arg("phase0"), py::arg("w"), py::arg("start"), py::arg("step"), py::arg("count"),
          py::arg("threads") = 0);
    m.def("fir_interpolate", &fir_interpolate,
          "fir_interpolate(x complex64, phases float64 (R, L), start, count, threads) -> out[k*R + p] = sum_j phases[p, j] x[start + k - j] (complex64)",
          py::arg("x"), py::arg("phases"), py::arg("start"), py::arg("count"), py::arg("threads") = 0);
}

} // namespace rpps::fir
