// Frame sync (rpps/sync/frame.py): the preamble metric at every position, and for every candidate position the best
// correlation of the symbols after it with a set of known header words. One call over all candidates, on several threads,
// with no matrix product library underneath (a BLAS threads inside a call and spins between calls, which slows everything
// around it).
#include "core/common.hpp"
#include "core/parallel.hpp"
#include "simd/dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rpps::frame {

namespace {

// The preamble metric at every position: c[j] = sum_k y[j+k] conj(pre[k]) and m[j] = |c[j]| / sqrt(max(E[j], 1e-30) Ep), E the
// energy of the window y[j .. j+L). Direct, on several threads: a short preamble costs L multiplications a position.
py::tuple preamble_metric(carray<cf32> y_a, carray<cf32> pre_a, double ep, int threads) {
    const long long S = y_a.size(), L = pre_a.size(), nw = S - L + 1;
    if (L < 1) throw std::invalid_argument("preamble_metric: empty preamble");
    const long long n = std::max(nw, 0LL);
    py::array_t<cf32> c(static_cast<py::ssize_t>(n));
    py::array_t<double> m(static_cast<py::ssize_t>(n));
    cf32 *co = c.mutable_data();
    double *mo = m.mutable_data();
    const cf32 *y = y_a.data(), *pre = pre_a.data();
    const long long CHUNK = std::max(256LL, std::min(4096LL, (1LL << 17)/L)); // about 128k multiply-adds a chunk
    {
        py::gil_scoped_release nogil;
        parallel_chunks(n, CHUNK, threads, [&](long long a, long long end) {
            double e = 0.0; // the window energy (in double: it is slid along); started afresh every chunk so rounding does not build up
            for (long long k = 0; k < L; k++) e += std::norm(cf64(y[a + k]));
            correlate_run(y + a, pre, L, end - a, co + a); // sum_k y[j+k] * conj(pre[k])
            for (long long j = a; j < end; j++) {
                const double cr = co[j].real(), ci = co[j].imag();
                mo[j] = std::sqrt(cr*cr + ci*ci)/std::sqrt(std::max(e, 1e-30)*ep);
                if (j + 1 < end) e += std::norm(cf64(y[j + L])) - std::norm(cf64(y[j]));
                e = std::max(e, 0.0);
            }
        });
    }
    return py::make_tuple(c, m);
}

// The whole word stage: for every position j whose preamble metric m[j] passes `cand` (and whose continuation is all in y), the
// metric over the preamble and its best continuation, (|c| + best word) / sqrt(E (L + n)), E the energy of the L + n symbols;
// 0 elsewhere. y starts where c does.
py::array_t<double> header_word_metric(carray<cf64> y_a, carray<cf64> c_a, carray<double> m_a, long long L, carray<float> w_a, double cand, int threads) {
    check_shape(w_a, {-1, -1}, "words");
    const long long nw = m_a.size(), M = w_a.shape(0), n2 = w_a.shape(1), n = n2/2, S = y_a.size();
    if (c_a.size() != nw) throw std::invalid_argument("c and m: one per position");
    const cf64 *y = y_a.data(), *c = c_a.data();
    const double *m = m_a.data();
    const float *w = w_a.data();
    py::array_t<double> out(static_cast<py::ssize_t>(nw));
    double *o = out.mutable_data();
    constexpr long long CHUNK = 4096;
    {
        py::gil_scoped_release nogil;
        parallel_chunks(nw, CHUNK, threads, [&](long long a, long long end) {
            std::vector<float> t(static_cast<size_t>(n2));
            for (long long j = a; j < end; j++) {
                if (!(m[j] > cand) || j + L + n > S) { o[j] = 0.0; continue; }
                const double cm = std::sqrt(c[j].real()*c[j].real() + c[j].imag()*c[j].imag());
                const double inv = 1.0/std::max(cm, 1e-30);
                const double ur = c[j].real()*inv, ui = -c[j].imag()*inv; // conj(c/|c|): the phase taken off
                const cf64 *s = y + j + L;
                for (long long k = 0; k < n; k++) {
                    t[2*k] = static_cast<float>(s[k].real()*ur - s[k].imag()*ui);
                    t[2*k + 1] = static_cast<float>(s[k].real()*ui + s[k].imag()*ur);
                }
                const double best = hot().best_word(t.data(), w, M, n2);
                double e = 0.0;
                for (long long k = 0; k < L + n; k++) e += y[j + k].real()*y[j + k].real() + y[j + k].imag()*y[j + k].imag();
                o[j] = (cm + best)/std::sqrt(std::max(e, 1e-30)*static_cast<double>(L + n));
            }
        });
    }
    return out;
}

// Pulse position pairs (rpps/sync/time/preamble.py, _pair_path): the cheapest path of three states, a 0 bit, a 1 bit and
// silence from there to the end, over cost (K, 9) of every (before, this) pair of states, and end (3) after the last.
py::array_t<std::uint8_t> pair_path(carray<double> cost_a, carray<double> end_a) {
    check_shape(cost_a, {-1, 9}, "cost");
    check_shape(end_a, {3}, "end");
    const long long K = cost_a.shape(0);
    py::array_t<std::uint8_t> states(static_cast<py::ssize_t>(K));
    if (K == 0) return states;
    const double *c = cost_a.data(), *end = end_a.data();
    std::uint8_t *out = states.mutable_data();
    std::vector<std::uint8_t> back(static_cast<std::size_t>(3*K));
    double a = c[0], b = c[1], off = c[2]; // the first pair: from the word, whatever the state before
    for (long long k = 1; k < K; k++) {
        const double *g = c + 9*k;
        const bool i = b + g[3] < a + g[0], j = b + g[4] < a + g[1];
        double quiet = a + g[2];
        std::uint8_t q = 0;
        if (b + g[5] < quiet) { quiet = b + g[5]; q = 1; }
        if (off + g[8] < quiet) { quiet = off + g[8]; q = 2; }
        const double na = i ? b + g[3] : a + g[0], nb = j ? b + g[4] : a + g[1];
        a = na; b = nb; off = quiet;
        back[3*k] = i; back[3*k + 1] = j; back[3*k + 2] = q;
    }
    const double last[3] = {a + end[0], b + end[1], off + end[2]};
    std::uint8_t s = 0;
    if (last[1] < last[s]) s = 1;
    if (last[2] < last[s]) s = 2;
    for (long long k = K - 1; k >= 0; k--) {
        out[k] = s;
        s = back[3*k + s];
    }
    return states;
}

} // namespace

void bind(py::module_ &m) {
    m.def("pair_path", &pair_path, "pair_path(cost (K, 9), end (3)) -> states (K) uint8: pulse position pairs (0, 1, silent to the end)",
          py::arg("cost"), py::arg("end"));
    m.def("preamble_metric", &preamble_metric, "preamble_metric(y complex64, preamble complex64, energy, threads) -> (c, m): the correlation (complex64) and the normalised metric of every position",
          py::arg("y"), py::arg("preamble"), py::arg("energy"), py::arg("threads") = 0);
    m.def("header_word_metric", &header_word_metric,
          "header_word_metric(y complex128, c complex128, m, L, words (M, 2n) float32, candidate, threads) -> the metric over the preamble and its best word at every candidate, 0 elsewhere",
          py::arg("y"), py::arg("c"), py::arg("m"), py::arg("L"), py::arg("words"), py::arg("candidate"), py::arg("threads") = 0);
}

} // namespace rpps::frame
