// The polyphase filter bank's two sums (rpps/signal/pfbank.py), both a weighted sum of rows a fixed stride apart
// (simd/loops.inl lane_sum): the analysis folds a frame's window into one transform's length, a synthesis adds the half
// blocks its last frames each give. Rows are independent: they run on several threads.
#include "core/common.hpp"
#include "core/parallel.hpp"
#include "simd/dispatch.hpp"

#include <algorithm>
#include <vector>

namespace rpps::pfb {

namespace {

// Each tap twice, so that a complex row is a plain multiply of floats
std::vector<float> doubled(const float *h, long long n) {
    std::vector<float> d(2*n);
    for (long long i = 0; i < n; i++) d[2*i] = d[2*i + 1] = h[i];
    return d;
}

py::array_t<cf32> pfb_fold(carray<cf32> x_a, carray<float> h_a, long long M, long long hop, long long rows, int threads) {
    const long long S = x_a.size(), L = h_a.size();
    if (M < 1 || hop < 1 || rows < 0 || L < M || L % M) throw std::invalid_argument("pfb_fold: bad length, hop or taps");
    if (rows && (rows - 1)*hop + L > S) throw std::invalid_argument("pfb_fold: windows outside the signal");
    py::array_t<cf32> out({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(M)});
    float *o = reinterpret_cast<float *>(out.mutable_data());
    const float *x = reinterpret_cast<const float *>(x_a.data());
    const std::vector<float> h = doubled(h_a.data(), L);
    {
        py::gil_scoped_release nogil;
        parallel_chunks(rows, std::max(1LL, (1LL << 15)/L), threads, [&](long long a, long long b) {
            for (long long r = a; r < b; r++) lane_sum(x + 2*r*hop, 2*M, h.data(), 2*M, L/M, o + 2*r*M);
        });
    }
    return out;
}

py::array_t<cf32> pfb_overlap(carray<cf32> v_a, carray<float> h_a, long long first, long long blocks, int threads) {
    if (v_a.ndim() != 2) throw std::invalid_argument("pfb_overlap: v of (frames, size)");
    const long long rows = v_a.shape(0), N = v_a.shape(1), H = N/2, L = h_a.size();
    if (H < 1 || N % 2 || L < H || L % H) throw std::invalid_argument("pfb_overlap: bad size or taps");
    const long long Q = L/H;
    if (blocks < 0 || (blocks && blocks + Q - 1 > rows)) throw std::invalid_argument("pfb_overlap: frames too few");
    py::array_t<cf32> out({static_cast<py::ssize_t>(blocks), static_cast<py::ssize_t>(H)});
    float *o = reinterpret_cast<float *>(out.mutable_data());
    const float *v = reinterpret_cast<const float *>(v_a.data());
    const std::vector<float> h = doubled(h_a.data(), L);
    {
        py::gil_scoped_release nogil;
        parallel_chunks(blocks, std::max(1LL, (1LL << 15)/L), threads, [&](long long a, long long b) {
            for (long long m = a; m < b; m++) { // frame b + Q - 1 first, going back
                const long long half = (first + m) & 1;
                lane_sum(v + 2*((m + Q - 1)*N + half*H), -2*N, h.data(), 2*H, Q, o + 2*m*H);
            }
        });
    }
    return out;
}

} // namespace

void bind(py::module_ &m) {
    m.def("pfb_fold", &pfb_fold,
          "pfb_fold(x complex64, taps float32 (a multiple of M), M, hop, rows, threads) -> (rows, M): sum_p taps[p M + m] x[r hop + p M + m]",
          py::arg("x"), py::arg("taps"), py::arg("M"), py::arg("hop"), py::arg("rows"), py::arg("threads") = 0);
    m.def("pfb_overlap", &pfb_overlap,
          "pfb_overlap(v complex64 (frames, N), taps float32 (Q N/2), first, blocks, threads) -> (blocks, N/2): block b is"
          " sum_q taps[q N/2 + s] v[b + Q - 1 - q][half + s], half N/2 where first + b is odd",
          py::arg("v"), py::arg("taps"), py::arg("first"), py::arg("blocks"), py::arg("threads") = 0);
}

} // namespace rpps::pfb
