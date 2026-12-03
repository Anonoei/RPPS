// Polar successive-cancellation list decoding (rpps/code/types/polar.py scl, the reference): every frame of a batch on
// several threads. The same tree as the reference, in natural order (no bit reversal): a node of m LLRs gives its left
// child box(a, c) (exact box-plus) and its right child c + (1 - 2v) a, and returns
// (v ^ w, w). A path's metric is the penalty sum log(1 + e^(-(1 - 2u) L)); at an information bit the 2P candidates
// (all paths with 0, then all with 1) are ranked by metric, stable, and the best `size` kept, as numpy's stable argsort
// keeps them. A node of frozen bits alone, or with one information bit at its end, is decided without its subtree
// (Decoder::whole). A path is one buffer per tree depth (LLRs, and the bits of the left child a node keeps), copied when the
// survivors are chosen: N is at most a few thousand and the list a few paths, so copying is cheaper than sharing.
#include "core/common.hpp"
#include "core/parallel.hpp"
#include "core/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace rpps::polar {

namespace {

// log(1 + e^-x) for x >= 0: cubic Hermite from values and slopes every 1/RES (error under 1e-13), 0 past TOP (e^-40)
constexpr double TOP = 40.0, RES = 256.0;
struct Softplus {
    std::vector<double> v, d; // the value, and the slope times the spacing
    Softplus() : v(static_cast<size_t>(TOP*RES) + 2), d(v.size()) {
        for (size_t i = 0; i < v.size(); i++) {
            const double x = i/RES;
            v[i] = std::log1p(std::exp(-x));
            d[i] = -1.0/(1.0 + std::exp(x))/RES;
        }
    }
    double operator()(double x) const {
        if (!(x < TOP)) return 0.0;
        const double u = x*RES;
        const size_t i = static_cast<size_t>(u);
        const double f = u - static_cast<double>(i), step = v[i + 1] - v[i];
        return v[i] + f*(d[i] + f*(3*step - 2*d[i] - d[i + 1] + f*(d[i] + d[i + 1] - 2*step)));
    }
};

const Softplus &softplus() {
    static const Softplus t;
    return t;
}

// The reference's exact box-plus, 2 atanh(tanh(a/2) tanh(b/2)), as its equal
// sign(a b) min(|a|, |b|) + log(1 + e^-|a+b|) - log(1 + e^-|a-b|): no transcendental calls, and no clipping of strong LLRs
// (only an infinite one is made finite)
inline double box(const Softplus &f, double a, double b) {
    const double x = std::min(std::fabs(a), 1e300), y = std::min(std::fabs(b), 1e300);
    const double lo = std::min(x, y), v = lo + (f(x + y) - f(std::fabs(x - y)));
    return (a < 0) != (b < 0) ? -v : v;
}

// A path's penalty for a bit against the LLR L: log(1 + e^-L)
inline double penalty(const Softplus &f, double L) { return L >= 0 ? f(L) : f(-L) - L; }

struct Path {
    std::vector<std::vector<double>> L; // L[d]: the LLRs of the node at depth d (N >> d of them)
    std::vector<std::vector<uint8_t>> X; // X[d]: the bits a node at depth d returns
    std::vector<std::vector<uint8_t>> V; // V[d]: a node's left child's bits, kept while its right child runs
    std::vector<uint8_t> u;
    double pm = 0;
};

struct Decoder {
    int n, N, size;
    const uint8_t *frozen;
    const Softplus &f = softplus();
    std::vector<Path> paths, next;
    std::vector<double> cand;
    std::vector<int> idx, uses, before; // before[i]: the information bits ahead of bit i
    // paths and next trade places at every information bit, so their buffers are allocated once and copied only where a
    // path splits

    Decoder(int n_, const uint8_t *frozen_, int size_) : n(n_), N(1 << n_), size(size_), frozen(frozen_), before(N + 1, 0) {
        for (int i = 0; i < N; i++) before[i + 1] = before[i] + (frozen[i] ? 0 : 1);
    }

    Path blank() const {
        Path p;
        p.L.resize(n + 1); p.X.resize(n + 1); p.V.resize(n + 1);
        for (int d = 0; d <= n; d++) {
            p.L[d].assign(static_cast<size_t>(N >> d), 0.0);
            p.X[d].assign(static_cast<size_t>(N >> d), 0);
            p.V[d].assign(static_cast<size_t>(std::max(1, (N >> d)/2)), 0);
        }
        p.u.assign(static_cast<size_t>(N), 0);
        return p;
    }

    // A node decided whole, without its tree: all its m bits frozen, or all but the last (a repetition code: x is that bit m
    // times). The leaves' penalties then sum to those of the node's own LLRs against x (the chain rule of the probabilities
    // exact box-plus gives), and nothing is chosen between before the node's last bit. m = 1 is a leaf
    void whole(int d, int i0, bool is_frozen) {
        const int m = N >> d;
        const int P = static_cast<int>(paths.size());
        const auto cost = [&](const Path &p, double sign) {
            const double *llr = p.L[d].data();
            double sum = 0.0;
            for (int k = 0; k < m; k++) sum += penalty(f, sign*llr[k]);
            return sum;
        };
        const auto give = [&](Path &p, uint8_t bit) {
            std::memset(p.u.data() + i0, 0, static_cast<size_t>(m));
            p.u[i0 + m - 1] = bit;
            std::memset(p.X[d].data(), bit, static_cast<size_t>(m));
        };
        if (is_frozen) {
            for (auto &p : paths) {
                p.pm += cost(p, 1.0);
                give(p, 0);
            }
            return;
        }
        cand.resize(static_cast<size_t>(2*P));
        for (int q = 0; q < P; q++) {
            cand[q] = paths[q].pm + cost(paths[q], 1.0);
            cand[P + q] = paths[q].pm + cost(paths[q], -1.0);
        }
        idx.resize(static_cast<size_t>(2*P));
        std::iota(idx.begin(), idx.end(), 0);
        // Ties in candidate order, as a stable sort (which allocates a buffer a call)
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return cand[a] < cand[b] || (cand[a] == cand[b] && a < b); });
        const int keep = std::min(2*P, size);
        uses.assign(static_cast<size_t>(P), 0);
        for (int j = 0; j < keep; j++) uses[idx[j] % P]++;
        next.resize(static_cast<size_t>(keep));
        for (int j = 0; j < keep; j++) {
            const int c = idx[j], q = c % P;
            Path &p = next[j];
            if (--uses[q]) p = paths[q]; // (two survivors from one path)
            else std::swap(p, paths[q]); // the path's last use takes its buffers
            p.pm = cand[c];
            give(p, static_cast<uint8_t>(c/P));
        }
        paths.swap(next);
    }

    // The node at depth d whose first bit is i0: its LLRs are in every path's L[d]; it leaves its bits in X[d]
    void node(int d, int i0) {
        const int m = N >> d, h = m/2;
        const int free = before[i0 + m] - before[i0];
        if (free == 0 || (free == 1 && !frozen[i0 + m - 1])) {
            whole(d, i0, free == 0);
            return;
        }
        for (auto &p : paths) {
            const double *a = p.L[d].data(), *c = a + h;
            double *o = p.L[d + 1].data();
            for (int k = 0; k < h; k++) o[k] = box(f, a[k], c[k]);
        }
        node(d + 1, i0);
        for (auto &p : paths) { // The left child's bits, then the right child's LLRs
            std::memcpy(p.V[d].data(), p.X[d + 1].data(), static_cast<size_t>(h));
            const double *a = p.L[d].data(), *c = a + h;
            const uint8_t *v = p.V[d].data();
            double *o = p.L[d + 1].data();
            for (int k = 0; k < h; k++) o[k] = c[k] + (1 - 2.0*v[k])*a[k];
        }
        node(d + 1, i0 + h);
        for (auto &p : paths) {
            const uint8_t *v = p.V[d].data(), *w = p.X[d + 1].data();
            uint8_t *x = p.X[d].data();
            for (int k = 0; k < h; k++) { x[k] = v[k] ^ w[k]; x[h + k] = w[k]; }
        }
    }

    void run(const double *llr) {
        paths.assign(1, blank());
        std::memcpy(paths[0].L[0].data(), llr, sizeof(double)*static_cast<size_t>(N));
        node(0, 0);
    }
};

// scl: (llr (W, N), frozen (N), size) -> (u (W, P, N), metric (W, P)), each frame's paths best first
py::tuple polar_scl(carray<double> llr, carray<bool> frozen_a, int size, int threads) {
    check_shape(llr, {-1, -1}, "llr");
    const long long W = llr.shape(0), N = llr.shape(1);
    int n = 0;
    while ((1LL << n) < N) n++;
    if ((1LL << n) != N || N < 1) throw std::invalid_argument("polar: N is not a power of 2");
    check_shape(frozen_a, {N}, "frozen");
    if (size < 1) throw std::invalid_argument("polar: list size is at least 1");
    std::vector<uint8_t> frozen(static_cast<size_t>(N));
    for (long long i = 0; i < N; i++) frozen[i] = frozen_a.data()[i] ? 1 : 0;
    long long info = 0;
    for (auto f : frozen) info += f ? 0 : 1;
    long long P = 1;
    for (long long i = 0; i < info && P < size; i++) P = std::min<long long>(2*P, size); // Paths at the end
    py::array_t<uint8_t> u({W, P, N});
    py::array_t<double> pm({W, P});
    const double *in = llr.data();
    uint8_t *uo = u.mutable_data();
    double *po = pm.mutable_data();
    {
        py::gil_scoped_release nogil;
        parallel_for(W, threads, [&](long long w) {
            Decoder dec(n, frozen.data(), size);
            dec.run(in + w*N);
            const long long np_ = static_cast<long long>(dec.paths.size());
            std::vector<int> order(static_cast<size_t>(np_));
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return dec.paths[a].pm < dec.paths[b].pm; });
            for (long long j = 0; j < P; j++) {
                const Path &p = dec.paths[order[std::min<long long>(j, np_ - 1)]];
                std::memcpy(uo + (w*P + j)*N, p.u.data(), static_cast<size_t>(N));
                po[w*P + j] = p.pm;
            }
        });
    }
    return py::make_tuple(u, pm);
}

} // namespace

void bind(py::module_ &m) {
    m.def("polar_scl", &polar_scl, "polar_scl(llr (W, N), frozen (N) bool, size, threads) -> (u (W, P, N) uint8, metric (W, P)), best first",
          py::arg("llr"), py::arg("frozen"), py::arg("size"), py::arg("threads") = 0);
}

} // namespace rpps::polar
