// Soft demapping of symbols to bit LLRs (rpps/math/demap.py): the noise level of each row estimated by EM over the
// constellation points, then log(P(bit=0)/P(bit=1)) per bit. Rows (frames) are independent: they run on several threads.
// A constellation that is a grid, each label bit following one axis (square and rectangular QAM, Gray or not), is demapped
// an axis at a time: sqrt(P) levels in place of P points, the other axis cancelling in every ratio. Two points (BPSK, an axis of
// QPSK) need no distances at all.
//
// The numpy reference's results to rounding. The noise comes from at most `em_symbols` of a row (every stride-th), by EM whose
// sums take the nearest point's distance out of the exponent and leave out terms under e^-40 (4e-18) of it. The LLRs share
// one exponential a point, shifted by the symbol's nearest (kept down to e^-700): every bit's sums are made of them, the
// shift cancelling in the ratio; a sum that underflows is done again with its own value's nearest point. Symbols go in
// tiles that stay in the cache, a long row in chunks over the threads.
#include "core/common.hpp"
#include "core/grid.hpp"
#include "core/parallel.hpp"
#include "simd/dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rpps::demap {

namespace {

// Loops over symbols are written to vectorise (arrays of one point's distances, no branches).
constexpr double TINY = 1e-250; // a bit value's sum below this (its nearest point that far beyond the symbol's): done again
constexpr double NEGLIGIBLE = 40.0;
constexpr long long TILE = 256; // symbols a tile: its distances and terms stay in the cache
constexpr long long CHUNK = 4096; // symbols a task: a long row is split over the threads

// The LLRs of one tile: o[l*B + j]. Exact: log(sum over the points with bit j 0) - log(sum over those with 1) of the shared
// terms; a sum that underflows (a symbol so far beyond every point of a bit value) is the log-sum-exp done the long way.
// Max-log: the nearest point of each value
static void tile_llr(const double *dp, const double *ep, const uint8_t *lab, long long T, long long P,
                     long long B, double inv, bool maxlog, double *s0, double *s1, float *o) {
    for (long long j = 0; j < B; j++) {
        if (maxlog) {
            for (long long l = 0; l < T; l++) { s0[l] = INFINITY; s1[l] = INFINITY; }
            for (long long p = 0; p < P; p++) {
                const double *d = dp + p*T;
                double *m = lab[p*B + j] ? s1 : s0;
                for (long long l = 0; l < T; l++) m[l] = d[l] < m[l] ? d[l] : m[l];
            }
            for (long long l = 0; l < T; l++) o[l*B + j] = static_cast<float>((s1[l] - s0[l])*inv);
            continue;
        }
        for (long long l = 0; l < T; l++) { s0[l] = 0.0; s1[l] = 0.0; }
        for (long long p = 0; p < P; p++) {
            const double *e = ep + p*T;
            double *s = lab[p*B + j] ? s1 : s0;
            for (long long l = 0; l < T; l++) s[l] += e[l];
        }
        for (long long l = 0; l < T; l++) {
            if (s0[l] >= TINY && s1[l] >= TINY) {
                o[l*B + j] = static_cast<float>(std::log(s0[l]) - std::log(s1[l]));
                continue;
            }
            double m0 = INFINITY, m1 = INFINITY; // the long way: each value's sum shifted by its own nearest point
            for (long long p = 0; p < P; p++) {
                const double d = dp[p*T + l];
                if (lab[p*B + j]) m1 = std::min(m1, d); else m0 = std::min(m0, d);
            }
            double a0 = 0.0, a1 = 0.0;
            for (long long p = 0; p < P; p++) {
                const bool one = lab[p*B + j];
                const double x = (dp[p*T + l] - (one ? m1 : m0))*inv;
                if (x < NEGLIGIBLE) (one ? a1 : a0) += std::exp(-x); // (the sums are 1 or more: e^-40 changes neither)
            }
            o[l*B + j] = static_cast<float>((m1 - m0)*inv + std::log(a0) - std::log(a1));
        }
    }
}

// What is demapped by itself: the whole constellation, or one axis of a grid (axis 0: I, 1: Q) as points on the real line
struct Part {
    int axis = -1; // -1: both
    std::vector<cf64> pts;
    std::vector<uint8_t> lab; // (points, bits)
    std::vector<long long> bits; // which bits of the symbol these are

    long long P() const { return static_cast<long long>(pts.size()); }
    long long B() const { return static_cast<long long>(bits.size()); }
    // T symbols (and their weights) as this part sees them
    void take(const cf64 *y, const double *wt, long long T, long long stride, cf64 *yo, double *wo) const {
        for (long long l = 0; l < T; l++) {
            const long long k = l*stride;
            yo[l] = axis < 0 ? y[k] : cf64(axis ? y[k].imag() : y[k].real(), 0.0);
            if (wt)
                for (int c = 0; c < 2; c++) wo[2*l + c] = wt[2*k + (axis < 0 ? c : axis)];
        }
    }
};

// The two axes of a grid constellation, or the whole of any other
std::vector<Part> parts_of(const cf64 *pts, const uint8_t *lab, long long P, long long B) {
    Part whole;
    whole.pts.assign(pts, pts + P);
    whole.lab.assign(lab, lab + P*B);
    for (long long j = 0; j < B; j++) whole.bits.push_back(j);
    const std::vector<Part> one{whole};
    Grid grid;
    if (!find_grid(pts, P, grid, 4)) return one; // (4: QPSK's two axes each need no distances)
    const std::vector<double> (&level)[2] = grid.level;
    const std::vector<long long> (&at)[2] = grid.at;
    std::vector<Part> out(2);
    for (long long j = 0; j < B; j++) {
        int follows = -1;
        for (int a = 0; a < 2 && follows < 0; a++) {
            std::vector<int> value(level[a].size(), -1);
            bool ok = true;
            for (long long p = 0; p < P && ok; p++) {
                int &v = value[at[a][p]];
                const int bit = lab[p*B + j] != 0;
                ok = v < 0 || v == bit;
                v = bit;
            }
            if (ok) follows = a;
        }
        if (follows < 0) return one;
        out[follows].bits.push_back(j);
    }
    for (int a = 0; a < 2; a++) {
        Part &part = out[a];
        part.axis = a;
        for (double v : level[a]) part.pts.emplace_back(v, 0.0);
        part.lab.assign(static_cast<std::size_t>(part.P()*part.B()), 0);
        for (long long p = 0; p < P; p++)
            for (long long j = 0; j < part.B(); j++) part.lab[at[a][p]*part.B() + j] = lab[p*B + part.bits[j]];
    }
    return out;
}

py::array_t<float> demap_llr(carray<cf64> y_a, carray<cf64> pts_a, carray<uint8_t> lab_a, carray<double> nv_a, bool maxlog,
                             int iters, double floor_var, double tol, int em_symbols, int threads, py::object weights) {
    check_shape(y_a, {-1, -1}, "y");
    check_shape(lab_a, {-1, -1}, "labels");
    const long long R = y_a.shape(0), L = y_a.shape(1), P = pts_a.size(), B = lab_a.shape(1);
    if (lab_a.shape(0) != P) throw std::invalid_argument("labels: one row per point");
    const bool given = nv_a.size() > 0;
    if (given && nv_a.size() != R && nv_a.size() != 1) throw std::invalid_argument("noise_var: one per row, or one");
    const cf64 *y_all = y_a.data(), *pts = pts_a.data();
    const uint8_t *lab = lab_a.data();
    const double *nvg = nv_a.data();
    carray<double> wt_a; // (R, L, 2), or none: every dimension weighs 1
    const double *wt_all = nullptr;
    if (!weights.is_none()) {
        wt_a = weights.cast<carray<double>>();
        check_shape(wt_a, {R, L, 2}, "weights");
        wt_all = wt_a.data();
        bool ok = true;
        for (long long k = 0; k < 2*R*L; k++) ok &= (wt_all[k] >= 0.0) & (wt_all[k] < INFINITY);
        if (!ok) throw std::invalid_argument("weights are finite and 0 or more");
    }
    const std::vector<Part> parts = parts_of(pts, lab, P, B);
    py::array_t<float> out({R, L*B});
    float *out_all = out.mutable_data();
    std::vector<double> nvs(static_cast<size_t>(R));
    {
        py::gil_scoped_release nogil;
        // The noise of each row: EM over every `stride`-th symbol (at most em_symbols of them: the variance of thousands of
        // symbols is known to a few percent, and it only scales the LLRs)
        const long long stride = (em_symbols > 0 && L > em_symbols) ? (L + em_symbols - 1)/em_symbols : 1;
        const long long Ls = L ? (L + stride - 1)/stride : 0;
        parallel_for(R, threads, [&](long long r) {
            double nv;
            if (given) {
                nv = nvg[nv_a.size() == 1 ? 0 : r];
            } else {
                const std::size_t n = static_cast<std::size_t>(Ls), np = parts.size();
                std::vector<cf64> ys(n);
                std::vector<double> ws(wt_all ? 2*n : 0), dmin(n*np), s(n), t(n);
                std::vector<std::vector<double>> dp(np);
                double dims = 2.0*Ls; // The real dimensions that say something
                if (wt_all) {
                    long long live = 0;
                    for (long long k = 0; k < Ls; k++)
                        for (int c = 0; c < 2; c++) live += wt_all[2*(r*L + k*stride) + c] > 0;
                    dims = static_cast<double>(std::max(live, 1LL));
                }
                double dsum = 0.0;
                for (std::size_t q = 0; q < np; q++) {
                    const Part &part = parts[q];
                    part.take(y_all + r*L, wt_all ? wt_all + 2*r*L : nullptr, Ls, stride, ys.data(), ws.data());
                    dp[q].resize(n*static_cast<std::size_t>(part.P()));
                    if (wt_all) tile_distances_w(ys.data(), ws.data(), part.pts.data(), Ls, part.P(), dp[q].data(), dmin.data() + q*n);
                    else tile_distances(ys.data(), part.pts.data(), Ls, part.P(), dp[q].data(), dmin.data() + q*n);
                }
                for (long long l = 0; l < Ls; l++) dsum += np == 1 ? dmin[l] : dmin[l] + dmin[n + l];
                double var = (Ls ? dsum/dims : 0.0) + floor_var;
                for (int it = 0; it < iters && Ls; it++) {
                    double acc = 0.0; // (the expected squared distance of independent axes is the sum of theirs)
                    for (std::size_t q = 0; q < np; q++)
                        acc += hot().em_step(dp[q].data(), dmin.data() + q*n, Ls, parts[q].P(), 1.0/(2*var), s.data(), t.data());
                    const double nu = std::max(acc/dims, floor_var);
                    const bool done = std::fabs(nu - var) <= tol*var;
                    var = nu;
                    if (done) break;
                }
                nv = 2*var;
            }
            nvs[r] = std::max(nv, 2*floor_var);
        });
        // The LLRs: tasks of CHUNK symbols (a long row over several threads), tiles of TILE symbols within each
        const long long per = L ? (L + CHUNK - 1)/CHUNK : 0;
        parallel_for(R*per, threads, [&](long long task) {
            const long long r = task/per, a = (task % per)*CHUNK, z = std::min(L, a + CHUNK);
            const std::size_t n = static_cast<std::size_t>(TILE), most = static_cast<std::size_t>(P);
            std::vector<double> dp(n*most), ep(n*most), dmin(n), s0(n), s1(n), ws(wt_all ? 2*n : 0);
            std::vector<cf64> ys(n);
            std::vector<float> axis_llr(parts.size() > 1 ? n*static_cast<std::size_t>(B) : 0);
            const double inv = 1.0/nvs[r];
            for (long long t0 = a; t0 < z; t0 += TILE) {
                const long long T = std::min(TILE, z - t0);
                const cf64 *y = y_all + r*L + t0;
                const double *wt = wt_all ? wt_all + 2*(r*L + t0) : nullptr;
                float *o = out_all + (r*L + t0)*B;
                for (const Part &part : parts) {
                    if (part.axis >= 0 && part.B() == 0) continue;
                    // Two points (BPSK, and each axis of QPSK): the log of the ratio of two exponentials is the difference of
                    // their distances, linear in the symbol, exact or max-log
                    if (part.P() == 2 && part.B() == 1 && part.lab[0] != part.lab[1]) {
                        const cf64 zero = part.pts[part.lab[0] ? 1 : 0], one = part.pts[part.lab[0] ? 0 : 1];
                        const double *v = reinterpret_cast<const double *>(y);
                        float *to = o + part.bits[0];
                        // Each component of a point adds its own term; an axis part has one, of that component of y
                        const int comps = part.axis < 0 ? 2 : 1, from = part.axis < 0 ? 0 : part.axis;
                        for (int c = 0; c < comps; c++) {
                            const double p0 = c ? zero.imag() : zero.real(), p1 = c ? one.imag() : one.real();
                            const double k = 2*(p0 - p1)*inv, off = (p1*p1 - p0*p0)*inv;
                            const int at = from + c;
                            for (long long l = 0; l < T; l++) {
                                const float term = static_cast<float>((k*v[2*l + at] + off)*(wt ? wt[2*l + at] : 1.0));
                                to[l*B] = c ? to[l*B] + term : term;
                            }
                        }
                        continue;
                    }
                    const cf64 *seen = y;
                    const double *seen_wt = wt;
                    if (part.axis >= 0) {
                        part.take(y, wt, T, 1, ys.data(), ws.data());
                        seen = ys.data();
                        if (wt) seen_wt = ws.data();
                    }
                    if (wt) tile_distances_w(seen, seen_wt, part.pts.data(), T, part.P(), dp.data(), dmin.data());
                    else tile_distances(seen, part.pts.data(), T, part.P(), dp.data(), dmin.data());
                    if (!maxlog) hot().tile_terms(dp.data(), dmin.data(), T, part.P(), inv, ep.data());
                    float *to = part.axis < 0 ? o : axis_llr.data();
                    tile_llr(dp.data(), ep.data(), part.lab.data(), T, part.P(), part.B(), inv, maxlog, s0.data(), s1.data(), to);
                    if (part.axis >= 0)
                        for (long long l = 0; l < T; l++)
                            for (long long j = 0; j < part.B(); j++) o[l*B + part.bits[j]] = to[l*part.B() + j];
                }
            }
        });
    }
    return out;
}

} // namespace

void bind(py::module_ &m) {
    m.def("demap_llr", &demap_llr,
          "demap_llr(y (R, L) complex128, points (P), labels (P, B) uint8, noise_var (R) or (1) or empty, maxlog, iters, floor, tol, em_symbols, threads, weights (R, L, 2) or None) -> LLRs (R, L*B) float32",
          py::arg("y"), py::arg("points"), py::arg("labels"), py::arg("noise_var"), py::arg("maxlog"), py::arg("iters"),
          py::arg("floor"), py::arg("tol"), py::arg("em_symbols") = 4096, py::arg("threads") = 0,
          py::arg("weights") = py::none());
}

} // namespace rpps::demap
