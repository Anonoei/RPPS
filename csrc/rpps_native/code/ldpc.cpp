// LDPC decoders (rpps/code/types/ldpc.py). Codewords are independent: batches run on several threads.
#include "core/common.hpp"
#include "core/parallel.hpp"
#include "simd/cpu.hpp"
#include "core/math.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rpps::ldpc {

namespace {

// phi(x) = -log(tanh(x/2)), its own inverse: the sum-product check update in the log domain, as rpps/code/types/ldpc.py
// _phi computes it. Below PHI_SMALL its series -log(x/2) + x^2/24 (x clamped at 1e-9: phi 21.4); from there to PHI_TOP
// linear interpolation in a table every 1/PHI_RES (error under 5e-4); past PHI_TOP the table's last value (phi(16) 2e-7).
// Twice to four times the speed of log(tanh) per edge.
constexpr double PHI_SMALL = 0.25, PHI_TOP = 16.0, PHI_RES = 64.0;
constexpr int PHI_N = static_cast<int>(PHI_TOP*PHI_RES) + 1;

const std::vector<double> &phi_table() {
    static const std::vector<double> t = [] {
        std::vector<double> v(PHI_N);
        for (int i = 0; i < PHI_N; i++) {
            const double x = std::max(i/PHI_RES, 1e-9);
            v[static_cast<size_t>(i)] = -std::log(std::tanh(0.5*x));
        }
        return v;
    }();
    return t;
}

inline double phi(const double *table, double x) {
    if (x < PHI_SMALL) {
        x = std::max(x, 1e-9);
        return -std::log(0.5*x) + x*x/24.0;
    }
    if (x >= PHI_TOP) return table[PHI_N - 1];
    const double u = x*PHI_RES;
    const long long i = static_cast<long long>(u);
    const double f = u - static_cast<double>(i);
    return table[i] + f*(table[i + 1] - table[i]);
}

// ---------------------------------------------------------------- min-sum, four codewords side by side
// The tables are the same for every codeword, so a variable's four values are one contiguous load (no gathers) and a check
// update is a few vector operations on four codewords. The arithmetic is ldpc_layered's, operation for operation (alpha
// times a sign of +-1 times the minimum is alpha times the minimum with its sign bit set), so the bits are the same. A
// codeword that converges leaves its lane to the next one.
#ifdef RPPS_X86
constexpr int LANES = 4;
// Several threads each hold LANES codewords' totals and messages: past this many bytes they leave the caches and one
// codeword a thread is quicker (DVB-S2's 64800-bit frames on 16 threads: 0.85x)
constexpr long long LANES_BYTES = 4 << 20;

struct Tables {
    const int64_t *var, *cstart, *deg, *rows;
    long long N, E, M, R;
};

// One layered iteration over total (N, 4) and r (E, 4); q: room for a check's edges. Returns the lanes with a check
// that does not hold
RPPS_TARGET("avx2")
int minsum_pass(const Tables &t, double alpha, double *total, double *r, double *q, int active) {
    const __m256d sign = _mm256_set1_pd(-0.0), zero = _mm256_setzero_pd(), al = _mm256_set1_pd(alpha);
    for (long long k = 0; k < t.R; k++) {
        const long long c = t.rows[k], e0 = t.cstart[c], d = t.deg[c];
        __m256d min1 = _mm256_set1_pd(INF), min2 = min1, i1 = zero, neg = zero;
        for (long long j = 0; j < d; j++) {
            const __m256d v = _mm256_sub_pd(_mm256_loadu_pd(total + t.var[e0 + j]*4), _mm256_loadu_pd(r + (e0 + j)*4));
            _mm256_storeu_pd(q + j*4, v);
            neg = _mm256_xor_pd(neg, _mm256_cmp_pd(v, zero, _CMP_LT_OQ));
            const __m256d a = _mm256_andnot_pd(sign, v);
            const __m256d lt = _mm256_cmp_pd(a, min1, _CMP_LT_OQ); // (the first of equal minima, as argmin)
            min2 = _mm256_blendv_pd(_mm256_min_pd(a, min2), min1, lt);
            min1 = _mm256_blendv_pd(min1, a, lt);
            i1 = _mm256_blendv_pd(i1, _mm256_set1_pd(static_cast<double>(j)), lt);
        }
        const __m256d m1 = _mm256_mul_pd(al, min1), m2 = _mm256_mul_pd(al, min2);
        for (long long j = 0; j < d; j++) {
            const __m256d v = _mm256_loadu_pd(q + j*4);
            const __m256d mine = _mm256_cmp_pd(i1, _mm256_set1_pd(static_cast<double>(j)), _CMP_EQ_OQ);
            const __m256d flip = _mm256_and_pd(sign, _mm256_xor_pd(neg, _mm256_cmp_pd(v, zero, _CMP_LT_OQ)));
            const __m256d nr = _mm256_xor_pd(_mm256_blendv_pd(m1, m2, mine), flip);
            _mm256_storeu_pd(r + (e0 + j)*4, nr);
            _mm256_storeu_pd(total + t.var[e0 + j]*4, _mm256_add_pd(v, nr));
        }
    }
    int bad = 0;
    for (long long c = 0; c < t.M && (bad & active) != active; c++) {
        __m256d par = zero;
        for (long long j = 0; j < t.deg[c]; j++)
            par = _mm256_xor_pd(par, _mm256_cmp_pd(_mm256_loadu_pd(total + t.var[t.cstart[c] + j]*4), zero, _CMP_LT_OQ));
        bad |= _mm256_movemask_pd(par);
    }
    return bad;
}

// Codewords taken from `next` until none is left
void minsum_lanes(const Tables &t, const double *llr, long long B, int iters, double alpha, std::atomic<long long> &next,
                  bool *hard, bool *conv) {
    long long dmax = 0;
    for (long long c = 0; c < t.M; c++) dmax = std::max<long long>(dmax, t.deg[c]);
    std::vector<double> total(static_cast<size_t>(t.N*LANES), 0.0), r(static_cast<size_t>(t.E*LANES), 0.0),
        q(static_cast<size_t>(dmax*LANES));
    long long word[LANES] = {-1, -1, -1, -1};
    int done_iters[LANES] = {0, 0, 0, 0};
    int active = 0;
    const auto take = [&](int l) {
        const long long b = next.fetch_add(1);
        if (b >= B) { word[l] = -1; active &= ~(1 << l); return; }
        word[l] = b; done_iters[l] = 0; active |= 1 << l;
        for (long long v = 0; v < t.N; v++) total[v*LANES + l] = llr[b*t.N + v];
        for (long long e = 0; e < t.E; e++) r[e*LANES + l] = 0.0;
    };
    for (int l = 0; l < LANES; l++) take(l);
    while (active) {
        const int bad = minsum_pass(t, alpha, total.data(), r.data(), q.data(), active);
        for (int l = 0; l < LANES; l++) {
            if (word[l] < 0) continue;
            const bool ok = !(bad & (1 << l));
            if (!ok && ++done_iters[l] < iters) continue;
            const long long b = word[l];
            for (long long v = 0; v < t.N; v++) hard[b*t.N + v] = total[v*LANES + l] < 0;
            conv[b] = ok;
            take(l);
        }
    }
}
#endif

// Layered decoding (rpps/code/types/ldpc.py layered): the checks in `rows` order (a colouring's layers one after the
// other: within a layer no two checks share a variable, so going row by row gives what the numpy decoder's layer at a
// time does). For each check: q = total - r (the variable's value without this check), the sign product, then
//   min-sum (SP false): the two smallest |q|, r = alpha * sign * the smallest of the others
//   sum-product (SP true): r = sign * phi(sum of phi|q| of the others), exact (no alpha)
// and total = q + r. Each codeword stops when every check holds.
template <bool SP>
py::tuple ldpc_layered(carray<double> llr, carray<int64_t> var_a, carray<int64_t> cstart_a, carray<int64_t> deg_a,
                       carray<int64_t> rows_a, int iters, double alpha, int threads) {
    check_shape(llr, {-1, -1}, "llr");
    const long long B = llr.shape(0), N = llr.shape(1), E = var_a.size(), M = cstart_a.size(), R = rows_a.size();
    check_shape(deg_a, {M}, "deg");
    const int64_t *var = var_a.data(), *cstart = cstart_a.data(), *deg = deg_a.data(), *rows = rows_a.data();
    for (long long e = 0; e < E; e++)
        if (var[e] < 0 || var[e] >= N) throw std::invalid_argument("ldpc: edge tables out of range");
    for (long long c = 0; c < M; c++)
        if (deg[c] < 1 || cstart[c] < 0 || cstart[c] + deg[c] > E) throw std::invalid_argument("ldpc: check tables out of range");
    for (long long k = 0; k < R; k++)
        if (rows[k] < 0 || rows[k] >= M) throw std::invalid_argument("ldpc: row order out of range");
    py::array_t<bool> hard({B, N});
    py::array_t<bool> conv(static_cast<py::ssize_t>(B));
    const double *ch_all = llr.data();
    const double *ptab = phi_table().data(); // (built before the threads start)
    bool *hd = hard.mutable_data(), *cv = conv.mutable_data();
    {
        py::gil_scoped_release nogil;
#ifdef RPPS_X86
        // Side by side only when the batch fills the lanes of every thread: fewer words are quicker a thread each
        const int T = thread_count(1LL << 40, threads);
        if (!SP && iters > 0 && B >= static_cast<long long>(LANES)*T && (T == 1 || (N + E)*LANES*8 <= LANES_BYTES)
            && simd_level() >= Simd::avx2 && !std::getenv("RPPS_NO_LANES")) {
            const Tables tables{var, cstart, deg, rows, N, E, M, R};
            std::atomic<long long> next{0};
            parallel_for(T, T, [&](long long) { minsum_lanes(tables, ch_all, B, iters, alpha, next, hd, cv); });
        } else
#endif
        parallel_for(B, threads, [&](long long b) {
            const double *ch = ch_all + b*N;
            std::vector<double> total(ch, ch + N), r(E, 0.0), q, p;
            bool done = false;
            for (int it = 0; it < iters && !done; it++) {
                for (long long k = 0; k < R; k++) {
                    const long long c = rows[k], e0 = cstart[c], d = deg[c];
                    q.resize(static_cast<size_t>(d));
                    int negs = 0;
                    if constexpr (SP) {
                        p.resize(static_cast<size_t>(d));
                        double sum = 0.0;
                        for (long long j = 0; j < d; j++) {
                            const double v = total[var[e0 + j]] - r[e0 + j];
                            q[j] = v;
                            if (v < 0) negs++;
                            p[j] = phi(ptab, std::fabs(v));
                            sum += p[j];
                        }
                        const double total_sign = (negs % 2 == 1) ? -1.0 : 1.0;
                        for (long long j = 0; j < d; j++) {
                            const double s = total_sign * (q[j] < 0 ? -1.0 : 1.0);
                            const double nr = s*phi(ptab, sum - p[j]);
                            r[e0 + j] = nr;
                            total[var[e0 + j]] = q[j] + nr;
                        }
                    } else {
                        long long i1 = 0; double min1 = INF;
                        for (long long j = 0; j < d; j++) {
                            const double v = total[var[e0 + j]] - r[e0 + j];
                            q[j] = v;
                            if (v < 0) negs++;
                            const double a = std::fabs(v);
                            if (j == 0 || a < min1) { min1 = a; i1 = j; } // first minimum, as argmin
                        }
                        double min2 = INF;
                        for (long long j = 0; j < d; j++) if (j != i1) min2 = std::min(min2, std::fabs(q[j]));
                        const double total_sign = (negs % 2 == 1) ? -1.0 : 1.0;
                        for (long long j = 0; j < d; j++) {
                            const double s = total_sign * (q[j] < 0 ? -1.0 : 1.0);
                            const double nr = alpha*s*(j == i1 ? min2 : min1);
                            r[e0 + j] = nr;
                            total[var[e0 + j]] = q[j] + nr;
                        }
                    }
                }
                done = true;
                for (long long c = 0; c < M && done; c++) {
                    int par = 0;
                    for (long long j = 0; j < deg[c]; j++) par ^= total[var[cstart[c] + j]] < 0 ? 1 : 0;
                    if (par) done = false;
                }
            }
            for (long long v = 0; v < N; v++) hd[b*N + v] = total[v] < 0;
            cv[b] = done;
        });
    }
    return py::make_tuple(hard, conv);
}

// LDPC normalized min-sum, flooding (every check from the same totals; rpps.code.types.ldpc, schedule "flooding"), frames in parallel.
// llr (B, n); idx (c, dmax) with deg (c) valid entries a row. Returns the totals (B, n). Ties in the minimum go to the
// first entry, as numpy's argmin.
py::array_t<double> ldpc_flood(carray<double> llr, carray<int64_t> idx, carray<int64_t> deg, int iters, double alpha, int threads) {
    check_shape(llr, {-1, -1}, "llr");
    check_shape(idx, {-1, -1}, "idx");
    const long long B = llr.shape(0), n = llr.shape(1), C = idx.shape(0), D = idx.shape(1);
    check_shape(deg, {C}, "deg");
    const int64_t *ix = idx.data(), *dg = deg.data();
    for (long long i = 0; i < C; i++) {
        if (dg[i] < 0 || dg[i] > D) throw std::invalid_argument("ldpc_flood: deg");
        for (long long j = 0; j < dg[i]; j++)
            if (ix[i*D + j] < 0 || ix[i*D + j] >= n) throw std::invalid_argument("ldpc_flood: idx outside the word");
    }
    py::array_t<double> out({B, n});
    const double *L = llr.data();
    double *T = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        parallel_for(B, threads, [&](long long b) {
            const double *l = L + b*n;
            double *t = T + b*n;
            std::vector<double> msg(static_cast<std::size_t>(C*D), 0.0), nt(n), q(D);
            std::copy(l, l + n, t);
            for (int it = 0; it < iters; it++) {
                std::copy(l, l + n, nt.begin());
                for (long long i = 0; i < C; i++) {
                    const long long d = dg[i];
                    if (!d) continue;
                    double *m = msg.data() + i*D;
                    const int64_t *ii = ix + i*D;
                    double m1 = INFINITY, m2 = INFINITY;
                    long long i1 = 0;
                    int neg = 0;
                    for (long long j = 0; j < d; j++) {
                        q[j] = t[ii[j]] - m[j];
                        const double a = std::fabs(q[j]);
                        if (q[j] < 0) neg ^= 1;
                        if (a < m1) { m2 = m1; m1 = a; i1 = j; }
                        else if (a < m2) m2 = a;
                    }
                    if (std::isinf(m2)) m2 = m1;
                    for (long long j = 0; j < d; j++) {
                        const double sg = ((neg ^ (q[j] < 0 ? 1 : 0)) ? -1.0 : 1.0);
                        m[j] = alpha*sg*(j == i1 ? m2 : m1);
                        nt[ii[j]] += m[j];
                    }
                }
                std::copy(nt.begin(), nt.end(), t);
            }
        });
    }
    return out;
}

} // namespace

void bind(py::module_ &m) {
    m.def("ldpc_flood", &ldpc_flood, "ldpc_flood(llr (B, n), idx (c, dmax), deg (c), iters, alpha, threads) -> totals (B, n)",
          py::arg("llr"), py::arg("idx"), py::arg("deg"), py::arg("iters"), py::arg("alpha"), py::arg("threads") = 0);
    m.def("ldpc_sumproduct", [](carray<double> llr, carray<int64_t> var, carray<int64_t> cstart, carray<int64_t> deg,
                                carray<int64_t> rows, int iters, int threads) {
              return ldpc_layered<true>(llr, var, cstart, deg, rows, iters, 1.0, threads);
          }, "ldpc_sumproduct(llr (B, N), var, cstart, deg, rows (check order: the layers), iters, threads) -> (hard (B, N), converged (B))",
          py::arg("llr"), py::arg("var"), py::arg("cstart"), py::arg("deg"), py::arg("rows"), py::arg("iters"), py::arg("threads") = 0);
    m.def("ldpc_minsum", &ldpc_layered<false>, "ldpc_minsum(llr (B, N), var, cstart, deg, rows (check order: the layers), iters, alpha, threads) -> (hard (B, N), converged (B))",
          py::arg("llr"), py::arg("var"), py::arg("cstart"), py::arg("deg"), py::arg("rows"), py::arg("iters"), py::arg("alpha"),
          py::arg("threads") = 0);
}

} // namespace rpps::ldpc
