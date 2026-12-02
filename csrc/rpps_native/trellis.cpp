// Trellis decoders: Viterbi (rpps/code/types/viterbi.py, fsm.py) and the forward-backward soft-in soft-out algorithm
// (trellis.py `siso`: bcjr, syndrome trellises, turbo codes). Generic over the code: Python hands over a trellis's tables.
#include "common.hpp"
#include "parallel.hpp"
#include "simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace rpps {

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();

// ---------------------------------------------------------------- Viterbi
// A step t has m inputs x[t]. Branch j into state s comes from pred[s][j] and sends pattern pat[s][j]; the
// pattern's cost is, by `metric`: 0 the squared distance sum_i (x_i - tab[c][i])^2 (amplitudes), 1 the dot product
// sum_i x_i tab[c][i] (LLRs against the pattern's 1 bits). The first of equal survivors wins, as numpy's argmin.
struct Trellis {
    int S, P, C, m, metric;
    const int32_t *pred, *pat;
    const double *tab;

    void costs(const double *x, double *cost) const {
        for (int c = 0; c < C; c++) {
            const double *t = tab + static_cast<std::size_t>(c)*m;
            double acc = 0.0;
            if (metric == 0) {
                for (int i = 0; i < m; i++) { const double d = x[i] - t[i]; acc += d*d; }
            } else {
                for (int i = 0; i < m; i++) acc += x[i]*t[i];
            }
            cost[c] = acc;
        }
    }

    // T steps from path metrics pm (S, updated): decisions dec (T, S)
    void forward(const double *x, long long T, double *pm, uint8_t *dec) const {
        std::vector<double> cost(C), nm(S);
        for (long long t = 0; t < T; t++) {
            costs(x + t*m, cost.data());
            double mn = INF;
            for (int s = 0; s < S; s++) {
                double best = INF; int bj = 0;
                for (int j = 0; j < P; j++) {
                    const double c = pm[pred[s*P + j]] + cost[pat[s*P + j]];
                    if (c < best) { best = c; bj = j; }
                }
                nm[s] = best;
                dec[t*S + s] = static_cast<uint8_t>(bj);
                if (best < mn) mn = best;
            }
            for (int s = 0; s < S; s++) pm[s] = nm[s] - mn;
        }
    }

    // Path back from state `end` after the last step: states[t] (the state after step t) and the branch taken
    void traceback(const uint8_t *dec, long long T, int end, int32_t *states, uint8_t *branch) const {
        int s = end;
        for (long long t = T - 1; t >= 0; t--) {
            const int j = dec[t*S + s];
            states[t] = s;
            branch[t] = static_cast<uint8_t>(j);
            s = pred[s*P + j];
        }
    }
};

Trellis make_trellis(carray<double> &tab, int metric, carray<int32_t> &pred, carray<int32_t> &pat) {
    check_shape(tab, {-1, -1}, "tab");
    check_shape(pred, {-1, -1}, "pred");
    check_shape(pat, {pred.shape(0), pred.shape(1)}, "pat");
    Trellis tr{static_cast<int>(pred.shape(0)), static_cast<int>(pred.shape(1)), static_cast<int>(tab.shape(0)),
               static_cast<int>(tab.shape(1)), metric, pred.data(), pat.data(), tab.data()};
    if (tr.P > 255) throw std::invalid_argument("more than 255 branches into a state");
    for (py::ssize_t i = 0; i < pred.size(); i++) {
        if (tr.pred[i] < 0 || tr.pred[i] >= tr.S || tr.pat[i] < 0 || tr.pat[i] >= tr.C)
            throw std::invalid_argument("pred/pat entries out of range");
    }
    return tr;
}

py::tuple viterbi_forward(carray<double> x, carray<double> tab, int metric, carray<int32_t> pred, carray<int32_t> pat, carray<double> pm_a) {
    Trellis tr = make_trellis(tab, metric, pred, pat);
    check_shape(x, {-1, tr.m}, "x");
    check_shape(pm_a, {tr.S}, "pm");
    const long long T = x.shape(0);
    py::array_t<uint8_t> dec({static_cast<py::ssize_t>(T), static_cast<py::ssize_t>(tr.S)});
    auto pm = empty<double>(static_cast<std::size_t>(tr.S));
    std::copy(pm_a.data(), pm_a.data() + tr.S, pm.mutable_data());
    {
        py::gil_scoped_release nogil;
        tr.forward(x.data(), T, pm.mutable_data(), dec.mutable_data());
    }
    return py::make_tuple(dec, pm);
}

py::tuple viterbi_traceback(carray<uint8_t> dec, carray<int32_t> pred, int end) {
    check_shape(dec, {-1, pred.shape(0)}, "dec");
    const long long T = dec.shape(0);
    const int S = static_cast<int>(pred.shape(0)), P = static_cast<int>(pred.shape(1));
    if (end < 0 || end >= S) throw std::invalid_argument("end state out of range");
    Trellis tr{S, P, 0, 0, 0, pred.data(), nullptr, nullptr};
    auto states = empty<int32_t>(static_cast<std::size_t>(T));
    auto branch = empty<uint8_t>(static_cast<std::size_t>(T));
    {
        py::gil_scoped_release nogil;
        for (long long i = 0; i < T*S; i++)
            if (dec.data()[i] >= P) throw std::invalid_argument("decision out of range");
        tr.traceback(dec.data(), T, end, states.mutable_data(), branch.mutable_data());
    }
    return py::make_tuple(states, branch);
}

// ---------------------------------------------------------------- Viterbi, eight sequences side by side
// The trellis tables are the same for every sequence, so a state's two predecessor metrics are one contiguous load of 8
// lanes (no gathers) and a state's add-compare-select is a few vector operations on 8 sequences. The decisions of the 8
// lanes are one byte (bit l: lane l took branch 1). The arithmetic is Trellis::forward's, operation for operation (adds, a
// compare, a select, a minimum: nothing a vector unit rounds differently), so the bits are the same.
// One step of states, three ways: plain loops (a compiler vectorizes them for whatever it targets: NEON, SSE2...), AVX2,
// AVX-512. PM, NM (S, 8) path metrics before and after, COST (C, 8) the step's branch costs, dt (S) the decisions;
// PM becomes NM less each lane's best.
void acs_generic(const int32_t *i0, const int32_t *i1, const int32_t *q0, const int32_t *q1, long long S, double *PM,
                 double *NM, const double *COST, uint8_t *dt) {
    double mn[8];
    for (int l = 0; l < 8; l++) mn[l] = INF;
    for (long long s = 0; s < S; s++) {
        const double *a0 = PM + static_cast<long long>(i0[s])*8, *a1 = PM + static_cast<long long>(i1[s])*8;
        const double *k0 = COST + static_cast<long long>(q0[s])*8, *k1 = COST + static_cast<long long>(q1[s])*8;
        unsigned d = 0;
        for (int l = 0; l < 8; l++) {
            const double c0 = a0[l] + k0[l], c1 = a1[l] + k1[l];
            const bool lt = c1 < c0;
            const double best = lt ? c1 : c0;
            NM[s*8 + l] = best;
            mn[l] = best < mn[l] ? best : mn[l];
            d |= static_cast<unsigned>(lt) << l;
        }
        dt[s] = static_cast<uint8_t>(d);
    }
    for (long long s = 0; s < S; s++)
        for (int l = 0; l < 8; l++) PM[s*8 + l] = NM[s*8 + l] - mn[l];
}

#ifdef RPPS_X86
RPPS_TARGET("avx2")
void acs_avx2(const int32_t *i0, const int32_t *i1, const int32_t *q0, const int32_t *q1, long long S, double *PM, double *NM,
              const double *COST, uint8_t *dt) {
    __m256d mnl = _mm256_set1_pd(INF), mnh = mnl;
    for (long long s = 0; s < S; s++) {
        const double *a0 = PM + static_cast<long long>(i0[s])*8, *a1 = PM + static_cast<long long>(i1[s])*8;
        const double *k0 = COST + static_cast<long long>(q0[s])*8, *k1 = COST + static_cast<long long>(q1[s])*8;
        const __m256d c0l = _mm256_add_pd(_mm256_loadu_pd(a0), _mm256_loadu_pd(k0));
        const __m256d c0h = _mm256_add_pd(_mm256_loadu_pd(a0 + 4), _mm256_loadu_pd(k0 + 4));
        const __m256d c1l = _mm256_add_pd(_mm256_loadu_pd(a1), _mm256_loadu_pd(k1));
        const __m256d c1h = _mm256_add_pd(_mm256_loadu_pd(a1 + 4), _mm256_loadu_pd(k1 + 4));
        const __m256d ltl = _mm256_cmp_pd(c1l, c0l, _CMP_LT_OQ), lth = _mm256_cmp_pd(c1h, c0h, _CMP_LT_OQ);
        const __m256d bl = _mm256_blendv_pd(c0l, c1l, ltl), bh = _mm256_blendv_pd(c0h, c1h, lth);
        _mm256_storeu_pd(NM + s*8, bl);
        _mm256_storeu_pd(NM + s*8 + 4, bh);
        mnl = _mm256_min_pd(bl, mnl); // (best < mn ? best : mn, as the scalar loop)
        mnh = _mm256_min_pd(bh, mnh);
        dt[s] = static_cast<uint8_t>(_mm256_movemask_pd(ltl) | (_mm256_movemask_pd(lth) << 4));
    }
    for (long long s = 0; s < S; s++) {
        _mm256_storeu_pd(PM + s*8, _mm256_sub_pd(_mm256_loadu_pd(NM + s*8), mnl));
        _mm256_storeu_pd(PM + s*8 + 4, _mm256_sub_pd(_mm256_loadu_pd(NM + s*8 + 4), mnh));
    }
}

RPPS_TARGET("avx512f")
void acs_avx512(const int32_t *i0, const int32_t *i1, const int32_t *q0, const int32_t *q1, long long S, double *PM, double *NM,
                const double *COST, uint8_t *dt) {
    __m512d mn = _mm512_set1_pd(INF);
    for (long long s = 0; s < S; s++) {
        const double *a0 = PM + static_cast<long long>(i0[s])*8, *a1 = PM + static_cast<long long>(i1[s])*8;
        const double *k0 = COST + static_cast<long long>(q0[s])*8, *k1 = COST + static_cast<long long>(q1[s])*8;
        const __m512d c0 = _mm512_add_pd(_mm512_loadu_pd(a0), _mm512_loadu_pd(k0));
        const __m512d c1 = _mm512_add_pd(_mm512_loadu_pd(a1), _mm512_loadu_pd(k1));
        const __mmask8 lt = _mm512_cmp_pd_mask(c1, c0, _CMP_LT_OQ);
        const __m512d best = _mm512_mask_blend_pd(lt, c0, c1);
        _mm512_storeu_pd(NM + s*8, best);
        mn = _mm512_min_pd(best, mn);
        dt[s] = static_cast<uint8_t>(lt);
    }
    for (long long s = 0; s < S; s++) _mm512_storeu_pd(PM + s*8, _mm512_sub_pd(_mm512_loadu_pd(NM + s*8), mn));
}
#endif

using AcsFn = void (*)(const int32_t *, const int32_t *, const int32_t *, const int32_t *, long long, double *, double *,
                       const double *, uint8_t *);

// The widest the CPU has; RPPS_VITERBI_ISA = generic | avx2 | avx512 picks (the tests compare them)
AcsFn pick_acs() {
    const char *want = std::getenv("RPPS_VITERBI_ISA");
    const std::string w = want ? want : "";
#ifdef RPPS_X86
    if (w != "generic" && w != "avx2" && cpu().avx512f) return acs_avx512;
    if (w != "generic" && cpu().avx2) return acs_avx2;
#endif
    return acs_generic;
}

// One block of up to 8 sequences: x (nl, T, m) from path metrics p0 (S); pm_out (nl, S); dec (T, S) bytes
void viterbi_lanes(const Trellis &tr, const int32_t *i0, const int32_t *i1, const int32_t *q0, const int32_t *q1, AcsFn acs,
                   const double *x, long long T, long long nl, const double *p0, double *pm_out, uint8_t *dec) {
    const long long S = tr.S, C = tr.C, m = tr.m;
    // (all in one buffer, 64-byte aligned by hand: a std::vector's storage is not)
    std::vector<double> buf(static_cast<std::size_t>(2*S + C + m)*8 + 8);
    double *PM = reinterpret_cast<double *>((reinterpret_cast<std::uintptr_t>(buf.data()) + 63) & ~static_cast<std::uintptr_t>(63));
    double *NM = PM + S*8, *COST = NM + S*8, *X = COST + C*8;
    for (long long s = 0; s < S; s++)
        for (int l = 0; l < 8; l++) PM[s*8 + l] = p0[s];
    for (long long t = 0; t < T; t++) {
        for (long long i = 0; i < m; i++)
            for (long long l = 0; l < 8; l++) X[i*8 + l] = l < nl ? x[(l*T + t)*m + i] : 0.0;
        for (long long c = 0; c < C; c++) {
            double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (long long i = 0; i < m; i++) {
                const double tv = tr.tab[c*m + i];
                if (tr.metric == 0) {
                    for (int l = 0; l < 8; l++) { const double d = X[i*8 + l] - tv; acc[l] += d*d; }
                } else {
                    for (int l = 0; l < 8; l++) acc[l] += X[i*8 + l]*tv;
                }
            }
            for (int l = 0; l < 8; l++) COST[c*8 + l] = acc[l];
        }
        acs(i0, i1, q0, q1, S, PM, NM, COST, dec + t*S);
    }
    for (long long l = 0; l < nl; l++)
        for (long long s = 0; s < S; s++) pm_out[l*S + s] = PM[s*8 + l];
}

// W independent sequences (W, T, m), all from path metrics pm0 (S); end (W): the final state, -1 = the best one
py::tuple viterbi_batch(carray<double> x, carray<double> tab, int metric, carray<int32_t> pred, carray<int32_t> pat,
                        carray<double> pm0, carray<int64_t> end, int threads) {
    Trellis tr = make_trellis(tab, metric, pred, pat);
    check_shape(x, {-1, -1, tr.m}, "x");
    check_shape(pm0, {tr.S}, "pm0");
    const long long W = x.shape(0), T = x.shape(1);
    check_shape(end, {W}, "end");
    py::array_t<int32_t> states({W, T});
    py::array_t<uint8_t> branch({W, T});
    py::array_t<double> pm_out({W, static_cast<long long>(tr.S)});
    const double *xs = x.data(), *p0 = pm0.data();
    const int64_t *ends = end.data();
    int32_t *st = states.mutable_data();
    uint8_t *br = branch.mutable_data();
    double *pmo = pm_out.mutable_data();
    for (long long w = 0; w < W; w++)
        if (ends[w] >= tr.S) throw std::invalid_argument("end state out of range");
    if (tr.P == 2 && W > 1 && static_cast<unsigned long long>(T)*tr.S <= (1ULL << 30) && !std::getenv("RPPS_NO_LANES")) {
        const AcsFn acs = pick_acs();
        std::vector<int32_t> i0(tr.S), i1(tr.S), q0(tr.S), q1(tr.S);
        for (int s = 0; s < tr.S; s++) { i0[s] = tr.pred[2*s]; i1[s] = tr.pred[2*s + 1]; q0[s] = tr.pat[2*s]; q1[s] = tr.pat[2*s + 1]; }
        {
        py::gil_scoped_release nogil;
        parallel_for((W + 7)/8, threads, [&](long long b) {
            const long long nl = std::min<long long>(8, W - b*8);
            std::vector<uint8_t> dec(static_cast<std::size_t>(T)*tr.S);
            viterbi_lanes(tr, i0.data(), i1.data(), q0.data(), q1.data(), acs, xs + b*8*T*tr.m, T, nl, p0, pmo + b*8*tr.S, dec.data());
            for (long long l = 0; l < nl; l++) {
                const long long w = b*8 + l;
                const double *pm = pmo + w*tr.S;
                int e = static_cast<int>(ends[w]);
                if (e < 0) {
                    double best = INF; e = 0;
                    for (int s = 0; s < tr.S; s++) if (pm[s] < best) { best = pm[s]; e = s; }
                }
                int s = e; // the path back, from this sequence's decisions
                for (long long t = T - 1; t >= 0; t--) {
                    const int j = (dec[t*tr.S + s] >> l) & 1;
                    st[w*T + t] = s;
                    br[w*T + t] = static_cast<uint8_t>(j);
                    s = tr.pred[static_cast<long long>(s)*2 + j];
                }
            }
        });
        }
        return py::make_tuple(states, branch, pm_out);
    }
    {
        py::gil_scoped_release nogil;
        parallel_for(W, threads, [&](long long w) {
            std::vector<uint8_t> dec(static_cast<std::size_t>(T)*tr.S);
            double *pm = pmo + w*tr.S;
            std::copy(p0, p0 + tr.S, pm);
            tr.forward(xs + w*T*tr.m, T, pm, dec.data());
            int e = static_cast<int>(ends[w]);
            if (e < 0) {
                double b = INF; e = 0;
                for (int s = 0; s < tr.S; s++) if (pm[s] < b) { b = pm[s]; e = s; }
            }
            if (T > 0) tr.traceback(dec.data(), T, e, st + w*T, br + w*T);
        });
    }
    return py::make_tuple(states, branch, pm_out);
}

// ---------------------------------------------------------------- SISO (forward-backward)
// numpy's logaddexp, so the results match the Python reference (rpps/code/types/trellis.py: no NaN reaches here, and
// the metrics are finite or -inf)
inline double logaddexp(double x, double y) {
    if (x == y) return x + 0.6931471805599453;
    const double d = x - y;
    return d > 0 ? x + std::log1p(std::exp(-d)) : y + std::log1p(std::exp(d));
}

template <bool ML>
inline double combine(double x, double y) { return ML ? (x < y ? y : x) : logaddexp(x, y); }

// Metrics less the largest, where there is one
inline void normalise(double *v, long long n) {
    double mx = v[0];
    for (long long i = 1; i < n; i++) mx = mx < v[i] ? v[i] : mx;
    if (mx > -INF)
        for (long long i = 0; i < n; i++) v[i] -= mx;
}

struct Siso {
    int P, S, M, C, m, metric;          // metric -1: x is the label metrics; 0: -|x - tab|^2; 1: x . tab
    double scale;
    const int32_t *next, *label;        // (P, S, M)
    const int32_t *pred, *pred_in;      // (P, S, M) of a regular trellis
    std::vector<int32_t> pred_label;    // (P, S, 2) of a binary regular one
    const double *tab;                  // (C, m)

    // The metric of each label at a step
    void costs(const double *x, double *cost) const {
        if (metric < 0) {
            for (long long c = 0; c < C; c++) cost[c] = x[c]*scale;
            return;
        }
        for (long long c = 0; c < C; c++) {
            const double *t = tab + static_cast<std::size_t>(c)*m;
            double acc = 0.0;
            if (metric == 0) {
                for (long long i = 0; i < m; i++) { const double d = x[i] - t[i]; acc += d*d; }
                cost[c] = acc*-scale;
            } else {
                for (long long i = 0; i < m; i++) acc += x[i]*t[i];
                cost[c] = acc*scale;
            }
        }
    }
};

// Two branches into and out of every state (a binary code), no priors, no label posteriors: the states gathered from
// their two predecessors. NS: the state count when known at compile time (the loops unroll), else 0
template <bool ML, int NS>
struct Binary {
    const Siso &tr;
    void forward(long long p, const double *cost, const double *, const double *a, double *an) const {
        const long long S = NS ? NS : tr.S;
        const int32_t *ps = tr.pred + p*S*2, *pl = tr.pred_label.data() + p*S*2;
        for (long long s = 0; s < S; s++)
            an[s] = combine<ML>(a[ps[2*s]] + cost[pl[2*s]], a[ps[2*s + 1]] + cost[pl[2*s + 1]]);
        normalise(an, S);
    }
    // b: the metrics after the step, nb: before it; a, app: the forward metrics before it and the posteriors asked for
    void backward(long long p, const double *cost, const double *, const double *b, double *nb, const double *a, double *app,
                  double *) const {
        const long long S = NS ? NS : tr.S;
        const int32_t *nx = tr.next + p*S*2, *lb = tr.label + p*S*2;
        double r0 = -INF, r1 = -INF;
        for (long long s = 0; s < S; s++) {
            const double g0 = cost[lb[2*s]], g1 = cost[lb[2*s + 1]], b0 = b[nx[2*s]], b1 = b[nx[2*s + 1]];
            if (app) {
                const double m0 = a[s] + g0 + b0, m1 = a[s] + g1 + b1;
                r0 = s ? combine<ML>(r0, m0) : m0;
                r1 = s ? combine<ML>(r1, m1) : m1;
            }
            nb[s] = combine<ML>(g0 + b0, g1 + b1);
        }
        normalise(nb, S);
        if (app) {
            app[0] = r0; app[1] = r1;
            normalise(app, 2);
        }
    }
};

// Any trellis: M branches out of each state, any number into it
template <bool ML>
struct General {
    const Siso &tr;
    void forward(long long p, const double *cost, const double *prior, const double *a, double *an) const {
        const long long S = tr.S, M = tr.M;
        const int32_t *nx = tr.next + p*S*M, *lb = tr.label + p*S*M;
        for (long long s = 0; s < S; s++) an[s] = -INF;
        for (long long s = 0; s < S; s++)
            for (long long u = 0; u < M; u++) {
                double g = cost[lb[s*M + u]];
                if (prior) g += prior[u];
                const long long d = nx[s*M + u];
                an[d] = combine<ML>(an[d], a[s] + g);
            }
        normalise(an, S);
    }
    // app (M) and lab (C): posteriors of the step, either null
    void backward(long long p, const double *cost, const double *prior, const double *b, double *nb, const double *a,
                  double *app, double *lab) const {
        const long long S = tr.S, M = tr.M;
        const int32_t *nx = tr.next + p*S*M, *lb = tr.label + p*S*M;
        if (app) for (long long u = 0; u < M; u++) app[u] = -INF;
        if (lab) for (long long c = 0; c < tr.C; c++) lab[c] = -INF;
        for (long long s = 0; s < S; s++) {
            double best = -INF;
            for (long long u = 0; u < M; u++) {
                const long long c = lb[s*M + u];
                double g = cost[c];
                if (prior) g += prior[u];
                const double nxt = b[nx[s*M + u]];
                best = combine<ML>(best, g + nxt);
                if (app) {
                    const double v = a[s] + g + nxt;
                    app[u] = combine<ML>(app[u], v);
                    if (lab) lab[c] = combine<ML>(lab[c], v);
                }
            }
            nb[s] = best;
        }
        normalise(nb, S);
        if (app) normalise(app, M);
        if (lab) normalise(lab, tr.C);
    }
};

// One word: x (T, m), prior (T, M) or null, alpha / beta (S) in and out, app (T, M), lab (T, C) or null.
// work: (T + 1) S + T C + 2 S doubles
template <typename Step>
void siso_word(const Siso &tr, const Step &step, long long T, long long wrap, const double *x, const double *prior,
               double *alpha, double *beta, double *app, double *lab, double *work) {
    const long long S = tr.S, M = tr.M, C = tr.C, m = tr.m, P = tr.P;
    double *al = work, *cost = al + (T + 1)*S, *b = cost + T*C, *nb = b + S;
    for (long long t = 0; t < T; t++) tr.costs(x + t*m, cost + t*C);
    const auto pri = [&](long long t) { return prior ? prior + t*M : nullptr; };
    std::copy(alpha, alpha + S, al);
    std::copy(beta, beta + S, b);
    if (wrap) { // A circular block: each end warmed up on the other
        for (long long t = T - wrap; t < T; t++) {
            step.forward(t % P, cost + t*C, pri(t), al, nb);
            std::copy(nb, nb + S, al);
        }
        for (long long t = wrap - 1; t >= 0; t--) {
            step.backward(t % P, cost + t*C, pri(t), b, nb, nullptr, nullptr, nullptr);
            std::copy(nb, nb + S, b);
        }
    }
    for (long long t = 0; t < T; t++) step.forward(t % P, cost + t*C, pri(t), al + t*S, al + (t + 1)*S);
    std::copy(al + T*S, al + (T + 1)*S, alpha);
    double *cur = b, *spare = nb;
    for (long long t = T - 1; t >= 0; t--) {
        step.backward(t % P, cost + t*C, pri(t), cur, spare, al + t*S, app + t*M, lab ? lab + t*C : nullptr);
        std::swap(cur, spare);
    }
    std::copy(cur, cur + S, beta);
}

py::tuple siso(carray<double> x, carray<double> tab, int metric, double scale, carray<int32_t> next, carray<int32_t> label,
               int C, carray<int32_t> pred, carray<int32_t> pred_in, carray<double> prior, carray<double> alpha0,
               carray<double> beta0, long long wrap, bool maxlog, bool labels, int threads) {
    check_shape(x, {-1, -1, -1}, "x");
    check_shape(next, {-1, -1, -1}, "next");
    const long long W = x.shape(0), T = x.shape(1);
    Siso tr{static_cast<int>(next.shape(0)), static_cast<int>(next.shape(1)), static_cast<int>(next.shape(2)), C,
            static_cast<int>(x.shape(2)), metric, scale, next.data(), nullptr, nullptr, nullptr, {}, nullptr};
    const int P = tr.P, S = tr.S, M = tr.M;
    if (P < 1 || S < 1 || M < 1 || C < 1) throw std::invalid_argument("empty trellis");
    check_shape(label, {P, S, M}, "label");
    tr.label = label.data();
    if (metric < -1 || metric > 1) throw std::invalid_argument("unknown metric");
    if (metric < 0) {
        if (tr.m != C) throw std::invalid_argument("x: one metric per label");
    } else {
        check_shape(tab, {C, tr.m}, "tab");
        tr.tab = tab.data();
    }
    for (py::ssize_t i = 0; i < next.size(); i++)
        if (next.data()[i] < 0 || next.data()[i] >= S || label.data()[i] < 0 || label.data()[i] >= C)
            throw std::invalid_argument("trellis tables out of range");
    const bool regular = pred.size() > 0;
    if (regular) {
        check_shape(pred, {P, S, M}, "pred");
        check_shape(pred_in, {P, S, M}, "pred_in");
        for (py::ssize_t i = 0; i < pred.size(); i++)
            if (pred.data()[i] < 0 || pred.data()[i] >= S || pred_in.data()[i] < 0 || pred_in.data()[i] >= M)
                throw std::invalid_argument("trellis predecessors out of range");
    }
    const bool has_prior = prior.size() > 0;
    if (has_prior) check_shape(prior, {W, T, M}, "prior");
    check_shape(alpha0, {W, S}, "alpha");
    check_shape(beta0, {W, S}, "beta");
    if (wrap < 0 || wrap > T) throw std::invalid_argument("wrap out of range");
    py::array_t<double> app({W, T, static_cast<long long>(M)});
    py::array_t<double> lab({labels ? W : 0, labels ? T : 0, static_cast<long long>(C)});
    py::array_t<double> alpha({W, static_cast<long long>(S)}), beta({W, static_cast<long long>(S)});
    std::copy(alpha0.data(), alpha0.data() + W*S, alpha.mutable_data());
    std::copy(beta0.data(), beta0.data() + W*S, beta.mutable_data());
    const bool binary = regular && M == 2 && !has_prior && !labels;
    if (binary) {
        tr.pred = pred.data();
        tr.pred_label.resize(static_cast<std::size_t>(P)*S*2);
        for (long long i = 0; i < static_cast<long long>(P)*S*2; i++) {
            const long long p = i/(S*2);
            tr.pred_label[i] = tr.label[(p*S + tr.pred[i])*2 + pred_in.data()[i]];
        }
    }
    const double *xs = x.data(), *pr = has_prior ? prior.data() : nullptr;
    double *ap = app.mutable_data(), *lp = labels ? lab.mutable_data() : nullptr;
    double *al = alpha.mutable_data(), *be = beta.mutable_data();
    {
        py::gil_scoped_release nogil;
        // Words handed out in chunks of work (about 128k max-log branches, a quarter of that log-MAP), so short ones don't
        // cost a hand-over each
        const long long per = std::max<long long>(1, (maxlog ? 1 << 17 : 1 << 15)/std::max<long long>(1, T*S*M));
        const long long chunks = (W + per - 1)/per;
        const auto run = [&](const auto &step) {
            parallel_for(chunks, threads, [&](long long k) {
                std::vector<double> work(static_cast<std::size_t>((T + 1)*S + T*C + 2*S));
                for (long long w = k*per; w < std::min(W, (k + 1)*per); w++)
                    siso_word(tr, step, T, wrap, xs + w*T*tr.m, pr ? pr + w*T*M : nullptr, al + w*S, be + w*S, ap + w*T*M,
                              lp ? lp + w*T*C : nullptr, work.data());
            });
        };
        if (binary) {
            if (maxlog) {
                if (S == 8) run(Binary<true, 8>{tr});
                else if (S == 16) run(Binary<true, 16>{tr});
                else run(Binary<true, 0>{tr});
            } else {
                run(Binary<false, 0>{tr});
            }
        } else if (maxlog) {
            run(General<true>{tr});
        } else {
            run(General<false>{tr});
        }
    }
    return py::make_tuple(app, lab, alpha, beta);
}

} // namespace

void register_trellis(py::module_ &m) {
    m.def("viterbi_forward", &viterbi_forward, "viterbi_forward(x (T, m), tab (C, m), metric, pred (S, P), pat (S, P), pm (S)) -> (dec (T, S), pm)",
          py::arg("x"), py::arg("tab"), py::arg("metric"), py::arg("pred"), py::arg("pat"), py::arg("pm"));
    m.def("viterbi_traceback", &viterbi_traceback, "viterbi_traceback(dec (T, S), pred (S, P), end) -> (states (T), branch (T))",
          py::arg("dec"), py::arg("pred"), py::arg("end"));
    m.def("viterbi_batch", &viterbi_batch, "viterbi_batch(x (W, T, m), tab, metric, pred, pat, pm0 (S), end (W), threads) -> (states (W, T), branch (W, T), pm (W, S))",
          py::arg("x"), py::arg("tab"), py::arg("metric"), py::arg("pred"), py::arg("pat"), py::arg("pm0"), py::arg("end"), py::arg("threads") = 0);
    m.def("siso", &siso, "siso(x (W, T, m), tab (C, m), metric, scale, next (P, S, M), label, C, pred (P, S, M) or empty, "
                         "pred_in, prior (W, T, M) or empty, alpha (W, S), beta (W, S), wrap, maxlog, labels, threads) -> "
                         "(inputs (W, T, M), labels (W, T, C), alpha (W, S), beta (W, S))",
          py::arg("x"), py::arg("tab"), py::arg("metric"), py::arg("scale"), py::arg("next"), py::arg("label"), py::arg("C"),
          py::arg("pred"), py::arg("pred_in"), py::arg("prior"), py::arg("alpha"), py::arg("beta"), py::arg("wrap"),
          py::arg("maxlog"), py::arg("labels"), py::arg("threads") = 0);
}

} // namespace rpps
