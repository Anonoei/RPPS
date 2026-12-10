// Viterbi decoders (rpps/code/types/viterbi.py, fsm.py). Generic over the code: Python hands over a trellis's tables.
#include "core/common.hpp"
#include "core/parallel.hpp"
#include "core/math.hpp"
#include "simd/cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace rpps::viterbi {

namespace {

// ---------------------------------------------------------------- Viterbi, one sequence, a butterfly trellis
// A feed-forward code's states: s and s + S/2 both come from 2s (branch 0) and 2s + 1 (branch 1), so four butterflies'
// predecessor metrics are two contiguous loads. The arithmetic is Trellis::forward's (adds, a compare, a select, a
// minimum), so the decisions are the same. Up to four patterns (rate 1/2) a step's costs sit in one register.
#ifdef RPPS_X86
template <bool PERMUTE>
RPPS_TARGET("avx2")
void butterfly_avx2(long long S, int C, int m, int metric, const int32_t *pat, const double *tab, const double *x,
                    long long T, double *pm, uint8_t *dec) {
    const long long H = S/2;
    const uint32_t spread[16] = {0x00000000, 0x00000001, 0x00000100, 0x00000101, 0x00010000, 0x00010001, 0x00010100,
                                 0x00010101, 0x01000000, 0x01000001, 0x01000100, 0x01000101, 0x01010000, 0x01010001,
                                 0x01010100, 0x01010101}; // bit l of a mask -> byte l
    // For each state, which cost each branch takes: as a register permutation (pairs of 32-bit lanes) or gather indices
    const int W = PERMUTE ? 8 : 4;
    std::vector<int32_t> idx(static_cast<std::size_t>(2*S/4*W));
    for (long long s = 0; s < S; s++)
        for (int j = 0; j < 2; j++) {
            int32_t *at = idx.data() + (s/4*2 + j)*W;
            const int32_t q = pat[s*2 + j];
            if (PERMUTE) { at[(s % 4)*2] = 2*q; at[(s % 4)*2 + 1] = 2*q + 1; }
            else at[s % 4] = q;
        }
    std::vector<double> cost(std::max(C, 4)), other(static_cast<std::size_t>(S));
    double *now = pm, *next = other.data();
    for (long long t = 0; t < T; t++) {
        for (int c = 0; c < C; c++) cost[c] = branch_sum(x + t*m, tab + static_cast<std::size_t>(c)*m, m, metric);
        const __m256d all = _mm256_loadu_pd(cost.data());
        const auto take = [&](long long group, int j) RPPS_TARGET("avx2") {
            const int32_t *at = idx.data() + (group*2 + j)*W;
            if constexpr (PERMUTE)
                return _mm256_castps_pd(_mm256_permutevar8x32_ps(_mm256_castpd_ps(all),
                                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(at))));
            else
                return _mm256_i32gather_pd(cost.data(), _mm_loadu_si128(reinterpret_cast<const __m128i *>(at)), 8);
        };
        __m256d mn = _mm256_set1_pd(INF);
        uint8_t *dt = dec + t*S;
        for (long long k = 0; k < H; k += 4) {
            const __m256d u = _mm256_loadu_pd(now + 2*k), v = _mm256_loadu_pd(now + 2*k + 4);
            const __m256d even = _mm256_permute4x64_pd(_mm256_unpacklo_pd(u, v), 0xD8);
            const __m256d odd = _mm256_permute4x64_pd(_mm256_unpackhi_pd(u, v), 0xD8);
            for (long long half = 0; half < 2; half++) {
                const long long s = k + half*H;
                const __m256d c0 = _mm256_add_pd(even, take(s/4, 0)), c1 = _mm256_add_pd(odd, take(s/4, 1));
                const __m256d lt = _mm256_cmp_pd(c1, c0, _CMP_LT_OQ);
                const __m256d best = _mm256_blendv_pd(c0, c1, lt);
                _mm256_storeu_pd(next + s, best);
                mn = _mm256_min_pd(best, mn);
                std::memcpy(dt + s, &spread[_mm256_movemask_pd(lt)], 4);
            }
        }
        __m128d low = _mm_min_pd(_mm256_castpd256_pd128(mn), _mm256_extractf128_pd(mn, 1));
        const __m256d least = _mm256_set1_pd(_mm_cvtsd_f64(_mm_min_sd(low, _mm_unpackhi_pd(low, low))));
        for (long long s = 0; s < S; s += 4) _mm256_storeu_pd(next + s, _mm256_sub_pd(_mm256_loadu_pd(next + s), least));
        std::swap(now, next);
    }
    if (now != pm) std::copy(now, now + S, pm);
}
#endif

// ---------------------------------------------------------------- Viterbi
// A step t has m inputs x[t]. Branch j into state s comes from pred[s][j] and sends pattern pat[s][j]; the
// pattern's cost is, by `metric`: 0 the squared distance sum_i (x_i - tab[c][i])^2 (amplitudes), 1 the dot product
// sum_i x_i tab[c][i] (LLRs against the pattern's 1 bits). The first of equal survivors wins, as numpy's argmin.
struct Trellis {
    int S, P, C, m, metric;
    const int32_t *pred, *pat;
    const double *tab;

    // The layout `butterfly_avx2` and `traceback` have a short way for
    bool butterfly() const {
        if (P != 2 || S < 8 || (S & (S - 1))) return false;
        for (int s = 0; s < S; s++)
            if (pred[s*2] != 2*(s & (S/2 - 1)) || pred[s*2 + 1] != pred[s*2] + 1) return false;
        return true;
    }

    void costs(const double *x, double *cost) const {
        for (int c = 0; c < C; c++) cost[c] = branch_sum(x, tab + static_cast<std::size_t>(c)*m, m, metric);
    }

    // T steps from path metrics pm (S, updated): decisions dec (T, S)
    void forward(const double *x, long long T, double *pm, uint8_t *dec) const {
#ifdef RPPS_X86
        if (simd_level() >= Simd::avx2 && butterfly()) {
            const auto step = C <= 4 ? butterfly_avx2<true> : butterfly_avx2<false>;
            step(S, C, m, metric, pat, tab, x, T, pm, dec);
            return;
        }
#endif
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
        const bool twos = butterfly();
        for (long long t = T - 1; t >= 0; t--) {
            const int j = dec[t*S + s];
            states[t] = s;
            branch[t] = static_cast<uint8_t>(j);
            s = twos ? ((s & (S/2 - 1)) << 1) | j : pred[s*P + j]; // (no second load in the chain)
        }
    }
};

// The state a path ends in: `end`, or with -1 the one of the best metric
int end_state(const double *pm, int S, int64_t end) {
    if (end >= 0) return static_cast<int>(end);
    double best = INF; int e = 0;
    for (int s = 0; s < S; s++) if (pm[s] < best) { best = pm[s]; e = s; }
    return e;
}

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
        uint8_t most = 0; // (a branch a byte costs more than the path back: take the largest)
        for (long long i = 0; i < T*S; i++) most = std::max(most, dec.data()[i]);
        if (most >= P) throw std::invalid_argument("decision out of range");
        tr.traceback(dec.data(), T, end, states.mutable_data(), branch.mutable_data());
    }
    return py::make_tuple(states, branch);
}

// ---------------------------------------------------------------- Viterbi, eight (or four) sequences side by side
// The trellis tables are the same for every sequence, so a state's two predecessor metrics are one contiguous load of 8
// lanes (no gathers) and a state's add-compare-select is a few vector operations on 8 sequences. The decisions of the 8
// lanes are one byte (bit l: lane l took branch 1). The arithmetic is Trellis::forward's, operation for operation (adds, a
// compare, a select, a minimum: nothing a vector unit rounds differently), so the bits are the same.
// One step of states, three ways: plain loops (a compiler vectorizes them for whatever it targets: NEON, SSE2...), AVX2,
// AVX-512. PM, NM (S, 8) path metrics before and after, COST (C, 8) the step's branch costs, dt (S) the decisions;
// PM becomes NM less each lane's best.
template <int NL>
void acs_generic(const int32_t *i0, const int32_t *i1, const int32_t *q0, const int32_t *q1, long long S, double *PM,
                 double *NM, const double *COST, uint8_t *dt) {
    double mn[NL];
    for (int l = 0; l < NL; l++) mn[l] = INF;
    for (long long s = 0; s < S; s++) {
        const double *a0 = PM + static_cast<long long>(i0[s])*NL, *a1 = PM + static_cast<long long>(i1[s])*NL;
        const double *k0 = COST + static_cast<long long>(q0[s])*NL, *k1 = COST + static_cast<long long>(q1[s])*NL;
        unsigned d = 0;
        for (int l = 0; l < NL; l++) {
            const double c0 = a0[l] + k0[l], c1 = a1[l] + k1[l];
            const bool lt = c1 < c0;
            const double best = lt ? c1 : c0;
            NM[s*NL + l] = best;
            mn[l] = best < mn[l] ? best : mn[l];
            d |= static_cast<unsigned>(lt) << l;
        }
        dt[s] = static_cast<uint8_t>(d);
    }
    for (long long s = 0; s < S; s++)
        for (int l = 0; l < NL; l++) PM[s*NL + l] = NM[s*NL + l] - mn[l];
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

// Four sequences, one register: a batch of up to four costs about half of eight lanes'
RPPS_TARGET("avx2")
void acs_avx2_4(const int32_t *i0, const int32_t *i1, const int32_t *q0, const int32_t *q1, long long S, double *PM,
                double *NM, const double *COST, uint8_t *dt) {
    __m256d mn = _mm256_set1_pd(INF);
    for (long long s = 0; s < S; s++) {
        const __m256d c0 = _mm256_add_pd(_mm256_loadu_pd(PM + static_cast<long long>(i0[s])*4),
                                         _mm256_loadu_pd(COST + static_cast<long long>(q0[s])*4));
        const __m256d c1 = _mm256_add_pd(_mm256_loadu_pd(PM + static_cast<long long>(i1[s])*4),
                                         _mm256_loadu_pd(COST + static_cast<long long>(q1[s])*4));
        const __m256d lt = _mm256_cmp_pd(c1, c0, _CMP_LT_OQ);
        const __m256d best = _mm256_blendv_pd(c0, c1, lt);
        _mm256_storeu_pd(NM + s*4, best);
        mn = _mm256_min_pd(best, mn);
        dt[s] = static_cast<uint8_t>(_mm256_movemask_pd(lt));
    }
    for (long long s = 0; s < S; s++) _mm256_storeu_pd(PM + s*4, _mm256_sub_pd(_mm256_loadu_pd(NM + s*4), mn));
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

// The step for NL (4 or 8) sequences side by side, of the vector level in use
template <int NL>
AcsFn pick_acs() {
#ifdef RPPS_X86
    const Simd level = simd_level();
    if (NL == 4 && level >= Simd::avx2) return acs_avx2_4;
    if (NL == 8 && level == Simd::avx512) return acs_avx512;
    if (NL == 8 && level == Simd::avx2) return acs_avx2;
#endif
    return acs_generic<NL>;
}

// One block of up to NL sequences: x (nl, T, m) from path metrics p0 (S); pm_out (nl, S); dec (T, S) bytes
template <int NL>
void viterbi_lanes(const Trellis &tr, const int32_t *i0, const int32_t *i1, const int32_t *q0, const int32_t *q1, AcsFn acs,
                   const double *x, long long T, long long nl, const double *p0, double *pm_out, uint8_t *dec) {
    const long long S = tr.S, C = tr.C, m = tr.m;
    // (all in one buffer, 64-byte aligned by hand: a std::vector's storage is not)
    std::vector<double> buf(static_cast<std::size_t>(2*S + C + m)*NL + 8);
    double *PM = reinterpret_cast<double *>((reinterpret_cast<std::uintptr_t>(buf.data()) + 63) & ~static_cast<std::uintptr_t>(63));
    double *NM = PM + S*NL, *COST = NM + S*NL, *X = COST + C*NL;
    for (long long s = 0; s < S; s++)
        for (int l = 0; l < NL; l++) PM[s*NL + l] = p0[s];
    for (long long t = 0; t < T; t++) {
        for (long long i = 0; i < m; i++)
            for (long long l = 0; l < NL; l++) X[i*NL + l] = l < nl ? x[(l*T + t)*m + i] : 0.0;
        for (long long c = 0; c < C; c++) {
            double acc[NL] = {};
            for (long long i = 0; i < m; i++) {
                const double tv = tr.tab[c*m + i];
                if (tr.metric == 0) {
                    for (int l = 0; l < NL; l++) { const double d = X[i*NL + l] - tv; acc[l] += d*d; }
                } else {
                    for (int l = 0; l < NL; l++) acc[l] += X[i*NL + l]*tv;
                }
            }
            for (int l = 0; l < NL; l++) COST[c*NL + l] = acc[l];
        }
        acs(i0, i1, q0, q1, S, PM, NM, COST, dec + t*S);
    }
    for (long long l = 0; l < nl; l++)
        for (long long s = 0; s < S; s++) pm_out[l*S + s] = PM[s*NL + l];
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
        const AcsFn acs8 = pick_acs<8>(), acs4 = pick_acs<4>();
        std::vector<int32_t> i0(tr.S), i1(tr.S), q0(tr.S), q1(tr.S);
        for (int s = 0; s < tr.S; s++) { i0[s] = tr.pred[2*s]; i1[s] = tr.pred[2*s + 1]; q0[s] = tr.pat[2*s]; q1[s] = tr.pat[2*s + 1]; }
        {
        py::gil_scoped_release nogil;
        parallel_for((W + 7)/8, threads, [&](long long b) {
            const long long nl = std::min<long long>(8, W - b*8);
            std::vector<uint8_t> dec(static_cast<std::size_t>(T)*tr.S);
            const auto lanes = nl <= 4 ? viterbi_lanes<4> : viterbi_lanes<8>;
            lanes(tr, i0.data(), i1.data(), q0.data(), q1.data(), nl <= 4 ? acs4 : acs8, xs + b*8*T*tr.m, T, nl, p0,
                  pmo + b*8*tr.S, dec.data());
            for (long long l = 0; l < nl; l++) {
                const long long w = b*8 + l;
                int s = end_state(pmo + w*tr.S, tr.S, ends[w]); // the path back, from this sequence's decisions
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
            if (T > 0) tr.traceback(dec.data(), T, end_state(pm, tr.S, ends[w]), st + w*T, br + w*T);
        });
    }
    return py::make_tuple(states, branch, pm_out);
}

} // namespace

void bind(py::module_ &m) {
    m.def("viterbi_forward", &viterbi_forward, "viterbi_forward(x (T, m), tab (C, m), metric, pred (S, P), pat (S, P), pm (S)) -> (dec (T, S), pm)",
          py::arg("x"), py::arg("tab"), py::arg("metric"), py::arg("pred"), py::arg("pat"), py::arg("pm"));
    m.def("viterbi_traceback", &viterbi_traceback, "viterbi_traceback(dec (T, S), pred (S, P), end) -> (states (T), branch (T))",
          py::arg("dec"), py::arg("pred"), py::arg("end"));
    m.def("viterbi_batch", &viterbi_batch, "viterbi_batch(x (W, T, m), tab, metric, pred, pat, pm0 (S), end (W), threads) -> (states (W, T), branch (W, T), pm (W, S))",
          py::arg("x"), py::arg("tab"), py::arg("metric"), py::arg("pred"), py::arg("pat"), py::arg("pm0"), py::arg("end"), py::arg("threads") = 0);
}

} // namespace rpps::viterbi
