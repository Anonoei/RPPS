// The hot loops by the names the kernels call, from the build this CPU can run (hot_loops.hpp). RPPS_SIMD=0 in the
// environment: the plain build, to compare the two
#pragma once

#include "common.hpp"
#include "hot_table.hpp"
#include "simd.hpp"

#include <cstdlib>

namespace rpps {

inline const Hot &hot() {
    static const Hot &h = []() -> const Hot & {
#ifdef RPPS_X86
        const char *env = std::getenv("RPPS_SIMD");
        if (cpu().avx2 && cpu().fma && !(env && env[0] == '0')) return hot_avx2;
#endif
        return hot_base;
    }();
    return h;
}

inline const float *flat(const cf32 *x) { return reinterpret_cast<const float *>(x); }
inline const double *flat(const cf64 *x) { return reinterpret_cast<const double *>(x); }

inline void dot_back(const cf32 *x, const double *h, long long nh, float *re, float *im) { hot().dot_back(flat(x), h, nh, re, im); }
inline void correlate_run(const cf64 *y, const cf64 *pre, long long L, long long n, cf64 *c) {
    hot().correlate_run(flat(y), flat(pre), L, n, reinterpret_cast<double *>(c));
}
inline void mmf_row(double off, double sps, double beta, const double *lag, const double *ca, const double *sa, const double *cb,
                    const double *sb, double s_a, double c_a, double s_b, double c_b, long long L, double *w) {
    hot().mmf_row(off, sps, beta, lag, ca, sa, cb, sb, s_a, c_a, s_b, c_b, L, w);
}
inline void mmf_dot(const float *x, const double *w, long long L, double *e, double *re, double *im) { hot().mmf_dot_f(x, w, L, e, re, im); }
inline void mmf_dot(const double *x, const double *w, long long L, double *e, double *re, double *im) { hot().mmf_dot_d(x, w, L, e, re, im); }
inline double em_step(const double *dp, const double *dmin, long long L, long long P, double inv, double *s, double *t) {
    return hot().em_step(dp, dmin, L, P, inv, s, t);
}
inline void tile_distances(const cf64 *y, const cf64 *pts, long long T, long long P, double *dp, double *dmin) {
    hot().tile_distances(flat(y), flat(pts), T, P, dp, dmin);
}
inline void tile_distances_w(const cf64 *y, const double *wt, const cf64 *pts, long long T, long long P, double *dp, double *dmin) {
    hot().tile_distances_w(flat(y), wt, flat(pts), T, P, dp, dmin);
}
inline void tile_terms(const double *dp, const double *dmin, long long T, long long P, double inv, double *ep) {
    hot().tile_terms(dp, dmin, T, P, inv, ep);
}
inline void read_complex(const float *buf, const float *tab2, long long taps, int nph, double pos0, double step, long long k0,
                         long long k1, float *out) {
    hot().read_complex(buf, tab2, taps, nph, pos0, step, k0, k1, out);
}
inline void read_real(const float *buf, const float *tab, long long taps, int nph, double pos0, double step, long long k0,
                      long long k1, float *out) {
    hot().read_real(buf, tab, taps, nph, pos0, step, k0, k1, out);
}
inline float best_word(const float *t, const float *w, long long M, long long n2) { return hot().best_word(t, w, M, n2); }

} // namespace rpps
