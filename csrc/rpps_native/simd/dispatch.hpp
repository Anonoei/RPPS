// The hot loops of the build this CPU runs: hot().<name>(...) (loops.inl; chosen at the first call, so RPPS_SIMD for them is
// the process's). The few below also turn complex arrays into the interleaved floats the loops take
#pragma once

#include "core/common.hpp"
#include "simd/cpu.hpp"
#include "simd/table.hpp"

namespace rpps {

inline const Hot &hot() {
    static const Hot &h = []() -> const Hot & {
#ifdef RPPS_X86
        if (simd_level() >= Simd::avx2 && cpu().fma) return hot_avx2;
#endif
        return hot_generic;
    }();
    return h;
}

inline const float *flat(const cf32 *x) { return reinterpret_cast<const float *>(x); }
inline const double *flat(const cf64 *x) { return reinterpret_cast<const double *>(x); }

inline void fir_run(const cf32 *x, const double *h, long long nh, long long count, long long step, cf32 *out, long long stride) {
    hot().fir_run(flat(x), h, nh, count, step, reinterpret_cast<float *>(out), stride);
}
inline void lane_sum(const float *x, long long stride, const float *h, long long n, long long taps, float *out) {
    hot().lane_sum(x, stride, h, n, taps, out);
}
inline void rotate_run(const cf32 *x, long long n, double ph, double w, cf32 *out) {
    hot().rotate_run(flat(x), n, ph, w, reinterpret_cast<float *>(out));
}
inline void fft_lanes(const cf32 *x, long long n, const float *tw, const float *join, bool inverse, float *work, cf32 *out) {
    hot().fft_lanes(flat(x), n, tw, join, inverse, work, reinterpret_cast<float *>(out));
}
inline void fft_lanes(const cf64 *x, long long n, const double *tw, const double *join, bool inverse, double *work, cf64 *out) {
    hot().fft_lanes_d(flat(x), n, tw, join, inverse, work, reinterpret_cast<double *>(out));
}
inline void correlate_run(const cf32 *y, const cf32 *pre, long long L, long long n, cf32 *c) {
    hot().correlate_run(flat(y), flat(pre), L, n, reinterpret_cast<float *>(c));
}
inline void mmf_dot(const float *x, const double *w, long long L, double *e, double *re, double *im) { hot().mmf_dot_f(x, w, L, e, re, im); }
inline void mmf_dot(const double *x, const double *w, long long L, double *e, double *re, double *im) { hot().mmf_dot_d(x, w, L, e, re, im); }
inline void tile_distances(const cf64 *y, const cf64 *pts, long long T, long long P, double *dp, double *dmin) {
    hot().tile_distances(flat(y), flat(pts), T, P, dp, dmin);
}
inline void tile_distances_w(const cf64 *y, const double *wt, const cf64 *pts, long long T, long long P, double *dp, double *dmin) {
    hot().tile_distances_w(flat(y), wt, flat(pts), T, P, dp, dmin);
}

} // namespace rpps
