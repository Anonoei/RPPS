// The kernels' hot loops, built twice: for any CPU of the platform (loops_base.cpp) and with AVX2 (loops_avx2.cpp, whose
// flag setup.py adds on x86-64). RPPS_HOT names the build and RPPS_HOT_TABLE its table of
// function pointers (table.hpp), filled at the end; dispatch.hpp picks one at run time. One source for GCC, Clang and
// MSVC, which has no way to build a single function for another instruction set.
//
// Only plain loops over raw pointers and this file's static functions: an inline function of a library header compiled
// here with AVX2 could be the copy the linker keeps for everyone. The compiler fuses no multiply with an add, so both
// builds give the same bits, but for the resampler's reads: the AVX2 build asks for FMA there (madd8), a quarter faster
// with GCC, and its output differs from the plain build's in the last bits.
#include "simd/table.hpp"

#include <math.h>
#include <stdint.h>
#include <utility>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace rpps {
namespace RPPS_HOT {

#if defined(_MSC_VER)
#define RPPS_INLINE __forceinline
#else
#define RPPS_INLINE inline __attribute__((always_inline))
#endif

// Eight floats added and multiplied lane by lane: AVX2, else the compiler's vector types (SSE2, NEON), else an array. The
// reductions are written once on it, so every compiler vectorises them and folds the lanes in one order (floating point
// addition may not be reordered without fast-math, and a compiler left to a loop over partial sums often gives up).
// fold8: lanes 0, 2, 4, 6 sum to the return value, 1, 3, 5, 7 to *odd, high half onto low as a vector, then high pair onto
// low: lane by lane through memory costs more than the multiplies of a short filter
#if defined(__AVX2__)
typedef __m256 v8f;
static RPPS_INLINE v8f zero8() { return _mm256_setzero_ps(); }
static RPPS_INLINE v8f ld(const float *p) { return _mm256_loadu_ps(p); }
static RPPS_INLINE v8f add8(v8f a, v8f b) { return _mm256_add_ps(a, b); }
static RPPS_INLINE v8f sub8(v8f a, v8f b) { return _mm256_sub_ps(a, b); }
static RPPS_INLINE v8f all8(float a) { return _mm256_set1_ps(a); }
static RPPS_INLINE v8f mul8(v8f a, v8f b) { return _mm256_mul_ps(a, b); }
#if defined(__FMA__) || defined(_MSC_VER) // (MSVC's /arch:AVX2 includes it and defines no macro)
static RPPS_INLINE v8f max8(v8f a, v8f b) { return _mm256_max_ps(a, b); }
static inline v8f madd8(v8f sum, v8f a, v8f b) { return _mm256_fmadd_ps(a, b, sum); }
#else
static inline v8f madd8(v8f sum, v8f a, v8f b) { return add8(sum, mul8(a, b)); }
#endif
static RPPS_INLINE void store8(float *p, v8f a) { _mm256_storeu_ps(p, a); }
static inline float fold8(v8f a, float *odd) {
    __m128 w = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    w = _mm_add_ps(w, _mm_movehl_ps(w, w));
    *odd = _mm_cvtss_f32(_mm_shuffle_ps(w, w, 1));
    return _mm_cvtss_f32(w);
}
#elif defined(__GNUC__)
typedef float v8f __attribute__((vector_size(32), may_alias));
static RPPS_INLINE v8f zero8() { return v8f{}; }
static RPPS_INLINE v8f ld(const float *p) { v8f v; __builtin_memcpy(&v, p, sizeof v); return v; }
static RPPS_INLINE v8f add8(v8f a, v8f b) { return a + b; }
static RPPS_INLINE v8f sub8(v8f a, v8f b) { return a - b; }
static RPPS_INLINE v8f all8(float a) { return v8f{a, a, a, a, a, a, a, a}; }
static RPPS_INLINE v8f mul8(v8f a, v8f b) { return a*b; }
static inline v8f madd8(v8f sum, v8f a, v8f b) { return sum + a*b; }
static RPPS_INLINE v8f max8(v8f a, v8f b) { return a > b ? a : b; }
static RPPS_INLINE void store8(float *p, v8f a) { __builtin_memcpy(p, &a, sizeof a); }
static inline float fold8(v8f a, float *odd) {
    typedef float v4f __attribute__((vector_size(16)));
    v4f w = {a[0], a[1], a[2], a[3]}; const v4f u = {a[4], a[5], a[6], a[7]};
    w += u;
    *odd = w[1] + w[3];
    return w[0] + w[2];
}
#else
struct v8f { float v[8]; };
static RPPS_INLINE v8f zero8() { return v8f{}; }
static RPPS_INLINE v8f ld(const float *p) { v8f r; for (int i = 0; i < 8; i++) r.v[i] = p[i]; return r; }
static RPPS_INLINE v8f add8(v8f a, v8f b) { for (int i = 0; i < 8; i++) a.v[i] += b.v[i]; return a; }
static RPPS_INLINE v8f sub8(v8f a, v8f b) { for (int i = 0; i < 8; i++) a.v[i] -= b.v[i]; return a; }
static RPPS_INLINE v8f all8(float a) { v8f r; for (int i = 0; i < 8; i++) r.v[i] = a; return r; }
static RPPS_INLINE v8f mul8(v8f a, v8f b) { for (int i = 0; i < 8; i++) a.v[i] *= b.v[i]; return a; }
static inline v8f madd8(v8f sum, v8f a, v8f b) { return add8(sum, mul8(a, b)); }
static RPPS_INLINE v8f max8(v8f a, v8f b) { for (int i = 0; i < 8; i++) a.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return a; }
static RPPS_INLINE void store8(float *p, v8f a) { for (int i = 0; i < 8; i++) p[i] = a.v[i]; }
static inline float fold8(v8f a, float *odd) {
    const float *l = a.v;
    *odd = (l[1] + l[5]) + (l[3] + l[7]);
    return (l[0] + l[4]) + (l[2] + l[6]);
}
#endif

// sum_j h[j] * x[j'] with x walked backwards from `last`, in four partial sums of each part
static void dot_back(const float *x, const double *h, long long nh, float *re, float *im) {
    double ar[4] = {0, 0, 0, 0}, ai[4] = {0, 0, 0, 0};
    long long j = 0;
#ifdef __AVX2__
    __m256d vr = _mm256_setzero_pd(), vi = vr;
    const __m256i split = _mm256_setr_epi32(6, 4, 2, 0, 7, 5, 3, 1); // re of samples j .. j+3, then their im
    for (; j + 4 <= nh; j += 4) {
        const __m256 v = _mm256_permutevar8x32_ps(_mm256_loadu_ps(x - 2*(j + 3)), split);
        const __m256d c = _mm256_loadu_pd(h + j);
        vr = _mm256_add_pd(vr, _mm256_mul_pd(c, _mm256_cvtps_pd(_mm256_castps256_ps128(v))));
        vi = _mm256_add_pd(vi, _mm256_mul_pd(c, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1))));
    }
    _mm256_storeu_pd(ar, vr);
    _mm256_storeu_pd(ai, vi);
#else
    for (; j + 4 <= nh; j += 4)
        for (int i = 0; i < 4; i++) { ar[i] += h[j + i]*x[-2*(j + i)]; ai[i] += h[j + i]*x[-2*(j + i) + 1]; }
#endif
    double sr = (ar[0] + ar[2]) + (ar[1] + ar[3]), si = (ai[0] + ai[2]) + (ai[1] + ai[3]);
    for (; j < nh; j++) { sr += h[j]*x[-2*j]; si += h[j]*x[-2*j + 1]; }
    *re = static_cast<float>(sr); *im = static_cast<float>(si);
}

// out[k*stride] = the dot_back from x[k*step], k < count: the outputs of a decimator, or one phase of an interpolator. The
// loop over them is here so that it is not a call through the table each
static void fir_run(const float *x, const double *h, long long nh, long long count, long long step, float *out, long long stride) {
    for (long long k = 0; k < count; k++) dot_back(x + 2*k*step, h, nh, out + 2*k*stride, out + 2*k*stride + 1);
}

// out[j] = sum_p h[p n + j] x[p stride + j], j < n, p < taps (stride may be negative): the filter bank's sums (pfb.cpp)
static void lane_sum(const float *x, long long stride, const float *h, long long n, long long taps, float *out) {
    long long j = 0;
    for (; j + 16 <= n; j += 16) {
        v8f a0 = zero8(), a1 = zero8();
        for (long long p = 0; p < taps; p++) {
            const float *s = x + p*stride + j, *t = h + p*n + j;
            a0 = add8(a0, mul8(ld(s), ld(t)));
            a1 = add8(a1, mul8(ld(s + 8), ld(t + 8)));
        }
        store8(out + j, a0);
        store8(out + j + 8, a1);
    }
    for (; j < n; j++) {
        float a = 0;
        for (long long p = 0; p < taps; p++) a += x[p*stride + j]*h[p*n + j];
        out[j] = a;
    }
}

// c[j] = sum_k y[j+k] conj(pre[k]) for the positions j = 0 .. n-1, in single precision. The AVX2 build takes sixteen
// positions at a time, each adding its own terms in the same order as one alone: the same bits
static void correlate_run(const float *y, const float *pre, long long L, long long n, float *c) {
    long long j = 0;
#ifdef __AVX2__
    const __m256 odd = _mm256_setr_ps(0.f, -0.f, 0.f, -0.f, 0.f, -0.f, 0.f, -0.f); // the imaginary part's second product is taken off
    for (; j + 16 <= n; j += 16) {
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0; // (re, im) of four positions each
        for (long long k = 0; k < L; k++) {
            const __m256 pr = _mm256_set1_ps(pre[2*k]), pi = _mm256_set1_ps(pre[2*k + 1]);
            const float *s = y + 2*(j + k);
#define RPPS_TERM(a, at)                                                                                              \
    {                                                                                                                 \
        const __m256 v = _mm256_loadu_ps(s + at);                                                                     \
        a = _mm256_add_ps(a, _mm256_add_ps(_mm256_mul_ps(v, pr),                                                      \
                                           _mm256_xor_ps(_mm256_mul_ps(_mm256_permute_ps(v, 0xB1), pi), odd)));       \
    }
            RPPS_TERM(a0, 0)
            RPPS_TERM(a1, 8)
            RPPS_TERM(a2, 16)
            RPPS_TERM(a3, 24)
#undef RPPS_TERM
        }
        _mm256_storeu_ps(c + 2*j, a0);
        _mm256_storeu_ps(c + 2*j + 8, a1);
        _mm256_storeu_ps(c + 2*j + 16, a2);
        _mm256_storeu_ps(c + 2*j + 24, a3);
    }
#endif
    for (; j < n; j++) {
        float cr = 0.0f, ci = 0.0f;
        for (long long k = 0; k < L; k++) {
            const float yr = y[2*(j + k)], yi = y[2*(j + k) + 1], pr = pre[2*k], pi = pre[2*k + 1];
            cr += yr*pr + yi*pi;
            ci += yi*pr - yr*pi;
        }
        c[2*j] = cr; c[2*j + 1] = ci;
    }
}

// power[l] = max over the M rows of |sum_{j < N} x[l+j] w[m, j]|^2 at the lags l < n: x as its real and imaginary parts
// (n+N-1 each), w as wr, wi (M by N), wi null for real rows. Eight lags at a time, each adding its terms in the order one
// alone would
static void despread_power(const float *xr, const float *xi, const float *wr, const float *wi, long long M, long long N,
                           long long n, float *power) {
    long long l = 0;
    for (; l + 8 <= n; l += 8) {
        v8f best = zero8();
        for (long long m = 0; m < M; m++) {
            v8f ar = zero8(), ai = zero8();
            const float *a = wr + m*N;
            if (wi) {
                const float *b = wi + m*N;
                for (long long j = 0; j < N; j++) {
                    const v8f r = ld(xr + l + j), i = ld(xi + l + j), c = all8(a[j]), d = all8(b[j]);
                    ar = madd8(madd8(ar, r, c), i, all8(-b[j]));
                    ai = madd8(madd8(ai, i, c), r, d);
                }
            } else {
                for (long long j = 0; j < N; j++) {
                    const v8f c = all8(a[j]);
                    ar = madd8(ar, ld(xr + l + j), c);
                    ai = madd8(ai, ld(xi + l + j), c);
                }
            }
            best = max8(best, madd8(mul8(ar, ar), ai, ai));
        }
        store8(power + l, best);
    }
    for (; l < n; l++) {
        float best = 0.0f;
        for (long long m = 0; m < M; m++) {
            float ar = 0.0f, ai = 0.0f;
            for (long long j = 0; j < N; j++) {
                const float r = xr[l + j], i = xi[l + j], c = wr[m*N + j], d = wi ? wi[m*N + j] : 0.0f;
                ar += r*c - i*d;
                ai += i*c + r*d;
            }
            const float p = ar*ar + ai*ai;
            best = p > best ? p : best;
        }
        power[l] = best;
    }
}

// out[i] = x[i] exp(j (ph + w i)), i < n. Eight phasors in turn, each stepping 8 w, so that the compiler takes them together
static void rotate_run(const float *x, long long n, double ph, double w, float *out) {
    double pr[8], pi[8];
    for (int l = 0; l < 8; l++) { pr[l] = cos(ph + w*l); pi[l] = sin(ph + w*l); }
    const double rr = cos(8*w), ri = sin(8*w);
    long long i = 0;
    for (; i + 8 <= n; i += 8) {
        float t[16];
        for (int l = 0; l < 8; l++) {
            const double xr = x[2*(i + l)], xi = x[2*(i + l) + 1];
            t[2*l] = static_cast<float>(xr*pr[l] - xi*pi[l]);
            t[2*l + 1] = static_cast<float>(xr*pi[l] + xi*pr[l]);
        }
        for (int l = 0; l < 16; l++) out[2*i + l] = t[l];
        for (int l = 0; l < 8; l++) {
            const double nr = pr[l]*rr - pi[l]*ri, ni = pr[l]*ri + pi[l]*rr;
            pr[l] = nr; pi[l] = ni;
        }
    }
    for (int l = 0; i < n; i++, l++) {
        const double xr = x[2*i], xi = x[2*i + 1];
        out[2*i] = static_cast<float>(xr*pr[l] - xi*pi[l]);
        out[2*i + 1] = static_cast<float>(xr*pi[l] + xi*pr[l]);
    }
}

// Eight doubles, as two of four (AVX2), else an array
#ifdef __AVX2__
struct v8d { __m256d a, b; };
static RPPS_INLINE v8d ld(const double *p) { return {_mm256_loadu_pd(p), _mm256_loadu_pd(p + 4)}; }
static RPPS_INLINE void store8(double *p, v8d v) { _mm256_storeu_pd(p, v.a); _mm256_storeu_pd(p + 4, v.b); }
static RPPS_INLINE v8d add8(v8d x, v8d y) { return {_mm256_add_pd(x.a, y.a), _mm256_add_pd(x.b, y.b)}; }
static RPPS_INLINE v8d sub8(v8d x, v8d y) { return {_mm256_sub_pd(x.a, y.a), _mm256_sub_pd(x.b, y.b)}; }
static RPPS_INLINE v8d mul8(v8d x, v8d y) { return {_mm256_mul_pd(x.a, y.a), _mm256_mul_pd(x.b, y.b)}; }
static RPPS_INLINE v8d all8(double x) { return {_mm256_set1_pd(x), _mm256_set1_pd(x)}; }
#else
struct v8d { double v[8]; };
static RPPS_INLINE v8d ld(const double *p) { v8d r; for (int i = 0; i < 8; i++) r.v[i] = p[i]; return r; }
static RPPS_INLINE void store8(double *p, v8d a) { for (int i = 0; i < 8; i++) p[i] = a.v[i]; }
static RPPS_INLINE v8d add8(v8d a, v8d b) { for (int i = 0; i < 8; i++) a.v[i] += b.v[i]; return a; }
static RPPS_INLINE v8d sub8(v8d a, v8d b) { for (int i = 0; i < 8; i++) a.v[i] -= b.v[i]; return a; }
static RPPS_INLINE v8d mul8(v8d a, v8d b) { for (int i = 0; i < 8; i++) a.v[i] *= b.v[i]; return a; }
static RPPS_INLINE v8d all8(double x) { v8d r; for (int i = 0; i < 8; i++) r.v[i] = x; return r; }
#endif
template <class T> struct Wide;
template <> struct Wide<float> { typedef v8f type; };
template <> struct Wide<double> { typedef v8d type; };

// One transform of n = 8 M = 2^k >= 64 points in eight lanes (four-step): lane l holds x[8 i + l], which is x as it lies in
// memory. (1) an M-point transform of every lane at once: Stockham, no bit reversal; radix 4, the first pass reading x
// itself, then one pass of radix 8, 4 or 2 with no twiddles. (2) eight bins k at a time, turned into columns, times
// exp(-2 pi j l k/n), then an 8-point transform across the lanes, whose results lie contiguous: X[k + M r].
// tw: for each radix-4 pass of length m > 8, (w^p, w^2p, w^3p), p < m/4, w = exp(-2 pi j/m), as re, im; join: for each
// block of eight k, for l = 1 .. 7, eight cosines and eight sines of -2 pi l (k + 0 .. 7)/n. work: 4 n floats (best
// aligned to 64 bytes). Inverse (scaled 1/n): re and im swapped going in and coming out.
// An element of the transform is eight lanes of re and of im (C8), 16 numbers in work: a cache line of floats, two of doubles. v8f for floats, v8d for doubles. No multiply is
// fused with an add, so every build gives the same bits
// (by the element, float or double: a vector type as a template argument loses its attributes, may_alias among them)
template <class T> struct C8 { typename Wide<T>::type r, i; };
template <class T> static RPPS_INLINE C8<T> operator+(C8<T> a, C8<T> b) { return {add8(a.r, b.r), add8(a.i, b.i)}; }
template <class T> static RPPS_INLINE C8<T> operator-(C8<T> a, C8<T> b) { return {sub8(a.r, b.r), sub8(a.i, b.i)}; }
template <class T> static RPPS_INLINE C8<T> turn(C8<T> a, typename Wide<T>::type wr, typename Wide<T>::type wi) { return {sub8(mul8(a.r, wr), mul8(a.i, wi)), add8(mul8(a.r, wi), mul8(a.i, wr))}; }
template <class T> static RPPS_INLINE C8<T> load_c(const T *p) { return {ld(p), ld(p + 8)}; }
template <class T> static RPPS_INLINE void store_c(T *p, C8<T> a) { store8(p, a.r); store8(p + 8, a.i); }

// x[0 .. 15] (eight complex) to lanes of re and of im (swap: the other way round), and back
static RPPS_INLINE C8<float> split(const float *x, bool swap) {
    v8f re, im;
#ifdef __AVX2__
    const __m256 a = _mm256_loadu_ps(x), b = _mm256_loadu_ps(x + 8);
    const __m256 lo = _mm256_permute2f128_ps(a, b, 0x20), hi = _mm256_permute2f128_ps(a, b, 0x31);
    re = _mm256_shuffle_ps(lo, hi, 0x88);
    im = _mm256_shuffle_ps(lo, hi, 0xDD);
#else
    float r[8], i[8];
    for (int l = 0; l < 8; l++) { r[l] = x[2*l]; i[l] = x[2*l + 1]; }
    re = ld(r); im = ld(i);
#endif
    return swap ? C8<float>{im, re} : C8<float>{re, im};
}
static RPPS_INLINE void join_up(v8f re, v8f im, float *x) {
#ifdef __AVX2__
    const __m256 lo = _mm256_unpacklo_ps(re, im), hi = _mm256_unpackhi_ps(re, im);
    _mm256_storeu_ps(x, _mm256_permute2f128_ps(lo, hi, 0x20));
    _mm256_storeu_ps(x + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
#else
    float r[8], i[8];
    store8(r, re); store8(i, im);
    for (int l = 0; l < 8; l++) { x[2*l] = r[l]; x[2*l + 1] = i[l]; }
#endif
}

// lane j of r[l] becomes lane l of r[j]
static RPPS_INLINE void transpose(v8f *r) {
#ifdef __AVX2__
    __m256 t[8], u[8];
    for (int i = 0; i < 4; i++) { t[2*i] = _mm256_unpacklo_ps(r[2*i], r[2*i + 1]); t[2*i + 1] = _mm256_unpackhi_ps(r[2*i], r[2*i + 1]); }
    for (int i = 0; i < 2; i++) {
        u[4*i] = _mm256_shuffle_ps(t[4*i], t[4*i + 2], 0x44); u[4*i + 1] = _mm256_shuffle_ps(t[4*i], t[4*i + 2], 0xEE);
        u[4*i + 2] = _mm256_shuffle_ps(t[4*i + 1], t[4*i + 3], 0x44); u[4*i + 3] = _mm256_shuffle_ps(t[4*i + 1], t[4*i + 3], 0xEE);
    }
    for (int i = 0; i < 4; i++) { r[i] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x20); r[i + 4] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x31); }
#else
    float in[8][8], out[8][8];
    for (int i = 0; i < 8; i++) store8(in[i], r[i]);
    for (int l = 0; l < 8; l++)
        for (int j = 0; j < 8; j++) out[l][j] = in[j][l];
    for (int i = 0; i < 8; i++) r[i] = ld(out[i]);
#endif
}

static RPPS_INLINE C8<double> split(const double *x, bool swap) {
    v8d re, im;
#ifdef __AVX2__
    for (int h = 0; h < 2; h++) {
        const __m256d a = _mm256_loadu_pd(x + 8*h), b = _mm256_loadu_pd(x + 8*h + 4);
        const __m256d lo = _mm256_permute2f128_pd(a, b, 0x20), hi = _mm256_permute2f128_pd(a, b, 0x31);
        (h ? re.b : re.a) = _mm256_unpacklo_pd(lo, hi);
        (h ? im.b : im.a) = _mm256_unpackhi_pd(lo, hi);
    }
#else
    for (int l = 0; l < 8; l++) { re.v[l] = x[2*l]; im.v[l] = x[2*l + 1]; }
#endif
    return swap ? C8<double>{im, re} : C8<double>{re, im};
}
static RPPS_INLINE void join_up(v8d re, v8d im, double *x) {
#ifdef __AVX2__
    for (int h = 0; h < 2; h++) {
        const __m256d r = h ? re.b : re.a, i = h ? im.b : im.a;
        const __m256d lo = _mm256_unpacklo_pd(r, i), hi = _mm256_unpackhi_pd(r, i);
        _mm256_storeu_pd(x + 8*h, _mm256_permute2f128_pd(lo, hi, 0x20));
        _mm256_storeu_pd(x + 8*h + 4, _mm256_permute2f128_pd(lo, hi, 0x31));
    }
#else
    for (int l = 0; l < 8; l++) { x[2*l] = re.v[l]; x[2*l + 1] = im.v[l]; }
#endif
}
static RPPS_INLINE void transpose(v8d *r) {
#ifdef __AVX2__
    __m256d q[2][2][4]; // [rows half][columns half]: four by four, each turned over
    for (int h = 0; h < 2; h++)
        for (int w = 0; w < 2; w++) {
            __m256d m[4];
            for (int i = 0; i < 4; i++) m[i] = w ? r[4*h + i].b : r[4*h + i].a;
            const __m256d t0 = _mm256_unpacklo_pd(m[0], m[1]), t1 = _mm256_unpackhi_pd(m[0], m[1]);
            const __m256d t2 = _mm256_unpacklo_pd(m[2], m[3]), t3 = _mm256_unpackhi_pd(m[2], m[3]);
            q[h][w][0] = _mm256_permute2f128_pd(t0, t2, 0x20); q[h][w][1] = _mm256_permute2f128_pd(t1, t3, 0x20);
            q[h][w][2] = _mm256_permute2f128_pd(t0, t2, 0x31); q[h][w][3] = _mm256_permute2f128_pd(t1, t3, 0x31);
        }
    for (int h = 0; h < 2; h++)
        for (int i = 0; i < 4; i++) { r[4*h + i].a = q[0][h][i]; r[4*h + i].b = q[1][h][i]; }
#else
    v8d out[8];
    for (int l = 0; l < 8; l++)
        for (int j = 0; j < 8; j++) out[l].v[j] = r[j].v[l];
    for (int i = 0; i < 8; i++) r[i] = out[i];
#endif
}

template <class T> static RPPS_INLINE void dft4(C8<T> a, C8<T> b, C8<T> c, C8<T> d, C8<T> &y0, C8<T> &y1, C8<T> &y2, C8<T> &y3) {
    const C8<T> apc = a + c, amc = a - c, bpd = b + d, bmd = b - d;
    y0 = apc + bpd; y2 = apc - bpd;
    y1 = {add8(amc.r, bmd.i), sub8(amc.i, bmd.r)};
    y3 = {sub8(amc.r, bmd.i), add8(amc.i, bmd.r)};
}
template <class T> static RPPS_INLINE void dft8(const C8<T> *z, C8<T> *o) { // o[r] = sum_l z[l] exp(-2 pi j l r/8)
    typedef typename Wide<T>::type V;
    C8<T> e0, e1, e2, e3, f0, f1, f2, f3;
    dft4(z[0], z[2], z[4], z[6], e0, e1, e2, e3);
    dft4(z[1], z[3], z[5], z[7], f0, f1, f2, f3);
    const V h = all8(static_cast<T>(0.7071067811865476)), mh = all8(static_cast<T>(-0.7071067811865476));
    const C8<T> g1 = {mul8(h, add8(f1.r, f1.i)), mul8(h, sub8(f1.i, f1.r))};
    const C8<T> g3 = {mul8(h, sub8(f3.i, f3.r)), mul8(mh, add8(f3.r, f3.i))};
    o[0] = e0 + f0; o[4] = e0 - f0;
    o[1] = e1 + g1; o[5] = e1 - g1;
    o[2] = {add8(e2.r, f2.i), sub8(e2.i, f2.r)};
    o[6] = {sub8(e2.r, f2.i), add8(e2.i, f2.r)};
    o[3] = e3 + g3; o[7] = e3 - g3;
}

template <class T>
static void fft_any(const T *x, long long n, const T *tw, const T *join, bool inverse, T *work, T *out) {
    typedef typename Wide<T>::type V;
    const long long M = n/8;
    T *a = work, *b = work + 16*M;
    long long m = M, s = 1;
    if (m > 8) { // the first pass reads x
        const long long q = m/4;
        for (long long p = 0; p < q; p++, tw += 6) {
            C8<T> y0, y1, y2, y3;
            dft4(split(x + 16*p, inverse), split(x + 16*(p + q), inverse), split(x + 16*(p + 2*q), inverse),
                 split(x + 16*(p + 3*q), inverse), y0, y1, y2, y3);
            T *o = b + 64*p;
            store_c(o, y0);
            store_c(o + 16, turn(y1, all8(tw[0]), all8(tw[1])));
            store_c(o + 32, turn(y2, all8(tw[2]), all8(tw[3])));
            store_c(o + 48, turn(y3, all8(tw[4]), all8(tw[5])));
        }
        std::swap(a, b);
        m /= 4; s = 4;
    } else {
        for (long long i = 0; i < M; i++) store_c(a + 16*i, split(x + 16*i, inverse));
    }
    for (; m > 8; m /= 4, s *= 4) {
        const long long q = m/4, step = 16*s;
        for (long long p = 0; p < q; p++, tw += 6) {
            const V w1r = all8(tw[0]), w1i = all8(tw[1]), w2r = all8(tw[2]), w2i = all8(tw[3]), w3r = all8(tw[4]), w3i = all8(tw[5]);
            const T *i0 = a + step*p, *i1 = i0 + step*q, *i2 = i1 + step*q, *i3 = i2 + step*q;
            T *o = b + 4*step*p;
            for (long long j = 0; j < step; j += 16) {
                C8<T> y0, y1, y2, y3;
                dft4(load_c(i0 + j), load_c(i1 + j), load_c(i2 + j), load_c(i3 + j), y0, y1, y2, y3);
                store_c(o + j, y0);
                store_c(o + step + j, turn(y1, w1r, w1i));
                store_c(o + 2*step + j, turn(y2, w2r, w2i));
                store_c(o + 3*step + j, turn(y3, w3r, w3i));
            }
        }
        std::swap(a, b);
    }
    // the last pass, with no twiddles: m is 8, 4 or 2
    for (long long j = 0, step = 16*s; j < step; j += 16) {
        if (m == 8) {
            C8<T> z[8], o[8];
            for (int l = 0; l < 8; l++) z[l] = load_c(a + j + step*l);
            dft8<T>(z, o);
            for (int l = 0; l < 8; l++) store_c(b + j + step*l, o[l]);
        } else if (m == 4) {
            C8<T> y0, y1, y2, y3;
            dft4(load_c(a + j), load_c(a + j + step), load_c(a + j + 2*step), load_c(a + j + 3*step), y0, y1, y2, y3);
            store_c(b + j, y0); store_c(b + j + step, y1); store_c(b + j + 2*step, y2); store_c(b + j + 3*step, y3);
        } else {
            const C8<T> u = load_c(a + j), v = load_c(a + j + step);
            store_c(b + j, u + v); store_c(b + j + step, u - v);
        }
    }
    const V scale = all8(inverse ? static_cast<T>(1)/static_cast<T>(n) : static_cast<T>(1));
    for (long long k = 0; k < M; k += 8) {
        V re[8], im[8];
        for (int v = 0; v < 8; v++) { re[v] = ld(b + 16*(k + v)); im[v] = ld(b + 16*(k + v) + 8); }
        transpose(re);
        transpose(im);
        C8<T> z[8], o[8];
        z[0] = {re[0], im[0]};
        for (int l = 1; l < 8; l++, join += 16) z[l] = turn(C8<T>{re[l], im[l]}, ld(join), ld(join + 8));
        dft8<T>(z, o);
        for (int r = 0; r < 8; r++) {
            const V yr = mul8(o[r].r, scale), yi = mul8(o[r].i, scale);
            join_up(inverse ? yi : yr, inverse ? yr : yi, out + 2*(k + M*r));
        }
    }
}

static void fft_lanes(const float *x, long long n, const float *tw, const float *join, bool inverse, float *work, float *out) {
    fft_any(x, n, tw, join, inverse, work, out);
}
static void fft_lanes_d(const double *x, long long n, const double *tw, const double *join, bool inverse, double *work, double *out) {
    fft_any(x, n, tw, join, inverse, work, out);
}

constexpr double PI_ = 3.141592653589793; // (not core/math.hpp: no library inline functions here)

// One row's weights by the general formula into w (wrong at a limit point: the caller fixes those)
static void mmf_row(double off, double sps, double beta, const double *lag, const double *ca, const double *sa,
                    const double *cb, const double *sb, double s_a, double c_a, double s_b, double c_b, long long L, double *w) {
    for (long long l = 0; l < L; l++) {
        const double t = (off + lag[l])/sps; // (lag[l] = l: converting the index itself has no AVX2 instruction)
        const double sin_a = s_a*ca[l] + c_a*sa[l]; // sin(pi (1 - beta) t)
        const double cos_b = c_b*cb[l] - s_b*sb[l]; // cos(pi (1 + beta) t)
        const double ft = 4.0*beta*t;
        w[l] = (sin_a + ft*cos_b)/(PI_*t*(1.0 - ft*ft));
    }
}

// sum w^2 and sum w x over a row (x as interleaved re, im)
template <typename T>
static void mmf_dot(const T *x, const double *w, long long L, double *e_out, double *re_out, double *im_out) {
    double e = 0.0, re = 0.0, im = 0.0;
    for (long long l = 0; l < L; l++) {
        e += w[l]*w[l];
        re += w[l]*static_cast<double>(x[2*l]);
        im += w[l]*static_cast<double>(x[2*l + 1]);
    }
    *e_out = e; *re_out = re; *im_out = im;
}

constexpr double CUT = 40.0; // exponents beyond this (relative to a sum's largest term) are dropped
constexpr double FAR = 700.0;   // a point's term exp(-(d - dmin)/nv) is kept down to e^-700 (a normal double): one shared shift

// exp(-x) for x in [0, CUT]: x = n ln2 + r (n integer, |r| <= ln2/2), a degree-12 polynomial for exp(-r), scaled by 2^-n built
// from the exponent bits. Agrees with std::exp to about 1e-15 relative, and has no branch or call.
static inline double expneg(double x) {
    const double n = ::floor(x*1.4426950408889634 + 0.5);
    const double r = (x - n*6.93147180369123816490e-01) - n*1.90821492927058770002e-10; // two-part ln2
    double p = 1.0/479001600.0;
    p = p*r*(-1.0) + 1.0/39916800.0;
    p = p*r*(-1.0) + 1.0/3628800.0;
    p = p*r*(-1.0) + 1.0/362880.0;
    p = p*r*(-1.0) + 1.0/40320.0;
    p = p*r*(-1.0) + 1.0/5040.0;
    p = p*r*(-1.0) + 1.0/720.0;
    p = p*r*(-1.0) + 1.0/120.0;
    p = p*r*(-1.0) + 1.0/24.0;
    p = p*r*(-1.0) + 1.0/6.0;
    p = p*r*(-1.0) + 0.5;
    p = p*r*(-1.0) + 1.0;
    p = p*r*(-1.0) + 1.0;
    union { double d; uint64_t u; } scale;
    scale.u = static_cast<uint64_t>(1023 - static_cast<int64_t>(n)) << 52; // 2^-n
    return p*scale.d;
}

#ifdef __AVX2__
// expneg of four, the same operations lane by lane (MSVC vectorises none of the loops that call it)
static inline __m256d expneg4(__m256d x) {
    const __m256d n = _mm256_floor_pd(_mm256_add_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.4426950408889634)), _mm256_set1_pd(0.5)));
    const __m256d r = _mm256_sub_pd(_mm256_sub_pd(x, _mm256_mul_pd(n, _mm256_set1_pd(6.93147180369123816490e-01))),
                                    _mm256_mul_pd(n, _mm256_set1_pd(1.90821492927058770002e-10)));
    const __m256d minus = _mm256_set1_pd(-1.0);
    static const double c[12] = {1.0/39916800.0, 1.0/3628800.0, 1.0/362880.0, 1.0/40320.0, 1.0/5040.0, 1.0/720.0,
                                 1.0/120.0, 1.0/24.0, 1.0/6.0, 0.5, 1.0, 1.0};
    __m256d p = _mm256_set1_pd(1.0/479001600.0);
    for (int i = 0; i < 12; i++) p = _mm256_add_pd(_mm256_mul_pd(_mm256_mul_pd(p, r), minus), _mm256_set1_pd(c[i]));
    const __m256i e = _mm256_sub_epi64(_mm256_set1_epi64x(1023), _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(n)));
    return _mm256_mul_pd(p, _mm256_castsi256_pd(_mm256_slli_epi64(e, 52))); // 2^-n
}

// (x < cut) ? expneg(x) : 0, four at a time
static inline __m256d term4(__m256d x, __m256d cut) {
    return _mm256_and_pd(_mm256_cmp_pd(x, cut, _CMP_LT_OQ), expneg4(_mm256_min_pd(x, cut)));
}
#endif

// One EM step over symbols l = 0..L-1, distances dp[p*L + l]: sum_l (sum_p w d)/(sum_p w), w = exp(-(d - dmin)/(2 var)), terms
// beyond CUT dropped
static double em_step(const double *dp, const double *dmin, long long L, long long P, double inv, double *s, double *t) {
    for (long long l = 0; l < L; l++) { s[l] = 0.0; t[l] = 0.0; }
    for (long long p = 0; p < P; p++) {
        const double *d = dp + p*L;
        long long l = 0;
#ifdef __AVX2__
        for (; l + 4 <= L; l += 4) {
            const __m256d v = _mm256_loadu_pd(d + l);
            const __m256d w = term4(_mm256_mul_pd(_mm256_sub_pd(v, _mm256_loadu_pd(dmin + l)), _mm256_set1_pd(inv)), _mm256_set1_pd(CUT));
            _mm256_storeu_pd(s + l, _mm256_add_pd(_mm256_loadu_pd(s + l), w));
            _mm256_storeu_pd(t + l, _mm256_add_pd(_mm256_loadu_pd(t + l), _mm256_mul_pd(w, v)));
        }
#endif
        for (; l < L; l++) {
            const double e = (d[l] - dmin[l])*inv;
            const double w = (e < CUT) ? expneg(e < CUT ? e : CUT) : 0.0;
            s[l] += w;
            t[l] += w*d[l];
        }
    }
    double acc = 0.0;
    for (long long l = 0; l < L; l++) acc += t[l]/s[l];
    return acc;
}

#ifdef __AVX2__
// re and im of four interleaved pairs, in order
static inline void split4(const double *y, __m256d *re, __m256d *im) {
    const __m256d a = _mm256_loadu_pd(y), b = _mm256_loadu_pd(y + 4);
    *re = _mm256_permute4x64_pd(_mm256_unpacklo_pd(a, b), 0xD8);
    *im = _mm256_permute4x64_pd(_mm256_unpackhi_pd(a, b), 0xD8);
}
#endif

// The same with a weight a dimension: wt[2l] on I, wt[2l + 1] on Q (a channel's reliability; 0 erases)
static void tile_distances_w(const double *y, const double *wt, const double *pts, long long T, long long P, double *dp,
                             double *dmin) {
    for (long long l = 0; l < T; l++) dmin[l] = HUGE_VAL;
    for (long long p = 0; p < P; p++) {
        double *d = dp + p*T;
        const double pr = pts[2*p], pi = pts[2*p + 1];
        long long l = 0;
#ifdef __AVX2__
        for (; l + 4 <= T; l += 4) {
            __m256d re, im, wr, wi;
            split4(y + 2*l, &re, &im);
            split4(wt + 2*l, &wr, &wi);
            const __m256d dr = _mm256_sub_pd(re, _mm256_set1_pd(pr)), di = _mm256_sub_pd(im, _mm256_set1_pd(pi));
            const __m256d v = _mm256_add_pd(_mm256_mul_pd(wr, _mm256_mul_pd(dr, dr)), _mm256_mul_pd(wi, _mm256_mul_pd(di, di)));
            _mm256_storeu_pd(d + l, v);
            _mm256_storeu_pd(dmin + l, _mm256_min_pd(v, _mm256_loadu_pd(dmin + l)));
        }
#endif
        for (; l < T; l++) {
            const double dr = y[2*l] - pr, di = y[2*l + 1] - pi;
            d[l] = wt[2*l]*(dr*dr) + wt[2*l + 1]*(di*di);
            dmin[l] = d[l] < dmin[l] ? d[l] : dmin[l];
        }
    }
}

// Distances of symbols y[0..T) from the points, dp[p*T + l], and each symbol's nearest
static void tile_distances(const double *y, const double *pts, long long T, long long P, double *dp, double *dmin) {
    for (long long l = 0; l < T; l++) dmin[l] = HUGE_VAL;
    for (long long p = 0; p < P; p++) {
        double *d = dp + p*T;
        const double pr = pts[2*p], pi = pts[2*p + 1];
        long long l = 0;
#ifdef __AVX2__
        for (; l + 4 <= T; l += 4) {
            __m256d re, im;
            split4(y + 2*l, &re, &im);
            const __m256d dr = _mm256_sub_pd(re, _mm256_set1_pd(pr)), di = _mm256_sub_pd(im, _mm256_set1_pd(pi));
            const __m256d v = _mm256_add_pd(_mm256_mul_pd(dr, dr), _mm256_mul_pd(di, di));
            _mm256_storeu_pd(d + l, v);
            _mm256_storeu_pd(dmin + l, _mm256_min_pd(v, _mm256_loadu_pd(dmin + l)));
        }
#endif
        for (; l < T; l++) {
            const double dr = y[2*l] - pr, di = y[2*l + 1] - pi;
            d[l] = dr*dr + di*di;
            dmin[l] = d[l] < dmin[l] ? d[l] : dmin[l];
        }
    }
}

// Each point's term exp(-(d - dmin)/nv), shared by every bit's sums (the shift cancels in the ratio): ep[p*T + l]
static void tile_terms(const double *dp, const double *dmin, long long T, long long P, double inv, double *ep) {
    for (long long p = 0; p < P; p++) {
        const double *d = dp + p*T;
        double *e = ep + p*T;
        long long l = 0;
#ifdef __AVX2__
        for (; l + 4 <= T; l += 4)
            _mm256_storeu_pd(e + l, term4(_mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(d + l), _mm256_loadu_pd(dmin + l)),
                                                        _mm256_set1_pd(inv)), _mm256_set1_pd(FAR)));
#endif
        for (; l < T; l++) {
            const double x = (d[l] - dmin[l])*inv;
            e[l] = (x < FAR) ? expneg(x < FAR ? x : FAR) : 0.0;
        }
    }
}

// 64-bit loop indices throughout: with -fno-strict-overflow (CPython's own flags) 32-bit ones are not widened and the loops run 3x slower
//
// Complex: s is interleaved (re, im) pairs and t2 the taps with each repeated (t, t, ...), so the products are one contiguous multiply per float and the lanes
// alternate re, im: no shuffling in the loop, and folding the lanes gives (re, im) directly
static void read_complex(const float *buf, const float *tab2, long long taps, int nph, double pos0, double step, long long k0, long long k1, float *out) {
    const long long half = taps/2, F = 2*taps;
    for (long long k = k0; k < k1; k++) {
        const double p = pos0 + static_cast<double>(k)*step;
        const long long i0 = static_cast<long long>(p);
        const int ph = static_cast<int>((p - static_cast<double>(i0))*nph + 0.5);
        const float *t = tab2 + static_cast<long long>(ph)*F;
        const float *s = buf + 2*(i0 - half + 1);
        long long j = 0;
        v8f a0 = zero8(), a1 = zero8();
        for (; j + 16 <= F; j += 16) { a0 = madd8(a0, ld(s + j), ld(t + j)); a1 = madd8(a1, ld(s + j + 8), ld(t + j + 8)); }
        for (; j + 8 <= F; j += 8) a0 = madd8(a0, ld(s + j), ld(t + j));
        float si, sr = fold8(add8(a0, a1), &si);
        for (; j < F; j += 2) { sr += s[j]*t[j]; si += s[j + 1]*t[j + 1]; }
        out[2*k] = sr; out[2*k + 1] = si;
    }
}

static void read_real(const float *buf, const float *tab, long long taps, int nph, double pos0, double step, long long k0, long long k1, float *out) {
    const long long half = taps/2;
    for (long long k = k0; k < k1; k++) {
        const double p = pos0 + static_cast<double>(k)*step;
        const long long i0 = static_cast<long long>(p);
        const int ph = static_cast<int>((p - static_cast<double>(i0))*nph + 0.5);
        const float *t = tab + static_cast<long long>(ph)*taps;
        const float *s = buf + (i0 - half + 1);
        long long j = 0;
        v8f a0 = zero8(), a1 = zero8();
        for (; j + 16 <= taps; j += 16) { a0 = madd8(a0, ld(s + j), ld(t + j)); a1 = madd8(a1, ld(s + j + 8), ld(t + j + 8)); }
        for (; j + 8 <= taps; j += 8) a0 = madd8(a0, ld(s + j), ld(t + j));
        float odd, sum = fold8(add8(a0, a1), &odd);
        sum += odd;
        for (; j < taps; j++) sum += s[j]*t[j];
        out[k] = sum;
    }
}

// max over the words m of dot(t, w[m]); t and the words are 2n floats (re, im pairs, the words already conjugated and signed
// so a plain dot is Re(sum t_k * word_k)). Eight partial sums, added in one order: both builds give the same bits
static inline float dot8(const float *acc, const float *t, const float *w, long long k, long long n2) {
    float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; k < n2; k++) s += t[k]*w[k];
    return s;
}

static float best_word(const float *t, const float *w, long long M, long long n2) {
    float best = -3.4e38f;
    long long m = 0;
#ifdef __AVX2__ // four words at a time: their additions then overlap
    for (; m + 4 <= M; m += 4) {
        const float *wm = w + m*n2;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        long long k = 0;
        for (; k + 8 <= n2; k += 8) {
            const __m256 x = _mm256_loadu_ps(t + k);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(x, _mm256_loadu_ps(wm + k)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(x, _mm256_loadu_ps(wm + n2 + k)));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(x, _mm256_loadu_ps(wm + 2*n2 + k)));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(x, _mm256_loadu_ps(wm + 3*n2 + k)));
        }
        float acc[4][8];
        _mm256_storeu_ps(acc[0], a0);
        _mm256_storeu_ps(acc[1], a1);
        _mm256_storeu_ps(acc[2], a2);
        _mm256_storeu_ps(acc[3], a3);
        for (int i = 0; i < 4; i++) {
            const float s = dot8(acc[i], t, wm + i*n2, k, n2);
            best = s > best ? s : best;
        }
    }
#endif
    for (; m < M; m++) {
        const float *wm = w + m*n2;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        long long k = 0;
        for (; k + 8 <= n2; k += 8)
            for (int i = 0; i < 8; i++) acc[i] += t[k + i]*wm[k + i];
        const float s = dot8(acc, t, wm, k, n2);
        best = s > best ? s : best;
    }
    return best;
}

} // namespace RPPS_HOT

extern const Hot RPPS_HOT_TABLE = {
#ifdef __AVX2__
    true,
#else
    false,
#endif
    RPPS_HOT::fir_run, RPPS_HOT::correlate_run, RPPS_HOT::mmf_row, RPPS_HOT::mmf_dot<float>, RPPS_HOT::mmf_dot<double>,
    RPPS_HOT::em_step, RPPS_HOT::tile_distances, RPPS_HOT::tile_distances_w, RPPS_HOT::tile_terms, RPPS_HOT::read_complex,
    RPPS_HOT::read_real, RPPS_HOT::best_word, RPPS_HOT::rotate_run, RPPS_HOT::fft_lanes,
    RPPS_HOT::fft_lanes_d, RPPS_HOT::despread_power, RPPS_HOT::lane_sum};

} // namespace rpps
