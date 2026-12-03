// The hot loops one build of hot_loops.hpp gives (complex arrays as interleaved re, im)
#pragma once

namespace rpps {

struct Hot {
    bool avx2; // built with AVX2
    void (*dot_back)(const float *, const double *, long long, float *, float *);
    void (*correlate_run)(const double *, const double *, long long, long long, double *);
    void (*mmf_row)(double, double, double, const double *, const double *, const double *, const double *, const double *, double,
                    double, double, double, long long, double *);
    void (*mmf_dot_f)(const float *, const double *, long long, double *, double *, double *);
    void (*mmf_dot_d)(const double *, const double *, long long, double *, double *, double *);
    double (*em_step)(const double *, const double *, long long, long long, double, double *, double *);
    void (*tile_distances)(const double *, const double *, long long, long long, double *, double *);
    void (*tile_distances_w)(const double *, const double *, const double *, long long, long long, double *, double *);
    void (*tile_terms)(const double *, const double *, long long, long long, double, double *);
    void (*read_complex)(const float *, const float *, long long, int, double, double, long long, long long, float *);
    void (*read_real)(const float *, const float *, long long, int, double, double, long long, long long, float *);
    float (*best_word)(const float *, const float *, long long, long long);
};

extern const Hot hot_base, hot_avx2;

} // namespace rpps
