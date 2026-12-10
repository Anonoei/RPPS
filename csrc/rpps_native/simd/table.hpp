// The hot loops one build of loops.inl gives (complex arrays as interleaved re, im). A member added here is added to the
// table at the end of loops.inl, in the same place
#pragma once

namespace rpps {

struct Hot {
    bool avx2; // built with AVX2
    void (*fir_run)(const float *, const double *, long long, long long, long long, float *, long long);
    void (*correlate_run)(const float *, const float *, long long, long long, float *);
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
    void (*rotate_run)(const float *, long long, double, double, float *);
    void (*fft_lanes)(const float *, long long, const float *, const float *, bool, float *, float *);
    void (*fft_lanes_d)(const double *, long long, const double *, const double *, bool, double *, double *);
    void (*despread_power)(const float *, const float *, const float *, const float *, long long, long long, long long, float *);
    void (*lane_sum)(const float *, long long, const float *, long long, long long, float *);
};

extern const Hot hot_generic, hot_avx2;

} // namespace rpps
