// The hot loops for AVX2 (setup.py gives this file the flag, on x86-64): hot_loops.hpp
#define RPPS_HOT avx2
#include "hot_loops.hpp"

namespace rpps {
extern const Hot hot_avx2 = {
#ifdef __AVX2__
    true,
#else
    false,
#endif
    avx2::dot_back, avx2::correlate_run, avx2::mmf_row, avx2::mmf_dot<float>, avx2::mmf_dot<double>, avx2::em_step,
    avx2::tile_distances, avx2::tile_distances_w, avx2::tile_terms, avx2::read_complex, avx2::read_real, avx2::best_word};
} // namespace rpps
