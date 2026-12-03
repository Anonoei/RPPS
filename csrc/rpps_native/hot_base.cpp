// The hot loops for any CPU of the platform: hot_loops.hpp
#define RPPS_HOT base
#include "hot_loops.hpp"

namespace rpps {
extern const Hot hot_base = {
#ifdef __AVX2__
    true,
#else
    false,
#endif
    base::dot_back, base::correlate_run, base::mmf_row, base::mmf_dot<float>, base::mmf_dot<double>, base::em_step,
    base::tile_distances, base::tile_distances_w, base::tile_terms, base::read_complex, base::read_real, base::best_word};
} // namespace rpps
