// The mixture fit of rpps.math.prob
#include "core/common.hpp"
#include "core/grid.hpp"
#include "core/math.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace rpps::mixture {

namespace {

// The mixture fit of rpps.math.prob.mixture_fit: unit-rms observations y around equiprobable points, one shared variance per
// real axis found by `iters` EM steps (from the nearest-point estimate), or `var` > 0 as given. Returns (mean log-likelihood
// per observation, variance, mean squared distance to the nearest point). The (N, P) distance matrix is never built:
// each observation's row is made, used and dropped, so the work is the exponentials alone. A grid constellation's density
// is the product of its axes' (the nearest distance and the expected one their sums): sqrt(P) terms an axis in place of P.
py::tuple mixture_fit(carray<cf64> y_a, carray<cf64> p_a, int iters, double var, double floor) {
    const long long N = y_a.size(), P = p_a.size();
    const cf64 *y = y_a.data(), *p = p_a.data();
    double ll = 0.0, near = 0.0;
    {
        py::gil_scoped_release nogil;
        Grid grid;
        const int parts = find_grid(p, P, grid) ? 2 : 1;
        std::vector<double> d2(static_cast<std::size_t>(P));
        long long n = P; // the terms of the part last made
        // Observation i's squared distances from part a's points, and the least of them
        auto row = [&](long long i, int a) {
            double lo = 1e300;
            if (parts == 1) {
                for (long long k = 0; k < P; k++) {
                    const double dr = y[i].real() - p[k].real(), di = y[i].imag() - p[k].imag();
                    d2[k] = dr*dr + di*di;
                    lo = std::min(lo, d2[k]);
                }
            } else {
                const double v = a ? y[i].imag() : y[i].real();
                const std::vector<double> &level = grid.level[a];
                n = static_cast<long long>(level.size());
                for (long long k = 0; k < n; k++) {
                    const double d = v - level[k];
                    d2[k] = d*d;
                    lo = std::min(lo, d2[k]);
                }
            }
            return lo;
        };
        for (long long i = 0; i < N; i++)
            for (int a = 0; a < parts; a++) near += row(i, a);
        near /= static_cast<double>(std::max(N, 1LL));
        if (var <= 0.0) {
            var = near/2 + floor;
            for (int it = 0; it < iters; it++) {
                double acc = 0.0;
                const double cut = 80*var; // (terms under e^-40 of the nearest's weigh nothing: skipped)
                for (long long i = 0; i < N; i++)
                    for (int a = 0; a < parts; a++) {
                        const double mx = row(i, a); // (logp's max is at the nearest point)
                        double sum = 0.0, num = 0.0;
                        for (long long k = 0; k < n; k++) {
                            if (d2[k] - mx > cut) continue;
                            const double w = std::exp(-(d2[k] - mx)/(2*var));
                            sum += w;
                            num += w*d2[k];
                        }
                        acc += num/sum;
                    }
                var = std::max(acc/(2.0*static_cast<double>(N)), floor);
            }
        }
        const double lg = std::log(static_cast<double>(P)) + std::log(TWO_PI*var);
        for (long long i = 0; i < N; i++) {
            double one = -lg;
            for (int a = 0; a < parts; a++) {
                const double mx = row(i, a);
                double sum = 0.0;
                for (long long k = 0; k < n; k++)
                    if (d2[k] - mx <= 80*var) sum += std::exp(-(d2[k] - mx)/(2*var));
                one += -mx/(2*var) + std::log(sum);
            }
            ll += one;
        }
        ll /= static_cast<double>(std::max(N, 1LL));
    }
    return py::make_tuple(ll, var, near);
}

} // namespace

void bind(py::module_ &m) {
    m.def("mixture_fit", &mixture_fit, "mixture_fit(y, points, iters, var, floor) -> (mean log-likelihood, variance, mean nearest d2): rpps.math.prob.mixture_fit",
          py::arg("y"), py::arg("points"), py::arg("iters"), py::arg("var"), py::arg("floor"));
}

} // namespace rpps::mixture
