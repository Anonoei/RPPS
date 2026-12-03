// Constants and the small functions several kernels share
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace rpps {

constexpr double PI = 3.141592653589793;
constexpr double TWO_PI = 6.283185307179586;
constexpr double INF = std::numeric_limits<double>::infinity();

// numpy's logaddexp
inline double logaddexp(double x, double y) {
    if (x == y) return x + 0.6931471805599453;
    const double d = x - y;
    return d > 0 ? x + std::log1p(std::exp(-d)) : y + std::log1p(std::exp(d));
}

// acc[c] = how far the m values x are from row c of tab (C, m): the squared distance (metric 0) or the dot product (1). The
// branch costs of a trellis step
inline double branch_sum(const double *x, const double *row, long long m, int metric) {
    double acc = 0.0;
    if (metric == 0) {
        for (long long i = 0; i < m; i++) { const double d = x[i] - row[i]; acc += d*d; }
    } else {
        for (long long i = 0; i < m; i++) acc += x[i]*row[i];
    }
    return acc;
}

} // namespace rpps
