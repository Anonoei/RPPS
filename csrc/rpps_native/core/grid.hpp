// Constellations that are a grid (square and rectangular QAM): their I and Q can be treated an axis at a time
#pragma once

#include "core/common.hpp"

#include <cmath>
#include <vector>

namespace rpps {

struct Grid {
    std::vector<double> level[2]; // the values on I and on Q
    std::vector<long long> at[2]; // each point's level on each
};

// Whether the P points are every pair of two sets of two or more levels. Fewer than `least` points are not worth splitting
inline bool find_grid(const cf64 *pts, long long P, Grid &g, long long least = 6) {
    if (P < least) return false;
    for (int a = 0; a < 2; a++) {
        g.level[a].clear();
        g.at[a].clear();
        for (long long p = 0; p < P; p++) {
            const double v = a ? pts[p].imag() : pts[p].real();
            std::size_t i = 0; // (levels equal to rounding: a constellation built from angles)
            while (i < g.level[a].size() && std::fabs(g.level[a][i] - v) > 1e-12*(1.0 + std::fabs(v))) i++;
            if (i == g.level[a].size()) g.level[a].push_back(v);
            g.at[a].push_back(static_cast<long long>(i));
        }
    }
    const long long NI = static_cast<long long>(g.level[0].size()), NQ = static_cast<long long>(g.level[1].size());
    if (NI < 2 || NQ < 2 || NI*NQ != P) return false;
    std::vector<char> seen(static_cast<std::size_t>(P), 0);
    for (long long p = 0; p < P; p++) {
        char &c = seen[g.at[0][p]*NQ + g.at[1][p]];
        if (c) return false;
        c = 1;
    }
    return true;
}

} // namespace rpps
