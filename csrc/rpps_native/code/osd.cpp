// The search of ordered statistics decoding (rpps/code/types/osd.py _search_word): over the sums of up to three rows of
// the reduced generator, the one that leaves the least weight differing from the hard decisions. Integer weights, the
// same order of patterns and strict improvement as the reference, so both pick the same word. A pattern's flipped basis
// positions alone are a lower bound on its cost: patterns past the best so far are not formed. Words run on several
// threads.
#include "core/common.hpp"
#include "core/parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace rpps::osd {

namespace {

py::array_t<int64_t> osd_search(carray<uint8_t> rows_a, carray<uint8_t> differ_a, carray<int64_t> weights_a,
                                carray<int64_t> pivots_a, int order, int threads) {
    check_shape(rows_a, {-1, -1, -1}, "rows");
    const long long B = rows_a.shape(0), k = rows_a.shape(1), n = rows_a.shape(2);
    check_shape(differ_a, {B, n}, "differ");
    check_shape(weights_a, {B, n}, "weights");
    check_shape(pivots_a, {B, k}, "pivots");
    if (order < 0 || order > 3) throw std::invalid_argument("osd_search: order 0..3");
    const uint8_t *rows = rows_a.data(), *differ = differ_a.data();
    const int64_t *weights = weights_a.data(), *pivots = pivots_a.data();
    for (long long i = 0; i < B*k; i++)
        if (pivots[i] < 0 || pivots[i] >= n) throw std::invalid_argument("osd_search: pivots out of range");
    py::array_t<int64_t> out({B, 3LL});
    int64_t *od = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        parallel_for(B, threads, [&](long long b) {
            const long long words = (n + 63)/64, bytes = (n + 7)/8;
            std::vector<uint64_t> R(static_cast<size_t>(k*words), 0), d(static_cast<size_t>(words), 0),
                one(static_cast<size_t>(words)), two(static_cast<size_t>(words)), three(static_cast<size_t>(words));
            // table[p][v]: the weight of the positions byte p of a mismatch word has set (bit i of the byte: position 8p + i)
            std::vector<int64_t> table(static_cast<size_t>(bytes*256), 0);
            const int64_t *w = weights + b*n;
            for (long long i = 0; i < n; i++)
                if (differ[b*n + i]) d[static_cast<size_t>(i >> 6)] |= 1ULL << (i & 63);
            for (long long r = 0; r < k; r++)
                for (long long i = 0; i < n; i++)
                    if (rows[(b*k + r)*n + i]) R[static_cast<size_t>(r*words + (i >> 6))] |= 1ULL << (i & 63);
            for (long long p = 0; p < bytes; p++) {
                int64_t *t = table.data() + p*256;
                for (int v = 1; v < 256; v++) {
                    const long long i = p*8 + ctz64(static_cast<uint64_t>(v));
                    t[v] = t[v & (v - 1)] + (i < n ? w[i] : 0);
                }
            }
            std::vector<int64_t> bound(static_cast<size_t>(k));
            for (long long r = 0; r < k; r++) bound[static_cast<size_t>(r)] = w[pivots[b*k + r]];
            // The cost of the mismatches d ^ row, given up once it reaches `limit`
            auto cost = [&](const uint64_t *a, const uint64_t *row, int64_t limit) {
                int64_t c = 0;
                for (long long p = 0; p < bytes && c < limit; p += 4) {
                    const uint64_t v = a[p >> 3] ^ row[p >> 3];
                    const long long stop = std::min(p + 4, bytes);
                    for (long long q = p; q < stop; q++) c += table[static_cast<size_t>(q*256 + ((v >> (8*(q & 7))) & 255))];
                }
                return c;
            };
            std::vector<uint64_t> zero(static_cast<size_t>(words), 0);
            int64_t best = cost(d.data(), zero.data(), INT64_MAX);
            long long found[3] = {-1, -1, -1};
            auto row = [&](long long r) { return R.data() + r*words; };
            auto add = [&](const std::vector<uint64_t> &a, long long r, std::vector<uint64_t> &to) {
                for (long long x = 0; x < words; x++) to[static_cast<size_t>(x)] = a[static_cast<size_t>(x)] ^ row(r)[x];
            };
            if (order >= 1)
                for (long long i = 0; i < k; i++) {
                    if (bound[static_cast<size_t>(i)] >= best) continue;
                    const int64_t c = cost(d.data(), row(i), best);
                    if (c < best) { best = c; found[0] = i; found[1] = -1; found[2] = -1; }
                }
            if (order >= 2)
                for (long long i = 0; i + 1 < k; i++) {
                    const int64_t bi = bound[static_cast<size_t>(i)];
                    if (bi >= best) continue;
                    add(d, i, one);
                    for (long long j = i + 1; j < k; j++) {
                        if (bi + bound[static_cast<size_t>(j)] >= best) continue;
                        const int64_t c = cost(one.data(), row(j), best);
                        if (c < best) { best = c; found[0] = i; found[1] = j; found[2] = -1; }
                    }
                }
            if (order >= 3)
                for (long long i = 0; i + 2 < k; i++) {
                    const int64_t bi = bound[static_cast<size_t>(i)];
                    if (bi >= best) continue;
                    add(d, i, one);
                    for (long long j = i + 1; j + 1 < k; j++) {
                        const int64_t bj = bi + bound[static_cast<size_t>(j)];
                        if (bj >= best) continue;
                        add(one, j, two);
                        for (long long m = j + 1; m < k; m++) {
                            if (bj + bound[static_cast<size_t>(m)] >= best) continue;
                            const int64_t c = cost(two.data(), row(m), best);
                            if (c < best) { best = c; found[0] = i; found[1] = j; found[2] = m; }
                        }
                    }
                }
            for (int j = 0; j < 3; j++) od[b*3 + j] = found[j];
        });
    }
    return out;
}

} // namespace

void bind(py::module_ &m) {
    m.def("osd_search", &osd_search, py::arg("rows"), py::arg("differ"), py::arg("weights"), py::arg("pivots"),
          py::arg("order"), py::arg("threads") = 0,
          "Ordered statistics search: rows (B, k, n), mismatches of the order 0 word (B, n), integer weights (B, n), "
          "basis positions (B, k) -> rows to add (B, 3), -1 for none");
}

} // namespace rpps::osd
