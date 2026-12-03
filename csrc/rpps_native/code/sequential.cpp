// Sequential (stack) decoding of long constraint length convolutional codes (rpps/code/types/sequential.py _stack): the
// branch metrics come as integers from Python, so the search takes the same path as the reference. Frames are
// independent: they run on several threads.
#include "core/common.hpp"
#include "core/parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

namespace rpps::sequential {

namespace {

struct Node {
    uint64_t state;
    int32_t parent;
    int32_t depth;
};

py::tuple stack_decode(carray<int64_t> metrics_a, carray<uint64_t> taps_a, int constraint, long long info, long long budget,
                       int threads) {
    check_shape(metrics_a, {-1, -1, -1}, "metrics");
    const long long W = metrics_a.shape(0), T = metrics_a.shape(1), P = metrics_a.shape(2), n = taps_a.size();
    if (constraint < 1 || constraint > 64) throw std::invalid_argument("stack_decode: constraint length 1..64");
    if (n < 1 || n > 20 || P != (1LL << n)) throw std::invalid_argument("stack_decode: 2^n metrics per step");
    if (budget < 0 || budget > (1LL << 30)) throw std::invalid_argument("stack_decode: budget out of range");
    const int64_t *metrics = metrics_a.data();
    const uint64_t *taps = taps_a.data();
    const uint64_t full = constraint == 64 ? ~0ULL : (1ULL << constraint) - 1;
    py::array_t<uint8_t> paths({W, T});
    py::array_t<bool> done(static_cast<py::ssize_t>(W));
    uint8_t *pd = paths.mutable_data();
    bool *dd = done.mutable_data();
    {
        py::gil_scoped_release nogil;
        std::fill(pd, pd + W*T, uint8_t(0));
        parallel_for(W, threads, [&](long long w) {
            const int64_t *m = metrics + w*T*P;
            std::vector<Node> nodes;
            nodes.reserve(static_cast<size_t>(std::min(2*budget + 2, 1LL << 16)));
            nodes.push_back({0, -1, 0});
            std::priority_queue<std::pair<int64_t, int32_t>> heap; // Largest metric first, then the newest node
            heap.push({0, 0});
            long long expanded = 0;
            int32_t deepest = 0, end = 0;
            bool ok = false;
            while (!heap.empty()) {
                const int64_t metric = heap.top().first;
                const int32_t at = heap.top().second;
                heap.pop();
                const Node node = nodes[static_cast<size_t>(at)];
                if (node.depth == T) { end = at; ok = true; break; }
                if (expanded == budget) break;
                expanded++;
                const int branches = node.depth < info ? 2 : 1;
                for (int u = 0; u < branches; u++) {
                    const uint64_t reg = ((node.state << 1) | static_cast<uint64_t>(u)) & full;
                    long long pattern = 0;
                    for (long long j = 0; j < n; j++) pattern = (pattern << 1) | (popcount64(reg & taps[j]) & 1);
                    const int32_t child = static_cast<int32_t>(nodes.size());
                    nodes.push_back({reg, at, node.depth + 1});
                    if (node.depth + 1 > nodes[static_cast<size_t>(deepest)].depth) deepest = child;
                    heap.push({metric + m[node.depth*P + pattern], child});
                }
            }
            for (int32_t at = ok ? end : deepest; at > 0; at = nodes[static_cast<size_t>(at)].parent) {
                const Node &node = nodes[static_cast<size_t>(at)];
                pd[w*T + node.depth - 1] = static_cast<uint8_t>(node.state & 1);
            }
            dd[w] = ok;
        });
    }
    return py::make_tuple(paths, done);
}

} // namespace

void bind(py::module_ &m) {
    m.def("stack_decode", &stack_decode, py::arg("metrics"), py::arg("taps"), py::arg("constraint"), py::arg("info"),
          py::arg("budget"), py::arg("threads") = 0,
          "Stack decoding of frames of branch metrics (W, T, 2^n): (input bits (W, T), reached the end (W,))");
}

} // namespace rpps::sequential
