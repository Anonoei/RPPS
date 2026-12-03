// Elimination over GF(2) (rpps.math.gf2)
#include "core/common.hpp"
#include "core/parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>
#include <pybind11/stl.h>

namespace rpps::gf2 {

namespace {

// rpps.math.gf2.eliminate_packed: reduced row echelon form over GF(2) of packed rows A (R, words) in place, pivots in
// the first ncols columns (column i at word i/64, bit 63 - i%64). Method of the Four Russians: up to 32 pivots are
// found (each candidate's bit read as the block's pivots would leave it), the pivot rows reduced among themselves,
// and in a single pass (threaded) every other row takes, per group of 8 pivots, one of the 256 combinations of that
// group's rows: the matrix is streamed once per 32 pivots (it is memory-bound). The same pivot choice and
// row swaps as the Python loop, so the same matrix bit for bit. Returns the pivot columns.
std::vector<long long> gf2_eliminate(py::array_t<uint64_t, py::array::c_style> A, long long ncols, int threads) {
    check_shape(A, {-1, -1}, "A");
    const long long R = A.shape(0), Wd = A.shape(1);
    if (ncols > Wd*64) throw std::invalid_argument("gf2_eliminate: ncols over the columns");
    uint64_t *a = A.mutable_data();
    std::vector<long long> piv;
    {
        py::gil_scoped_release nogil;
        auto bit = [&](long long row, long long col) -> int {
            return static_cast<int>((a[row*Wd + (col >> 6)] >> (63 - (col & 63))) & 1ULL);
        };
        std::vector<uint64_t> tab, tmp(Wd);
        long long r = 0, col = 0;
        while (col < ncols && r < R) {
            long long pc[32], np = 0;
            const long long w0 = col >> 6; // every pivot of this block is at or after word w0
            long long c = col;
            for (; c < ncols && np < 32 && r + np < R; c++) {
                // the first row from r + np whose bit c, once the block's pivots are taken out, is set
                long long p = -1;
                for (long long i = r + np; i < R; i++) {
                    int v = bit(i, c);
                    for (long long j = 0; j < np; j++)
                        if (bit(i, pc[j])) v ^= bit(r + j, c);
                    if (v) { p = i; break; }
                }
                if (p < 0) continue;
                uint64_t *rp = a + p*Wd;
                for (long long j = 0; j < np; j++)
                    if (bit(p, pc[j])) {
                        const uint64_t *pj = a + (r + j)*Wd;
                        for (long long w = w0; w < Wd; w++) rp[w] ^= pj[w];
                    }
                if (p != r + np) {
                    uint64_t *rq = a + (r + np)*Wd;
                    std::copy(rp, rp + Wd, tmp.begin());
                    std::copy(rq, rq + Wd, rp);
                    std::copy(tmp.begin(), tmp.end(), rq);
                }
                const uint64_t *nr = a + (r + np)*Wd;
                for (long long j = 0; j < np; j++) // keep the block's pivot rows reduced among themselves
                    if (bit(r + j, c)) {
                        uint64_t *pj = a + (r + j)*Wd;
                        for (long long w = w0; w < Wd; w++) pj[w] ^= nr[w];
                    }
                pc[np++] = c;
                piv.push_back(c);
            }
            col = c;
            if (np == 0) break;
            // per group of 8 pivot rows, their 256 combinations from word w0 (Gray code: one xor each)
            const long long span = Wd - w0, ng = (np + 7)/8;
            tab.assign(static_cast<std::size_t>(ng*256*span), 0ULL);
            for (long long gr = 0; gr < ng; gr++) {
                const long long gs = std::min(8LL, np - 8*gr), T = 1LL << gs;
                uint64_t *tg = tab.data() + gr*256*span;
                for (long long g = 1; g < T; g++) {
                    const long long j = ctz64(static_cast<uint64_t>(g));
                    const uint64_t *src = tg + (g ^ (1LL << j))*span, *pr = a + (r + 8*gr + j)*Wd + w0;
                    uint64_t *dst = tg + g*span;
                    for (long long w = 0; w < span; w++) dst[w] = src[w] ^ pr[w];
                }
            }
            const long long rb = r, nb = np;
            parallel_for(R, R*span > (1 << 15) ? threads : 1, [&](long long i) {
                if (i >= rb && i < rb + nb) return;
                uint64_t *ri = a + i*Wd;
                const uint64_t *t[4];
                long long nt = 0;
                for (long long gr = 0; gr < ng; gr++) { // the row's bits at every pivot, read before any change
                    long long idx = 0;
                    for (long long j = 8*gr; j < std::min(nb, 8*gr + 8); j++)
                        idx |= static_cast<long long>((ri[pc[j] >> 6] >> (63 - (pc[j] & 63))) & 1ULL) << (j - 8*gr);
                    if (idx) t[nt++] = tab.data() + (gr*256 + idx)*span;
                }
                for (long long q = 0; q < nt; q++)
                    for (long long w = 0; w < span; w++) ri[w0 + w] ^= t[q][w];
            });
            r += np;
        }
    }
    return piv;
}

} // namespace

void bind(py::module_ &m) {
    m.def("gf2_eliminate", &gf2_eliminate, "gf2_eliminate(A (R, words) uint64 in place, ncols, threads) -> pivot columns",
          py::arg("A"), py::arg("ncols"), py::arg("threads") = 0);
}

} // namespace rpps::gf2
