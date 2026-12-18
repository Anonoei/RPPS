// Elimination over GF(2) (rpps.math.gf2)
#include "core/common.hpp"
#include "core/parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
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

using Poly = std::vector<uint64_t>; // bit k of the words (little-endian): the coefficient of x^k

// The degree of a, known to be at most `top` (-1: a is 0)
long long degree(const Poly &a, long long top) {
    for (long long w = top >> 6; w >= 0; w--)
        if (a[w]) return w*64 + top64(a[w]);
    return -1;
}

// a ^= b x^s, b of degree db, a long enough for the result: only b's words are touched
void xor_shifted(uint64_t *__restrict a, const uint64_t *__restrict b, long long db, long long s) {
    const long long nb = (db >> 6) + 1, ws = s >> 6, bs = s & 63;
    a += ws;
    if (!bs) {
        for (long long i = 0; i < nb; i++) a[i] ^= b[i];
        return;
    }
    a[0] ^= b[0] << bs;
    for (long long i = 1; i < nb; i++) a[i] ^= (b[i] << bs) | (b[i - 1] >> (64 - bs));
    const uint64_t over = b[nb - 1] >> (64 - bs);
    if (over) a[nb] ^= over;
}

// The greatest common divisor over GF(2) of a and b (as long as each other), of degrees at most `top`: Euclid's, a step a
// degree at a time (the loop of rpps.math.gf2.pgcd), over the words the degrees still reach. Left in a; its degree is returned
long long gcd(Poly &a, Poly &b, long long top) {
    long long da = degree(a, top), db = degree(b, top);
    if (da < 0) { std::swap(a, b); return db; }
    while (db >= 0) {
        if (da < db) { std::swap(a, b); std::swap(da, db); }
        xor_shifted(a.data(), b.data(), db, da - db);
        da = degree(a, da);
        if (da < 0) { std::swap(a, b); return db; }
    }
    return da;
}

// rpps.math.gf2.pgcd_ends: for each end e from L down to min_end, the GCD of the rows of D (R, L) cut at e (a row's bits
// first = highest power), with its powers of x stripped, when its degree is at least min_deg: (e, the GCD's bytes, big-endian)
py::list gf2_pgcd_ends(py::array_t<uint8_t, py::array::c_style> D, long long min_end, long long min_deg) {
    check_shape(D, {-1, -1}, "D");
    const long long R = D.shape(0), L = D.shape(1);
    const uint8_t *d = D.data();
    std::vector<std::pair<long long, std::string>> found;
    {
        py::gil_scoped_release nogil;
        for (long long e = L; e >= min_end; e--) {
            const long long nw = (e + 63)/64 + 1;
            Poly g(nw, 0), p(nw, 0);
            long long dg = -1;
            for (long long r = 0; r < R; r++) {
                Poly &into = r == 0 ? g : p;
                into.assign(nw, 0);
                for (long long i = 0; i < e; i++)
                    if (d[r*L + i]) { const long long k = e - 1 - i; into[k >> 6] |= 1ULL << (k & 63); }
                dg = r == 0 ? degree(g, e - 1) : gcd(g, p, e - 1);
                if (dg < min_deg) break; // (the GCD only shrinks, and stripping x only lowers its degree)
            }
            if (dg < 0) continue;
            long long tz = 0; // (powers of x stripped)
            while (!((g[tz >> 6] >> (tz & 63)) & 1)) tz++;
            if (dg - tz < min_deg) continue;
            const long long nbits = dg - tz + 1, nbytes = (nbits + 7)/8;
            std::string out(nbytes, '\0');
            for (long long k = 0; k < nbits; k++)
                if ((g[(k + tz) >> 6] >> ((k + tz) & 63)) & 1) out[nbytes - 1 - (k >> 3)] |= static_cast<char>(1 << (k & 7));
            found.emplace_back(e, std::move(out));
        }
    }
    py::list res;
    for (auto &f : found) res.append(py::make_tuple(f.first, py::bytes(f.second)));
    return res;
}

} // namespace

void bind(py::module_ &m) {
    m.def("gf2_pgcd_ends", &gf2_pgcd_ends, "gf2_pgcd_ends(D (R, L) uint8, min_end, min_deg) -> [(e, gcd bytes)]",
          py::arg("D"), py::arg("min_end"), py::arg("min_deg"));
    m.def("gf2_eliminate", &gf2_eliminate, "gf2_eliminate(A (R, words) uint64 in place, ncols, threads) -> pivot columns",
          py::arg("A"), py::arg("ncols"), py::arg("threads") = 0);
}

} // namespace rpps::gf2
