// Block FEC decoders: LDPC min-sum (rpps/code/types/ldpc.py) and the algebraic decoding of cyclic codes over
// GF(2^m) (rpps/math/cyclic.py: Reed-Solomon with erasures, binary BCH). Codewords are independent: batches run on
// several threads.
#include "common.hpp"
#include "parallel.hpp"

#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <limits>
#include <vector>

namespace rpps {

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();

// phi(x) = -log(tanh(x/2)), its own inverse: the sum-product check update in the log domain, as rpps/code/types/ldpc.py
// _phi computes it. Below PHI_SMALL its series -log(x/2) + x^2/24 (x clamped at 1e-9: phi 21.4); from there to PHI_TOP
// linear interpolation in a table every 1/PHI_RES (error under 5e-4); past PHI_TOP the table's last value (phi(16) 2e-7).
// Twice to four times the speed of log(tanh) per edge.
constexpr double PHI_SMALL = 0.25, PHI_TOP = 16.0, PHI_RES = 64.0;
constexpr int PHI_N = static_cast<int>(PHI_TOP*PHI_RES) + 1;

const std::vector<double> &phi_table() {
    static const std::vector<double> t = [] {
        std::vector<double> v(PHI_N);
        for (int i = 0; i < PHI_N; i++) {
            const double x = std::max(i/PHI_RES, 1e-9);
            v[static_cast<size_t>(i)] = -std::log(std::tanh(0.5*x));
        }
        return v;
    }();
    return t;
}

inline double phi(const double *table, double x) {
    if (x < PHI_SMALL) {
        x = std::max(x, 1e-9);
        return -std::log(0.5*x) + x*x/24.0;
    }
    if (x >= PHI_TOP) return table[PHI_N - 1];
    const double u = x*PHI_RES;
    const long long i = static_cast<long long>(u);
    const double f = u - static_cast<double>(i);
    return table[i] + f*(table[i + 1] - table[i]);
}

// Layered decoding (rpps/code/types/ldpc.py layered): the checks in `rows` order (a colouring's layers one after the
// other: within a layer no two checks share a variable, so going row by row gives what the numpy decoder's layer at a
// time does). For each check: q = total - r (the variable's value without this check), the sign product, then
//   min-sum (SP false): the two smallest |q|, r = alpha * sign * the smallest of the others
//   sum-product (SP true): r = sign * phi(sum of phi|q| of the others), exact (no alpha)
// and total = q + r. Each codeword stops when every check holds.
template <bool SP>
py::tuple ldpc_layered(carray<double> llr, carray<int64_t> var_a, carray<int64_t> cstart_a, carray<int64_t> deg_a,
                       carray<int64_t> rows_a, int iters, double alpha, int threads) {
    check_shape(llr, {-1, -1}, "llr");
    const long long B = llr.shape(0), N = llr.shape(1), E = var_a.size(), M = cstart_a.size(), R = rows_a.size();
    check_shape(deg_a, {M}, "deg");
    const int64_t *var = var_a.data(), *cstart = cstart_a.data(), *deg = deg_a.data(), *rows = rows_a.data();
    for (long long e = 0; e < E; e++)
        if (var[e] < 0 || var[e] >= N) throw std::invalid_argument("ldpc: edge tables out of range");
    for (long long c = 0; c < M; c++)
        if (deg[c] < 1 || cstart[c] < 0 || cstart[c] + deg[c] > E) throw std::invalid_argument("ldpc: check tables out of range");
    for (long long k = 0; k < R; k++)
        if (rows[k] < 0 || rows[k] >= M) throw std::invalid_argument("ldpc: row order out of range");
    py::array_t<bool> hard({B, N});
    py::array_t<bool> conv(static_cast<py::ssize_t>(B));
    const double *ch_all = llr.data();
    const double *ptab = phi_table().data(); // (built before the threads start)
    bool *hd = hard.mutable_data(), *cv = conv.mutable_data();
    {
        py::gil_scoped_release nogil;
        parallel_for(B, threads, [&](long long b) {
            const double *ch = ch_all + b*N;
            std::vector<double> total(ch, ch + N), r(E, 0.0), q, p;
            bool done = false;
            for (int it = 0; it < iters && !done; it++) {
                for (long long k = 0; k < R; k++) {
                    const long long c = rows[k], e0 = cstart[c], d = deg[c];
                    q.resize(static_cast<size_t>(d));
                    int negs = 0;
                    if constexpr (SP) {
                        p.resize(static_cast<size_t>(d));
                        double sum = 0.0;
                        for (long long j = 0; j < d; j++) {
                            const double v = total[var[e0 + j]] - r[e0 + j];
                            q[j] = v;
                            if (v < 0) negs++;
                            p[j] = phi(ptab, std::fabs(v));
                            sum += p[j];
                        }
                        const double total_sign = (negs % 2 == 1) ? -1.0 : 1.0;
                        for (long long j = 0; j < d; j++) {
                            const double s = total_sign * (q[j] < 0 ? -1.0 : 1.0);
                            const double nr = s*phi(ptab, sum - p[j]);
                            r[e0 + j] = nr;
                            total[var[e0 + j]] = q[j] + nr;
                        }
                    } else {
                        long long i1 = 0; double min1 = INF;
                        for (long long j = 0; j < d; j++) {
                            const double v = total[var[e0 + j]] - r[e0 + j];
                            q[j] = v;
                            if (v < 0) negs++;
                            const double a = std::fabs(v);
                            if (j == 0 || a < min1) { min1 = a; i1 = j; } // first minimum, as argmin
                        }
                        double min2 = INF;
                        for (long long j = 0; j < d; j++) if (j != i1) min2 = std::min(min2, std::fabs(q[j]));
                        const double total_sign = (negs % 2 == 1) ? -1.0 : 1.0;
                        for (long long j = 0; j < d; j++) {
                            const double s = total_sign * (q[j] < 0 ? -1.0 : 1.0);
                            const double nr = alpha*s*(j == i1 ? min2 : min1);
                            r[e0 + j] = nr;
                            total[var[e0 + j]] = q[j] + nr;
                        }
                    }
                }
                done = true;
                for (long long c = 0; c < M && done; c++) {
                    int par = 0;
                    for (long long j = 0; j < deg[c]; j++) par ^= total[var[cstart[c] + j]] < 0 ? 1 : 0;
                    if (par) done = false;
                }
            }
            for (long long v = 0; v < N; v++) hd[b*N + v] = total[v] < 0;
            cv[b] = done;
        });
    }
    return py::make_tuple(hard, conv);
}

// ---------------------------------------------------------------- GF(2^m) and cyclic codes
// exp (2*size) / log (size) tables of rpps.math.gf.GF. Polynomials lowest degree first, as in rpps.math.cyclic.
struct GF {
    const int64_t *exp, *log;
    int64_t q; // size - 1

    int64_t mod(int64_t e) const { e %= q; return e < 0 ? e + q : e; }
    // A sum of two exponents below q: no division (a decode is mostly these)
    int64_t add(int64_t a, int64_t b) const { const int64_t e = a + b; return e >= q ? e - q : e; }
    int64_t mul(int64_t a, int64_t b) const { return (a == 0 || b == 0) ? 0 : exp[add(log[a], log[b])]; }
    int64_t inv(int64_t a) const { return exp[mod(q - log[a])]; }
    int64_t pow_alpha(int64_t e) const { return exp[mod(e)]; }
    int64_t pow(int64_t a, int64_t e) const {
        if (e == 0) return 1;
        if (a == 0) return 0;
        return exp[mod(log[a]*e)];
    }
};

// S_i = r(alpha^((fcr + i)*prim)), i < nroots, position 0 the highest power of x: the exponent of every set symbol worked out
// as it comes
void syndromes(const GF &gf, const int64_t *w, long long N, int nroots, int fcr, int prim, int64_t *S) {
    for (int i = 0; i < nroots; i++) {
        int64_t acc = 0;
        const int64_t step = static_cast<int64_t>(fcr + i)*prim;
        for (long long k = 0; k < N; k++)
            if (w[k]) acc ^= gf.exp[gf.mod(gf.log[w[k]] + (N - 1 - k)*step)];
        S[i] = acc;
    }
}

// A table of more entries than this (nroots x N) leaves the cache and is slower than syndromes() (a DVB-S2 BCH frame's is
// over a million; RS(255, 223)'s 8160)
constexpr long long SYN_TABLE_MAX = 1 << 16;

// The syndromes of many words of one length from tables built once: exponent (N-1-k)(fcr+i)prim mod q of every (i, k), and exp
// doubled, so log[w_k] + e_ik indexes it with no division: the same values as syndromes(), for short words.
struct SynTable {
    long long N;
    int nroots;
    std::vector<int64_t> e, exp2;
    SynTable(const GF &gf, long long N_, int nroots_, int fcr, int prim) : N(N_), nroots(nroots_), e(static_cast<std::size_t>(nroots_*N_)), exp2(2*gf.q) {
        for (int64_t k = 0; k < 2*gf.q; k++) exp2[k] = gf.exp[k % gf.q];
        for (int i = 0; i < nroots; i++) {
            const int64_t step = gf.mod(static_cast<int64_t>(fcr + i)*prim);
            int64_t v = 0; // (N-1-k) step mod q, from k = N-1 down
            for (long long k = N - 1; k >= 0; k--) { e[i*N + k] = v; v += step; if (v >= gf.q) v -= gf.q; }
        }
    }
    void run(const GF &gf, const int64_t *w, int64_t *S) const {
        for (int i = 0; i < nroots; i++) {
            const int64_t *ei = e.data() + i*N;
            int64_t acc = 0;
            for (long long k = 0; k < N; k++)
                if (w[k]) acc ^= exp2[gf.log[w[k]] + ei[k]];
            S[i] = acc;
        }
    }
};

// Whether a word of bits is a codeword of a binary cyclic code, from its remainder by the generator polynomial, eight bits a
// step: zero exactly when every syndrome is (the generator's roots are the syndromes' and their conjugates), at a small
// part of their cost. Most words after an inner decoder are clean. A generator of degree 8 .. WORDS*64 - 1 only (usable)
struct Remainder {
    static constexpr int WORDS = 4;
    using Reg = std::array<uint64_t, WORDS>;
    int r = 0;
    bool usable = false;
    std::vector<Reg> table; // t(x) x^r mod g(x), t < 256

    Remainder(const GF &gf, int nroots, int fcr, int prim) {
        std::vector<char> root(static_cast<std::size_t>(gf.q), 0);
        std::vector<int64_t> g{1}; // lowest degree first
        for (int i = 0; i < nroots; i++)
            for (int64_t j = gf.mod(static_cast<int64_t>(fcr + i)*prim); !root[j]; j = gf.mod(2*j)) {
                root[j] = 1;
                if (static_cast<int>(g.size()) > WORDS*64 - 1) return;
                g.push_back(0);
                for (std::size_t k = g.size() - 1; k > 0; k--) g[k] = g[k - 1] ^ gf.mul(g[k], gf.exp[j]);
                g[0] = gf.mul(g[0], gf.exp[j]);
            }
        r = static_cast<int>(g.size()) - 1;
        if (r < 8) return;
        Reg low{}; // g without its leading term
        for (int k = 0; k < r; k++) {
            if (g[k] != 0 && g[k] != 1) return; // (not over GF(2): not this field's own code)
            if (g[k]) low[k/64] |= uint64_t{1} << (k % 64);
        }
        std::array<Reg, 8> power; // x^(r + b) mod g
        power[0] = low;
        for (int b = 1; b < 8; b++) {
            const bool over = (power[b - 1][(r - 1)/64] >> ((r - 1) % 64)) & 1;
            power[b] = shifted(power[b - 1], 1);
            if (over) add(power[b], low);
        }
        table.assign(256, Reg{});
        for (int t = 0; t < 256; t++)
            for (int b = 0; b < 8; b++)
                if ((t >> b) & 1) add(table[t], power[b]);
        usable = true;
    }
    static void add(Reg &a, const Reg &b) { for (int i = 0; i < WORDS; i++) a[i] ^= b[i]; }
    // a x^n (n 1 .. 8), the terms from x^r on dropped
    Reg shifted(const Reg &a, int n) const {
        Reg out;
        for (int i = WORDS - 1; i >= 0; i--) out[i] = (a[i] << n) | (i ? a[i - 1] >> (64 - n) : 0);
        for (int k = r; k < WORDS*64; k += 64 - k % 64) out[k/64] &= (uint64_t{1} << (k % 64)) - 1;
        return out;
    }
    // w: N symbols, the highest power first; false for a symbol that is not a bit too
    bool zero(const int64_t *w, long long N) const {
        Reg reg{};
        int64_t other = 0;
        long long k = 0;
        const auto step = [&](unsigned in, int n) {
            const int from = r - n;
            uint64_t top = reg[from/64] >> (from % 64);
            if (from % 64 > 64 - n && from/64 + 1 < WORDS) top |= reg[from/64 + 1] << (64 - from % 64);
            reg = shifted(reg, n);
            reg[0] |= in;
            add(reg, table[top & ((1u << n) - 1)]);
        };
        if (const int head = static_cast<int>(N % 8)) {
            unsigned in = 0;
            for (; k < head; k++) { in = 2*in + static_cast<unsigned>(w[k] & 1); other |= w[k] >> 1; }
            step(in, head);
        }
        for (; k < N; k += 8) {
            unsigned in = 0;
            for (int j = 0; j < 8; j++) { in = 2*in + static_cast<unsigned>(w[k + j] & 1); other |= w[k + j] >> 1; }
            step(in, 8);
        }
        uint64_t any = 0;
        for (int i = 0; i < WORDS; i++) any |= reg[i];
        return !any && !other;
    }
};

void berlekamp_massey(const GF &gf, const int64_t *S, int nroots, const std::vector<int64_t> *gamma, std::vector<int64_t> &sigma, int &L) {
    sigma.assign(nroots + 1, 0);
    int e = 0;
    if (!gamma) {
        sigma[0] = 1;
    } else {
        e = static_cast<int>(gamma->size()) - 1;
        std::copy(gamma->begin(), gamma->end(), sigma.begin());
    }
    std::vector<int64_t> prev = sigma, T, shifted(nroots + 1);
    L = e;
    int m = 1;
    int64_t b = 1;
    for (int n = e; n < nroots; n++) {
        int64_t d = S[n];
        for (int i = 1; i <= std::min(L, n); i++) d ^= gf.mul(sigma[i], S[n - i]);
        if (d == 0) { m++; continue; }
        T = sigma;
        std::fill(shifted.begin(), shifted.end(), 0);
        const int64_t f = gf.mul(d, gf.inv(b));
        for (int i = m; i <= nroots; i++) shifted[i] = gf.mul(f, prev[i - m]);
        for (int i = 0; i <= nroots; i++) sigma[i] ^= shifted[i];
        if (2*L <= n + e) { L = n + 1 - L + e; prev = T; b = d; m = 1; }
        else m++;
    }
}

// Whether sigma (degree L >= 2) has L distinct roots in the field, i.e. divides x^(2^m) - x: x squared m times mod sigma
// gives x again. The locator of an uncorrectable word almost never does, and this is cheaper than searching it for roots
bool splits(const GF &gf, const std::vector<int64_t> &sigma, int L) {
    if (!sigma[L]) return false;
    const int64_t lead = gf.inv(sigma[L]);
    std::vector<int64_t> low(L), r(L, 0), s(2*L - 1);
    for (int i = 0; i < L; i++) low[i] = gf.mul(sigma[i], lead);
    r[1] = 1;
    for (int64_t size = 1; size <= gf.q; size *= 2) {
        std::fill(s.begin(), s.end(), 0);
        for (int i = 0; i < L; i++) s[2*i] = gf.mul(r[i], r[i]); // (the cross terms cancel in characteristic 2)
        for (int d = 2*L - 2; d >= L; d--)
            if (s[d])
                for (int i = 0; i < L; i++) s[d - L + i] ^= gf.mul(s[d], low[i]);
        std::copy(s.begin(), s.begin() + L, r.begin());
    }
    for (int i = 0; i < L; i++)
        if (r[i] != (i == 1)) return false;
    return true;
}

// Errors (and erasures, sorted unique positions) of one word of length N. false: uncorrectable
bool correct(const GF &gf, const int64_t *S, long long N, int nroots, int t, int fcr, int prim, bool binary,
             const std::vector<long long> &erasures, std::vector<long long> &pos, std::vector<int64_t> &val) {
    pos.clear(); val.clear();
    const int e = static_cast<int>(erasures.size());
    std::vector<int64_t> sigma;
    int L;
    if (e) {
        if (e > nroots) return false;
        std::vector<int64_t> g{1};
        for (long long p : erasures) {
            const int64_t X = gf.pow_alpha(gf.mod((N - 1 - p)*prim));
            std::vector<int64_t> nx(g.size() + 1, 0);
            for (std::size_t i = 0; i < g.size(); i++) nx[i] = g[i];
            for (std::size_t i = 0; i < g.size(); i++) nx[i + 1] ^= gf.mul(g[i], X);
            g.swap(nx);
        }
        berlekamp_massey(gf, S, nroots, &g, sigma, L);
        if (2*L - e > nroots) return false;
    } else {
        berlekamp_massey(gf, S, nroots, nullptr, sigma, L);
        if (L > t) return false;
    }
    int m = 0;
    while ((int64_t{1} << m) <= gf.q) m++;
    if (L >= 2 && static_cast<long long>(m)*L*L < N*(L + 1) && !splits(gf, sigma, L)) return false;
    // Chien search: term i at position k is sigma_i alpha^(-(N-1-k) prim i), so each step to k + 1 adds prim i to its exponent
    std::vector<int64_t> lg(L + 1, 0), inc(L + 1, 0);
    for (int i = 0; i <= L; i++)
        if (sigma[i]) { lg[i] = gf.mod(gf.log[sigma[i]] - static_cast<int64_t>(N - 1)*prim*i); inc[i] = gf.mod(static_cast<int64_t>(prim)*i); }
    for (long long k = 0; k < N; k++) {
        int64_t v = 0;
        for (int i = 0; i <= L; i++)
            if (sigma[i]) {
                v ^= gf.exp[lg[i]];
                lg[i] += inc[i];
                if (lg[i] >= gf.q) lg[i] -= gf.q;
            }
        if (v == 0) pos.push_back(k);
    }
    if (static_cast<int>(pos.size()) != L) return false;
    if (binary) { val.assign(L, 1); return true; }
    std::vector<int64_t> omega(nroots, 0); // Forney
    for (int i = 0; i < nroots; i++)
        for (int j = 0; j < std::min(i + 1, L + 1); j++) omega[i] ^= gf.mul(sigma[j], S[i - j]);
    for (long long p : pos) {
        const int64_t x = gf.pow_alpha((N - 1 - p)*prim), xinv = gf.inv(x);
        int64_t num = 0, den = 0;
        for (int k = 0; k < nroots; k++) num ^= gf.mul(omega[k], gf.pow(xinv, k));
        for (int i = 1; i <= L; i += 2) den ^= gf.mul(sigma[i], gf.pow(xinv, i - 1));
        if (den == 0) return false;
        val.push_back(gf.mul(gf.mul(num, gf.inv(den)), gf.pow(x, 1 - fcr)));
    }
    return true;
}

GF make_gf(carray<int64_t> &exp, carray<int64_t> &log) {
    const int64_t size = log.size();
    if (size < 2 || exp.size() < 2*size - 1) throw std::invalid_argument("GF tables: exp needs 2*size entries, log size");
    return GF{exp.data(), log.data(), size - 1};
}

void check_symbols(const int64_t *w, long long n, int64_t size) {
    for (long long k = 0; k < n; k++)
        if (w[k] < 0 || w[k] >= size) throw std::invalid_argument("symbol outside the field");
}

// Syndromes of many words: S_i = sum_k w_k alpha^((N-1-k)(fcr+i) prim), the exponent of every (i, k) taken mod q once
// for all words (a table) and exp doubled so log[w_k] + e_ik indexes it with no modulo: independent lookups a symbol,
// words in parallel. The same values as SynTable below.
py::array_t<int64_t> gf_syndromes(carray<int64_t> words, carray<int64_t> exp, carray<int64_t> log, int nroots, int fcr, int prim,
                                  int threads) {
    GF gf = make_gf(exp, log);
    check_shape(words, {-1, -1}, "words");
    const long long W = words.shape(0), N = words.shape(1);
    check_symbols(words.data(), W*N, gf.q + 1);
    py::array_t<int64_t> S({W, static_cast<long long>(nroots)});
    const int64_t *w = words.data();
    int64_t *out = S.mutable_data();
    {
        py::gil_scoped_release nogil;
        const int64_t q = gf.q;
        std::vector<int64_t> exp2(2*q);
        for (int64_t e = 0; e < 2*q; e++) exp2[e] = gf.exp[e % q];
        std::vector<int64_t> e(static_cast<std::size_t>(nroots*N));
        for (int i = 0; i < nroots; i++) {
            const int64_t step = gf.mod(static_cast<int64_t>(fcr + i)*prim);
            int64_t v = 0; // (N-1-k) step mod q, from k = N-1 down
            for (long long k = N - 1; k >= 0; k--) { e[i*N + k] = v; v += step; if (v >= q) v -= q; }
        }
        const int64_t *lg = gf.log, *ex = exp2.data(), *et = e.data();
        parallel_for(W, W*N*nroots > (1 << 16) ? threads : 1, [&](long long r) {
            const int64_t *x = w + r*N;
            int64_t *o = out + r*nroots;
            for (int i = 0; i < nroots; i++) {
                const int64_t *ei = et + i*N;
                int64_t acc = 0;
                for (long long k = 0; k < N; k++)
                    if (x[k]) acc ^= ex[lg[x[k]] + ei[k]];
                o[i] = acc;
            }
        });
    }
    return S;
}

// One word from its syndromes: (positions, values), or None when it can't be corrected
py::object cyclic_correct(carray<int64_t> S, carray<int64_t> exp, carray<int64_t> log, long long N, int nroots, int t, int fcr,
                          int prim, bool binary, std::vector<long long> erasures) {
    GF gf = make_gf(exp, log);
    if (S.size() < nroots) throw std::invalid_argument("too few syndromes");
    std::sort(erasures.begin(), erasures.end());
    erasures.erase(std::unique(erasures.begin(), erasures.end()), erasures.end());
    if (binary && !erasures.empty()) throw std::invalid_argument("Erasures need a non-binary code (Reed-Solomon)");
    std::vector<long long> pos;
    std::vector<int64_t> val;
    bool ok;
    {
        py::gil_scoped_release nogil;
        ok = correct(gf, S.data(), N, nroots, t, fcr, prim, binary, erasures, pos, val);
    }
    if (!ok) return py::none();
    auto p = empty<int64_t>(pos.size()), v = empty<int64_t>(val.size());
    std::copy(pos.begin(), pos.end(), p.mutable_data());
    std::copy(val.begin(), val.end(), v.mutable_data());
    return py::make_tuple(p, v);
}

// Every word (W, N) decoded in place: errors[w] = 0 (syndromes zero), -1 (uncorrectable), else the corrected count
// (non-zero error values for RS, bit flips for binary). erased (W, N): positions known unreliable (none: empty).
// verify: re-check the corrected word's syndromes (Reed-Solomon does).
py::tuple cyclic_decode(carray<int64_t> words, carray<uint8_t> erased, carray<int64_t> exp, carray<int64_t> log, int nroots, int t,
                        int fcr, int prim, bool binary, bool verify, int threads) {
    GF gf = make_gf(exp, log);
    check_shape(words, {-1, -1}, "words");
    const long long W = words.shape(0), N = words.shape(1);
    const bool have_erased = erased.size() > 0;
    if (have_erased) check_shape(erased, {W, N}, "erased");
    if (binary && have_erased) throw std::invalid_argument("Erasures need a non-binary code (Reed-Solomon)");
    check_symbols(words.data(), W*N, gf.q + 1);
    py::array_t<int64_t> out({W, N});
    auto errors = empty<int64_t>(static_cast<std::size_t>(W));
    int64_t *o = out.mutable_data(), *er = errors.mutable_data();
    std::copy(words.data(), words.data() + W*N, o);
    const uint8_t *ers = erased.data();
    {
        py::gil_scoped_release nogil;
        std::unique_ptr<SynTable> table;
        if (static_cast<long long>(nroots)*N <= SYN_TABLE_MAX) table = std::make_unique<SynTable>(gf, N, nroots, fcr, prim);
        std::unique_ptr<Remainder> rem; // (a binary code: clean words are told without their syndromes)
        if (binary) rem = std::make_unique<Remainder>(gf, nroots, fcr, prim);
        const auto syn = [&](const int64_t *w, int64_t *s) {
            if (table) table->run(gf, w, s);
            else syndromes(gf, w, N, nroots, fcr, prim, s);
        };
        parallel_for(W, threads, [&](long long w) {
            int64_t *word = o + w*N;
            std::vector<int64_t> S(nroots), S2(nroots), val;
            std::vector<long long> pos, eras;
            if (rem && rem->usable && rem->zero(word, N)) { er[w] = 0; return; }
            syn(word, S.data());
            if (std::all_of(S.begin(), S.end(), [](int64_t s) { return s == 0; })) { er[w] = 0; return; }
            if (have_erased)
                for (long long k = 0; k < N; k++) if (ers[w*N + k]) eras.push_back(k);
            if (!correct(gf, S.data(), N, nroots, t, fcr, prim, binary, eras, pos, val)) { er[w] = -1; return; }
            std::vector<int64_t> fixed(word, word + N);
            for (std::size_t i = 0; i < pos.size(); i++) fixed[pos[i]] ^= val[i];
            if (verify) {
                syn(fixed.data(), S2.data());
                if (std::any_of(S2.begin(), S2.end(), [](int64_t s) { return s != 0; })) { er[w] = -1; return; }
            }
            std::copy(fixed.begin(), fixed.end(), word);
            er[w] = binary ? static_cast<int64_t>(pos.size())
                           : static_cast<int64_t>(std::count_if(val.begin(), val.end(), [](int64_t v) { return v != 0; }));
        });
    }
    return py::make_tuple(out, errors);
}

// Words of a Reed-Solomon code that decode, per phase of a stream of field elements (rpps.analysis.identify._scans._rs_ok):
// word w of phase p is the n symbols from p + (first + w) n, sent as positions off .. off + n - 1 of the N-symbol codeword,
// the rest (erased) punctured. Every window's syndromes come from one running XOR per root: x_m = seg[m] b^-m, b the root,
// and S(s) = b^(N-1-off+s) (X[s+n] ^ X[s]), where word by word they cost n products each. A window of one repeated value
// is not counted. need > 0: a phase that can no longer reach it is left. zero: only words whose syndromes are all zero count
// (_rs_zero): the running XOR of the first root alone, the other syndromes of the few words it passes one by one.
py::array_t<int64_t> rs_count_decodes(carray<int64_t> seg, carray<int64_t> phases, long long first, int words, int need,
                                      long long n, long long N, long long off, carray<int64_t> erased, carray<int64_t> exp,
                                      carray<int64_t> log, int nroots, int t, int fcr, int prim, int threads, bool zero) {
    GF gf = make_gf(exp, log);
    check_shape(seg, {-1}, "seg");
    check_shape(phases, {-1}, "phases");
    const long long L = seg.shape(0), P = phases.shape(0);
    check_symbols(seg.data(), L, gf.q + 1);
    if (n < 1 || off < 0 || off + n > N || first < 0 || words < 0) throw std::invalid_argument("rs_count_decodes: word layout");
    long long lo = L, hi = 0;
    for (long long i = 0; i < P; i++) {
        const long long p = phases.data()[i];
        if (p < 0 || p + (first + words)*n > L) throw std::invalid_argument("rs_count_decodes: a word past the stream");
        lo = std::min(lo, p + first*n);
        hi = std::max(hi, p + (first + words)*n);
    }
    auto out = empty<int64_t>(static_cast<std::size_t>(P));
    int64_t *o = out.mutable_data();
    std::fill(o, o + P, 0);
    if (!P || !words) return out;
    const int64_t *x = seg.data(), *ph = phases.data();
    const std::vector<long long> eras(erased.data(), erased.data() + erased.size());
    {
        py::gil_scoped_release nogil;
        const long long M = hi - lo, q = gf.q;
        const int R = zero ? 1 : nroots; // Roots a running XOR is kept for
        std::vector<int64_t> X(static_cast<std::size_t>((M + 1)*R), 0), step(nroots);
        for (int i = 0; i < nroots; i++) step[i] = gf.mod(static_cast<int64_t>(fcr + i)*prim);
        std::vector<long long> run(static_cast<std::size_t>(M)); // How many equal symbols end here
        std::vector<int64_t> back(nroots, 0);                    // -m step mod q
        for (long long m = 0; m < M; m++) {
            const int64_t v = x[lo + m];
            run[m] = m && v == x[lo + m - 1] ? run[m - 1] + 1 : 1;
            for (int i = 0; i < R; i++) {
                X[(m + 1)*R + i] = X[m*R + i] ^ (v ? gf.exp[gf.add(gf.log[v], back[i])] : 0);
                back[i] -= step[i];
                if (back[i] < 0) back[i] += q;
            }
        }
        parallel_for(P, zero ? 1 : threads, [&](long long j) { // (a zero test is too little work to hand out)
            std::vector<int64_t> S(nroots), val;
            std::vector<long long> pos;
            long long ok = 0;
            for (int w = 0; w < words; w++) {
                if (need && ok + (words - w) < need) break;
                const long long s = ph[j] + (first + w)*n - lo;
                if (run[s + n - 1] >= n) continue;
                if (zero) {
                    if (X[s + n] != X[s]) continue;
                    bool all = true;
                    for (int i = 1; i < nroots && all; i++) {
                        int64_t acc = 0, e = gf.mod((N - 1 - off)*step[i]); // (N-1-off-k) step mod q
                        for (long long k = 0; k < n; k++) {
                            const int64_t v = x[lo + s + k];
                            if (v) acc ^= gf.exp[gf.add(gf.log[v], e)];
                            e -= step[i];
                            if (e < 0) e += q;
                        }
                        all = acc == 0;
                    }
                    ok += all;
                    continue;
                }
                bool clean = true;
                for (int i = 0; i < nroots; i++) {
                    const int64_t d = X[(s + n)*R + i] ^ X[s*R + i];
                    S[i] = d ? gf.exp[gf.mod(gf.log[d] + (N - 1 - off + s)*step[i])] : 0;
                    clean = clean && !S[i];
                }
                if (!clean) {
                    if (!correct(gf, S.data(), N, nroots, t, fcr, prim, false, eras, pos, val)) continue;
                    bool left = false; // The corrected word's syndromes: what the corrections do not take off
                    for (int i = 0; i < nroots && !left; i++) {
                        int64_t r = S[i];
                        for (std::size_t k = 0; k < pos.size(); k++)
                            if (val[k]) r ^= gf.exp[gf.mod(gf.log[val[k]] + (N - 1 - pos[k])*step[i])];
                        left = r != 0;
                    }
                    if (left) continue;
                }
                ok++;
            }
            o[j] = ok;
        });
    }
    return out;
}

// LDPC normalized min-sum, flooding (every check from the same totals; rpps.code.types.ldpc, schedule "flooding"), frames in parallel.
// llr (B, n); idx (c, dmax) with deg (c) valid entries a row. Returns the totals (B, n). Ties in the minimum go to the
// first entry, as numpy's argmin.
py::array_t<double> ldpc_flood(carray<double> llr, carray<int64_t> idx, carray<int64_t> deg, int iters, double alpha, int threads) {
    check_shape(llr, {-1, -1}, "llr");
    check_shape(idx, {-1, -1}, "idx");
    const long long B = llr.shape(0), n = llr.shape(1), C = idx.shape(0), D = idx.shape(1);
    check_shape(deg, {C}, "deg");
    const int64_t *ix = idx.data(), *dg = deg.data();
    for (long long i = 0; i < C; i++) {
        if (dg[i] < 0 || dg[i] > D) throw std::invalid_argument("ldpc_flood: deg");
        for (long long j = 0; j < dg[i]; j++)
            if (ix[i*D + j] < 0 || ix[i*D + j] >= n) throw std::invalid_argument("ldpc_flood: idx outside the word");
    }
    py::array_t<double> out({B, n});
    const double *L = llr.data();
    double *T = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        parallel_for(B, threads, [&](long long b) {
            const double *l = L + b*n;
            double *t = T + b*n;
            std::vector<double> msg(static_cast<std::size_t>(C*D), 0.0), nt(n), q(D);
            std::copy(l, l + n, t);
            for (int it = 0; it < iters; it++) {
                std::copy(l, l + n, nt.begin());
                for (long long i = 0; i < C; i++) {
                    const long long d = dg[i];
                    if (!d) continue;
                    double *m = msg.data() + i*D;
                    const int64_t *ii = ix + i*D;
                    double m1 = INFINITY, m2 = INFINITY;
                    long long i1 = 0;
                    int neg = 0;
                    for (long long j = 0; j < d; j++) {
                        q[j] = t[ii[j]] - m[j];
                        const double a = std::fabs(q[j]);
                        if (q[j] < 0) neg ^= 1;
                        if (a < m1) { m2 = m1; m1 = a; i1 = j; }
                        else if (a < m2) m2 = a;
                    }
                    if (std::isinf(m2)) m2 = m1;
                    for (long long j = 0; j < d; j++) {
                        const double sg = ((neg ^ (q[j] < 0 ? 1 : 0)) ? -1.0 : 1.0);
                        m[j] = alpha*sg*(j == i1 ? m2 : m1);
                        nt[ii[j]] += m[j];
                    }
                }
                std::copy(nt.begin(), nt.end(), t);
            }
        });
    }
    return out;
}

} // namespace

void register_fec(py::module_ &m) {
    m.def("ldpc_flood", &ldpc_flood, "ldpc_flood(llr (B, n), idx (c, dmax), deg (c), iters, alpha, threads) -> totals (B, n)",
          py::arg("llr"), py::arg("idx"), py::arg("deg"), py::arg("iters"), py::arg("alpha"), py::arg("threads") = 0);
    m.def("ldpc_sumproduct", [](carray<double> llr, carray<int64_t> var, carray<int64_t> cstart, carray<int64_t> deg,
                                carray<int64_t> rows, int iters, int threads) {
              return ldpc_layered<true>(llr, var, cstart, deg, rows, iters, 1.0, threads);
          }, "ldpc_sumproduct(llr (B, N), var, cstart, deg, rows (check order: the layers), iters, threads) -> (hard (B, N), converged (B))",
          py::arg("llr"), py::arg("var"), py::arg("cstart"), py::arg("deg"), py::arg("rows"), py::arg("iters"), py::arg("threads") = 0);
    m.def("ldpc_minsum", &ldpc_layered<false>, "ldpc_minsum(llr (B, N), var, cstart, deg, rows (check order: the layers), iters, alpha, threads) -> (hard (B, N), converged (B))",
          py::arg("llr"), py::arg("var"), py::arg("cstart"), py::arg("deg"), py::arg("rows"), py::arg("iters"), py::arg("alpha"),
          py::arg("threads") = 0);
    m.def("gf_syndromes", &gf_syndromes, "gf_syndromes(words (W, N), exp, log, nroots, fcr, prim, threads) -> S (W, nroots)",
          py::arg("words"), py::arg("exp"), py::arg("log"), py::arg("nroots"), py::arg("fcr"), py::arg("prim"), py::arg("threads") = 0);
    m.def("cyclic_correct", &cyclic_correct, "cyclic_correct(S, exp, log, N, nroots, t, fcr, prim, binary, erasures) -> (positions, values) or None",
          py::arg("S"), py::arg("exp"), py::arg("log"), py::arg("N"), py::arg("nroots"), py::arg("t"), py::arg("fcr"), py::arg("prim"),
          py::arg("binary"), py::arg("erasures"));
    m.def("rs_count_decodes", &rs_count_decodes,
          "rs_count_decodes(seg, phases, first, words, need, n, N, off, erased, exp, log, nroots, t, fcr, prim, threads, zero) -> counts per phase",
          py::arg("seg"), py::arg("phases"), py::arg("first"), py::arg("words"), py::arg("need"), py::arg("n"), py::arg("N"),
          py::arg("off"), py::arg("erased"), py::arg("exp"), py::arg("log"), py::arg("nroots"), py::arg("t"), py::arg("fcr"),
          py::arg("prim"), py::arg("threads") = 0, py::arg("zero") = false);
    m.def("cyclic_decode", &cyclic_decode, "cyclic_decode(words (W, N), erased (W, N) or empty, exp, log, nroots, t, fcr, prim, binary, verify, threads) -> (words, errors)",
          py::arg("words"), py::arg("erased"), py::arg("exp"), py::arg("log"), py::arg("nroots"), py::arg("t"), py::arg("fcr"), py::arg("prim"),
          py::arg("binary"), py::arg("verify"), py::arg("threads") = 0);
}

} // namespace rpps
