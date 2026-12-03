// The blind Reed-Solomon search (rpps/analysis/code/block/rs.py)
#include "core/common.hpp"
#include "core/parallel.hpp"
#include "simd/cpu.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace rpps::rs_blind {

namespace {

// ---------------------------------------------------------------- blind Reed-Solomon search (rpps/analysis/code/block/rs.py)
// _count_zeros: the sliding transform of every byte stream (variant) at every root beta^j of every field, and how often
// it is zero (z0) or the inverted-polarity constant Q (z1) at each codeword phase. Per (variant, field) independent: the
// items of the parallel loop write disjoint cells. M1[(p*255 + j)*256 + x] = x*beta^j, MN the same for beta^(j*n).
#ifdef RPPS_X86
// Multiplying by a constant of GF(2^8) is linear over GF(2), so for any field polynomial it is one vgf2p8affineqb: the
// 8x8 bit matrix of x -> table[x] (a table of 256 products), the byte 7-i holding the row of output bit i.
uint64_t affine_matrix(const uint8_t *table) {
    uint64_t m = 0;
    for (int i = 0; i < 8; i++) {
        uint8_t row = 0;
        for (int b = 0; b < 8; b++) row |= static_cast<uint8_t>(((table[1 << b] >> i) & 1) << b);
        m |= static_cast<uint64_t>(row) << (8*(7 - i));
    }
    return m;
}

// One group of 8 variants against one field: the bytes of the 8 variants sit in one 64-bit lane, so a root j is one qword
// of E and one matrix, and 4 roots a 256-bit vector. XG[t]: the t-th byte of each variant. Counts (uint8: a cell is hit at
// most words + 1 times) go to cnt[(s*2 + which)*256 + j], a qword of the 8 variants' counts.
RPPS_TARGET("avx2,gfni")
void rs_zeros_group(const uint64_t *XG, long long T, long long n, const uint64_t *PA, const uint64_t *PB, const uint64_t *QQ,
                    uint64_t *cnt) {
    alignas(32) uint64_t E[256] = {0};
    const __m256i zero = _mm256_setzero_si256();
    for (long long t = 0; t < T; t++) {
        const __m256i X = _mm256_set1_epi64x(static_cast<long long>(XG[t]));
        const bool leave = t >= n, count = t >= n - 1;
        const __m256i Y = leave ? _mm256_set1_epi64x(static_cast<long long>(XG[t - n])) : zero;
        uint64_t *c0 = count ? cnt + ((t - n + 1) % n)*512 : nullptr, *c1 = count ? c0 + 256 : nullptr;
        for (long long j = 0; j < 256; j += 4) {
            __m256i e = _mm256_load_si256(reinterpret_cast<const __m256i *>(E + j));
            e = _mm256_gf2p8affine_epi64_epi8(e, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(PA + j)), 0);
            e = _mm256_xor_si256(e, X);
            if (leave)
                e = _mm256_xor_si256(e, _mm256_gf2p8affine_epi64_epi8(Y, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(PB + j)), 0));
            _mm256_store_si256(reinterpret_cast<__m256i *>(E + j), e);
            if (count) {
                const __m256i z0 = _mm256_cmpeq_epi8(e, zero);
                const __m256i z1 = _mm256_cmpeq_epi8(e, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(QQ + j)));
                __m256i *d0 = reinterpret_cast<__m256i *>(c0 + j), *d1 = reinterpret_cast<__m256i *>(c1 + j);
                _mm256_storeu_si256(d0, _mm256_sub_epi8(_mm256_loadu_si256(d0), z0)); // (a match is -1)
                _mm256_storeu_si256(d1, _mm256_sub_epi8(_mm256_loadu_si256(d1), z1));
            }
        }
    }
}

bool gfni_ok() {
    return cpu().gfni && simd_level() >= Simd::avx2;
}
#endif

py::tuple rs_zero_counts(carray<uint8_t> V_a, long long n, carray<uint8_t> M1_a, carray<uint8_t> MN_a, carray<uint8_t> Q_a,
                         long long words, int threads) {
    check_shape(V_a, {-1, -1}, "V");
    check_shape(Q_a, {-1, 255}, "Q");
    const long long Vn = V_a.shape(0), L = V_a.shape(1), P = Q_a.shape(0);
    if (M1_a.size() != P*255*256 || MN_a.size() != P*255*256)
        throw std::invalid_argument("rs_zero_counts: M1 and MN are P*255*256 bytes");
    if (n < 1)
        throw std::invalid_argument("rs_zero_counts: n >= 1");
    const long long T = std::min(L, n*(words + 1));
    py::array_t<int16_t> z0({n, Vn, P, 255LL}), z1({n, Vn, P, 255LL});
    int16_t *Z0 = z0.mutable_data(), *Z1 = z1.mutable_data();
    const uint8_t *V = V_a.data(), *M1 = M1_a.data(), *MN = MN_a.data(), *Q = Q_a.data();
#ifdef RPPS_X86
    if (gfni_ok() && T/n + 1 <= 255) { // the vector path: every cell is written, so no fill first
        const long long G = (Vn + 7)/8;
        std::vector<uint64_t> PA(P*256, 0), PB(P*256, 0), QQ(P*256, 0); // (root 255 pads the last vector: matrix 0)
        for (long long p = 0; p < P; p++)
            for (long long j = 0; j < 255; j++) {
                PA[p*256 + j] = affine_matrix(M1 + (p*255 + j)*256);
                PB[p*256 + j] = affine_matrix(MN + (p*255 + j)*256);
                QQ[p*256 + j] = 0x0101010101010101ULL*Q[p*255 + j];
            }
        {
        py::gil_scoped_release nogil;
        parallel_for(G*P, threads, [&](long long gp) {
            const long long g = gp/P, p = gp % P;
            std::vector<uint64_t> XG(static_cast<std::size_t>(T), 0), cnt(static_cast<std::size_t>(n*512), 0);
            for (long long v = 0; v < 8 && g*8 + v < Vn; v++)
                for (long long t = 0; t < T; t++) XG[t] |= static_cast<uint64_t>(V[(g*8 + v)*L + t]) << (8*v);
            rs_zeros_group(XG.data(), T, n, PA.data() + p*256, PB.data() + p*256, QQ.data() + p*256, cnt.data());
            const uint8_t *c = reinterpret_cast<const uint8_t *>(cnt.data());
            for (long long s = 0; s < n; s++)
                for (long long v = 0; v < 8 && g*8 + v < Vn; v++) {
                    const long long at = ((s*Vn + g*8 + v)*P + p)*255;
                    for (long long j = 0; j < 255; j++) {
                        Z0[at + j] = c[(s*512 + j)*8 + v];
                        Z1[at + j] = c[(s*512 + 256 + j)*8 + v];
                    }
                }
        });
        }
        return py::make_tuple(z0, z1);
    }
#endif
    std::fill(Z0, Z0 + z0.size(), 0);
    std::fill(Z1, Z1 + z1.size(), 0);
    {
        py::gil_scoped_release nogil;
        parallel_for(Vn*P, threads, [&](long long vp) {
            const long long v = vp/P, p = vp % P;
            const uint8_t *m1 = M1 + p*255*256, *mn = MN + p*255*256, *q = Q + p*255, *row = V + v*L;
            uint8_t E[255] = {0};
            for (long long t = 0; t < T; t++) {
                const uint8_t x = row[t], y = t >= n ? row[t - n] : 0;
                const bool leave = t >= n, count = t >= n - 1;
                const long long base = count ? (((t - n + 1) % n)*Vn + v)*P*255 + p*255 : 0;
                for (long long j = 0; j < 255; j++) {
                    uint8_t e = static_cast<uint8_t>(m1[j*256 + E[j]] ^ x);
                    if (leave) e ^= mn[j*256 + y];
                    E[j] = e;
                    if (count) {
                        Z0[base + j] += e == 0;
                        Z1[base + j] += e == q[j];
                    }
                }
            }
        });
    }
    return py::make_tuple(z0, z1);
}

} // namespace

void bind(py::module_ &m) {
    m.def("rs_zero_counts", &rs_zero_counts, "rs_zero_counts(V (Vn, L) uint8, n, M1, MN (P*255*256) uint8, Q (P, 255) uint8, words, threads) -> (z0, z1) (n, Vn, P, 255) int16",
          py::arg("V"), py::arg("n"), py::arg("M1"), py::arg("MN"), py::arg("Q"), py::arg("words"), py::arg("threads") = 0);
}

} // namespace rpps::rs_blind
