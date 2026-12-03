// Blind binary CPM detection (rpps.analysis.modulation.cpm)
#include "core/common.hpp"
#include "core/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rpps::cpm_blind {

namespace {

inline double wrap(double a) {
    a = std::fmod(a, TWO_PI);
    return a < 0 ? a + TWO_PI : a;
}

// rpps.analysis.modulation.cpm._mlse_python: per-survivor Viterbi over binary CPM with h = 1/2. r: n*ns samples; Q (L, ns): the
// phase a symbol j back adds at sample n; atab (2, 8): alpha for (parity, b_k + 2 b_{k-1} + 4 b_{k-2}); S state bits.
// Returns (bits (n,), the best path's metric).
py::tuple cpm_mlse(carray<std::complex<double>> r, carray<double> Q, carray<int8_t> atab, int S, int parity, double k1, double k2) {
    check_shape(Q, {-1, -1}, "Q");
    check_shape(atab, {2, 8}, "atab");
    if (S < 2 || S > 16) throw std::invalid_argument("cpm_mlse: S in 2..16");
    const long long L = Q.shape(0), ns = Q.shape(1);
    const long long n = static_cast<long long>(r.size()) / ns;
    const long long N = 1LL << S, half = N >> 1;
    const long long Lh = std::max(L - 1, 1LL);
    const double hpi = TWO_PI/4; // pi h, h = 1/2
    auto bits = empty<uint8_t>(static_cast<std::size_t>(n));
    double best;
    {
        py::gil_scoped_release nogil;
        const std::complex<double> *x = r.data();
        const double *q = Q.data();
        const int8_t *at = atab.data();
        std::vector<double> M(N, 0.0), phi(N, 0.0), psi(N), nu(N, 0.0), ah(N*Lh, 0.0);
        std::vector<double> M2(N), phi2(N), psi2(N), nu2(N), ah2(N*Lh);
        std::vector<int> b1(N), b2(N), b1n(N), b2n(N);
        std::vector<int32_t> prev(static_cast<std::size_t>(n*N));
        std::vector<double> cre(N*2), cim(N*2), an(N*2), mm(N*2), theta(ns);
        for (long long s = 0; s < N; s++) {
            psi[s] = TWO_PI*static_cast<double>(s)/static_cast<double>(N);
            b1[s] = s & 1;
            b2[s] = (s >> 1) & 1;
        }
        for (long long k = 0; k < n; k++) {
            const std::complex<double> *rk = x + k*ns;
            const int par = static_cast<int>((k + parity) & 1);
            for (long long s = 0; s < N; s++) {
                // the tail's phase over the symbol: symbols k-1 .. k-L+1 of this survivor
                for (long long t = 0; t < ns; t++) {
                    double th = phi[s] + psi[s];
                    for (long long j = 1; j < L; j++) th += ah[s*Lh + j - 1]*q[j*ns + t];
                    theta[t] = th;
                }
                for (int b = 0; b < 2; b++) {
                    const double a = at[par*8 + b + 2*b1[s] + 4*b2[s]];
                    double re = 0.0, im = 0.0;
                    for (long long t = 0; t < ns; t++) {
                        const double th = theta[t] + a*q[t];
                        const double c = std::cos(th), sn = std::sin(th);
                        // r e^{-j th}
                        re += rk[t].real()*c + rk[t].imag()*sn;
                        im += rk[t].imag()*c - rk[t].real()*sn;
                    }
                    an[s*2 + b] = a;
                    cre[s*2 + b] = re;
                    cim[s*2 + b] = im;
                    mm[s*2 + b] = M[s] + re;
                }
            }
            int32_t *pv = prev.data() + k*N;
            for (long long t = 0; t < N; t++) {
                const long long p0 = t >> 1, p1 = p0 | half;
                const int bb = static_cast<int>(t & 1);
                const long long w = mm[p0*2 + bb] >= mm[p1*2 + bb] ? p0 : p1;
                pv[t] = static_cast<int32_t>(w);
                const double e = std::atan2(cim[w*2 + bb], cre[w*2 + bb]);
                const double settled = L > 1 ? ah[w*Lh + L - 2] : an[w*2 + bb];
                M2[t] = mm[w*2 + bb];
                phi2[t] = wrap(phi[w] + hpi*settled);
                psi2[t] = wrap(psi[w] + k1*e + nu[w]);
                nu2[t] = nu[w] + k2*e;
                ah2[t*Lh] = an[w*2 + bb];
                for (long long j = 1; j < Lh; j++) ah2[t*Lh + j] = ah[w*Lh + j - 1];
                b2n[t] = b1[w];
                b1n[t] = bb;
            }
            M.swap(M2); phi.swap(phi2); psi.swap(psi2); nu.swap(nu2); ah.swap(ah2); b1.swap(b1n); b2.swap(b2n);
        }
        long long s = std::max_element(M.begin(), M.end()) - M.begin();
        best = M[s];
        uint8_t *o = bits.mutable_data();
        for (long long k = n - 1; k >= 0; k--) {
            o[k] = static_cast<uint8_t>(s & 1);
            s = prev[k*N + s];
        }
    }
    return py::make_tuple(bits, best);
}

} // namespace

void bind(py::module_ &m) {
    m.def("cpm_mlse", &cpm_mlse, "cpm_mlse(r, Q (L, ns), atab (2, 8), S, parity, k1, k2) -> (bits, metric)",
          py::arg("r"), py::arg("Q"), py::arg("atab"), py::arg("S"), py::arg("parity"), py::arg("k1"), py::arg("k2"));
}

} // namespace rpps::cpm_blind
