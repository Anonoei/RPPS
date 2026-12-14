// rpps._native: optional C++ kernels for the per-sample loops. Every kernel has a pure Python reference in rpps
#include "core/common.hpp"
#include "simd/dispatch.hpp"

// The kernel files, each `namespace rpps::<name>` with a bind(m) that defines its functions
#define RPPS_KERNELS(X)                                                                                               \
    X(iir) X(fir) X(pfb) X(fft) X(resample) X(loops) X(timing) X(carrier) X(frame) X(mixture) X(bits) X(gf2) X(demap) X(despread)    \
    X(cpm_rx) X(viterbi) X(siso_fb) X(ldpc) X(cyclic) X(polar) X(osd) X(sequential) X(cpm_blind) X(rs_blind) X(spectrum)

#define RPPS_DECLARE(name) namespace rpps::name { void bind(py::module_ &); }
RPPS_KERNELS(RPPS_DECLARE)

PYBIND11_MODULE(_native, m) {
    m.doc() = "C++ kernels for RPPS per-sample loops (optional: rpps falls back to Python without them)";
    m.def("simd", [] {
        const rpps::Simd level = rpps::simd_level();
        if (level == rpps::Simd::avx512) return std::string("avx512");
        return std::string(rpps::hot().avx2 ? "avx2" : "generic"); // (a whole build for AVX2: its plain loops are that)
    }, "the vector level the kernels run at: generic, avx2 or avx512 (simd/cpu.hpp)");
    m.def("cpu", [] {
        py::dict d; // (empty on a CPU other than x86-64, or a build without vector paths)
#ifdef RPPS_X86
        const rpps::Cpu &c = rpps::cpu();
        d["avx2"] = c.avx2;
        d["fma"] = c.fma;
        d["avx512f"] = c.avx512f;
        d["gfni"] = c.gfni;
#endif
        return d;
    }, "the vector extensions the kernels have paths for, and whether this CPU (and its OS) has each");
#ifdef RPPS_SRC_HASH // rpps._srchash of csrc/rpps_native when built (setup.py), a bare token: quotes in -D differ by compiler
#define RPPS_STR2(x) #x
#define RPPS_STR(x) RPPS_STR2(x)
    m.attr("SRC_HASH") = RPPS_STR(RPPS_SRC_HASH);
#endif
#define RPPS_BIND(name) rpps::name::bind(m);
    RPPS_KERNELS(RPPS_BIND)
}
