// What this CPU has, which vector level the kernels use, and the macros to compile a function for an instruction set (GCC,
// Clang, MSVC; x86-64). Every run-time choice of the kernels is made from simd_level() here.
//
// A kernel with a vector path writes it for AVX2 / AVX-512 / GFNI in functions marked RPPS_TARGET("..."), picks it by
// simd_level(), and keeps a portable path (plain loops a compiler vectorizes for whatever it targets: NEON on ARM, SSE2
// on a default x86-64 build) for every other CPU and platform. MSVC needs no target marking (its intrinsics work in any
// function), only the run-time check.
//
// RPPS_SIMD=generic|avx2|avx512 in the environment caps the level (never raises it past the CPU's), to compare the paths.
#pragma once

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(RPPS_NO_SIMD) // (-DRPPS_NO_SIMD: the portable loops only)
#define RPPS_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

#if defined(__GNUC__) || defined(__clang__)
#define RPPS_TARGET(x) __attribute__((target(x)))
#else
#define RPPS_TARGET(x)
#endif

namespace rpps {

struct Cpu {
    bool avx2 = false, fma = false, avx512f = false, gfni = false; // (the operating system saves the registers too)
};

inline const Cpu &cpu() {
    static const Cpu c = [] {
        Cpu r;
#if defined(RPPS_X86) && (defined(__GNUC__) || defined(__clang__))
        __builtin_cpu_init();
        r.avx2 = __builtin_cpu_supports("avx2");
        r.fma = __builtin_cpu_supports("fma");
        r.avx512f = __builtin_cpu_supports("avx512f");
        r.gfni = __builtin_cpu_supports("gfni");
#elif defined(RPPS_X86)
        int leaf0[4], leaf1[4], leaf7[4];
        __cpuid(leaf0, 0);
        if (leaf0[0] >= 7) {
            __cpuid(leaf1, 1);
            __cpuidex(leaf7, 7, 0);
            const bool avx = (leaf1[2] & (1 << 28)) && (leaf1[2] & (1 << 27)); // AVX, and the OS keeps registers (XSAVE)
            const unsigned long long xcr = avx ? _xgetbv(0) : 0;
            r.avx2 = (xcr & 6) == 6 && (leaf7[1] & (1 << 5));
            r.fma = r.avx2 && (leaf1[2] & (1 << 12));
            r.avx512f = r.avx2 && (xcr & 0xE6) == 0xE6 && (leaf7[1] & (1 << 16));
            r.gfni = r.avx2 && (leaf7[2] & (1 << 8));
        }
#endif
        return r;
    }();
    return c;
}

enum class Simd { generic = 0, avx2 = 1, avx512 = 2 };

inline const char *simd_name(Simd s) { return s == Simd::avx512 ? "avx512" : s == Simd::avx2 ? "avx2" : "generic"; }

// The widest level the CPU has, capped by RPPS_SIMD. Read at every call: a kernel asks once, before its loops
inline Simd simd_level() {
    const Simd has = cpu().avx512f ? Simd::avx512 : cpu().avx2 ? Simd::avx2 : Simd::generic;
    const char *env = std::getenv("RPPS_SIMD");
    if (!env || !*env) return has;
    for (const Simd s : {Simd::generic, Simd::avx2, Simd::avx512})
        if (!std::strcmp(env, simd_name(s))) return s < has ? s : has;
    throw std::invalid_argument(std::string("RPPS_SIMD=") + env + ": generic, avx2 or avx512");
}

} // namespace rpps
