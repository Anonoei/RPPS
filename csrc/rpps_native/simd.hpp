// Which vector instructions this CPU has, and the macros to compile a function for them (GCC, Clang, MSVC; x86-64).
//
// A kernel with a vector path writes it for AVX2 / AVX-512 / GFNI in functions marked RPPS_TARGET("..."), picks it at run
// time with cpu(), and keeps a portable path (plain loops a compiler vectorizes for whatever it targets: NEON on ARM, SSE2
// on a default x86-64 build) for every other CPU and platform. MSVC needs no target marking (its intrinsics work in any
// function), only the run-time check.
#pragma once

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(RPPS_NO_SIMD) // (-DRPPS_NO_SIMD: the portable loops only)
#define RPPS_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

#if defined(__GNUC__) || defined(__clang__)
#define RPPS_TARGET(x) __attribute__((target(x)))
#define RPPS_FORCE_INLINE inline __attribute__((always_inline))
#else
#define RPPS_TARGET(x)
#define RPPS_FORCE_INLINE __forceinline
#endif

namespace rpps {

#ifdef RPPS_X86
struct Cpu {
    bool avx2 = false, fma = false, avx512f = false, gfni = false; // (the operating system saves the registers too)
};

inline const Cpu &cpu() {
    static const Cpu c = [] {
        Cpu r;
#if defined(__GNUC__) || defined(__clang__)
        __builtin_cpu_init();
        r.avx2 = __builtin_cpu_supports("avx2");
        r.fma = __builtin_cpu_supports("fma");
        r.avx512f = __builtin_cpu_supports("avx512f");
        r.gfni = __builtin_cpu_supports("gfni");
#elif defined(_MSC_VER)
        int regs[4];
        __cpuid(regs, 0);
        if (regs[0] >= 7) {
            __cpuid(regs, 1);
            const bool avx = (regs[2] & (1 << 28)) && (regs[2] & (1 << 27)); // AVX, and the OS keeps the registers (XSAVE)
            const unsigned long long xcr = avx ? _xgetbv(0) : 0;
            __cpuidex(regs, 7, 0);
            r.avx2 = avx && (xcr & 6) == 6 && (regs[1] & (1 << 5));
            int leaf1[4];
            __cpuid(leaf1, 1);
            r.fma = r.avx2 && (leaf1[2] & (1 << 12));
            r.avx512f = r.avx2 && (xcr & 0xE6) == 0xE6 && (regs[1] & (1 << 16));
            r.gfni = r.avx2 && (regs[2] & (1 << 8));
        }
#endif
        return r;
    }();
    return c;
}
#endif

} // namespace rpps
