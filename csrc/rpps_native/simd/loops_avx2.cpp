// The hot loops for AVX2 (setup.py gives this file, and no other, the AVX2 and FMA flags on x86-64): loops.inl
#define RPPS_HOT avx2
#define RPPS_HOT_TABLE hot_avx2
#include "simd/loops.inl"
