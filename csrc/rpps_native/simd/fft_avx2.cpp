// pysdrlib's FFT kernel for AVX2 (setup.py gives this file, with loops_avx2.cpp, the AVX2 flag on x86-64; math/fft.cpp)
#define PYSDRLIB_FFT_BUILD avx2
#define PYSDRLIB_FFT_TABLE kernels_avx2
#include "pysdrlib/fft/kernel.inl"
