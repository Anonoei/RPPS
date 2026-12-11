// pysdrlib's FFT kernel for any CPU (no instruction set flags; math/fft.cpp)
#define PYSDRLIB_FFT_BUILD generic
#define PYSDRLIB_FFT_TABLE kernels_generic
#include "pysdrlib/fft/kernel.inl"
