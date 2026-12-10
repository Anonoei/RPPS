// The module, filters, resampling, despreading and CPM. A compile unit: pybind11's headers cost a few seconds in every one, so the kernels share a few
#include "core/module.cpp"
#include "signal/iir.cpp"
#include "signal/fir.cpp"
#include "signal/pfb.cpp"
#include "math/fft.cpp"
#include "signal/resample.cpp"
#include "symbol/despread.cpp"
#include "wave/cpm.cpp"
