// Synchronization and demapping. A compile unit: pybind11's headers cost a few seconds in every one, so the kernels share a few
#include "sync/loops.cpp"
#include "sync/timing.cpp"
#include "sync/carrier.cpp"
#include "sync/frame.cpp"
#include "symbol/demap.cpp"
#include "math/mixture.cpp"
