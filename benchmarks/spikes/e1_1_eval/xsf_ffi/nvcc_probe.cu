// Spike E1.1 (#14): does xsf's cyl_hankel_1 (AMOS port) compile as CUDA device code?
// nvcc -std=c++17 -I$XSF_INCLUDE -c nvcc_probe.cu
#include <thrust/complex.h>  // xsf uses thrust::complex under nvcc (as in CuPy)

#include "xsf/bessel.h"

__global__ void hankel_table(const thrust::complex<double>* z, int64_t size,
                             int64_t nmax, thrust::complex<double>* out) {
  int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= size) return;
  for (int64_t n = 0; n <= nmax; ++n) {
    out[i * (nmax + 1) + n] = xsf::cyl_hankel_1(static_cast<double>(n), z[i]);
  }
}
