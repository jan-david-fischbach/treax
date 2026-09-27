// Spike E1.1 (#14), strategy (d): XLA FFI custom call into scipy's header-only xsf.
// Order tables out[..., n] = H(n, z[...]) for n = 0..nmax (complex128), CPU.
// spherical != 0: sqrt(pi / (2 z)) * H1_{n+1/2}(z) (treams, _bessel.pyx:34),
// otherwise the integer-order H1_n(z). Build: see build.sh.
#include <complex>
#include <cstdint>

#include "xla/ffi/api/ffi.h"
#include "xsf/bessel.h"

namespace ffi = xla::ffi;

static ffi::Error HankelTableImpl(ffi::Buffer<ffi::C128> z, int64_t nmax,
                                  bool spherical,
                                  ffi::ResultBuffer<ffi::C128> out) {
  const size_t size = z.element_count();
  const std::complex<double>* zp = z.typed_data();
  std::complex<double>* op = out->typed_data();
  const double pi = 3.141592653589793238462643383279502884;
  for (size_t i = 0; i < size; ++i) {
    const std::complex<double> zi = zp[i];
    const std::complex<double> pre =
        spherical ? std::sqrt(pi / (2.0 * zi)) : std::complex<double>(1.0);
    const double shift = spherical ? 0.5 : 0.0;
    for (int64_t n = 0; n <= nmax; ++n) {
      op[i * (nmax + 1) + n] = pre * xsf::cyl_hankel_1(n + shift, zi);
    }
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(HankelTable, HankelTableImpl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::Buffer<ffi::C128>>()
                                  .Attr<int64_t>("nmax")
                                  .Attr<bool>("spherical")
                                  .Ret<ffi::Buffer<ffi::C128>>());
