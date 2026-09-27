#!/bin/bash
# Build the xsf FFI prototype (CPU). XSF_INCLUDE: path to a checkout of
# github.com/scipy/xsf's include/ (pip scipy does not ship the headers).
# PYTHON: interpreter with jax installed (for the XLA FFI headers).
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
JAXINC=$($PY -c "import jax.ffi; print(jax.ffi.include_dir())")
g++ -O3 -std=c++17 -shared -fPIC -I"$XSF_INCLUDE" -I"$JAXINC" \
    xsf_hankel.cc -o libxsf_hankel.so
