#!/usr/bin/env bash
# Build the vendored macuda CUDA shim (third_party/intel-mac-cuda/vendor/macuda/cuda-shim) for an Ampere card (sm_86):
# the libraries the Intel Mac build (cmake -DSTRATA_ENABLE_MACUDA=ON) links.  Run it once before configuring the
# engine, and again after updating third_party/intel-mac-cuda.
#
#   tools/build_macuda_shim.sh [LLVM_PREFIX]
#
# LLVM_PREFIX: an LLVM 20 install with clang, clang++ and lib/libLLVMDemangle.a (the toolchain the engine is built with
# too).  Default: $LLVM_PREFIX, else toolchain/llvm next to this checkout.  The CUDA headers are copied first, out of the
# nvidia/cuda Docker image the device compile uses, so Docker Desktop has to be running the first time.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHIM="$REPO_ROOT/third_party/intel-mac-cuda/vendor/macuda/cuda-shim"
LLVM="${1:-${LLVM_PREFIX:-$(cd "$REPO_ROOT/.." && pwd)/toolchain/llvm}}"

if [ ! -x "$LLVM/bin/clang" ] || [ ! -f "$LLVM/lib/libLLVMDemangle.a" ]; then
  echo "build_macuda_shim.sh: no LLVM toolchain at $LLVM (needs bin/clang and lib/libLLVMDemangle.a)." >&2
  echo "  Pass its prefix: tools/build_macuda_shim.sh /path/to/llvm" >&2
  exit 1
fi

# The CUDA headers.  The vendored fetch script mounts its own cuda-13/ into the container, and Docker Desktop may not
# be allowed to mount folders under ~/Documents or ~/Desktop (macOS privacy settings): it runs from a copy in a temporary
# folder instead (tools/macuda_nvcc.sh works through /tmp for the same reason), and the headers are moved in after.
if [ ! -f "$SHIM/cuda-13/include/cuda_runtime.h" ] || [ ! -f "$SHIM/cuda-13/include/cublas_v2.h" ]; then
  stage="$(mktemp -d /tmp/polystrata-cuda-headers.XXXXXX)"
  trap 'rm -rf "$stage"' EXIT
  mkdir -p "$stage/build"
  cp "$SHIM/build/fetch-cuda-headers.sh" "$SHIM/build/container-runtime.sh" "$stage/build/"
  sh "$stage/build/fetch-cuda-headers.sh"
  rm -rf "$SHIM/cuda-13"
  mv "$stage/cuda-13" "$SHIM/cuda-13"
fi
make -C "$SHIM" BUILD=build/shim-sm_86 CUBIN_ARCH=sm_86 LLVM_PREFIX="$LLVM" -j"$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
echo "build_macuda_shim.sh: built $SHIM/build/shim-sm_86"
