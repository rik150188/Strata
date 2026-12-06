#!/usr/bin/env bash
# Build the Strata engine for Qwen4-35B-A3B (model shape q4_lite) on an AMD card under Linux, with AMD's ROCm SDK from pip.
#
#   tools/qwen4/build-amd.sh [VENV]
#
#   VENV       the Python venv that holds AMD's pip ROCm SDK (default: ~/rocm-sdk).  Install it first, for example:
#                python3 -m venv ~/rocm-sdk
#                ~/rocm-sdk/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
#                  "rocm[libraries,devel,device-gfx1201]==10.1.0"
#
# Settings (environment variables):
#   ARCH=gfx1201     the card's GPU target (gfx1201 = Radeon AI PRO R9700, RX 9070 XT, RX 9070).  Other cards need their
#                    own target here AND the matching device-<target> extra in the pip line above.
#   PORTABLE=1       CPU code for any x86-64 CPU with AVX2 (default: tuned for the CPU of the build machine)
#   JOBS=8           parallel compile jobs (each HIP job can take a few GB of RAM)
#   BUILD_DIR=...    default: build-q4lite in the repository root
#
# The flags are upstream's HIP build (docs/AMD_HIP.md "Build") plus -DSTRATA_GEOMETRY=q4_lite (docs/QWEN4_35B.md) and the
# compiler paths of the pip SDK.  -DSTRATA_BUILD_TESTS=ON is upstream's default on x86-64; it is written out so the engine
# is built exactly as the one we measured.  Only the `strata` target is built.
#
# Tested on Ubuntu 26.04.1 with ROCm SDK 10.1.0 for gfx1201.  Other cards, ROCm versions and systems: not tested.
# Needs cmake (3.24+), ninja, a C++20 compiler (g++) and git.  No sudo is needed for the build itself.
set -euo pipefail

VENV=${1:-$HOME/rocm-sdk}
ARCH=${ARCH:-gfx1201}
JOBS=${JOBS:-8}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BUILD_DIR=${BUILD_DIR:-$REPO/build-q4lite}

if [ ! -x "$VENV/bin/rocm-sdk" ]; then
    echo "build-amd.sh: no rocm-sdk in $VENV/bin. Install AMD's pip ROCm SDK into that venv first (see the top of this file)." >&2
    exit 1
fi
for tool in cmake ninja; do
    command -v "$tool" >/dev/null || { echo "build-amd.sh: $tool is missing (Ubuntu: sudo apt install cmake ninja-build)" >&2; exit 1; }
done

SDK=$("$VENV/bin/rocm-sdk" path --root)   # .../site-packages/_rocm_sdk_devel
SP=$(dirname "$SDK")                       # .../site-packages
echo "ROCm SDK: $SDK"
echo "GPU target: $ARCH   build folder: $BUILD_DIR   jobs: $JOBS"

EXTRA=()
if [ "${PORTABLE:-0}" = 1 ]; then EXTRA+=(-DSTRATA_PORTABLE=ON); fi

cmake -S "$REPO/engine" -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
    -DCMAKE_HIP_ARCHITECTURES="$ARCH" \
    -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=ON \
    -DCMAKE_HIP_COMPILER="$SDK/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$SDK" \
    "-DCMAKE_HIP_FLAGS=--no-default-config --rocm-path=$SDK --hip-path=$SDK -isystem$SDK/include --rocm-device-lib-path=$SDK/lib/llvm/amdgcn/bitcode" \
    "-DCMAKE_PREFIX_PATH=$SDK;$SP/_rocm_sdk_libraries" \
    ${EXTRA[@]+"${EXTRA[@]}"}
cmake --build "$BUILD_DIR" --target strata --parallel "$JOBS"

# The binary has no built-in library path: it finds the ROCm libraries through LD_LIBRARY_PATH (tools/qwen4/start.sh
# and the server set it from the config's "lib_dirs").
export LD_LIBRARY_PATH="$SP/_rocm_sdk_libraries/lib:$SP/_rocm_sdk_core/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
shape=$("$BUILD_DIR/strata" --geometry)
echo "built: $BUILD_DIR/strata (model shape: $shape)"
if [ "$shape" != "q4_lite" ]; then
    echo "build-amd.sh: expected q4_lite" >&2
    exit 1
fi
cat <<EOF

The config's "lib_dirs" are these two folders (they replace <SP>/... in configs/qwen4/*.example.json):
  "lib_dirs": ["$SP/_rocm_sdk_libraries/lib", "$SP/_rocm_sdk_core/lib"]
EOF
