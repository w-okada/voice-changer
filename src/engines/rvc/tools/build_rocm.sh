#!/bin/bash
# Builds the ROCm backend (AMD GPU) into build-rocm/.  Needs no ROCm installation: its libraries are loaded
# at run time (include/rvcn/rocm/hip_api.hpp).
#   tools/build_rocm.sh [target ...]   default: librvcn_rocm (the backend library the C API loads at run time)
#                                      and rvcn_rocm_optest (operator-level check)
#   RVCN_ROCM_BUILD_DIR=<dir>          other output directory
#   RVCN_ROCM_INSTALL="<dir> ..."      also copies librvcn_rocm.so next to an executable
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CXX=${CXX:-clang++-18}
OUT=${RVCN_ROCM_BUILD_DIR:-build-rocm}
mkdir -p "$OUT"
FLAGS=(-std=c++20 -O3 -DNDEBUG -mavx2 -mfma -mf16c -ffp-contract=off -Wall -Iinclude -static-libstdc++ -static-libgcc)
targets=("$@")
[ ${#targets[@]} -gt 0 ] || targets=(librvcn_rocm rvcn_rocm_optest)
for t in "${targets[@]}"; do
  if [[ "$t" == librvcn_* ]]; then
    $CXX "${FLAGS[@]}" -fPIC -shared -fvisibility=hidden -fvisibility-inlines-hidden "src/${t#lib}_plugin.cpp" \
      -Wl,--exclude-libs,ALL -lpthread -ldl -o "$OUT/$t.so"
    echo "built $OUT/$t.so"
    # placed under another name and renamed: a running server may have the old file loaded
    for d in ${RVCN_ROCM_INSTALL:-}; do
      mkdir -p "$d" && cp "$OUT/$t.so" "$d/.$t.so.new" && mv -f "$d/.$t.so.new" "$d/$t.so" && echo "installed $d/$t.so"
    done
  else
    $CXX "${FLAGS[@]}" "tools/$t.cpp" -lpthread -ldl -o "$OUT/$t"
    echo "built $OUT/$t"
  fi
done
