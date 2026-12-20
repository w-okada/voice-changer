#!/bin/bash
# Builds the TensorRT backend into build-trt/ (clang++-18, same flags as the CPU build).
#   tools/build_trt.sh [target ...]    default: librvcn_trt (the backend library the C API loads at run time) and
#                                      rvcn_trt_optest (operator-level check of the backend)
#   RVCN_TRT_INSTALL="<dir> ..." tools/build_trt.sh librvcn_trt   also copies librvcn_trt.so next to an executable
#   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<dir> tools/build_trt.sh librvcn_trt
#       for distribution: librvcn_trt.so goes to <dir> and looks for the TensorRT-RTX / CUDA runtime libraries only in its
#       own folder ($ORIGIN) and the system search path; the SDK directories of this checkout are not written into it
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/trt_env.sh"
cd "$RVCN_DIR"
mkdir -p build-trt
CXX=${CXX:-clang++-18}
PLUGIN_DIR=${RVCN_TRT_BUILD_DIR:-build-trt}
mkdir -p "$PLUGIN_DIR"
PLUGIN_RPATH=(-Wl,-rpath,'$ORIGIN')
[ "${RVCN_TRT_RPATH:-}" = origin ] || PLUGIN_RPATH+=(-Wl,-rpath,"$TENSORRT_RTX_ROOT/lib" -Wl,-rpath,"$CUDA_PATH/lib")
tools=("$@")
[ ${#tools[@]} -gt 0 ] || tools=(rvcn_trt_optest librvcn_trt)
for t in "${tools[@]}"; do
  if [ "$t" = librvcn_trt ]; then
    # TensorRT backend of the C API (loaded by librvcn at run time; see src/rvcn_stream.cpp).  RUNPATH: its own
    # directory first (redistribution), then the SDK directories of this checkout.
    $CXX -std=c++20 -O3 -DNDEBUG -mavx2 -mfma -mf16c -ffp-contract=off -Wall -Wno-deprecated-declarations -fPIC -shared \
      -fvisibility=hidden -fvisibility-inlines-hidden \
      -Iinclude -isystem "$TENSORRT_RTX_ROOT/include" -isystem "$CUDA_PATH/include" \
      src/rvcn_trt_plugin.cpp \
      -L"$TENSORRT_RTX_ROOT/lib" -ltensorrt_rtx -L"$CUDA_PATH/lib" -lcudart -lpthread \
      -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL -Wl,--enable-new-dtags \
      "${PLUGIN_RPATH[@]}" -o "$PLUGIN_DIR/librvcn_trt.so"
    echo "built $PLUGIN_DIR/librvcn_trt.so"
    # RVCN_TRT_INSTALL="dir1 dir2": プラグインを実行ファイルの隣へ複製する (そこにあれば --backend-dir / RVCN_BACKEND_DIR は要らない)
    # 上書きではなく別名で置いてから改名する: 動いているサーバが古いプラグインを読み込んだままでも壊さない
    for d in ${RVCN_TRT_INSTALL:-}; do mkdir -p "$d" && cp "$PLUGIN_DIR/librvcn_trt.so" "$d/.librvcn_trt.so.new" && mv -f "$d/.librvcn_trt.so.new" "$d/librvcn_trt.so" && echo "installed $d/librvcn_trt.so"; done
    continue
  fi
  [ -f tools/$t.cpp ] || { echo "skip $t (no source)"; continue; }
  $CXX -std=c++20 -O3 -DNDEBUG -mavx2 -mfma -mf16c -ffp-contract=off -Wall -Wno-deprecated-declarations \
    -Iinclude -isystem "$TENSORRT_RTX_ROOT/include" -isystem "$CUDA_PATH/include" \
    tools/$t.cpp tools/alloc_counter.cpp \
    -L"$TENSORRT_RTX_ROOT/lib" -ltensorrt_rtx -L"$CUDA_PATH/lib" -lcudart -lpthread \
    -Wl,-rpath,"$TENSORRT_RTX_ROOT/lib" -Wl,-rpath,"$CUDA_PATH/lib" -o build-trt/$t
  echo "built build-trt/$t"
done
