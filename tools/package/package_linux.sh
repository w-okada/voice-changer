#!/usr/bin/env bash
# Linux (x86-64) の配布物を作る: dist-package/vcclient-<版>-linux-x86_64.tar.gz
#   tools/package/package_linux.sh
# 要るもの: Rust、clang++ (既定 clang++-18)、node + pnpm、Tauri の依存 (libwebkit2gtk-4.1-dev など)、
#           TensorRT 版のプラグインのために TensorRT-RTX と CUDA のヘッダとライブラリ (場所は src/engines/rvc/tools/trt_env.sh。
#           無い機械では VCCLIENT_SKIP_TRT=1 で、プラグインなし = CPU だけの配布物になる)。
# NVIDIA のライブラリ (TensorRT-RTX / CUDA のランタイム) は入れない。入れるのは自作のプラグイン librvcn_trt.so だけで、
# それには開発機の場所 (rpath) を入れない (自分のフォルダと OS の検索パスからランタイムを探す)。
# AMD の GPU 用のプラグイン (librvcn_rocm.so) は ROCm が無くてもビルドできるので、いつも入れる。ROCm は入れない。
# 環境変数: VCCLIENT_SKIP_GUI=1 (既にある dist を使う)、VCCLIENT_SKIP_TRT=1、VCCLIENT_BUILD_PREFIX (ビルドの前に付ける
#           コマンド。例: "taskset -c 0-3")
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
NAME=vcclient-$VERSION-linux-x86_64
STAGE=$OUT/$NAME
RUN=${VCCLIENT_BUILD_PREFIX:-}
rm -rf "$STAGE" "$OUT/$NAME.tar.gz"
build_gui
(cd "$APPS/vcclient-server" && $RUN cargo build --release --locked --bin vcclient-server)
(cd "$APPS/gui/src-tauri" && $RUN cargo build --release --locked)
add_common "$STAGE" "$STAGE/web"
cp "$APPS/vcclient-server/target/release/vcclient-server" "$APPS/gui/src-tauri/target/release/vcclient-app" "$STAGE/"
if [ "${VCCLIENT_SKIP_TRT:-}" != 1 ]; then
  RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR="$OUT/build-trt" $RUN "$ENGINE/tools/build_trt.sh" librvcn_trt
  cp "$OUT/build-trt/librvcn_trt.so" "$STAGE/"
  strip --strip-debug "$STAGE/librvcn_trt.so"
  # 開発機の場所が入っていないこと (RUNPATH は $ORIGIN だけ)
  if readelf -d "$STAGE/librvcn_trt.so" | grep -E 'RPATH|RUNPATH' | grep -qv '\[\$ORIGIN\]'; then
    echo "librvcn_trt.so has an rpath other than \$ORIGIN" >&2
    exit 1
  fi
fi
RVCN_ROCM_BUILD_DIR="$OUT/build-rocm" $RUN "$ENGINE/tools/build_rocm.sh" librvcn_rocm
cp "$OUT/build-rocm/librvcn_rocm.so" "$STAGE/"
strip --strip-debug "$STAGE/librvcn_rocm.so"
strip --strip-debug "$STAGE/vcclient-server" "$STAGE/vcclient-app"
chmod +x "$STAGE/vcclient-server" "$STAGE/vcclient-app"
# NVIDIA のファイルが紛れ込んでいないこと
if find "$STAGE" -name 'libtensorrt*' -o -name 'libcudart*' -o -name 'libnv*' | grep -q .; then
  echo "NVIDIA runtime libraries must not be part of the package" >&2
  exit 1
fi
tar -C "$OUT" -czf "$OUT/$NAME.tar.gz" "$NAME"
echo "built $OUT/$NAME.tar.gz"
