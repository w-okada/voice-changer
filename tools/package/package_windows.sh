#!/usr/bin/env bash
# Windows (x64) の配布物を作る: dist-package/vcclient-<版>-windows-x86_64.zip
# Linux から llvm-mingw でクロスビルドする (サーバは src/apps/vcclient-server/tools/build_windows.sh と同じ設定)。
#   tools/package/package_windows.sh
# 要るもの: Rust と target x86_64-pc-windows-gnu、llvm-mingw (既定: <repo>/sdk/llvm-mingw/*。LLVM_MINGW=<dir> で変更)、
#           node + pnpm、zip。
# エンジン (CPU + DirectML) はサーバの exe に静的リンクされる (追加の DLL なし。DirectML.dll は Windows 付属のものを実行時に読む)。
# ウィンドウ (vcclient-app.exe) には WebView2Loader.dll が要る (同じフォルダに置く)。
# 環境変数: VCCLIENT_SKIP_GUI=1、VCCLIENT_BUILD_PREFIX (ビルドの前に付けるコマンド)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
NAME=vcclient-$VERSION-windows-x86_64
STAGE=$OUT/$NAME
TARGET=x86_64-pc-windows-gnu
RUN=${VCCLIENT_BUILD_PREFIX:-}
rm -rf "$STAGE" "$OUT/$NAME.zip"
M=${LLVM_MINGW:-$(ls -d "$ROOT"/sdk/llvm-mingw/*/ | head -1)}
export PATH="$M/bin:$PATH"
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-clang
export CC_x86_64_pc_windows_gnu=x86_64-w64-mingw32-clang CXX_x86_64_pc_windows_gnu=x86_64-w64-mingw32-clang++ AR_x86_64_pc_windows_gnu=llvm-ar
# C++ ランタイム (libc++) は静的リンク。libunwind も静的に入れる。Rust の windows-gnu ターゲットが求める libgcc / libgcc_eh は
# llvm-mingw に無いので、空のライブラリで満たす (build_windows.sh と同じ)。
export CXXSTDLIB_x86_64_pc_windows_gnu=c++ CXXSTDLIB_STATIC_x86_64_pc_windows_gnu=1
STUBS=$OUT/build-win-stubs
mkdir -p "$STUBS"
for l in gcc gcc_eh; do [ -f "$STUBS/lib$l.a" ] || llvm-ar rc "$STUBS/lib$l.a"; done
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUSTFLAGS="-L native=$STUBS -C link-arg=-static -C link-arg=-l:libunwind.a"
unset RUSTFLAGS CXX CC
build_gui
(cd "$APPS/vcclient-server" && $RUN cargo build --release --locked --target $TARGET --features directml --bin vcclient-server)
(cd "$APPS/gui/src-tauri" && $RUN cargo build --release --locked --target $TARGET)
add_common "$STAGE" "$STAGE/web"
cp "$APPS/gui/src-tauri/target/$TARGET/release/vcclient-app.exe" \
  "$APPS/gui/src-tauri/target/$TARGET/release/WebView2Loader.dll" "$STAGE/"
llvm-strip --strip-debug -o "$STAGE/vcclient-server.exe" "$APPS/vcclient-server/target/$TARGET/release/vcclient-server.exe"
llvm-strip --strip-debug "$STAGE/vcclient-app.exe"
# サーバの exe にマニフェスト (文字コードを UTF-8 にする指定) が入っていること
if ! grep -a -q "<activeCodePage" "$STAGE/vcclient-server.exe"; then
  echo "vcclient-server.exe has no activeCodePage manifest" >&2
  exit 1
fi
# 追加の DLL に依存していないこと (Windows 付属のものと WebView2Loader.dll だけ)
for exe in vcclient-server.exe vcclient-app.exe; do
  if llvm-objdump -p "$STAGE/$exe" | grep 'DLL Name' | grep -qiE 'libc\+\+|libunwind|libgcc|libstdc|libwinpthread'; then
    echo "$exe depends on a runtime DLL that is not part of the package" >&2
    exit 1
  fi
done
# Windows のメモ帳でも読めるように、テキストの改行を CRLF にする
for f in LICENSE.txt THIRD-PARTY-LICENSES.txt README.txt; do sed -i 's/\r$//; s/$/\r/' "$STAGE/$f"; done
(cd "$OUT" && zip -qr "$NAME.zip" "$NAME")
echo "built $OUT/$NAME.zip"
