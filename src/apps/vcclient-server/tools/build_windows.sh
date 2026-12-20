#!/bin/bash
# vcclient-server を Linux から Windows (x86_64-pc-windows-gnu) 向けにクロスビルドする。
#   tools/build_windows.sh [cargo の追加引数]      → target/x86_64-pc-windows-gnu/release/{vcclient-server.exe, examples/*.exe}
# 必要: rustup の target x86_64-pc-windows-gnu、llvm-mingw (既定: <repo>/sdk/llvm-mingw/*。LLVM_MINGW=<dir> で変更)。
# エンジン (rvc-native: CPU + DirectML) は src/crates/rvcn の build.rs が同じコンパイラでその場でビルドし、exe に静的リンクする。
# C++ ランタイム (libc++ / libunwind) も静的リンクするので、配布物は exe 1 つ (DirectML.dll は Windows 付属のものを実行時に読む)。
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
M=${LLVM_MINGW:-$(ls -d "$ROOT"/sdk/llvm-mingw/*/ | head -1)}
export PATH="$M/bin:$PATH"
T=x86_64-pc-windows-gnu
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-clang
export CC_x86_64_pc_windows_gnu=x86_64-w64-mingw32-clang CXX_x86_64_pc_windows_gnu=x86_64-w64-mingw32-clang++ AR_x86_64_pc_windows_gnu=llvm-ar
# C++ ランタイム (libc++) は静的リンク (cc crate の CXXSTDLIB_STATIC)。libunwind は下の link-arg で静的に入れる。
export CXXSTDLIB_x86_64_pc_windows_gnu=c++ CXXSTDLIB_STATIC_x86_64_pc_windows_gnu=1
# Rust の windows-gnu ターゲットは libgcc / libgcc_eh をリンクしようとするが、llvm-mingw には無い (compiler-rt と libunwind が
# その役をする) ので、空のライブラリを置いて満たす。
STUBS="$HERE/target/win-stubs"
mkdir -p "$STUBS"
for l in gcc gcc_eh; do [ -f "$STUBS/lib$l.a" ] || llvm-ar rc "$STUBS/lib$l.a"; done
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUSTFLAGS="-L native=$STUBS -C link-arg=-static -C link-arg=-l:libunwind.a"
unset RUSTFLAGS CXX CC
cd "$HERE"
cargo build --release --target $T --features directml --bins --examples "$@"
# 配布用: デバッグ情報を落としたものを dist/ に置く
D=target/$T/release/dist
mkdir -p "$D"
for f in vcclient-server.exe examples/ws_client.exe examples/server_check.exe; do llvm-strip -o "$D/$(basename $f)" "target/$T/release/$f"; done
ls -la "$D"
echo "DLL: $(llvm-objdump -p "$D/vcclient-server.exe" | grep 'DLL Name' | sed 's/.*: //' | grep -vi '^api-ms' | sort -u | tr '\n' ' ')"
# RVCN_TESTS=1: src/crates/rvcn のテスト (directml feature つき) も Windows 向けにビルドする (実行は Windows 側で)。
if [ "${RVCN_TESTS:-0}" = 1 ]; then
  (cd "$ROOT/src/crates/rvcn" && cargo test --release --no-run --target $T --features directml 2>&1 | grep -E "Executable|error" || true)
fi
