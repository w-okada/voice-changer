#!/usr/bin/env bash
# macOS (Apple シリコン) の配布物を作る: dist-package/vcclient-<版>-macos-arm64.zip (中身は VCClient.app と説明・ライセンス)
# Mac の上で動かす。
#   tools/package/package_macos.sh
# 要るもの: Rust、Xcode Command Line Tools (clang++、sips、iconutil、codesign、ditto)、node + pnpm。
# エンジン (CPU + Metal) はサーバの実行ファイルに静的リンクされる (--features metal)。
# 署名は、その場かぎりの署名 (ad-hoc) だけ。Apple の公証は受けていないので、ダウンロードした Mac では初回に警告が出る。
# 環境変数: VCCLIENT_SKIP_GUI=1 (既にある dist を使う)、VCCLIENT_THIRD_PARTY=<作ってある THIRD-PARTY-LICENSES.txt> (node が無いとき)、
#           VCCLIENT_SKIP_APP=1 (ウィンドウのプログラムを作らず、サーバだけの .app にする。確認用)、CARGO (cargo の場所)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
NAME=vcclient-$VERSION-macos-arm64
STAGE=$OUT/$NAME
APP=$STAGE/VCClient.app
CARGO=${CARGO:-cargo}
rm -rf "$STAGE" "$OUT/$NAME.zip"
build_gui
(cd "$APPS/vcclient-server" && "$CARGO" build --release --locked --features metal --bin vcclient-server)
# VCClient.app: 実行ファイルは vcclient-server (引数なしで起動されるとウィンドウつきで動く)。画面は Resources/web
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
add_common "$STAGE" "$APP/Contents/Resources/web"
cp "$APPS/vcclient-server/target/release/vcclient-server" "$APP/Contents/MacOS/"
strip -S "$APP/Contents/MacOS/vcclient-server"
if [ "${VCCLIENT_SKIP_APP:-}" != 1 ]; then
  (cd "$APPS/gui/src-tauri" && "$CARGO" build --release --locked)
  cp "$APPS/gui/src-tauri/target/release/vcclient-app" "$APP/Contents/MacOS/"
  strip -S "$APP/Contents/MacOS/vcclient-app"
fi
sed "s/@VERSION@/$VERSION/g" "$ROOT/tools/package/Info.plist" > "$APP/Contents/Info.plist"
# アイコン (icon.png → icon.icns)
ICONSET=$OUT/icon.iconset
rm -rf "$ICONSET" && mkdir -p "$ICONSET"
for size in 16 32 128 256; do
  sips -z $size $size "$APPS/gui/src-tauri/icons/icon.png" --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
done
for size in 16 128; do
  double=$((size * 2))
  sips -z $double $double "$APPS/gui/src-tauri/icons/icon.png" --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/icon.icns"
rm -rf "$ICONSET"
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"
(cd "$OUT" && ditto -c -k --keepParent "$NAME" "$NAME.zip")
echo "built $OUT/$NAME.zip"
