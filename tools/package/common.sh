# 配布物を作るスクリプトの共通部分 (source して使う)。
#   ROOT     リポジトリの場所
#   VERSION  版 (vcclient-server の Cargo.toml。環境変数 VCCLIENT_VERSION で上書きできる)
#   OUT      出力先 (既定 dist-package。環境変数 VCCLIENT_PACKAGE_DIR で上書きできる)
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
VERSION=${VCCLIENT_VERSION:-$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/src/apps/vcclient-server/Cargo.toml" | head -1)}
OUT=${VCCLIENT_PACKAGE_DIR:-$ROOT/dist-package}
APPS=$ROOT/src/apps
ENGINE=$ROOT/src/engines/rvc

# 画面 (GUI の dist) を作る。VCCLIENT_SKIP_GUI=1 なら、既にある dist を使う
build_gui() {
  if [ "${VCCLIENT_SKIP_GUI:-}" = 1 ] && [ -f "$APPS/gui/dist/index.html" ]; then return; fi
  (cd "$APPS/gui" && pnpm install --frozen-lockfile && pnpm build)
}

# どの OS の配布物にも入れるもの: 画面、ライセンス、説明
#   $1: 置き場  $2: 画面 (web) の置き場
add_common() {
  mkdir -p "$1" "$2"
  cp -R "$APPS/gui/dist/." "$2/"
  cp "$ROOT/LICENSE" "$1/LICENSE.txt"
  # VCCLIENT_THIRD_PARTY: 作ってあるテキストを使う (node の無い機械で試すとき)
  if [ -n "${VCCLIENT_THIRD_PARTY:-}" ]; then
    cp "$VCCLIENT_THIRD_PARTY" "$1/THIRD-PARTY-LICENSES.txt"
  else
    node "$ROOT/tools/package/licenses-text.mjs" "$APPS/gui/public/licenses.json" > "$1/THIRD-PARTY-LICENSES.txt"
  fi
  cp "$ROOT/tools/package/README.txt" "$1/README.txt"
}
