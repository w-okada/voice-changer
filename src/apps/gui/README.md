# VCClient GUI

ボイスチェンジャーの画面。TypeScript + React + Vite。**サーバの操作は REST (`/api/v1`) と WebSocket (`/ws/events`、`/ws/audio`) だけ**で行う
(仕様は [`../vcclient-server/docs/api.md`](../vcclient-server/docs/api.md))。同じ画面を 2 通りに使う。

- **ブラウザ版**: `vcclient-server --web-dir dist` が配信する。`http://127.0.0.1:18888/` を開く。
- **デスクトップ版 (Tauri v2)**: `src-tauri/` の `vcclient-app`。画面を表示するだけの薄いウィンドウで、サーバもエンジンも持たない。
  `vcclient-server --gui` が子プロセスとして開き (サーバの場所とトークンは環境変数 `VCCLIENT_SERVER_URL` / `VCCLIENT_SERVER_TOKEN` で
  受け取る)、ウィンドウを閉じるとサーバも終わり、サーバが終わるとウィンドウも閉じる。`vcclient-app` を単体で起動
  (ダブルクリック) すると、隣の `vcclient-server` を `--gui` 付きで立ち上げて自分は終わる (Windows ではコンソールの窓を出さない)。
  Tauri の invoke で画面に渡すのは「サーバの場所とトークン」(`server_endpoint`) と「外部リンクを OS の既定のブラウザで開く」
  (`open_external`。`src/external.ts` がリンクのクリックを受けて呼ぶ) だけ。

## ビルドと起動

```bash
cd src/apps/gui
pnpm install
pnpm build                     # 型チェック + dist/ を作る

# ブラウザ版: サーバに dist を配信させる → http://127.0.0.1:18888/
../vcclient-server/target/release/vcclient-server --web-dir dist

# デスクトップ版。先に pnpm build で dist/ を作っておく (画面は実行ファイルに埋め込まれる)
cd src-tauri && cargo build --release
# vcclient-app は vcclient-server と同じフォルダに置く (別の場所なら --gui-app)
../../vcclient-server/target/release/vcclient-server --gui --gui-app target/release/vcclient-app
```

- デスクトップ版のビルドは `cargo build` だけで足りる (Tauri の CLI は要らない)。Linux では webkit2gtk-4.1 と gtk3 の開発ファイルが要る。
- サーバのオプション (`--data-dir`、`--hubert` / `--astraf0` など) は [`../vcclient-server/README.md`](../vcclient-server/README.md)。
- 配布物 (サーバ + ウィンドウ + 画面 + ライセンス) は、リポジトリの `tools/package/package_{linux,windows,macos}.sh` が作る。

### 開発

```bash
# ホットリロード (http://127.0.0.1:5173)。/api と /ws を、動いているサーバへ中継する
VCCLIENT_SERVER=http://127.0.0.1:18888 pnpm dev
```

- 中継先の既定は `http://127.0.0.1:18888` (環境変数 `VCCLIENT_SERVER` で変更)。ブラウザが付ける Origin は開発サーバのものになるので、
  サーバは `--allow-origin http://127.0.0.1:5173` を付けて起動する。
- `pnpm typecheck` / `pnpm lint` / `pnpm format` (prettier。確認だけなら `pnpm format:check`)。
- URL に `?server=http://host:port&token=...` を付けると、別の場所のサーバにつなぐ (そのサーバが `--allow-origin` でこの画面の
  オリジンを許可している場合)。

## フォルダの構成

```
index.html              入口
src/main.tsx, App.tsx   起動と、画面全体の組み立て
src/api/types.ts        REST / WebSocket の JSON の型 (docs/api.md に対応)
src/api/client.ts       REST クライアント + /ws/events の購読 (fetch と WebSocket だけ。React に依存しない)
src/store.ts            画面全体の状態と操作 (依存ライブラリなしの小さなストア)
src/audio/browserAudio.ts   このブラウザを音声クライアントにする (マイク → /ws/audio → スピーカー。AudioWorklet)
src/i18n/               文言の辞書 (en.ts が基準。ほかの言語は同じキーを型で強制)。index.ts が言語の一覧
src/components/         Dialog、Slider、Tip (ツールチップ)、Toasts、Portrait
src/views/              ModelsCard (一覧・アップロード・編集)、SamplesCard (サンプルモデル)、SharedModelsCard (共用モデルの取得)、
                        StatusCards (選択中のモデル・性能)、Controls (開始 / 停止・入出力・ゲイン・モデルごとの設定)、
                        SettingsDialogs (音声設定・詳細設定・サーバ情報)、DataDialogs (データの初期化・ログ)、LicensesDialog
src/external.ts         外部リンクを OS の既定のブラウザで開く (デスクトップ版)
src/links.ts            画面に出す外部リンクの一覧
src/styles.css          素の CSS (テーマは CSS 変数)
public/licenses.json    ライセンス一覧 (tools/gen-licenses.mjs が作る)
src-tauri/              デスクトップ版のウィンドウ (Rust、Tauri v2)。crate 名は vcclient-app。アイコンは icons/
tools/gen-licenses.mjs  ライセンス一覧を作る
tools/licenses-extra/   ライセンス一覧に足すもの
```

## 画面

1. **ボイスモデル**: モデルのタイル (アイコン、名前、サンプルレート / F0 / index のバッジ)。タイルを押すと選択。
   アップロード (.pth + 任意で index とアイコン、名前)、編集 (名前・説明、アイコンと index の登録 / 差し替え / 削除、モデルの削除)。
   サンプルモデルの取得。
2. **メイン操作**: 開始 / 停止、パススルー。準備中の進行表示、開始できない理由 (モデル未選択、共用モデルの取得待ち)、エラー文を
   カードの中に出す。デバイスを開けなかったときは、種別ごとの説明と「共有のデバイスに切り替える」「もう一度試す」。
3. **パフォーマンス**: 入出力レベル、処理時間 (中央値 / 最大)、合計遅延 (ツールチップに内訳)、チャンク長、超過の回数。
   値は動いているエンジンのもので、停止中・準備中は「—」。
4. **入力 / 出力**: 「直接」(入力 = マイク、出力 = スピーカー。サーバの PC のデバイス) か「ネットワーク」(入力・出力とも WebSocket) を
   選ぶ。続けて入力・出力・モニタのデバイスの選択。「音声設定」は、使用中のデバイス、共有 / 直接の違い、ネットワーク経由の音声の
   接続先を出すダイアログ。
5. **ゲイン** (入力 / 出力 / モニタ) と **チューニング** (ピッチ、インデックス比率、プロテクト、チャンク長、コンテキスト長、話者)。
   変更が即時反映だったか作り直しだったかを、API の応答 (`applied`) に従って項目の下に出す。
6. **詳細設定** (バックエンド、精度、スレッド数、スリープの抑止、GPU キャッシュ)、**サーバ情報**、**データ** (使用量と初期化)、
   **ログ**、**ライセンス**。
7. ヘッダ: 接続状態、テーマ (ライト / ダーク)、言語。サーバにつながらないときは帯で知らせ、自動で再接続する。API のエラーは
   `code: message` を右上に出す。
8. **共用モデル (HuBERT と、AstraF0 / RMVPE のうち選ばれているほう)**: そろっていない間だけ、一番上にカードを出す (進行、失敗の理由、再試行、手で置く場所)。

### ネットワーク = このブラウザを音声クライアントにする

入出力を「ネットワーク」にして開始すると、このブラウザのマイクを `/ws/audio` へ送り、変換結果をこのブラウザのスピーカーで再生する
(`src/audio/browserAudio.ts`)。
再生側は、変換結果が 1 チャンクずつまとまって届くので、「次の塊が届く直前の残量」を余裕として小さく保つバッファを持つ
(届く間隔のゆらぎに合わせて余裕を決め、再生の速さを最大 ±0.5 % 変えて、ゆらぎと時計のずれを音を切らずに吸収する。
流れ始めは余裕を多めに取り、数秒かけて詰める。途切れたら、遅れた分だけ余裕を増やし、使われなければ数分かけて戻す)。
画面の「再生の途切れ」は、次の塊が間に合わずに無音が入った回数。流れ始めの 2 秒、変換の停止やエンジンの作り直しで
届かなかった間、サーバが入力を捨てた直後は数えない。合計遅延の「再生バッファ」は、その余裕 (届く直前の残量の平均)。

- デバイス欄は「このブラウザのデバイス」に切り替わる (「直接」のときは「サーバの PC のデバイス」)。選択はブラウザごとに
  localStorage に保存する。マイクの許可が出るまではデバイス名が出ないので、「マイクを許可する」ボタンを出す。
- 出力デバイスの選択とモニタは、`AudioContext.setSinkId` のあるブラウザだけ。
- HTTPS か localhost で開いていないと使えない (ブラウザの制限)。LAN の別の PC から使うときは、サーバを `--https` で起動する。

## ライセンス一覧

画面の「ライセンス」は `public/licenses.json` を表示する。依存を増やしたり更新したりしたら、作り直してコミットする。

```bash
node tools/gen-licenses.mjs
```

対象は、(1) `vcclient-server` とデスクトップ版 (`src-tauri`) に実行時に入る Rust の crate (全 OS 分。ビルド時だけの依存と
手続きマクロは除く)、(2) `package.json` の `dependencies` とその先 (`devDependencies` は除く)、(3) `tools/licenses-extra/*.json`
(上の 2 つに出てこないもの: 移植元の実装、Windows 版に静的リンクするランタイム)。crate の中にライセンスのファイルが無いものの文面は
`tools/licenses-extra/fill/` に置く (`index.json` が crate 名との対応)。実行時に crate の取得元 (crates.io) へ接続することがある。

## 依存

- 実行時: react 19 / react-dom 19。
- 開発時: vite 7、typescript 5、eslint 9 + typescript-eslint、prettier 3。
- デスクトップ版: tauri 2、tauri-plugin-dialog 2。

UI ライブラリ、CSS フレームワーク、状態管理ライブラリ、アイコン集は使っていない。
