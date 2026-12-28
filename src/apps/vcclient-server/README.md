# vcclient-server

RVC v2 のボイスチェンジャーのサーバ。`server-core` (Rust ライブラリ: モデル管理・設定・経路・変換スレッド) を、1 つのポートの
REST + WebSocket で外に出す。変換は `src/crates/rvcn` (変換エンジンのコア API の Rust ラッパー) を通す。
REST / WebSocket の仕様は [docs/api.md](docs/api.md)、画面は [`../gui`](../gui/README.md)。

```
画面 (ブラウザ / ウィンドウ) / クライアント
        │ REST (制御)            │ WS /ws/audio (音声、同時 1 接続)   │ WS /ws/events (状態通知)
┌───────┴────────────────────────┴────────────────────────────────────┴──────┐
│ vcclient-server (axum, 1 ポート)                                           │
├────────────────────────────────────────────────────────────────────────────┤
│ server-core: モデル管理 / 設定 / 経路 / 変換スレッド                       │
│   入力: mic (cpal) | ws      出力: speaker (cpal) | ws   (独立に選べる)    │
├────────────────────────────────────────────────────────────────────────────┤
│ コア API: src/crates/rvcn (Rust ラッパー) → 変換エンジン (rvcn_stream_*)   │
│   cpu | tensorrt (librvcn_trt.so を実行時に読む) | directml | metal        │
└────────────────────────────────────────────────────────────────────────────┘
```

REST / WebSocket はコア API ([`src/engines/rvc/docs/core_api.md`](../../engines/rvc/docs/core_api.md)) の上のアプリ層である。
REST の設定項目 (`pitch_shift`、`index_ratio`、`chunk_sec`、`context_sec`、`protect`、`speaker_id`) は、コア API の同名の項目にそのまま渡る。

## 起動

起動のしかたは 2 通り。

- **サーバだけ**: `vcclient-server`。ブラウザか API から使う。
- **ウィンドウつき**: `vcclient-server --gui`。サーバを立てたあと、ウィンドウ `vcclient-app` ([`../gui/src-tauri`](../gui/src-tauri)) を
  子プロセスとして開く。ウィンドウを閉じるとサーバも終わり、サーバが終わるとウィンドウも閉じる。このときは `--port` を省くと
  OS が選ぶ空きポート、`--token` を省くとその場で作ったトークンになる。`vcclient-app` は既定で実行ファイルと同じフォルダから探す
  (別の場所なら `--gui-app PATH`)。`vcclient-app` を単体で起動すると、隣の `vcclient-server` を `--gui` 付きで立ち上げる。

```bash
cd src/apps/vcclient-server
target/release/vcclient-server \
  --data-dir /path/to/data \               # 省くと OS ごとの既定の場所 (下の「OS ごとの対応」)
  --web-dir ../gui/dist \                  # 画面を配信する → ブラウザで http://127.0.0.1:18888/
  --import-dir /path/to/models             # サーバ側のパス指定での取り込みを許す場所 (省くとアップロードのみ)
```

起動すると、待ち受けている場所 (`vcclient-server: http://127.0.0.1:18888 ...`) を標準出力とログに出す。Ctrl-C (SIGINT) で終わる。

### オプション

`vcclient-server --help` で一覧が出る。

| オプション | 内容 |
|---|---|
| `--data-dir DIR` | モデルと状態の置き場 |
| `--hubert PATH` / `--astraf0 PATH` / `--rmvpe PATH` | 共用モデルの場所。既定は `<data-dir>/shared/hubert_base.pt` / `astraf0.pt` / `rmvpe.pt` (無ければ自動で取得する。AstraF0 と RMVPE は選ばれているほうだけ)。場所を明示したファイルは取得も照合もしない |
| `--causal-hubert PATH` | 因果的 HuBERT のファイル (軽量化モード 2 が使う。下の「軽量化モード 2」)。既定は `<data-dir>/shared/causal_hubert/` の下 (軽量化モード 2 を選んだときに自動で取得する)。場所を明示したファイルは取得も照合もしない |
| `--no-auto-download` | 共用モデルが無くても自動で取得しない (外部への通信をしない) |
| `--shared-models-url URL` / `--sample-models-url URL` | 共用モデル / サンプルモデルの取得元の差し替え (HTTPS のみ。SHA-256 は照合する) |
| `--gpu-runtime-url URL` | (Linux) GPU 用ライブラリ (NVIDIA の wheel) の取得元の差し替え (`URL/<wheel のファイル名>`。HTTPS のみ。SHA-256 は照合する) |
| `--cache-dir DIR` | GPU バックエンドのコンパイル結果の置き場。既定 `<data-dir>/cache` |
| `--backend-dir DIR` | 実行時に読み込むバックエンド (`librvcn_trt.so`) の場所。既定は実行ファイルと同じ場所 |
| `--listen ADDR` | 待ち受けアドレス。既定 127.0.0.1 |
| `--port N` | 省くと 18888。使われていたら 18889 から順に 20 個まで空きを探し、実際の場所を起動時に表示する。指定したときはそのポートだけを使う (使われていたらエラー)。0 は OS が選ぶ空きポート |
| `--gui` / `--gui-app PATH` | ウィンドウつきで起動する / ウィンドウのプログラムの場所 |
| `--allow-lan` | ループバック以外のアドレスで待ち受けることを許可する (`--listen` と併用) |
| `--https` | HTTPS / WSS で待ち受ける。証明書の指定が無ければ自己署名の証明書を作って `<data-dir>/tls` に置く |
| `--tls-cert PATH` / `--tls-key PATH` | HTTPS の証明書と秘密鍵 (PEM)。組で指定する (指定すると `--https` も有効) |
| `--allow-origin URL` | ブラウザからの接続を許可する Origin (複数可)。既定は自分自身と Tauri の Origin |
| `--token TEXT` | 全リクエストに `Authorization: Bearer TEXT` (WebSocket は `?token=TEXT` も可) を要求する |
| `--max-upload-mb N` / `--max-index-mb N` / `--max-icon-kb N` | モデル / index / アイコンのアップロード上限。既定 512 / 2048 / 2048 |
| `--import-dir DIR` | サーバ側のパス指定でモデル / index を取り込める場所 (複数可)。未指定ならパス指定の取り込みは不可 |
| `--web-dir DIR` | 画面 (ビルド済みの `src/apps/gui/dist`) の場所。既定は実行ファイルと同じフォルダの `web` (macOS の .app では `Contents/Resources/web`)。無ければ配信しない |
| `--all-audio-devices` | (Linux) デバイスの一覧に ALSA の PCM をすべて出す |
| `--device-rate HZ` | (Linux) 音声デバイスを開くレート。既定 48000 |
| `--thread-priority normal\|audio` | 変換スレッドの優先度。既定 audio |
| `--process-priority auto\|normal\|high` | (Windows) プロセスの優先度。既定 auto |
| `--log-level L` / `--log-dir DIR` / `--no-log-file` / `--log-max-mb N` / `--log-files N` | ログ (下の「ログ」) |
| `--reset TARGETS` / `--yes` | サーバを起動せずにデータを初期化して終わる (下の「データの初期化」) |

## データディレクトリ

```
<data-dir>/
  models/<id>/model.pth     本体 (サンプルレートと F0 の有無は取り込み時に .pth から読む)
              model.index   index (任意。faiss の IVF Flat、768 次元)
              icon          アイコン画像 (任意。PNG / JPEG / WebP)
              meta.json     情報と、このモデルの設定 (pitch_shift / index_ratio / chunk_sec / context_sec / speaker_id / protect)
  settings.json             全体設定・最後に選択したモデル・経路・モデルの並び順
  tmp/                      受信中のアップロード
  shared/hubert_base.pt, astraf0.pt, rmvpe.pt     共用モデル (--hubert / --astraf0 / --rmvpe を渡さない場合)
  shared/embedders/<名前>.bin         ContentVec 以外の特徴抽出モデル (それで学習されたモデルを選んだときに取得する)
  shared/causal_hubert/contentvec_causal_2a.pt
                                      因果的 HuBERT (軽量化モード 2 を選んだときに取得する。--causal-hubert を渡さない場合)
  cache/                    GPU バックエンドの構築キャッシュ
  runtime/tensorrt/         (Linux) 利用者の指示で取得した NVIDIA のライブラリと、その許諾の文書
  tls/cert.pem, key.pem, info.txt     自己署名の証明書 (--https で、証明書の指定が無いとき)
  logs/vcclient-server.log[.1 …]      ログ
```

- **再起動後の復元**: 最後に選択したモデル (とその設定)・全体設定・経路を復元する。変換は自動では始めない (開始状態は保存しない。
  起動直後にマイクを開いて音を出さないため)。
- **自動保存**: 設定の変更は約 0.3 秒後にまとめて書く (スライダーの操作で書き込みが連発しないよう、最後の値だけを書く)。
  終了時 (SIGINT) には残りを書き切る。強制終了の場合、直前約 0.3 秒の変更は失われうる。
- データディレクトリには、ほかのソフトのファイルが同居しうる。このサーバは、自分が作った名前のファイル以外には触らない
  (初期化のときも同じ)。

### 共用モデル (HuBERT / AstraF0 / RMVPE)

HuBERT (`hubert_base.pt`) と、音高の推定に使う AstraF0 (`astraf0.pt`) / RMVPE (`rmvpe.pt`) は全モデル共用。
AstraF0 と RMVPE は全体設定の `f0_estimator` (既定 `astraf0`) で選び、選んだほうだけを取得する。場所を指定するオプションを付けておらず、`<data-dir>/shared/` に無ければ、
起動時に自動で取得して SHA-256 を照合する (`--no-auto-download` で無効)。**このサーバが自分から外部へ通信するのは、この取得と、
利用者が操作したときのサンプルモデルの取得、ContentVec 以外の特徴抽出モデルの取得 (下) だけ**。F0 なしのモデルだけなら AstraF0 も RMVPE も無くてよい。
Applio で、ContentVec 以外の特徴抽出モデル (中国語・日本語・韓国語の HuBERT、SPIN、SPIN v2) を選んで学習したモデルは、
そのモデルを選んだときに、対応する重み (約 360 MB) を `<data-dir>/shared/embedders/` へ取得して使う。
取得元、進み具合の見え方、手で置く場合は `docs/api.md` の「共用モデル (HuBERT / AstraF0 / RMVPE) の自動取得」。

### 軽量化モード 2 (因果的 HuBERT)

全体設定の `lite_mode` を `"lite2"` (画面では「詳細設定 → 軽量化モード → 軽量化モード 2」) にすると、軽量化モード 1 の動作に加えて、
HuBERT を因果的 HuBERT に置き換え、チャンクごとに新しい分だけを計算する (遅延は変わらない)。

- 因果的 HuBERT のファイル (約 184 MB) は、軽量化モード 2 を選んだときに `<data-dir>/shared/causal_hubert/` へ
  自動で取得する (`--no-auto-download` のときは、画面のボタンか `POST /shared-models/download` で取得する)。
  取得できるまでは、軽量化モード 1 と同じ動作で動き、取得が終わると因果的 HuBERT に切り替わる。
  取得元、進み具合の見え方、手で置く場合は `docs/api.md` の「共用モデル (HuBERT / AstraF0 / RMVPE) の自動取得」。
- 手元のファイルを使うなら、`--causal-hubert PATH` で渡す。場所を明示したファイルは取得も照合もせず、データの初期化の
  対象にもならない。明示した場所にファイルが無ければ、軽量化モード 2 は選べない (`lite2` で保存されている設定は、起動時に
  `lite1` になる)。
- CPU バックエンド専用。GPU バックエンド (TensorRT / DirectML / Metal) では、軽量化モード 1 と同じ動作になる。
- ContentVec で学習された声のモデルだけ。ほかの特徴抽出モデルのモデルでは軽量化モード 1 と同じ動作。
- 因果的 HuBERT は、ContentVec から英語と日本語の音声で蒸留したモデル。特徴は通常の HuBERT のものとは少し違うので、音が変わる。

詳しくは `docs/api.md` の「軽量化モード (`lite_mode`)」。

### データの初期化

画面の「詳細メニュー → データ」、`POST /api/v1/reset`、またはサーバを起動せずに次のコマンドで行う。区分は
`settings`、`model_settings`、`models`、`cache`、`shared_models`、`gpu_runtime`、`tls`、`logs` (カンマ区切り) か `all`。区分ごとに消すもの / 消さないものは
`docs/api.md` の「データの初期化と使用量」。

```sh
vcclient-server --reset models,cache          # 消すものを表示し、確認してから実行する
vcclient-server --reset all --yes             # 確認なし
```

`--data-dir` / `--cache-dir` / `--log-dir` / `--hubert` / `--rmvpe` は、ふだんの起動時と同じものを付ける。
そのデータディレクトリを使っているサーバが動いているときは、先に止めること (このコマンドは動いているサーバを止めない)。

## ログ

- 置き場: `<data-dir>/logs/vcclient-server.log` (`--log-dir` で変更、`--no-log-file` でファイルなし)。1 ファイルの上限は 5 MB
  (`--log-max-mb`) で、超える前に世代交代し、古い世代を 3 つ残す (`--log-files`。`.log.1` が 1 つ前)。同じ内容を標準エラーにも出す。
  詳しさは `--log-level` (error / warn / info / debug。既定 info)。
- 形: 1 行 1 件のテキスト `時刻 レベル 対象 メッセージ`。時刻は UTC の ISO 8601 (ミリ秒、末尾 `Z`)。本文は英語、値は `key=value`。
- 記録する内容:
  - 起動 (`start`): 版、OS / アーキテクチャ、CPU、GPU、バックエンドごとの可否と理由、引数、データディレクトリ、待ち受けアドレス。
  - モデル (`model`): 取り込み / 削除 / 選択、index の変更。エンジン (`engine`): 構築の開始と結果。
  - 設定と経路の変更 (`settings`): 「何が何から何へ」。
  - 変換 (`convert`): 開始 (開いたデバイス)、停止 (ブロック数、処理時間、超過数)、エラー。モニタ (`monitor`)、スリープの抑止 (`sleep`)、
    プロセスの優先度 (`priority`)。
  - 性能 (`perf`): 処理の超過、入力の破棄、デバイスの取りこぼし / 不足 (warn)。動作中は定期的に要約 (P50 / P99 / 最大 / 超過数)。
  - 共用モデルの取得 (`shared`)、GPU キャッシュの掃除 (`cache`)、データの初期化 (`reset`)、自己署名証明書の生成 (`tls`)。
  - REST (`http`): 変更系 (POST / PUT / PATCH / DELETE) の要求と WebSocket の接続 (メソッド、パス、結果コード、所要時間、接続元アドレス)。
    参照系 (GET) は記録しない。認証の失敗、Origin / Host の拒否は warn。
  - パニック (`panic`): スレッド名、場所、メッセージ。
- **記録しないもの**: 音声、トークン (引数の `--token` の値と、文中に現れたトークンは `***`)、証明書の鍵 (`--tls-key` の値も伏せる)、
  URL のクエリ (パスだけ書く)、アップロード元のファイル名。場所は、データディレクトリを `<data>`、ホームディレクトリを `~` に
  置き換えて書く。
- **記録するもの (知っておくこと)**: モデルの ID と表示名、音声デバイスの名前、接続元の IP アドレス、自己署名証明書の名前の一覧
  (ホスト名を含みうる)。
- ログに入らないもの: TensorRT や ALSA などのライブラリが標準エラーに直接出す行 (端末には出る)。
- 見る / 保存する: 画面の「詳細メニュー → ログ」、`GET /api/v1/logs`、`GET /api/v1/logs/download` (環境の要約つき)。
- ログの書き込みは変換スレッドを待たせない (専用のスレッドが書く。キューがいっぱいのときは、その行を捨てて件数を記録する)。

## HTTPS と LAN

既定では 127.0.0.1 だけで待ち受ける。LAN に出すには `--listen ADDR --allow-lan` の両方が要る (`--token` の併用を勧める)。

ブラウザのマイク / スピーカーは HTTPS か localhost でしか使えないので、LAN の別の PC のブラウザを音声クライアントにするには
`--https` が要る。

```bash
vcclient-server --web-dir ../gui/dist --listen 0.0.0.0 --allow-lan --https
# → ブラウザで https://<この PC の IP アドレス>:18888/ (LAN から開く URL は起動時に表示される)
```

- `--https` だけなら自己署名の証明書を作って `<data-dir>/tls` に置き、次回も使う。ブラウザは最初に警告を出すので、
  「詳細設定」→「アクセスする」を選ぶ (初回だけ)。自前の証明書は `--tls-cert` / `--tls-key` で渡す。
- `--allow-lan` のときは、このサーバ自身が配信した画面 (IP アドレスかこの PC のホスト名で開いたもの) からの要求を
  `--allow-origin` なしで受ける。ほかのオリジンの画面から使うときは `--allow-origin URL` を付ける。
- Origin / Host の検査とトークンの詳細は `docs/api.md` の「共通 → セキュリティ」。

## GPU 用ライブラリ (Linux の TensorRT)

Linux で `tensorrt` バックエンドを使うには、NVIDIA の GPU とドライバに加えて、NVIDIA のライブラリ 2 つ (`libtensorrt_rtx.so.1`、
`libcudart.so.12`) が要る。**これらは配布物に入っていない** (NVIDIA の許諾の下で配られているもの)。

- OS のライブラリの検索パスか `librvcn_trt.so` と同じフォルダにあれば、それを使う。
- 無ければ、画面の「詳細設定」のバックエンドの欄に取得のボタンが出る (API は `POST /api/v1/gpu-runtime/download`)。押すと、NVIDIA が
  PyPI で配っている wheel 2 つ (合計 約 90 MB) を取得して SHA-256 を照合し、ライブラリと許諾の文書を `<data-dir>/runtime/tensorrt/`
  (約 210 MB) に取り出す。終わると、再起動なしで `tensorrt` が選べるようになる。自動では取得しない。
- 取得したライブラリは、NVIDIA Software License Agreement (TensorRT) と NVIDIA CUDA Toolkit EULA に従って使う。
  画面は取得の前に許諾へのリンクを出し、文書そのものも取り出し先に置く。
- 消すときは、データの初期化の区分 `gpu_runtime`。取得元の差し替えは `--gpu-runtime-url`。詳細は `docs/api.md` の「GPU 用ライブラリ」。

## GPU のキャッシュ

GPU バックエンドのコンパイル結果 (TensorRT のプランと実行時キャッシュ) を `--cache-dir` (既定 `<data-dir>/cache`) に置く。
DirectML と Metal は、このキャッシュを使わない。

- プランは構成ごとに別のファイルになる (モデル、チャンク長 / コンテキスト長、精度などが変わると別)。HuBERT と RMVPE のプランは
  声のモデルの間で共通で、モデルごとに持つのは残りの部分だけ。
- 合計が全体設定 `gpu_cache_max_gb` (既定 4.0) を超えたら、使用中でないものを最後に使った時刻の古い順に消す。モデルを削除すると、
  そのモデルだけが使っていたキャッシュも消える。消されたキャッシュは、次にその構成を使うときに作り直される。
- 読み込めなくなったプラン (壊れたファイル、TensorRT / ドライバ / GPU の変更) は、エンジンが消して作り直す。
- 中身の確認と手動の掃除: 画面の「詳細設定」、`GET` / `DELETE /api/v1/cache` (`docs/api.md` の「GPU キャッシュ」)。

## 音声デバイス (Linux)

Linux では同じ機器に行き着く名前がいくつもあるので、デバイスの一覧 (`GET /api/v1/audio/devices`) は機器ごとに次の方式だけを出す。

| 方式 | ID | 特徴 |
|---|---|---|
| システムの既定 (共有) | `default` | PipeWire の既定のシンク / ソース。一覧に「いまの既定」の機器名が出る |
| 共有 | `shared:<ノード名>` | PipeWire 経由で機器を指定する。ほかのアプリと同時に使える。遅延は直接より大きい |
| 直接 | `direct:<カード>,<デバイス>` | ALSA を直接開く (plughw)。遅延は最小。その機器を占有する (ほかのアプリはその機器から音を出せない) |

- 入力の「共有」に出ない機器がある (PipeWire のプロファイルが出力だけの機器など)。その場合は直接を使う。
- `--all-audio-devices` を付けると、ALSA の PCM をすべて一覧に足す。
- **デバイスが使用中 (`device_busy`) のとき**: 「直接」は占有なので、ほかのアプリや PipeWire がその機器を保持している間は開けない。
  対処: (1) 同じ機器の「共有」に切り替える (`status.device_error.suggest` に ID が入る。画面では「共有のデバイスに切り替える」)、
  (2) 数秒待って「もう一度試す」、(3) その機器を使っているアプリを止める。
- 主の出力とモニタに、同じ機器を別の方式 (共有と直接) で指定することはできない (設定時に 400 で断る)。

## OS ごとの対応

REST / WebSocket の仕様は 3 つの OS で同じ。動いているサーバの状態は `GET /api/v1/info` の `os` / `backends` /
`recommended_backend` / `priority` で分かる。

| | Linux | Windows | macOS (Apple シリコン) |
|---|---|---|---|
| ビルド | `cargo build --release` | Linux から `tools/build_windows.sh` (x86_64-pc-windows-gnu) | Mac 上で `cargo build --release --features metal` |
| エンジン | 実行ファイルに静的リンク (CPU)。TensorRT は `librvcn_trt.so` を実行時に読む | 実行ファイルに静的リンク (CPU + DirectML)。`DirectML.dll` は Windows 付属のもの | 実行ファイルに静的リンク (CPU + Metal) |
| 勧めるバックエンド (`recommended_backend`) | tensorrt (使えれば)、無ければ cpu | directml | metal |
| 音声デバイス | ALSA / PipeWire。`--device-rate` (既定 48 kHz) で開く | WASAPI 共有モード。デバイスの現在の形式のまま開く。入力 / 出力ごとに排他モードも選べる (`route` の `input_exclusive` / `output_exclusive`) | CoreAudio。デバイスの現在の形式のまま開く |
| `--thread-priority audio` (既定) | 何もしない | 変換スレッドを MMCSS "Pro Audio" に登録 | 変換スレッドの QoS を USER_INTERACTIVE に |
| `--process-priority auto` (既定) | 何もしない | CPU バックエンドで変換している間だけ HIGH_PRIORITY_CLASS、それ以外は NORMAL | 何もしない |
| データの既定の場所 | `$XDG_DATA_HOME/vcclient` (無ければ `~/.local/share/vcclient`) | `%APPDATA%\vcclient` | `~/Library/Application Support/vcclient` |

- 設定の初期値のバックエンドは、どの OS でも `cpu` (どの計算機でも動くため)。サーバが勝手に切り替えることはしない。
- **音声デバイスのレート**: Windows と macOS では、デバイスごとの現在のレート (48000 / 44100 Hz など) で開く。入力と出力でレートが
  違ってもよい (周波数変換はコア API の中で行う)。
- **デバイスが抜かれたとき**: 変換を止め、`status.state` が `error` になる。経路を選び直して `start` すれば再開する。
- **スリープの抑止**: 変換が動いている間だけ、システムのアイドルスリープを抑止する (全体設定 `prevent_sleep`、既定 true)。
  画面の消灯、ふたを閉じる・電源ボタン・電池切れによるスリープは抑止しない。OS ごとの方式は `docs/api.md` の `sleep_inhibited` の説明。

### Windows

- `127.0.0.1` で待ち受けている間は、Windows ファイアウォールの確認ダイアログは出ない (`--allow-lan` で LAN に出すと出る)。
- **優先度**: CPU バックエンドは、通常の優先度のままだと、ほかの処理に割り込まれて 1 ブロックの処理がチャンク長を超えることがある。
  既定では、変換スレッドを MMCSS に登録し (`--thread-priority audio`)、さらに CPU バックエンドで変換している間だけプロセスを
  HIGH_PRIORITY_CLASS にする (`--process-priority auto`。エンジンのワーカースレッドにも効かせるため)。DirectML・停止中・
  モデル未選択・素通しの間は NORMAL に戻す。実際の値は `status.process_priority` に出る。`normal` / `high` を指定すると固定。

### macOS

- **マイクの許可**: マイクを開くと、起動元のアプリ (ターミナルなど) に対して OS の許可ダイアログが出る。許可されていないと、
  エラーにならずに無音が入ってくることがある (`status.input_level_db` が −120 のまま)。
- F0 ありのモデルを Metal で動かすときは、RMVPE を CPU で動かすので、全体設定 `threads` が効く。

## ビルド

エンジンは `src/crates/rvcn` の `build.rs` が一緒にビルドし、実行ファイルに静的リンクする。

### Linux

```bash
cd src/apps/vcclient-server
cargo build --release                      # → target/release/vcclient-server (エンジンは CPU)
# TensorRT を使う場合だけ: プラグイン librvcn_trt.so を作って実行ファイルの隣に置く
RVCN_TRT_INSTALL="$PWD/target/release" ../../engines/rvc/tools/build_trt.sh librvcn_trt
```

`librvcn_trt.so` を実行ファイルと別の場所に置くなら、起動時に `--backend-dir DIR` で指す。TensorRT のビルドに要るものは
`src/engines/rvc/tools/build_trt.sh` の先頭の説明を参照。

### Windows (Linux からのクロスビルド)

```bash
src/apps/vcclient-server/tools/build_windows.sh [cargo の追加引数]
# → target/x86_64-pc-windows-gnu/release/dist/{vcclient-server,server_check,ws_client}.exe (デバッグ情報を落としたもの)
```

必要なもの: rustup の target `x86_64-pc-windows-gnu` と llvm-mingw (場所は環境変数 `LLVM_MINGW=<dir>` で指定できる)。
エンジン (CPU + DirectML) と C++ ランタイム (libc++ / libunwind) を静的リンクするので、サーバは `vcclient-server.exe` 1 つで動く。
依存する DLL は Windows 付属のものだけで、DirectML は `DirectML.dll` を実行時に読む。

### macOS (Apple シリコン)

```bash
# Mac 上で (Xcode Command Line Tools と Rust が要る)
cd src/apps/vcclient-server && cargo build --release --features metal
```

### 配布物

サーバ + ウィンドウ + 画面 + ライセンスをまとめた配布物は、リポジトリの `tools/package/package_{linux,windows,macos}.sh` が作る
(出力先は既定で `dist-package/`)。

## テスト

```bash
RVCN_TEST_ASSETS=<検証用データの場所> cargo test --release     # src/apps/server-core と src/apps/vcclient-server のそれぞれで
```

- `RVCN_TEST_ASSETS` は、検証用のファイルを置いたフォルダ: `models/rvc/test_voice_v2_<名前>.pth`、`downloads/hf/hubert_base.pt`、
  `downloads/hf/rmvpe.pt`、`downloads/hf/astraf0.pt`、`index/test_10k.index`。設定されていなければ、これらを使うテストは何もせずに成功する。
- テストはデータを `target/tmp` の下に置き、音声デバイスを使わない。利用者のデータディレクトリには触らない。

## examples

どちらも Linux / Windows / macOS で同じように動く (`cargo build --release --examples` → `target/release/examples/`)。

### `examples/ws_client.rs` — 音声用 WebSocket (`/ws/audio`) のクライアント

WAV を実時間のペースで送り、返ってきた音声を WAV に保存する。出力フレームの `input_end` と、自分がそのサンプルを送った時刻から、
往復遅延 (送信 → 変換結果の受信) を測る。

```bash
cargo run --release --example ws_client -- --url ws://127.0.0.1:18888 --wav in.wav --out out.wav
```

オプション: `--send-ms N` (1 回に送る長さ。既定 20)、`--format i16|f32` (既定 i16)、`--out-rate HZ` (受け取るレート。既定は入力と同じ)、
`--seconds S` (送る長さ。既定はファイル全体)、`--speed X` (実時間の X 倍で送る)、`--token TEXT`、`--nagle on` (TCP_NODELAY を付けない)。

自作のクライアントでも TCP_NODELAY を有効にすること (小さな送信が Nagle と遅延 ACK で遅れるのを避ける。サーバ側は有効にしている)。

### `examples/server_check.rs` — サーバの動作確認

サーバを子プロセスとして 127.0.0.1 の指定ポート (`--port`、既定 28781) で起動し、REST で操作して結果を標準出力に書き、最後に止める。
curl や jq は要らない。

```bash
target/release/examples/server_check e2e --server target/release/vcclient-server --data-dir <作業ディレクトリ> \
  --hubert <hubert_base.pt> --rmvpe <rmvpe.pt> --models-dir <test_voice_v2_*.pth の場所> --wav <48 kHz モノラル WAV> \
  --ws-client target/release/examples/ws_client
```

| mode | 内容 |
|---|---|
| `info` | `GET /info` の要約 (OS、バックエンド、優先度) と音声デバイスの一覧 |
| `e2e` | バックエンド × モデルごとに `ws_client` で音声を流し、往復遅延、処理時間、超過数を出す |
| `index` | index の登録 → `index_ratio` の変更 → 削除 (`--index FILE`) |
| `device` | マイク → スピーカーで動かして status を記録する (実際に音が出る。`--gain-db` で音量、既定 −30 dB) |
| `open` | 音声デバイスを開けるかだけを確かめる (`--no-mic` でマイクを開かない) |
| `priority` | プロセスの優先度が状態に追随するかを見る |
| `sleep` | スリープの抑止が状態に追随するかを見る |
| `cache` | GPU キャッシュの掃除を見る (`--cache-max-gb` で上限を設定) |
| `shared` | 共用モデルの自動取得を見る (**実際の配布元から取得する**) |

共通のオプション (`--backends "cpu:default,directml:default"`、`--models "40k,48k_nof0"`、`--seconds`、`--threads`、`--pin`、
`--server-arg`) と mode ごとの必要な引数は、ファイルの先頭の説明を参照。

## index 検索と protect

モデルに index (`PUT /api/v1/models/{id}/index`) を登録し、`index_ratio` を 0 より大きくすると効く。`protect` は、無声部で検索前の特徴を
どれだけ残すか (0.5 = 無効、0 = 無声部は検索前に完全に戻す)。GPU バックエンドでは、`index_ratio` が 0 の間は index なしの構成のまま
動かし、0 より大きくしたときに index つきの構成へ作り直す。計算の定義とバックエンドごとの構成は `docs/api.md` の「index 検索と protect」。
