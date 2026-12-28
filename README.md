# Realtime Voice Changer Client (VCClient) v3

<p align="center">
 <a href="https://www.star-history.com/w-okada/voice-changer">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /><img alt="Star History Rank" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=rank" /></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending&theme=dark" /><source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /><img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=w-okada/voice-changer&type=trending" /></picture>
 </a>
</p>

[日本語](README.md) | [English](README_en.md) | [한국어](README_ko.md) | [中文](README_zh.md) | [Deutsch](README_de.md) | [Español](README_es.md) | [Français](README_fr.md) | [Italiano](README_it.md) | [Русский](README_ru.md) | [Ελληνικά](README_el.md) | [Türkçe](README_tr.md) | [العربية](README_ar.md) | [Bahasa Melayu](README_ms.md) | [Latina](README_la.md)

AI を用いたリアルタイムのボイスチェンジャーです。Python や PyTorch を使わない独自の推論エンジンで動き、
配布物は 10 MB 前後です。CPU だけでも動き、GPU があればさらに短い遅延で変換できます。

v3 は作り直した版です。v2 までの設定、データ、API との互換はありません。

## できること

- マイクの声をリアルタイムに変換して、スピーカーや仮想オーディオデバイスへ出す
- ボイスモデルを複数登録して、画面から切り替える (モデルごとにピッチなどの設定を保存)
- index による検索 (声質を学習データへ寄せる) と、無声音の保護
- ほかの PC やスマートフォンのブラウザから使う (そのブラウザのマイクとスピーカーで変換)
- REST と WebSocket の API でほかのアプリから操作する
- サンプルのボイスモデルを画面から取得する
- 14 言語の画面、ライト / ダークのテーマ

### 対応しているモデル

| 項目 | 対応 |
|---|---|
| RVC のバージョン | v2 (v1 は非対応) |
| F0 (ピッチ) | あり / なし |
| サンプリング周波数 | 32 kHz / 40 kHz / 48 kHz |
| 特徴抽出 | RVC 公式の `hubert_base` (ContentVec) |
| ピッチ推定 | AstraF0 (既定)、RMVPE |
| index | faiss の IVF Flat (RVC が出力する `.index`) |

Applio で学習したモデルのうち、特徴抽出に中国語・日本語・韓国語の HuBERT、SPIN、SPIN v2 を選んだものも使えます (必要なファイル約 360 MB は、そのモデルを選んだときに取得します)。Applio の RefineGAN のモデル (24 kHz / 32 kHz) も使えます。

### 実行環境とバックエンド

| OS | バックエンド | 動作条件 |
|---|---|---|
| Windows 10 / 11 (x64) | CPU、DirectML | AVX2。DirectML は Direct3D 12 対応の GPU (メーカーは問いません) |
| macOS 14 以降 | Metal | Apple シリコン |
| Linux (x86-64) | CPU、TensorRT、ROCm | AVX2、glibc 2.39 以降、ALSA。TensorRT は NVIDIA の GPU とドライバ。ROCm は AMD の GPU と ROCm (実験的) |

ウィンドウの表示には、Windows では WebView2 ランタイム (Windows 11 には付属)、Linux では WebKitGTK 4.1 が必要です。
サーバだけを起動してブラウザから使う場合は要りません。

## 変換の速さ (v1 との比較)

1 回の変換 (チャンク長 80 ms、F0 抽出は RMVPE、index なし) にかかる時間です。数字は中央値で、かっこ内は 99% 値です。
同じ機械、同じモデル (v2、40 kHz、F0 あり) で測りました。v1 は 1.5.3 系の最終版です。

![v1 と v3 の変換時間の比較](src/docs/speed-v1-v3.ja.svg)

| 機械 | 構成 | v1 | v3 | 短縮 |
|---|---|---:|---:|---:|
| Linux: Core i9-14900KF (4 コアに固定) + RTX 4090 | GPU | 35.1 ms (39.8) — CUDA、fp16 | 8.2 ms (9.6) — TensorRT、fp16 | 4.3 倍 |
| | CPU | 152.9 ms (206.8) | 43.4 ms (51.6) | 3.5 倍 |
| Windows: Ryzen 9 7900X + Radeon RX 7900 XTX | GPU | 54.6 ms (73.8) — ONNX、DirectML | 11.2 ms (12.4) — DirectML | 4.9 倍 |
| | CPU | 110.0 ms (159.9) — ONNX | 30.1 ms (32.1) | 3.7 倍 |
| Mac: MacBook Air (M1) | GPU | 291.9 ms (305.6) | 42.5 ms (46.6) — Metal | 6.9 倍 |

変換時間がチャンク長 (ここでは 80 ms) を超えると、実時間では変換できません。v1 の CPU と Mac は 80 ms を超えています。

この時間は、1 チャンクの処理にかかる時間です (特徴抽出の HuBERT、F0 抽出、音声の合成、クロスフェード、周波数変換を含みます)。
声が遅れて聞こえる時間 (遅延) ではありません。遅延は、この時間に次のものを足した長さになります。

- チャンクがたまるのを待つ時間: 0〜チャンク長 (ここでは 0〜80 ms。チャンクの先頭の音ほど長く待ちます)
- クロスフェードのために、まだ確定していない末尾の出力を次のチャンクまで保留する時間: クロスフェード + SOLA の長さ (既定で 60 ms)
- 周波数変換の遅延 (48 kHz の入出力で約 6 ms)
- オーディオデバイスのバッファと、ネットワーク経由のときは通信の時間

- v1 は Windows と Mac では配布されていた実行ファイル、Linux ではソースから動かしました。Windows の v1 は、モデルを v1 の機能で
  ONNX に書き出したものです (.pth のままでは CPU で 161.9 ms)。
- v1 の時間は、変換結果を返す HTTP の口の往復時間から、変換をしないときの往復時間を引いたものです。v3 の時間はサーバが自分で測った値です。
- 各条件 30 秒、1 回ずつの計測です。Linux の v3 は、TensorRT の fp32 では 21.1 ms (21.8) です。
- 時間は、機械、モデル、設定によって変わります。

### 配布物の大きさ

ダウンロードするファイルの大きさです。v1 は、上の計測に使った配布物です。

| OS | v1 | v3 |
|---|---:|---:|
| Windows | 3,193 MB | 10.9 MB |
| Mac | 808 MB | 6.8 MB |
| Linux | (配布物なし。ソースから動かす) | 8.4 MB |

どちらの版も、このほかに、変換に使う共用モデルを最初の起動のときに取得します (v3 は約 190 MB)。

## 使い方

### 1. 入手して起動する

[Releases](https://github.com/w-okada/voice-changer/releases) から、OS に合った配布物を取得して展開します。

| OS | ウィンドウつきで起動 | サーバだけ起動 |
|---|---|---|
| Windows | `vcclient-app.exe` をダブルクリック | `vcclient-server.exe` |
| macOS | `VCClient.app` をダブルクリック | `VCClient.app/Contents/MacOS/vcclient-server --port 18888` |
| Linux | `./vcclient-app` | `./vcclient-server` |

サーバだけを起動したときは、ブラウザで `http://127.0.0.1:18888/` を開きます。ポート 18888 が使われているときは、
空いている次のポートを使います。実際の場所は起動時に表示されます。

このアプリにはコード署名がありません。

そのため、ダウンロードするときや起動するときに、ブラウザや Windows、ウイルス対策ソフトが警告を出すことがあります。
ウイルス対策ソフトの一部が、誤って検出することもあります。配布物は、このリポジトリのソースから GitHub Actions でビルドしたものです。

- Windows: SmartScreen の警告が出たら、「詳細情報」→「実行」。
- macOS: 初回は `VCClient.app` を右クリック →「開く」。開けないときは `xattr -dr com.apple.quarantine VCClient.app`。

### 2. 最初の起動

変換に必要な共用モデル (HuBERT と AstraF0、あわせて約 190 MB) を、最初の起動のときに Hugging Face と GitHub から取得します。
進み具合は画面に出ます。

ボイスモデルは入っていません。次のどちらかで用意します。

- **モデルをアップロード**: RVC v2 の `.pth` を登録します。`.index` とアイコンの画像も一緒に登録できます。
- **サンプルを取得**: サンプルのボイスモデルを選んで取得します。それぞれに利用規約があります。使う前に必ず読んでください。

### 3. 変換する

1. ボイスモデルのタイルを押して、モデルを選びます。
2. 「入力 / 出力」の「音声設定」で、マイクとスピーカーを選びます。
3. 「開始」を押します。

| 設定 | 内容 |
|---|---|
| ピッチシフト | 声の高さを半音単位で上下します |
| インデックス比率 | 学習データの声質へ寄せる強さ。0 で検索を使いません |
| プロテクト | 無声音 (子音や息) を検索の影響から守る強さ。0.5 で無効 |
| 品質 | チャンク長・コンテキスト長・つなぎ目の探索幅をまとめて設定する。品質を上げると遅延が増える |
| チャンク長 | 1 回に変換する長さ。短いほど遅延が減り、負荷が上がります |
| コンテキスト長 | 変換のときに参照する、手前の音声の長さ。長いほど安定し、負荷が上がります |

モデルごとの設定は、変更すると選択中のモデルに保存されます。「パフォーマンス」の処理時間がチャンク長より短く収まっていれば、
途切れずに変換できています。

### GPU を使う

「詳細メニュー」→「詳細設定」でバックエンドを選びます。その配布物で使えるものだけが出ます。

- **Windows (DirectML)** と **macOS (Metal)** は、追加の準備は要りません。
- **Windows 10 で DirectML を使う**には、新しい `DirectML.dll` を自分で置く必要があります。Windows 10 に付属のものは古く、
  そのままでは変換を始めると `DMLCreateDevice1 failed` というエラーになります。NuGet の [Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) で
  「Download package」を押し、取得した `.nupkg` の拡張子を `.zip` に変えて展開して、中の `bin\x64-win\DirectML.dll` を
  `vcclient-server.exe` と同じフォルダに置いてください。Windows 11 でも、長く更新していない場合は付属の `DirectML.dll` が古く、同じ手順が要ります (エラーは `the DirectML.dll of this Windows is too old`。3.0.2 までは `CreateOperator(DML type 157, …) failed`)。更新済みの Windows 11 では要りません。
- **Linux (TensorRT)** は、NVIDIA のドライバに加えて、NVIDIA の TensorRT-RTX と CUDA のランタイムライブラリが必要です。
  配布物には入っていません。「詳細設定」のバックエンドの欄にある取得のボタンを押すと、NVIDIA の配布元から取得して
  データの置き場に保存します (取得は約 90 MB、保存後は約 210 MB)。取得すると、NVIDIA のライセンスに同意したことになります。
  ライセンスへのリンクは、ボタンの横にあります。
  また、Linux 版の配布物には TensorRT 用のプラグイン (`librvcn_trt.so`) が入っていません。入っていない間は、バックエンドに
  TensorRT が出ません。使うときは、[Linux の TensorRT 用プラグイン](#linux-の-tensorrt-用プラグイン) の手順で作って、配布物のフォルダに置いてください。
- **Linux (ROCm、AMD の GPU。実験的)** は、AMD の ROCm (HIP のランタイム) を自分で入れておく必要があります。ライブラリの検索パス、
  `$ROCM_PATH/lib`、`/opt/rocm/lib` の順に探し、見つかればバックエンドに rocm が出ます。モデルごとのコンパイルは無く、数秒で始まります。
  精度の設定にかかわらず fp32 で動きます。
  動作を確認したのは Radeon RX 7900 XTX (WSL2 の Ubuntu 24.04、ROCm 10.0.0) だけです。同じ環境の ROCm 10.1 / 10.2 では、GPU への転送で止まりました。

設定を変えると、GPU 向けにエンジンを組み立て直すので、数秒待つことがあります。

### ほかの端末のブラウザから使う

「入力 / 出力」のモードを「ネットワーク」にすると、画面を開いているブラウザのマイクとスピーカーで変換します。
ほかの端末から開くには、次のように起動して `https://<この PC の IP アドレス>:18888/` を開きます。

```
vcclient-server --listen 0.0.0.0 --allow-lan --https
```

ブラウザがマイクを使うには HTTPS が必要です。証明書は自己署名なので、ブラウザの警告が出ます。
信頼できないネットワークで使うときは、`--token` で合い言葉を付けてください。

## データの置き場

| OS | 場所 |
|---|---|
| Windows | `%APPDATA%\vcclient` |
| macOS | `~/Library/Application Support/vcclient` |
| Linux | `~/.local/share/vcclient` |

モデル、設定、共用モデル、GPU 向けのキャッシュ、ログが入ります。`--data-dir` で場所を変えられます。
使用量の確認と初期化は、「詳細メニュー」→「データ管理」から行えます。

## API

画面が行う操作は、すべて REST の API でも行えます。音声は WebSocket で送受信できます。

- REST / WebSocket の仕様: [apps/vcclient-server/docs/api.md](src/apps/vcclient-server/docs/api.md)
- 変換エンジンを直接使う C API (コア API): [engines/rvc/docs/core_api.md](src/engines/rvc/docs/core_api.md)
- サーバのオプション: `vcclient-server --help`、[apps/vcclient-server/README.md](src/apps/vcclient-server/README.md)

## 構成

| フォルダ | 内容 |
|---|---|
| `src/engines/rvc` | 推論エンジン (C++)。CPU (AVX2 / NEON)、DirectML、TensorRT、ROCm、Metal |
| `src/crates/rvcn` | エンジンの Rust ラッパー |
| `src/apps/server-core` | モデル管理、設定、音声の経路、変換スレッド |
| `src/apps/vcclient-server` | REST + WebSocket のサーバ |
| `src/apps/gui` | 画面 (TypeScript + React) と、ウィンドウ (Tauri) |

ビルドの手順は、各フォルダの README にあります。

## ビルド

配布物は `tools/package/` のスクリプトで作ります。出力先は `dist-package/` です。

| OS | スクリプト | 作る場所 |
|---|---|---|
| Linux (x86-64) | `tools/package/package_linux.sh` | Linux |
| Windows (x64) | `tools/package/package_windows.sh` | Linux (llvm-mingw でクロスビルド) |
| macOS (Apple シリコン) | `tools/package/package_macos.sh` | Mac |

必要な道具は、各スクリプトの先頭に書いてあります。

GitHub Actions (`.github/workflows/build.yml`) でも、同じスクリプトで 3 つを作れます。`v` で始まるタグを push すると、3 つを作って
下書きのリリースに載せます。手動でも起動できます。そのときは作るだけで、リリースのタグを入れたときだけ下書きのリリースに載せます。

### Linux の TensorRT 用プラグイン

Linux で TensorRT を使うには、プラグイン `librvcn_trt.so` が `vcclient-server` と同じフォルダに必要です。ビルドに NVIDIA の SDK が
要るので、GitHub Actions では作っていません。次の手順で作ります。

1. 次のものを用意します。
   - clang++ 18
   - TensorRT for RTX 1.7.1 の SDK (CUDA 12.9 用)。NVIDIA の開発者向けサイトから、ライセンスに同意して取得します。
   - CUDA 12.9 のランタイムのアーカイブ (`cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz`)。NVIDIA が公開している
     再配布用のアーカイブです。
2. ビルドします。

   ```sh
   TENSORRT_RTX_ROOT=<TensorRT-RTX-1.7.1.116 を展開した場所> \
   CUDA_PATH=<cuda_cudart のアーカイブを展開した場所> \
   RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<出力先> \
     src/engines/rvc/tools/build_trt.sh librvcn_trt
   ```

3. `<出力先>/librvcn_trt.so` を、配布物を展開したフォルダ (`vcclient-server` の隣) に置きます。

`tools/package/package_linux.sh` に同じ `TENSORRT_RTX_ROOT` と `CUDA_PATH` を付けて動かすと、プラグインを含んだ配布物ができます
(`VCCLIENT_SKIP_TRT=1` を付けると、プラグインなしになります)。

プラグインを置いたあと、実行時に要る NVIDIA のライブラリは、[GPU を使う](#gpu-を使う) のとおりに画面から取得します。

## ライセンス

このソフトウェアは MIT ライセンスです ([LICENSE](LICENSE))。組み込んでいるソフトウェアのライセンスは、
画面の「詳細メニュー」→「ライセンス情報」と、配布物の `THIRD-PARTY-LICENSES.txt` にあります。

ボイスモデルには、それぞれの作者が定めた利用規約があります。モデルを使うとき、変換した音声を公開するときは、
その規約に従ってください。他人の声を、本人の同意なしに、なりすましや誤解を招く目的で使わないでください。

## 支援

開発を支援していただける場合は、[Buy Me a Coffee](https://www.buymeacoffee.com/wokad) からお願いします。

## Star History

<a href="https://www.star-history.com/?repos=w-okada%2Fvoice-changer&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=w-okada/voice-changer&type=date&legend=top-left" />
 </picture>
</a>
