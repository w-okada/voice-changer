# rvc-native: RVC v2 の推論エンジン

RVC v2 の声質変換を、PyTorch や ONNX Runtime を使わずに実行する C++20 のエンジン。モデルのファイル (`.pth` / `.pt`) を
直接読み、C の API (`include/rvcn/rvcn.h`) で音声を受け取って変換後の音声を返す。リアルタイムの変換が主な用途。

```
入力 (任意のレート、モノラル float32)
  → 16 kHz へ周波数変換 → チャンクにためる → 推論窓
  → HuBERT → (index 検索 + protect) → RMVPE (F0 ありのモデル) → synth
  → SOLA + クロスフェード → 出力のレートへ周波数変換
出力 (任意のレート、モノラル float32)
```

- 計算の定義は RVC の公式実装 (RVC-Project/Retrieval-based-Voice-Conversion-WebUI) のリアルタイム推論と同じ。
  コードは移植ではなく、この定義に合わせて書き起こしたもの。
- 音声デバイス、ネットワーク、モデルの一覧の管理は含まない (アプリの側の仕事)。

## 対応するモデル

| ファイル | 内容 |
|---|---|
| 声のモデル (`.pth`) | RVC **v2**。F0 あり / F0 なし、32 / 40 / 48 kHz (種類はファイルから読む)。v1 は読み込み時にエラーにする。デコーダは公式の NSF-HiFiGAN のほか、Applio の RefineGAN (`.pth` の `vocoder` が `RefineGAN`。24 / 32 kHz、F0 あり) を読む (全バックエンド。GPU バックエンドでは、生成器の中で足す雑音を CPU で作って入力として渡す) |
| HuBERT base の重み | 12 層目の 768 次元の出力を使う。fairseq 形式 (`hubert_base.pt` = ContentVec) と、transformers 形式 (`pytorch_model.bin`) を読む。ネットワークは HuBERT base で固定なので、同じ形で重みだけが違うもの (各言語の HuBERT base、SPIN) も使える。声のモデルが学習に使ったものを渡すこと (`rvcn_probe_model` が種類を返す) |
| 因果的 HuBERT の重み (任意) | 軽量化モード 2 でだけ使う。ContentVec を、過去の音だけを見る形に蒸留したもの (蒸留に使った音声は英語と日本語)。`tools/make_causal_hubert.py` が書く形式 (PyTorch の state dict、fp16) を読む。ContentVec で学習された声のモデル用 |
| `astraf0.pt` / `rmvpe.pt` | F0 の推定。AstraF0 と RMVPE のどちらかを渡す (同じ `rmvpe_path`。どちらかはファイルの中身で見分ける)。F0 ありのモデルでだけ必要 |
| 特徴 index (`.index`、任意) | faiss の IVF Flat 形式、768 次元 (RVC の学習が書く `added_*.index`)。faiss を使わずに読む。ほかの形式はエラーにする |

モデルのファイルは同梱しない。

## フォルダの構成

| 場所 | 内容 |
|---|---|
| `include/rvcn/rvcn.h` | **公開 API** (C)。前半が窓単位の低レベル API、後半がコア API (`rvcn_stream_*`) |
| `include/rvcn/*.hpp` | エンジン本体 (ヘッダ主体)。`pth.hpp` チェックポイントの読み込み、`hubert.hpp` / `causal_hubert.hpp` (軽量化モード 2 の因果的 HuBERT) / `rmvpe.hpp` / `model.hpp` 各段、`index.hpp` index 検索、`pipeline.hpp` CPU のパイプライン、`resample.hpp` 周波数変換、`core.hpp` / `nn.hpp` / `conv.hpp` / `simd.hpp` 共通の部品、`file_id.hpp` モデルファイルの指紋 |
| `include/rvcn/backend_iface.h` | C API とバックエンドの間の内部インタフェース (公開 API ではない) |
| `include/rvcn/dml/` | GPU バックエンド共通のグラフ記述 (`ir.hpp`)、各段をグラフとして組む部分 (`hubert_dml.hpp` など)、グラフを CPU で評価する参照実装 (`ref_exec.hpp`)、DirectML での実行 (`dml_backend.hpp`、`dml_single.hpp`) |
| `include/rvcn/trt/`、`include/rvcn/metal/` | 同じグラフを TensorRT / Metal (MPSGraph) で実行する部分 |
| `src/` | C API の実装。`rvcn_c.cpp` (低レベル API)、`rvcn_stream.cpp` (コア API と CPU バックエンド)、`rvcn_trt_plugin.cpp` (TensorRT)、`rvcn_directml_backend.cpp` (DirectML)、`rvcn_metal_backend.mm` (Metal)、`rvcn.map` (共有ライブラリが公開するシンボル) |
| `tools/` | ビルド用のスクリプトと確認ツール (下の「確認ツール」) |
| `docs/core_api.md` | コア API の仕様 |
| `third_party/DirectX-Headers/` | `DirectML.h` (DirectML バックエンドのビルドに使う) |

## 公開 API

アプリから使うのは**コア API** (`rvcn_stream_*`、`rvcn_backend_*`、`rvcn_probe_*`)。どのバックエンドでも同じ呼び出しで、
周波数変換・チャンクへの分割・SOLA・クロスフェードを中に含む。仕様は [`docs/core_api.md`](docs/core_api.md)
(設定項目、`process` の意味論、遅延、スレッド規則、エラー、ABI の互換方針、最小の例)。

- ABI の番号は `RVCN_ABI_VERSION` (現在 7)。
- Rust からは `src/crates/rvcn` (`rvcn::Engine`) が同じ形で包んでいる。
- **軽量化モード** (`rvcn_stream_config.lite_mode`。既定は `RVCN_LITE_MODE_ORIGINAL`): モード 1 (`RVCN_LITE_MODE_1`) は、つなぎのために
  保留する末尾 (`crossfade_sec + sola_sec`) のうち 10 ms だけをクロスフェードに使い、`crossfade_sec` の残りを右側の文脈としてだけ使う。
  このとき `crossfade_sec` は保留する長さを意味し、遅延は変わらない。CPU バックエンドは、使わない音のためだけの計算
  (HiFi-GAN デコーダの一部) を省く。RefineGAN のモデルと GPU バックエンドは計算を省かない。
  モード 2 (`RVCN_LITE_MODE_2`) は、モード 1 に加えて、HuBERT を因果的 HuBERT
  (`rvcn_stream_config.causal_hubert_path`) に置き換える。特徴が過去の音だけで決まるので、チャンクごとに新しく届いた分の
  フレームだけを計算し、残りは前に計算したものを使う。特徴は通常の HuBERT と同じものにはならない (英語と日本語の音声で蒸留した近似)。
  ContentVec で学習された声のモデル用。CPU バックエンドだけで、GPU バックエンド (TensorRT / DirectML / Metal) はモード 1 で
  動く。詳細は `docs/core_api.md` の 4 節。
- 低レベル API (`rvcn_create` / `rvcn_process_window` など) は CPU だけの窓単位の入口で、SOLA もクロスフェードもかけない
  モデルの出力をそのまま返す。

## バックエンド

`rvcn_stream_config.backend` で選ぶ。この環境で使えるかどうかは `rvcn_backend_status` (理由つき) で分かる。

| | cpu | tensorrt | directml | metal |
|---|---|---|---|---|
| 動く環境 | x86-64 (AVX2 + FMA + F16C)、AArch64 (NEON) | Linux + NVIDIA の GPU | Windows | macOS |
| 入る場所 | 常に本体 (`librvcn`) | 別の共有ライブラリ `librvcn_trt.so`。本体が実行時に読み込む | 本体に組み込む (`RVCN_WITH_DIRECTML`) | 本体に組み込む (`RVCN_WITH_METAL`) |
| 実行時に要るもの | なし | TensorRT-RTX と CUDA のランタイムライブラリ | Windows 付属の `DirectML.dll` (実行時に読み込む) | Metal / MetalPerformanceShadersGraph |
| 形 | HuBERT → RMVPE → synth を `threads` 本のスレッドで実行 | 4 グラフ (HuBERT / RMVPE / F0 の後処理 / synth。F0 なしは 2) を GPU 上でつなぐ | 全体を 1 グラフ (index ありは 3 グラフ。F0 なしのモデルでは 2 グラフ) | F0 あり: HuBERT と synth を GPU、RMVPE を CPU。F0 なし: 全体を 1 グラフ |
| 話者 (`speaker_id`) の変更 | 動作中にできる | ストリームの作り直し | 作り直し | 作り直し |
| `cache_dir` | 使わない | コンパイル済みのプランを置く | — | — |

- GPU バックエンドは、エンジンの計算を共通のグラフ記述 (`include/rvcn/dml/ir.hpp`) に組み、それを各 GPU の API の
  演算に 1 つずつ置き換えて実行する (ONNX は経由しない)。
- TensorRT バックエンドを別ライブラリにしてあるのは、TensorRT / CUDA の無い機械でも本体が CPU バックエンドで動くようにするため。
  `librvcn_trt.so` を探す順は、環境変数 `RVCN_BACKEND_DIR` → 本体を含むモジュール (静的リンクなら実行ファイル、
  そうでなければ `librvcn.so`) と同じフォルダ → 動的ローダの通常の探索。
- 表の RMVPE は、AstraF0 を渡したときは無くなる。AstraF0 は軽いので、どのバックエンドでも CPU で計算し (`include/rvcn/astraf0.hpp`)、
  結果の F0 を GPU の「F0 の後処理」へ渡す (TensorRT は 3 グラフになる)。
- TensorRT は、生きているストリームと条件が同じなら、コンパイル済みの HuBERT / RMVPE を次のストリームでも使う
  (声のモデルの切り替えが速くなる。条件と使い方は `docs/core_api.md` の 4 節)。
- DirectML は、HuBERT / RMVPE のグラフの部品を主記憶に持ち続けて、次のストリームの作成でファイルの読み直しを省く。

### 精度の選び方 (`precision`)

| | DEFAULT | FP32 | FP16 |
|---|---|---|---|
| cpu | 演算 fp32、HuBERT と RMVPE の重みを fp16 で保持 | 重みも fp32 | 全段の重みを fp16 で保持 (演算は fp32) |
| tensorrt | 全段 fp32 | 全段 fp32 | Flow + 生成器、F0 ありのモデルは RMVPE の畳み込み部も fp16 (HuBERT と TextEncoder は fp32) |
| directml | fp32 | fp32 | 選べない (fp32 で動く) |
| metal | fp32 | fp32 | F0 あり: HuBERT + synth (RMVPE は CPU で fp32)。F0 なし: Flow + 生成器 |

- 既定は DEFAULT。FP16 は速く小さいが、正確さは落ちる。TensorRT の FP16 は、RMVPE が fp16 になるので F0 の有声 / 無声の
  判定がまれに変わる。
- F0 なしのモデルは入力側の誤差を広げやすいので、HuBERT と TextEncoder は FP16 でも fp32 のままにしている。
- DirectML は全体を 1 つの精度でコンパイルする形で、全体を fp16 にすると正確さが足りないので fp32 だけ。
- 実際に何が fp16 になったかは `rvcn_stream_info.description` に出る。

## ビルド

C++20。x86-64 と AArch64 だけに対応する。既定の命令セットは x86-64 が AVX2 + FMA + F16C、Apple シリコンが
`-mcpu=apple-m1`、そのほかの AArch64 が `-march=armv8-a` (`-march=native` は使わない)。浮動小数の縮約は切ってある
(`-ffp-contract=off`)。コンパイラは clang を想定している。

### CMake (Linux / macOS、CPU バックエンドと確認ツール)

```sh
cmake -S src/engines/rvc -B build -DCMAKE_CXX_COMPILER=clang++-18
cmake --build build -j
```

- できるもの: `librvcn.a`、`librvcn.so` (macOS は `librvcn.dylib`。公開するシンボルは `rvcn_*` だけ)、確認ツール
  (`rvcn_stream_tool`、`rvcn_capi_test`、`rvcn_pth`、`rvcn_index`、`rvcn_resample`、`rvcn_voicing`、`rvcn_tail_check`、`rvcn_graph_check`、`rvcn_graph_check2`)。
- `-DRVCN_ARCH_FLAGS="-march=native"` のように命令セットを変えられる。
- Linux の `librvcn.so` は libstdc++ / libgcc を静的に含む。
- CMake でできる `librvcn` に入るのは CPU バックエンドだけ (TensorRT は下。DirectML / Metal は Rust の crate からビルドする)。

### ROCm バックエンド (Linux、AMD の GPU。実験的)

- `tools/build_rocm.sh` で `build-rocm/` に `librvcn_rocm.so`、演算ごとの確認 `rvcn_rocm_optest` ができる
  (CMake なら `-DRVCN_ROCM=ON`)。ROCm はビルドには要らない。実行時に HIP と hipRTC だけを読み込む。
- グラフをコンパイルしない。IR のグラフをカーネル呼び出しの列にして、チャンクごとに順に実行する (`include/rvcn/rocm/rocm_backend.hpp`)。
  カーネル (`include/rvcn/rocm/kernels.hpp`) は形を引数で受け取るので、コンパイルはプロセスごとに 1 回 (約 0.5 秒) で済む。
  畳み込みは、入力を窓ごとに並べてから行列積にする。
- fp16 は無い (fp32 で動く)。`RVCN_ROCM_PROFILE=1` で、演算の種類ごとの時間を最後に出す (1 つずつ待つので、合計は実際より長い)。
- 測定 (Radeon RX 7900 XTX、WSL2、80 ms チャンク、40k・F0 あり): 1 回 P50 11.2 ms (80 ms 間隔では 18.5 ms)、ストリームの作成 約 1.8 秒、
  HuBERT / RMVPE を使いまわすモデルの切り替え 約 0.4 秒。CPU バックエンドとの差は SNR 94 dB (SOLA なし)。

### TensorRT バックエンド (Linux)

要るもの: TensorRT-RTX 1.7.x (CUDA 12.9 向け) と CUDA 12.9 のランタイム (ヘッダとライブラリ)。どちらも展開して置くだけでよく、
システムへのインストールは要らない。

- **`tools/build_trt.sh`** (CMake を使わない): `build-trt/` に `librvcn_trt.so` と `rvcn_trt_optest` を作る。
  SDK の場所は `tools/trt_env.sh` が決める (リポジトリ直下の `sdk/trt-cu129/TensorRT-RTX-1.7.1.116` と `sdk/cuda-12.9`)。
  コンパイラは `clang++-18` (`CXX` で変更)。

  ```sh
  tools/build_trt.sh                       # librvcn_trt.so と rvcn_trt_optest
  tools/build_trt.sh librvcn_trt           # ライブラリだけ
  RVCN_TRT_INSTALL="<dir> ..." tools/build_trt.sh librvcn_trt     # できたライブラリを実行ファイルの隣へも複製する
  RVCN_TRT_RPATH=origin RVCN_TRT_BUILD_DIR=<dir> tools/build_trt.sh librvcn_trt     # 配布用
  ```

  通常のビルドは、`librvcn_trt.so` に自分のフォルダ (`$ORIGIN`) と SDK のフォルダを RUNPATH として書き込む。
  配布用 (`RVCN_TRT_RPATH=origin`) は `$ORIGIN` だけを書き込むので、TensorRT-RTX と CUDA のランタイムライブラリを
  `librvcn_trt.so` と同じフォルダに置いて配る。
- **CMake**: `-DRVCN_TENSORRT=ON -DTENSORRT_RTX_ROOT=<TensorRT-RTX のフォルダ> -DRVCN_CUDA_ROOT=<CUDA のフォルダ>` で
  同じ `librvcn_trt.so` と `rvcn_trt_optest` ができる (既定は off)。
- `tools/trt_env.sh` は `source` して使う。SDK の場所 (`TENSORRT_RTX_ROOT`、`CUDA_PATH`) と `LD_LIBRARY_PATH` を設定し、
  `CUDA_VISIBLE_DEVICES` が未設定なら 0 にする。
- 本体は TensorRT バックエンドを読み込む前に `NVIDIA_TF32_OVERRIDE=0` を設定する (TF32 を使わない)。

### Rust から (`src/crates/rvcn`)

`src/crates/rvcn` の `build.rs` が、cc crate でこのエンジンの C API (`src/rvcn_c.cpp`、`src/rvcn_stream.cpp` と
ヘッダ) をその場でビルドして静的にリンクする。CMake は要らない。

| 指定 | 意味 |
|---|---|
| feature `directml` | DirectML バックエンドを組み込む (Windows のみ)。`d3d12` / `dxgi` / `dxguid` / `winmm` をリンクする |
| feature `metal` | Metal バックエンドを組み込む (macOS のみ)。Metal / MetalPerformanceShaders / MetalPerformanceShadersGraph / Foundation をリンクする |
| 環境変数 `RVCN_LIB_DIR` | ビルド済みの `librvcn.a` があるフォルダ。指定するとその場でのビルドをせず、それをリンクする |
| 環境変数 `RVCN_ENGINE_DIR` | このフォルダの場所 (既定: crate から見た `../../engines/rvc`) |
| 環境変数 `CXX` | C++ コンパイラ。未指定で、クロスビルドでなければ `clang++-18`、`clang++` の順に探し、無ければ cc crate の既定 |

- TensorRT は実行時に読み込む別ライブラリなので、feature は無い (`librvcn_trt.so` を上の手順で作って置く)。
- 命令セットの既定は CMake と同じ。

### Windows

Windows 向けは Rust の crate からビルドする (`--features directml`)。コンパイラは clang (llvm-mingw) を想定していて、
Linux から `x86_64-pc-windows-gnu` へのクロスビルドでは cc crate の規則 (`CXX_x86_64_pc_windows_gnu` など) でコンパイラを渡す。
`DirectML.h` は `third_party/DirectX-Headers` のものを使い、`DirectML.dll` はリンクせず実行時に読み込む。
サーバのクロスビルドの手順は `src/apps/vcclient-server/tools/build_windows.sh`。

### macOS

CPU バックエンドだけなら CMake でビルドできる。Metal バックエンドは Rust の crate からビルドする (`--features metal`。
`src/rvcn_metal_backend.mm` を Objective-C++ (ARC) としてコンパイルする)。

## 確認ツール (`tools/`)

モデルのファイルは各自で用意する。引数の詳細は各ソースの先頭にある。

| ツール | 内容 | 使い方 |
|---|---|---|
| `rvcn_stream_tool` | コア API を C API だけで動かす (全バックエンド)。入力の分け方、入出力のレート、index、ノイズ対策、`flush`、処理時間、別の出力との SNR | `rvcn_stream_tool --backends`<br>`rvcn_stream_tool --backend cpu --synth X.pth --hubert hubert_base.pt --rmvpe rmvpe.pt --wav in.wav --out out.f32` |
| `rvcn_capi_test` | 純粋な C から静的ライブラリを呼ぶ確認 (低レベル API、エラーの返り方) | `rvcn_capi_test synth.pth hubert_base.pt [rmvpe.pt]` |
| `rvcn_pth` | チェックポイントの中身 (設定、テンソルの一覧と要約値) を表示する | `rvcn_pth X.pth [--tensors] [--opaque]` |
| `rvcn_astraf0` | AstraF0 だけを動かして F0 を書き出す (公式実装との照合用)。時間も出す | `rvcn_astraf0 astraf0.pt in.f32 f0.f32 [threads]` |
| `rvcn_voicing` | protect が無声フレームだけに効くことを確かめる。モデル不要 | `rvcn_voicing /tmp/tiny.index` |
| `rvcn_index` | index ファイルの読み込みと検索の確認、検索の時間 | `rvcn_index --index X.index`<br>`rvcn_index --index X.index --queries q.f32 --out DIR` |
| `rvcn_resample` | 周波数変換だけを動かす (特性、呼び出しの分け方によらないこと、速さ、ファイルの変換) | `rvcn_resample --from 48000 --to 16000 [--in in.f32 --out out.f32]` |
| `rvcn_tail_check` | 軽量化モード 1 の計算の削減 (CPU の synth が末尾の計算を省く `skip_tail`) を、全部計算した場合と比べる (HiFi-GAN ではビット一致)。synth の時間も出す | `rvcn_tail_check --synth X.pth --hubert hubert_base.pt --rmvpe rmvpe.pt --wav in.wav [--skip-tail 4]` |
| `rvcn_causal_check` | 軽量化モード 2 の因果的 HuBERT の逐次計算を、一度に計算した場合と比べる (丸めの範囲で一致。`reset` の後のやり直しはビット一致)。ブロックごとの時間も出す | `rvcn_causal_check --causal contentvec_causal.pt --wav in.wav [--block 1280] [--out feats.f32]` |
| `make_causal_hubert.py` | 因果的 HuBERT の重みを、エンジンが読む形式に書き出す (PyTorch が要る。CMake のターゲットではない) | `python tools/make_causal_hubert.py --base pytorch_model.bin --causal causal.pt --out contentvec_causal.pt` |
| `rvcn_sola` | チャンクのつなぎ目を合成音で確かめる (息の音量が下がらないこと、有声部の波形がそろうこと)。モデル不要 | `rvcn_sola --check` |
| `rvcn_graph_check` | GPU バックエンド用に組んだ synth のグラフを、CPU の参照実装で評価して CPU エンジンと比べる (GPU は要らない) | `rvcn_graph_check --model X.pth` |
| `rvcn_graph_check2` | 同じく HuBERT / RMVPE のグラフとパイプライン全体 (遅い) | `rvcn_graph_check2 --synth X.pth --hubert hubert_base.pt --rmvpe rmvpe.pt --wav in.wav` |
| `rvcn_trt_optest` | TensorRT バックエンドの演算ごとの確認 (小さなグラフを CPU の参照実装と比べる)。`tools/build_trt.sh` でビルドする | `source tools/trt_env.sh; build-trt/rvcn_trt_optest [--fp16]` |
| `rvcn_metal_optest.mm` | Metal バックエンドの演算ごとの確認。CMake のターゲットは無い (macOS で Objective-C++ (ARC) としてコンパイルする) | `rvcn_metal_optest [--fp16]` |

ツールが共有するソース: `audio_in.hpp` (PCM16 モノラルの WAV と生の float32 の読み込み)、`op_cases.hpp` (演算ごとの確認に使う
グラフ)、`alloc_counter.cpp` (ヒープ確保の回数を数える。glibc のみ)。

- 入力の `--wav` は PCM16 モノラルの WAV か、生の float32 (`.f32`)。出力は生の float32。
- `rvcn_stream_tool` は静的ライブラリだけをリンクするので、TensorRT を使うときは `librvcn_trt.so` を実行ファイルの隣に置くか、
  `RVCN_BACKEND_DIR` で場所を渡す。
- Rust の側のテストは `src/crates/rvcn` の `cargo test --release` (モデルの場所を `RVCN_TEST_ASSETS` で渡す。
  `docs/core_api.md` の 15 節)。

## 依存とライセンス上の注意

- **CPU バックエンド (本体)**: 外部のライブラリに依存しない (C++ の標準ライブラリとスレッド、Linux では `dl`)。
  faiss、PyTorch、ONNX Runtime は使わない。
- **RVC の公式実装との関係**: HuBERT、RMVPE、synth、index 検索、パイプラインは、RVC の公式実装 (MIT) の推論の定義に合わせて
  書き起こしたもので、そのコードは含まない。AstraF0 も同じく、公式実装 (KdaiP/AstraF0、MIT) の定義に合わせて書き起こした。
- **`third_party/DirectX-Headers`**: microsoft/DirectX-Headers の `DirectML.h` を変更せずに置いてある (MIT。
  `third_party/DirectX-Headers/LICENSE`、出どころとハッシュは同じフォルダの `README.txt`)。DirectML バックエンドのビルドにだけ使う。
  配布物にこのヘッダ由来のコードを含める場合は、MIT の表示を添える。
- **DirectML**: `DirectML.dll` は Windows に付属のものを実行時に読み込む。同梱しない。
- **TensorRT-RTX / CUDA**: NVIDIA の SDK。このリポジトリには含まない。`librvcn_trt.so` と一緒にランタイムライブラリを
  配る場合は、それぞれの SDK のライセンスの再配布条件に従う。
- **モデルのファイル** (`hubert_base.pt`、`astraf0.pt`、`rmvpe.pt`、因果的 HuBERT の重み、声のモデル): 同梱しない。それぞれの配布元の条件に従う。
