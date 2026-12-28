# rvcn (Rust ラッパー)

`src/engines/rvc` の**コア API** (`rvcn.h` の `rvcn_stream_*`、ABI 7) の薄い安全なラッパー。CPU / TensorRT / DirectML / Metal を
同じ型で扱う。

用語: **コア API** = 変換エンジンの層 (C の `rvcn_stream_*` と、それと同じ形のこの crate。範囲は変換だけ)。
**server-core** (`src/apps/server-core`) = サーバの中核 (モデル管理・設定・経路・変換スレッド) で、コア API の上のアプリ層。
仕様は [`src/engines/rvc/docs/core_api.md`](../../engines/rvc/docs/core_api.md)。この crate の型と関数は C と 1 対 1 に対応する。

```rust
let mut engine = rvcn::Engine::new(&rvcn::Config {
    backend: rvcn::Backend::Cpu,                 // Cpu / TensorRt / DirectMl / Metal
    synth: "model.pth".into(),
    hubert: "hubert_base.pt".into(),
    rmvpe: Some("rmvpe.pt".into()),              // F0 なしのモデルなら None でよい
    in_sample_rate: Some(48000),                 // 入力のレート (None: 16000 = 変換なし)。8000〜192000
    out_sample_rate: Some(48000),                // 出力のレート (None: モデルのレート = 変換なし)
    chunk_sec: 0.08, context_sec: 0.4,           // 秒 (0.01 の倍数でなければ Err)
    crossfade_sec: 0.05, sola_sec: 0.01,
    pitch_shift: 3.0, speaker_id: 0,             // 半音 / 話者 ID
    index: Some("added.index".into()),           // 特徴 index (faiss IVF Flat、768 次元)。None: 使わない
    index_ratio: 0.75, protect: 0.33,            // 混合率 (0 で検索しない) / 無声部の保護 (0.5 = 無効)
    threads: 4, cpus: vec![0, 2, 4, 6],          // CPU バックエンド
    precision: rvcn::Precision::Default,         // Default / Fp32 / Fp16
    cache_dir: Some("cache".into()),             // GPU バックエンドの構築キャッシュ
    ..Default::default()
})?;
let info = engine.info();                        // model_sample_rate, in / out_sample_rate (実際の値), has_f0, chunk_in_samples,
                                                 // chunk_out_samples, latency_sec, resample_delay_in_sec / out_sec, ...
let out: &[f32] = engine.process(&input)?;       // input: 入力レートの任意の長さ。out: 変換できた分すべて (空のこともある)
let n = engine.process_into(&input, &mut buf)?;  // 呼び出し側のバッファへ。入りきらない分は次回に返る。戻り値: 書いた数
let n = engine.process_into(&[], &mut buf)?;     // 入力なし: 保持中の出力の取り出しだけ
engine.output_bound(input.len());                // いまこの長さを渡すと受け取れる出力サンプル数
engine.position();                               // input_samples, output_samples, chunks, input_end, buffered_input, pending_output
let tail = engine.flush()?;                      // 入力の終わり: 残りを無音で押し出す
engine.set_pitch_shift(3.0)?; engine.set_index(0.5, 0.5)?; engine.set_speaker_id(1)?;   // 即時 (次のチャンクから)
engine.set_noise(&rvcn::NoiseConfig { gate_db: Some(-60.0), ..Default::default() })?;    // ノイズ対策 (即時。既定はすべて無効)
engine.set_sample_rates(Some(44100), None)?;     // レートの変更 (モデルは作り直さない。状態は消える)
engine.reset()?;                                 // 過去の音声に依存する状態を消す
engine.times(); engine.index_ms(); engine.resample_ms();   // 直近のチャンクの時間 (ms)
rvcn::backends();                                // Vec<BackendStatus>: バックエンドごとに使えるか・使えない理由
rvcn::probe_model("model.pth".as_ref())?;        // sample_rate / has_f0 / n_speakers (重みは読まない)
rvcn::probe_index("added.index".as_ref())?;      // vectors / lists / nprobe / memory_bytes (ベクトルは読まない。使えないファイルは Err)
```

- **任意長の入力**: `process` は何サンプルでも受け取り、チャンク (`chunk_sec`) がたまるたびに変換する。複数チャンク分を一度に渡すと
  その呼び出しの中で全部変換する (時間はチャンク数に比例)。出力は分け方によらない (CPU ではビット一致)。リアルタイムでは
  `info().chunk_in_samples` ずつ渡すのが最短遅延で、その使い方では `process` は確保をしない。
- **周波数変換はエンジンの中**。同じレートなら素通し (ビット一致)。遅延は `Info::resample_delay_*_sec` と `latency_sec` に出る。
- `Engine` は `Send` だが `Sync` ではない。処理は `&mut self` なので、同時呼び出しは型で防がれる。
- エラーは `rvcn::Error::{Argument, Load, Runtime, Unsupported}` (C API のコード + メッセージ)。GPU バックエンドでの話者変更は
  `Unsupported` (話者はコンパイル済みグラフの定数。`Info::speaker_needs_rebuild` が true のときは作り直す)。
- index (`Config::index`) は自前のリーダと検索 (faiss には依存しない)。`index_ratio` が 0 の間は検索を省き、出力は index なしと同じ。
  GPU バックエンドでは index を渡すと「HuBERT と synth を別グラフにして間を CPU で検索」の構成になるので、検索を使わない間は
  `index: None` で作るのが最速 (`Info::index_loaded` / `index_bytes` / `index_load_ms` で読み込み結果が分かる)。
- `rvcn::sys` に C API の生の宣言がある。コア API ではない低レベル API (窓単位の `rvcn_create` など) も
  ここ経由で呼べる。

## ビルド

| 環境変数 / feature | 意味 |
|---|---|
| (既定) | `build.rs` が cc crate でエンジンの C API (`src/rvcn_c.cpp`, `src/rvcn_stream.cpp`) をその場でビルドして静的リンクする。コンパイラは `CXX`、無ければ clang++-18 / clang++、それも無ければ cc crate の既定 |
| `RVCN_LIB_DIR` | ビルド済みの `librvcn.a` がある場所 (CMake の結果など)。指定すればそれをリンクする |
| `RVCN_ENGINE_DIR` | `src/engines/rvc` の場所 (既定: `../../engines/rvc`) |
| feature `metal` (macOS) | Metal バックエンド (`src/rvcn_metal_backend.mm`) を組み込む |
| feature `directml` (Windows) | DirectML バックエンド (`src/rvcn_directml_backend.cpp`) を組み込む |

TensorRT は feature ではなく、実行時に `librvcn_trt.so` (`src/engines/rvc/tools/build_trt.sh librvcn_trt`) を探して読み込む:
`$RVCN_BACKEND_DIR` → 実行ファイル / ライブラリと同じ場所 → 通常のライブラリ検索。見つからなければ `backends()` が理由を返す。

対応する環境:

- Linux x86-64: CPU + TensorRT。
- macOS (Apple シリコン): CPU + Metal (`--features metal`)。
- Windows x86-64: CPU + DirectML (`--features directml`)。Linux から x86_64-pc-windows-gnu + llvm-mingw でクロスビルドする。
  要る環境変数は `src/apps/vcclient-server/tools/build_windows.sh` にある (`RVCN_TESTS=1` でこの crate のテストもビルドする)。
  MSVC ターゲットでのビルドは未確認。

## テスト

```bash
RVCN_TEST_ASSETS=/path/to/test-assets cargo test --release
```

`RVCN_TEST_ASSETS` が指すフォルダの下に次のファイルを置く。環境変数が無い、または `hubert_base.pt` が無いときは、
エンジンを動かすテストはスキップする。

- `models/rvc/test_voice_v2_*.pth` (`32k` / `40k` / `48k` と、F0 なしの `*_nof0`)
- `downloads/hf/hubert_base.pt`、`downloads/hf/rmvpe.pt`、`downloads/hf/astraf0.pt` (任意。無ければ AstraF0 のテストはスキップ)
- `index/test_10k.index` (任意。faiss IVF Flat、768 次元。無ければ index のテストはスキップ)

GPU バックエンドをコア API 経由で確かめるテスト (`gpu_backend_through_the_core_api` など) は、環境変数で指定したときだけ動く:
`RVCN_TEST_BACKEND=tensorrt|metal|directml` (TensorRT は `RVCN_BACKEND_DIR` と、任意で `RVCN_TEST_CACHE` も)。

