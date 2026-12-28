# コア API 仕様 (rvc-native、ABI 7)

## 1. 用語

| 言葉 | 指すもの |
|---|---|
| **コア API** | **変換エンジンの層**。C のストリーミング API (`rvcn_stream_*` と、付随する `rvcn_backend_*` / `rvcn_probe_*`。`include/rvcn/rvcn.h`) と、その上の同じ形のバインディング (Rust: `src/crates/rvcn` の `rvcn::Engine`。Python / TypeScript は将来)。範囲は**変換だけ**。 |
| **server-core** | サーバの中核 (`src/apps/server-core`、Rust)。モデルの一覧管理・設定の保存・音声の経路 (デバイス / ストリームポート)・変換スレッド。REST / WebSocket を除いた部分。**コア API ではなく、その上のアプリ層**で、変換はすべてコア API を通す。 |
| サーバ | `src/apps/vcclient-server`。server-core に REST / WebSocket を付けたもの。REST はコア API ではない (アプリ層)。 |
| 低レベル API | `rvcn_create` / `rvcn_process_window` / `rvcn_process_block` など窓単位の C API。**コア API ではない** (CPU のみ、生の窓末尾を返す)。14 節。 |

コア API に**含まれない**もの: 音声デバイス、ネットワーク、モデルの一覧やファイルの管理、設定の保存、ファイル 1 本をまとめて変換する機能。

## 2. 層

```
 GUI / 外部クライアント
        │  REST + WebSocket                      (アプリ層。コア API ではない)
 src/apps/vcclient-server ──────────────────────┐
        │  Rust の関数呼び出し                 │
 src/apps/server-core  モデル管理・設定・経路・変換スレッド   (アプリ層。コア API ではない)
        │
 ═══════╪══════════════════════════════════ コア API ═══════════════
        │  rvcn::Engine (Rust)  /  将来: Python, TypeScript バインディング
        │  rvcn_stream_*  (C、include/rvcn/rvcn.h、ABI 7)
 src/engines/rvc  src/rvcn_stream.cpp
        │   周波数変換 (入力側) → チャンクにためる → 推論窓 → [バックエンド] → SOLA + クロスフェード
        │   → 周波数変換 (出力側) → 出力の待ち行列
        │  内部の関数表 (include/rvcn/backend_iface.h。公開 API ではない)
   cpu (本体) / tensorrt (librvcn_trt.so) / directml (Windows) / metal (macOS)
```

- バインディングも、サーバも、変換は必ずコア API を通す。バックエンドの違いはコア API の下に隠れる。
- 低レベル API は CPU バックエンドの中身 (`rvcn::Pipeline`) を直接たたく別の入口で、コア API とは独立。

## 3. 処理の流れと「チャンク」

```
入力 (in_sample_rate、モノラル float32、1 回に任意のサンプル数)
  → 周波数変換 in_sample_rate → 16 kHz            (同じレートなら素通し)
  → チャンク (chunk_sec) がたまるまで保持
  → (ノイズ対策: ハイパス / ローパス → 音量の測定 → ノイズゲートの判定。4 節。既定は無効)
  → 推論窓 = context_sec + chunk_sec + crossfade_sec + sola_sec を作ってモデルを実行
       HuBERT → (index 検索 + protect) → AstraF0 か RMVPE (F0 ありのモデル) → synth
  → SOLA (つなぎ位置の探索) + クロスフェード       → モデルのレートで chunk_sec 分
  → (ノイズ対策: 音量調整)
  → 周波数変換 モデルのレート → out_sample_rate   (同じレートなら素通し)
  → 出力の待ち行列
出力 (out_sample_rate、モノラル float32、できている分だけ)
```

- **チャンク** = 1 回の変換の単位。入力 `chunk_sec` 分を消費して、出力 `chunk_sec` 分を作る。
- チャンクの境界は **16 kHz 側 (入力の周波数変換の後) で数える**。入力レートが 16 kHz でなくても、チャンクは常に
  16 kHz で `chunk_sec × 16000` サンプル。
- 連続するチャンクの出力は継ぎ目なくつながる (SOLA + sin² クロスフェード。前のチャンクの末尾 `crossfade_sec` 分を持ち越す)。
  息や無声子音はチャンクごとに別の雑音から作られるので、そのまま重ねると真ん中で約 3 dB 下がる。つなぎ目の相関を見て、その分の
  音量を補う (相関 1 の有声部は変わらない。`include/rvcn/sola.hpp`、`rvcn_sola` で確かめられる)。
- `sola_sec` は出力の声の 1 周期より長くないと、波形をそろえられないことがある (100 Hz 以下の低い声では 0.02 を勧める)。
- モデルが作る音は窓の末尾 `chunk_sec + crossfade_sec + sola_sec` 分で、そのうち最後の `crossfade_sec + sola_sec` は出力せずに
  保留し、次のチャンクの先頭とつなぐ。保留した部分は、モデルが右側の文脈を見るための待ちにもなっている。
  保留した部分の使い方は `lite_mode` で選ぶ (4 節の「軽量化モード」)。

## 4. 設定項目 (`rvcn_stream_config` / `rvcn::Config`)

長さは**秒** (浮動小数)。**0.01 の倍数でなければエラー** (内部は 10 ms 単位の整数)。`rvcn_stream_config_init` が既定値を入れる。

| 項目 | 型 | 単位 | 既定 | 範囲 | 反映 | 意味 |
|---|---|---|---|---|---|---|
| `backend` | int | — | CPU | `RVCN_BACKEND_CPU / TENSORRT / DIRECTML / METAL` | 作り直し | 実行するバックエンド |
| `synth_path` | 文字列 | — | (必須) | RVC v2 の `.pth` | 作り直し | 声のモデル (F0 あり / なし、32 / 40 / 48 kHz。ファイルから読む)。Applio の RefineGAN のモデルは 24 / 32 kHz |
| `hubert_path` | 文字列 | — | (必須) | HuBERT base の重み (fairseq `hubert_base.pt`、または transformers `pytorch_model.bin`) | 作り直し | 声のモデルが学習に使ったもの (`rvcn_probe_model` の `embedder`) |
| `rmvpe_path` | 文字列 | — | NULL | `astraf0.pt` か `rmvpe.pt` | 作り直し | F0 の推定に使うモデル。どちらかはファイルの中身で見分ける。F0 ありのモデルでは必須。F0 なしなら NULL 可 |
| `cache_dir` | 文字列 | — | NULL | | 作り直し | GPU バックエンドのコンパイル結果の置き場 (NULL: キャッシュしない) |
| **`in_sample_rate`** | int | Hz | 0 (= 16000) | 0、8000〜192000 | **即時** (`set_sample_rates`。状態は消える) | `process` に渡す音声のレート |
| **`out_sample_rate`** | int | Hz | 0 (= モデルのレート) | 0、8000〜192000 | **即時** (同上) | `process` が返す音声のレート |
| **`chunk_sec`** | double | 秒 | 0.08 | 0.01〜2 | 作り直し | 1 回の変換の長さ |
| **`context_sec`** | double | 秒 | 0.4 | 0〜10 | 作り直し | チャンクの左に持つ文脈 (長いほど安定、重い) |
| `crossfade_sec` | double | 秒 | 0.05 | 0.01〜0.5、`chunk_sec` 以下 | 作り直し | チャンクのつなぎ目のクロスフェード長。`lite_mode` が 1 / 2 のときは、つなぎのために保留する長さ (クロスフェードそのものは 0.01) |
| `sola_sec` | double | 秒 | 0.01 | 0〜0.1 | 作り直し | つなぎ位置の探索幅 (0: 探索なし) |
| `lite_mode` | int | — | ORIGINAL | `RVCN_LITE_MODE_ORIGINAL / 1 / 2` | 作り直し | 軽量化モード (下の「軽量化モード」) |
| `causal_hubert_path` | 文字列 | — | NULL | 因果的 HuBERT の重み (`tools/make_causal_hubert.py` が書く形式) | 作り直し | `lite_mode` が 2 で、バックエンドが CPU のときに必須 (このとき `hubert_path` は読まない)。それ以外では使わない |
| **`pitch_shift`** | float | 半音 | 0 | −48〜48 | **即時** (`set_pitch_shift`) | 音高の移動。F0 なしのモデルでは効果なし |
| `speaker_id` | int | — | 0 | 0〜話者数−1 | CPU: **即時** (`set_speaker_id`) / GPU: 作り直し | 話者 ID (GPU ではグラフの定数。`info.speaker_needs_rebuild`) |
| `index_path` | 文字列 | — | NULL | faiss IVF Flat、768 次元 | 作り直し | 特徴 index (RVC の学習が書く `added_*.index`) |
| **`index_ratio`** | float | — | 0 | 0〜1 | **即時** (`set_index`) | 検索結果の混合率。0 は検索を一切しない |
| `protect` | float | — | 0.5 | 0〜0.5 | **即時** (`set_index`) | 無声フレームの保護 (0.5 = 無効)。index があり F0 ありのときだけ効く |
| `f0_mode` | int | — | ROLLING | `RVCN_F0_ROLLING / FULL` | 作り直し | F0 推定の範囲 (rolling: 新しい部分だけ) |
| `precision` | int | — | DEFAULT | `RVCN_PRECISION_DEFAULT / FP32 / FP16` | 作り直し | 精度 (バックエンドごとの意味は 12 節) |
| `device` | int | — | −1 | | 作り直し | GPU の番号 (−1: 既定) |
| `threads` | int | 本 | 4 | 1〜256 | 作り直し | CPU スレッド数 (CPU: 全段、Metal: AstraF0 / RMVPE、他: 無視) |
| `cpus` / `n_cpus` | int 配列 | — | なし | | 作り直し | スレッドごとの論理 CPU。`cpus[0]` は作成を呼んだスレッドに適用 |
| `spin_us` | int | µs | −1 (既定) | | 作り直し | ワーカーが仕事の後に空回りして待つ時間 |
| `seed` | u64 | — | 0 (既定) | | 作り直し | 雑音の種。CPU では同じ種 + 同じ入力 = 同じ出力 |

太字は、アプリが利用者に見せることの多い項目 (`pitch_shift` 半音、`index_ratio`、`chunk_sec`、`context_sec`、入出力のサンプルレート)。
長さの設定は秒だが、**処理時間の項目は ms** (`rvcn_times`、`index_ms`、`resample_ms`、`build_ms`)。

### 軽量化モード (`lite_mode`)

保留する末尾 (`crossfade_sec + sola_sec`) のうち、つなぎに使う音は先頭側だけで足りる。`lite_mode` は残りの扱いを選ぶ
(モード 2 は、それに加えて HuBERT の計算のしかたを変える)。
推論窓、保留する長さ、遅延 (`latency_sec`) はどのモードでも同じ。

| 値 | Rust | 動作 |
|---|---|---|
| `RVCN_LITE_MODE_ORIGINAL` (0、既定) | `LiteMode::Original` | 保留した部分をすべて音として使う。クロスフェードは `crossfade_sec` の長さ |
| `RVCN_LITE_MODE_1` (1) | `LiteMode::Lite1` | クロスフェードを 0.01 秒で行う。SOLA は設定どおり。`crossfade_sec` の残り (`crossfade_sec` − 0.01) は「余白」= モデルの右側の文脈としてだけ使い、音としては使わない |
| `RVCN_LITE_MODE_2` (2) | `LiteMode::Lite2` | モード 1 に加えて、HuBERT を因果的 HuBERT (`causal_hubert_path`) に置き換え、チャンクごとに新しい分のフレームだけを計算する。CPU バックエンドだけ (GPU バックエンドはモード 1 で動く) |

- 既定の設定 (`crossfade_sec` 0.05、`sola_sec` 0.01) のモード 1 は、クロスフェード 10 ms + SOLA 10 ms + 余白 40 ms。
  `crossfade_sec` が 0.01 なら余白が無く、ORIGINAL と同じ動作 (CPU ではビット一致)。
- 実際にかけるクロスフェードの長さは `info.join_crossfade_sec` に出る。
- **計算の削減 (CPU バックエンド、HiFi-GAN デコーダ)**: 余白の音は要らないので、デコーダの各層を「必要な出力 + その層より後ろの
  右側の受容野」までしか計算しない (`SynthOptions::skip_tail`)。使う部分 (`chunk_sec` + 0.01 + `sola_sec`) の音は、省かずに全部計算した
  場合と**ビット一致**する (雑音の並びと消費の順も同じ。`rvcn_tail_check` で確かめられる)。HuBERT、RMVPE、TextEncoder、Flow は
  余白の分も計算する (右側の文脈として必要)。
- **RefineGAN のモデル、GPU バックエンド (TensorRT / DirectML / Metal)**: つなぎ方は同じ (短いクロスフェード + 余白) だが、
  計算は減らない (末尾まで計算して、余白を使わずに捨てる)。
- **モード 2**: 通常の HuBERT は推論窓 (`context_sec` + `chunk_sec` + 保留する末尾) を毎回すべて計算し、
  窓の中の位置や窓の右端までの距離によって同じ時刻の特徴が変わる。因果的 HuBERT は、ContentVec と同じ形のネットワークを
  過去だけを見るように制約して (自己注意は自分より前の 150 フレーム = 3 秒まで、位置の畳み込みは過去側のタップだけ)、
  ContentVec の出力を教師に蒸留したもの。フレームの特徴はそれより後の音によらないので、一度計算したら変わらない。
  - 各チャンクでは、新しく届いた音で完成したフレームだけを計算し (`chunk_sec` 0.08 なら 4 フレーム)、窓の残りのフレームは
    前に計算した特徴をそのまま使う。持ち越すのは、畳み込みの特徴抽出部の入力の端数、位置の畳み込みの過去の入力、
    各層の過去 150 フレーム分のキーとバリュー。結果は、同じ音をまとめて一度に計算した場合と丸めの範囲で一致する
    (`rvcn_causal_check`)。
  - フレーム (20 ms) はストリームの先頭から数えた位置に固定される。`chunk_sec` が 0.02 の倍数でないときも、同じ時刻の
    特徴はどのチャンクでも同じ。index の検索、F0、synth は、この特徴を受け取って今までどおり動く。
  - 特徴抽出部の最初の正規化 (チャネルごとに時間方向の平均と分散で割る) は、通常の HuBERT では窓全体の統計を使う。
    因果的 HuBERT では、そのフレームまでの直近およそ 4 秒の統計を使う。値がすべて 0 の区間は統計に入れない。また、分散が
    「直近の分散の最大値 (30 秒で半分に減衰) の半分」より小さくならないようにしている: 話していない間に小さな雑音を声の
    大きさまで持ち上げないため、また話し始めを過大に扱わないため。
  - `reset` / `set_sample_rates` は、持ち越した状態と統計も消す。`flush` で足す無音は、ほかの入力と同じく特徴の履歴に入る。
    作成 / `reset` の直後は、統計がたまるまでの 1〜2 秒、特徴の精度が下がることがある。
  - 特徴は ContentVec の近似で、同じものにはならない (蒸留に使った音声は英語と日本語)。通常の HuBERT のモードとは変換結果の
    音が変わる。**ContentVec で学習された声のモデル用** (ほかの特徴抽出モデルで学習されたモデルには使えない。エンジンは
    声のモデルの種類との整合を確かめないので、呼び出し側が `rvcn_probe_model` の `embedder` で判断する)。
  - 重みは同梱も自動取得もしない。無ければ `rvcn_stream_create` は `RVCN_ERR_ARG`。
  - **GPU バックエンド (TensorRT / DirectML / Metal) には因果的 HuBERT が無く、モード 1 で動く** (`causal_hubert_path` は
    読まない。`info.causal_hubert` は 0)。
- 番号は今後のモードのために空けてある (知らない値は `RVCN_ERR_ARG`)。

### ノイズ対策 (`rvcn_noise_config` / `rvcn::NoiseConfig`)

入力に混ざったノイズが声として変換されるのを抑える、独立した 3 つの処理。`rvcn_stream_set_noise` (`engine.set_noise`) で
設定し、どの項目も即時 (次のチャンクから)。**既定はすべて無効で、一度も設定しないストリームの出力は、この機能が無い場合と
ビット一致する。**

| 項目 (C) | Rust | 範囲 (`rvcn_noise_config_init` の値) | 内容 |
|---|---|---|---|
| `highpass`、`highpass_hz` | `highpass_hz: Option<f32>` | 20〜1000 Hz (100) | ハイパスフィルタ |
| `lowpass`、`lowpass_hz` | `lowpass_hz: Option<f32>` | 1000〜7600 Hz (7600) | ローパスフィルタ |
| `gate`、`gate_db` | `gate_db: Option<f32>` | −100〜0 dBFS (−60) | ノイズゲートのしきい値 |
| `level_match`、`level_match_rate` | `level_match_rate: Option<f32>` | 0〜1 (0) | 音量調整で、モデルが出した音量を残す割合 |

- **フィルタ**: 16 kHz に変換した後の入力に掛ける 4 次のバターワース。ほかのすべて (モデル、下の 2 つの音量の測定) より前なので、
  低い音のノイズ (空調、机の振動、電源のハム音) は、ゲートの判定にも音量調整にも数えられない。8 kHz より上は、フィルタが
  無くてもモデルに入らない (16 kHz に変換する時点で落ちる)。
- **ノイズゲート**: チャンクの音量 = そのチャンクの 10 ms ごとの RMS の最大 (dBFS)。これが `gate_db` 以上のチャンクと、その後
  約 0.2 秒 (チャンク単位に切り上げ。`crossfade_sec + sola_sec` より短くはしない) のチャンクは変換する。それ以外のチャンクは
  **モデルを実行せず**、無音を出す (そのチャンクの処理時間は、ほぼ 0 になる)。
  - 閉じている間も、入力は推論窓に入れ続ける。開いた最初のチャンクは、直前の実際の音を文脈に持つ。出力は入力より
    `latency_sec` 遅れているので、音量がしきい値を超えたチャンクの出力には、超える前の音が含まれる (語頭は欠けない)。
  - 無音とのつなぎは、クロスフェードの長さ (`join_crossfade_sec`) のフェードアウト / フェードイン。遅延は変わらない。
  - F0 の履歴 (rolling) は、開くときに消す (閉じる前の音のピッチが残っているため)。
  - 軽量化モード 2 (CPU): **閉じている間も因果的 HuBERT だけは動かし続ける** (特徴が過去の音声すべてに依存し、開くときに
    始め直すと語頭の特徴が崩れるため)。閉じているチャンクの処理時間は、HuBERT の分だけ残る。
  - 開いた最初のチャンクでは、スレッドが眠っているぶん処理時間が少し長くなることがある。
- **音量調整**: 変換したチャンクに、ゲイン = (入力の RMS ÷ 出力の RMS) ^ (1 − `level_match_rate`) を掛ける。公式 RVC の
  `rms_mix_rate` と同じ定義で、0 で入力の音量どおり、1 で変化なし。RMS は 10 ms ごとに測って時定数 40 ms でならし、
  ゲインは 10 ms の中で直線的に動かす。上限は +12 dB。入力はフィルタの後、出力は SOLA とクロスフェードの後の音で、
  同じ時間の区間どうしを比べる。小さい入力 (話していない間のノイズ) は、モデルが付ける音量ではなく、入力と同じ小ささで出る。
- 状態は `rvcn_stream_get_noise_state` (`engine.noise_state()`) で読む: `gate_closed` (直近のチャンクを変換しなかった)、
  `gated_chunks` (変換しなかったチャンクの数。`rvcn_times.calls` には数える)、`level_db` (直近のチャンクの音量。ゲートが
  無効でも測る)、`gain_db` (音量調整が直近のチャンクの終わりで掛けていたゲイン)。
- ゲートが閉じているチャンクの `rvcn_times` は、`f0_ms` と `synth_ms` が 0、`hubert_ms` は軽量化モード 2 のときだけ 0 でない。
- GPU バックエンド: フィルタ、ゲートの判定、音量調整は CPU で行う。ゲートが閉じている間は GPU を使わない。

### 即時反映と作り直し

- **即時** = 動作中のストリームに対して setter を呼ぶ。次に変換するチャンクから効く (モデルは作り直さない)。
  - `pitch_shift`、`index_ratio`、`protect`、(CPU のみ) `speaker_id`、ノイズ対策 (`rvcn_stream_set_noise`): 音声の状態は保たれる。
  - `in_sample_rate`、`out_sample_rate`: フィルタを作り直し、**`reset` と同じく音声の状態を消す** (モデルは作り直さない)。
- **作り直し** = 呼ぶ側が `destroy` → 新しい設定で `create` する。コア API は自動では作り直さない (どの項目が作り直しかは上の表)。
  GPU バックエンドの作り直しは、初回はコンパイルで数秒〜十数秒かかる。`cache_dir` に結果があれば短くなり、
  TensorRT で HuBERT / RMVPE を使いまわせた場合 (下) はさらに短い。
- index の**有無**は作り直し (`index_path`)。GPU バックエンドは index ありで作ると HuBERT の出力を CPU に戻す構成になり、
  `index_ratio` が 0 の間も少し遅い (12 節)。
- **HuBERT / RMVPE の使いまわし (TensorRT)**: TensorRT バックエンドは、コンパイル済みの HuBERT と RMVPE を
  ライブラリの中の表に持ち、**生きているストリームと条件が同じなら新しいストリームでも同じものを使う** (参照数で管理し、
  最後のストリームを `destroy` したときに解放する)。条件 = GPU (`device`)、ファイル (中身の指紋。下の「モデルファイルの見分け方」)、長さ
  (HuBERT: 推論窓 = `context_sec + chunk_sec + crossfade_sec + sola_sec`。RMVPE: F0 の入力長。rolling では `chunk_sec` が
  0.27 以下なら一定、full では推論窓)、`precision` (RMVPE のみ)。使いまわせたストリームは声のモデルに依存する
  小さな 2 段 (F0 の後処理、synth) だけを作り、`hubert_base.pt` / `rmvpe.pt` は読まない。
  - **声のモデルを切り替えるときは、新しいストリームを `create` してから古いストリームを `destroy` する**
    (先に `destroy` すると表が空になり、全部を作り直す)。その間、声のモデルの分だけ GPU メモリが二重になる
    (長さも変えた場合は HuBERT の分も加わる)。
  - 使いまわしても出力は変わらない (fp32: 使いまわしなしとビット一致)。HuBERT / RMVPE は状態を持たない。
  - 何を使いまわしたかは `info.description` の `reused=hubert+rmvpe` / `hubert` / `rmvpe` / `none` に出る。
  - CPU / Metal はストリームごとに読み込む (共有しない)。DirectML は下。
- **プランのキャッシュ (TensorRT、`cache_dir`)**: HuBERT / RMVPE / synth のプランは「モデルファイルの中身の指紋 + 長さ + 設定
  (精度、話者、TensorRT の版、グラフの作り方の版 `RVCN_TRT_GRAPH_VERSION`)」で引く。プランがあれば、重みを読まず、
  グラフも作らない (`hubert_base.pt` / `rmvpe.pt` は指紋を取るときに 1 回読むだけ)。
- **HuBERT / RMVPE のグラフ部品の保持 (DirectML)**: DirectML は 1 グラフ構成 (分けると変換が遅くなる)。
  グラフのうち声のモデルによらない部分 (HuBERT、RMVPE の節と定数) をライブラリが 1 組だけ主記憶に持ち続け、ファイルと長さが
  同じ次のストリームは、ファイルを読み直さずにそれを写して使う。**最初の DirectML ストリームを作ってからプロセスが終わるまで、
  主記憶を約 0.7 GiB (HuBERT 0.37 + RMVPE 0.34) 余計に使う**。コンパイルされるグラフは同じなので、出力も変換の速さも変わらない。
  `create` → `destroy` の順序は問わない。HuBERT の部分は長さごとなので、チャンク長を変えると作り直す
  (RMVPE の部分は rolling なら使いまわす)。
- **モデルファイルの見分け方** (`include/rvcn/file_id.hpp`): ファイル全体の 64 bit ハッシュと大きさ。プロセスの中では
  (パス、大きさ、更新時刻、inode、状態変更時刻) ごとに 1 回だけ計算する。同じパスのファイルを置き換えれば別のファイルとして
  扱い、中身が同じなら別のパスでも同じものとして扱う。Windows では inode / 状態変更時刻が無いので、**大きさと更新時刻を
  両方保ったまま同じパスの中身だけを書き換えた場合に限り、プロセスを再起動するまで気づかない** (DirectML の部品の保持が対象)。

## 5. 操作の一覧

| C | Rust (`rvcn::Engine`) | 内容 |
|---|---|---|
| `rvcn_stream_config_init(&cfg)` | `Config::default()` | 既定値 |
| `rvcn_stream_create(&cfg, &s)` | `Engine::new(&config)` | 作成 (モデルの読み込み、GPU はコンパイル)。失敗時は `*s = NULL` |
| `rvcn_stream_destroy(s)` | `Drop` | 破棄 |
| `rvcn_stream_get_info(s, &info)` | `engine.info()` | 構成の情報 (下) |
| `rvcn_stream_process(s, in, n_in, out, out_capacity, &n_out)` | `engine.process(input) -> &[f32]` / `process_into(input, output) -> usize` | 変換 (6 節) |
| `rvcn_stream_flush(s, out, out_capacity, &n_out)` | `engine.flush() -> &[f32]` | 入力の終わり: 残りを無音で押し出す (6 節) |
| `rvcn_stream_output_bound(s, n_in)` | `engine.output_bound(n_in)` | いま `n_in` サンプル渡すと受け取れる出力サンプル数 (保持中の分を含む) |
| `rvcn_stream_get_position(s, &pos)` | `engine.position()` | 入出力のサンプル数、保持量、入力と出力の対応 (6 節) |
| `rvcn_stream_reset(s)` | `engine.reset()` | 過去の音声に依存する状態をすべて消す (設定は残る) |
| `rvcn_stream_set_sample_rates(s, in, out)` | `engine.set_sample_rates(in, out)` | 入出力レートの変更 (0 / `None` = 既定)。状態を消す |
| `rvcn_stream_set_pitch_shift(s, semitones)` | `engine.set_pitch_shift(st)` | 即時 |
| `rvcn_stream_set_speaker_id(s, id)` | `engine.set_speaker_id(id)` | 即時 (CPU)。GPU は `RVCN_ERR_UNSUPPORTED` |
| `rvcn_stream_set_index(s, index_ratio, protect)` | `engine.set_index(ratio, protect)` | 即時 |
| `rvcn_noise_config_init(&nz)` / `rvcn_stream_set_noise(s, &nz)` | `engine.set_noise(&NoiseConfig)` | ノイズ対策 (4 節)。即時 |
| `rvcn_stream_get_noise_state(s, &st)` | `engine.noise_state()` | ノイズゲートの状態、音量、音量調整のゲイン |
| `rvcn_stream_get_times(s, &t)` | `engine.times()` | 直近のチャンクの時間 (ms): hubert / f0 / synth / total、`calls` = 作成からのチャンク数 |
| `rvcn_stream_index_ms(s)` | `engine.index_ms()` | 直近のチャンクの index 検索 + 混合 (ms) |
| `rvcn_stream_resample_ms(s)` | `engine.resample_ms()` | 直近のチャンクの周波数変換 (入力側 + 出力側、ms) |
| `rvcn_backend_name(id)` / `rvcn_backend_status(id, reason, n)` | `rvcn::backends()` / `backend_status()` | バックエンドがこの環境で使えるか (使えない理由つき) |
| `rvcn_probe_model(path, &mi)` | `rvcn::probe_model(path)` | 声のモデルのレート / F0 の有無 / 話者数だけを読む |
| `rvcn_probe_index(path, &ii)` | `rvcn::probe_index(path)` | index ファイルの検査 (ベクトルは読まない) |
| `rvcn_abi_version()` | `rvcn::abi_version()` | 7 |
| `rvcn_last_error(NULL)` | `rvcn::Error` | 直前に失敗した呼び出しのメッセージ (スレッドローカル) |

### `rvcn_stream_info` (`rvcn::Info`)

| 項目 | 内容 |
|---|---|
| `backend` | 実行しているバックエンド |
| `model_sample_rate` | 声のモデルのレート (32000 / 40000 / 48000) |
| `in_sample_rate`、`out_sample_rate` | **実際の**入力 / 出力のレート (0 は既定値に解決済み) |
| `has_f0`、`n_speakers`、`speaker_needs_rebuild` | モデルの種類、話者数、話者変更に作り直しが要るか |
| `window_samples` | 推論窓の長さ (16 kHz のサンプル数) |
| `chunk_in_samples` | 1 チャンク分の入力サンプル数 (入力レート、切り上げ。レートが 100 の倍数なら端数なし) |
| `chunk_out_samples` | 1 チャンク分の出力サンプル数 (出力レート、切り上げ) |
| `chunk_sec`、`context_sec`、`crossfade_sec`、`sola_sec`、`lite_mode` | 設定された値 |
| `join_crossfade_sec` | 実際にかけるクロスフェードの長さ (`crossfade_sec`。`lite_mode` が 1 / 2 なら 0.01) |
| `causal_hubert` | 1: 特徴を因果的 HuBERT で計算している (`lite_mode` が 2 で、バックエンドが CPU)。それ以外は 0 |
| `latency_sec` | エンジンが加える遅延 = `crossfade_sec + sola_sec + resample_delay_in_sec + resample_delay_out_sec` (9 節) |
| `resample_delay_in_sec`、`resample_delay_out_sec` | 入力側 / 出力側の周波数変換の群遅延 (変換なしなら 0) |
| `build_ms` | 作成にかかった時間 |
| `description` | 解決後の構成 (段ごとの精度、グラフの形など) |
| `index_loaded`、`index_vectors`、`index_lists`、`index_bytes`、`index_load_ms`、`index_queries` | index の情報 (無ければ 0) |

### `rvcn_stream_position` (`rvcn::Position`)

作成 / 直近の `reset` からの数。入力は入力レート、出力は出力レートで数える。

| 項目 | 内容 |
|---|---|
| `input_samples` | 受け取った入力サンプル数 |
| `output_samples` | 呼び出し側に書いた出力サンプル数 |
| `chunks` | 変換したチャンク数 |
| `input_end` | ここまでに書いた出力は入力の `[0, input_end)` から変換したもの (詳細は 6 節) |
| `buffered_input` | 受け取ったがまだ変換していない入力 (チャンクがたまるのを待っている分) |
| `pending_output` | 変換済みでまだ書いていない出力 |

## 6. 任意長の入力: `process` の意味論

```c
int rvcn_stream_process(rvcn_stream* s, const float* in, int32_t n_in,
                        float* out, int32_t out_capacity, int32_t* n_out);
```

- `in`: 入力レートの `n_in` サンプル。**`n_in` は 0 以上の任意の数** (1 サンプルでも、数秒分でもよい)。
- 渡した入力は**必ず全部受け取る**。チャンクがたまるまではエンジンが保持し (`buffered_input`)、この呼び出しで完成した
  チャンクは**すべてこの呼び出しの中で変換する**。
  - 完成したチャンクが 0 個ならすぐ返る (出力 0 サンプル)。
  - 複数チャンク分をまとめて渡すと続けて変換するので、**呼び出しの時間は完成したチャンク数に比例して伸びる**
    (例: 80 ms チャンクで 30 秒分を 1 回で渡すと、375 チャンクを変換し終えるまで戻らない)。
- `out` には、できている出力を `out_capacity` まで書き、書いた数を `*n_out` に返す。
- **出力バッファが足りない場合**: 入りきらない分は**エンジンが保持し、次の呼び出しで先に返る** (`pending_output`)。
  捨てることはない。必要な大きさは `rvcn_stream_output_bound(s, n_in)` で事前に分かる (保持中の分を含む正確な数)。
- **`n_in = 0` の呼び出しは出力の取り出しだけ**を行う (`in` は NULL でよい)。
- **出力は入力の分け方によらない**。同じ音声を 1 サンプルずつ / 素数長 / チャンク長 / 数秒まとめて渡しても、出力の列は同じ
  (CPU バックエンドではビット一致)。
- 失敗 (`RVCN_ERR_RUNTIME`、バックエンドの実行時エラー) のとき、変換中だったチャンクは失われる。続ける前に `reset` を呼ぶ。

### 入力と出力の対応 (`input_end`)

`rvcn_stream_position.input_end` は「最後に書いた出力サンプルを生んだチャンクが完成した時点の、入力サンプルの通し数」。
つまり、ここまでに受け取った出力は入力の `[0, input_end)` を変換したものである (出力は加えて `latency_sec` だけ遅れている)。
ネットワーク越しのクライアントが「そのサンプルを送った時刻」と「出力を受け取った時刻」の差で往復の遅延を測るのに使える。

- 入力レートが 16 kHz なら `input_end = チャンク数 × chunk_sec × 16000`。
- 入力側で周波数変換するときは、チャンクが完成する最小の入力数になる (48 kHz 入力、80 ms チャンクの 4 個目:
  16 kHz 側の 5120 サンプル目が出るのは入力 3 × 5119 + 1 = 15358 個目。15360 ではない)。
- 出力を一部だけ取り出した場合は、最後に取り出したサンプルが属するチャンクの値になる。

### `flush`: 入力の終わり

`rvcn_stream_flush` は、**ここまでに受け取った入力に対応する出力がすべて出るのに必要な最小限の無音**を足して変換する
(`process` に無音を渡すのと同じ動作)。具体的には、端数のチャンクを無音で埋め、さらに `latency_sec` の分
(クロスフェード + SOLA + 周波数変換の遅延でエンジン内に残っている末尾) が出るまでチャンク単位で無音を足す。

- 足した無音は入力として数える (`input_samples` が増える)。出力はチャンク単位なので、末尾に無音の変換結果が少し付く。
- 出力の書き方は `process` と同じ (入りきらない分は保持)。続けて 2 回呼んでも 2 回目は何も足さない。
- flush の後もストリームはそのまま使える (無音が挟まった扱い)。別の音声を始めるなら `reset`。
- リアルタイムの用途では不要。発話やファイルの終わりで末尾まで取り出したいときに使う。

### リアルタイムでの使い方 (指針)

- **`chunk_in_samples` ずつ渡すのが最短遅延**。1 回の呼び出しでちょうど 1 チャンクが完成し、`chunk_out_samples` (前後 1) が返る。
- デバイスの周期 (例: 10 ms) のまま渡してもよい。その場合、チャンクが完成する呼び出しだけが変換の時間 (数 ms〜数十 ms)
  かかり、それ以外はすぐ返る。**オーディオのコールバックから直接呼ぶなら、この時間のばらつきに注意** (変換は別スレッドで
  行い、リングバッファで受け渡すのが安全)。
- 出力の受け皿は `rvcn_stream_output_bound(s, n_in)` 個あれば必ず全部受け取れる。
- 遅れを取り戻すためにまとめて渡すと、その呼び出しが長くなる。古い入力を捨てる判断はアプリ側で行う
  (server-core は滞留が設定値を超えたら古い入力を捨てる)。
- 入力 1 チャンク以下 + 出力を毎回受け取りきる使い方では、`process` は**動的確保をしない**。出力を受け取らずに入力だけ
  渡し続けると、保持用のバッファが伸びる (確保が起きる)。

## 7. 周波数変換

- **必要なときだけ**変換する。`in_sample_rate` が 16000、`out_sample_rate` がモデルのレートなら、その側は**素通し**
  (サンプルをそのまま複製。フィルタなし、遅延なし)。
- 対応レート: 8000〜192000 Hz の任意の整数 (44100 ↔ 16000 など非整数比を含む)。
- 方式 (`include/rvcn/resample.hpp`): 有理比 L/M (L = 変換先 / gcd、M = 変換元 / gcd) の**多相 FIR**。係数は Kaiser 窓 (β = 10) の
  sinc で、出力の位相ごとに 1 行。片側の零交差は低い方のレートで 64 個。遮断 (−6 dB) は低い方のナイキスト周波数の 0.95 倍。
  位置は整数 (入力の番号 + 位相 / L) で持つので、誤差がたまらず、分け方にもよらない。
- 状態を持つストリーミング処理で、チャンクの境目に継ぎ目は出ない。`reset` と `set_sample_rates` で状態を消す。
- n サンプル入れた時点の出力数は正確に ceil(n × L / M)。レートが 100 の倍数なら、10 ms の倍数の塊は毎回同じ数になる。
- **遅延** (因果的な線形位相 FIR。群遅延は正確にフィルタ長の半分):
  - 入力側: 入力レート ≥ 16 kHz なら **4.0 ms** (16 kHz の 64 サンプル分。44.1 kHz は 177 サンプル = 4.014 ms)。8 kHz 入力は 8.0 ms。
  - 出力側: 低い方のレートの 64 サンプル分。40 kHz → 48 kHz は **1.6 ms**、32 kHz → 48 kHz は 2.0 ms、48 kHz → 44.1 kHz は 1.46 ms、
    48 kHz → 16 kHz は 4.0 ms。
  - 両方とも `info.resample_delay_*_sec` に出て、`latency_sec` に含まれる。
- **特性** (fn = 低い方のナイキスト周波数。レートの組によらずほぼ同じ。`rvcn_resample` で確かめられる):

  | 項目 | 値 |
  |---|---|
  | 通過域リップル (0〜0.80 fn) | ±0.0001 dB |
  | 通過域の端 | −0.1 dB: 0.917 fn、−1 dB: 0.931 fn、−3 dB: 0.942 fn (48k → 16k なら 7.34 / 7.45 / 7.54 kHz。40k → 48k なら 18.4 / 18.6 / 18.8 kHz) |
  | 阻止域 (fn 以上 = 折り返し / イメージの抑圧) | **−98.5 dB 以下** (fn ちょうどで −104〜−115 dB) |
  | 正弦波の SNR (理想の遅延正弦波との比較) | 109〜149 dB |
  | 折り返し (48k → 16k、8.16〜15.2 kHz の正弦波の残り) | −100 dB 以下 |

- **処理時間**: 1 チャンクあたり 1 ms に満たず、モデルの実行 (数 ms〜数十 ms) に対して無視できる。
  チャンクごとの値は `rvcn_stream_resample_ms` で読める。
- 係数表の大きさは L × (1 位相のタップ数) × 4 バイト。一般的なレートでは 1〜230 kB。互いに素に近いレート (例: 44101 → 16000) では
  20 MB を超え、作成にも時間がかかる。64 MB を超える組 (131 kHz を超える半端なレートの一部。例: 191999 → 16000) では、
  代わりに半分の長さのフィルタ (零交差 32 個、遮断 0.90 倍。通過域は 0.83 fn まで、遅延は半分) を使う。
- 通過域が 0.92 fn までなのは、遅延 (フィルタ長) と阻止域の深さとの設計上の釣り合い。入力側では 7.3〜8 kHz、
  出力側 (40k → 48k) では 18.4〜20 kHz が落ちる。品質の定数は `rvcn::ResampleQuality` の 1 か所 (API では選べない)。

## 8. 状態の消去 (`reset`)

`rvcn_stream_reset` は過去の音声に依存するものをすべて消す: ためた入力、未渡しの出力、両側の周波数変換の履歴、推論窓、
F0 の履歴、クロスフェードの持ち越し、軽量化モード 2 の因果的 HuBERT が持ち越す状態と統計、`rvcn_stream_position` の数、
ノイズ対策のフィルタの履歴・ゲートの保持・音量調整の状態・`gated_chunks`。
設定 (`pitch_shift`、ノイズ対策など) と index は残る。
**乱数 (雑音) の列は巻き戻さない** (作成直後と同じ出力を再現したいときは作り直す)。入力元を切り替えたときに呼ぶ。

## 9. 遅延の内訳

入力のある瞬間の音が出力に現れるまでの時間は、次の和。

| 要素 | 大きさ | 既定 (80 ms チャンク、48 kHz 入出力、40 kHz モデル) |
|---|---|---|
| チャンクがたまるのを待つ時間 | 0〜`chunk_sec` (チャンクの先頭の音ほど長く待つ) | 0〜80 ms |
| 変換の処理時間 | バックエンドと設定による (`rvcn_times.total_ms`) | 数 ms〜数十 ms |
| クロスフェード + SOLA (保留する末尾) | `crossfade_sec + sola_sec` (SOLA が選んだずれの分だけ短くなることがある)。`lite_mode` によらない | 60 ms |
| 入力側の周波数変換 | `resample_delay_in_sec` | 4.0 ms |
| 出力側の周波数変換 | `resample_delay_out_sec` | 1.6 ms |
| (API の外) デバイスのバッファ、ネットワーク | アプリ層による | — |

`info.latency_sec` は 3〜5 行目の和 (既定の例で 65.6 ms)。1〜2 行目は呼び出し方と計算機で決まるので含めない。

## 10. スレッド規則

- 1 ストリーム = 呼び出しスレッド + (`threads` − 1) 本のワーカー。**同じストリームへの呼び出しを重ねてはいけない**
  (setter や `get_position` を含む。別スレッドから設定を変えるなら、変換スレッドに渡して変換の合間に呼ぶ)。
- 呼び出しが重ならなければ、ストリームを別のスレッドへ移してよい。GPU バックエンドは作成したスレッドで使い続けるのが無難。
- CPU 固定 (`cpus`) は `cpus[0]` を **`create` を呼んだスレッド**に適用する。変換スレッドの上で作成すること。
- 別々のストリームは別々のスレッドから同時に使える。TensorRT では、同じ GPU のストリームは 1 つの実行環境と
  HuBERT / RMVPE を共有するので、`create` / `process` / `reset` / `destroy` はライブラリの中で GPU ごとに 1 つずつ順に実行される
  (同時に呼んでよい。結果は変わらないが、並列には進まない)。
- `rvcn_last_error` はスレッドローカル。失敗した呼び出しと同じスレッドで、次の API 呼び出しの前に読む。
- Rust: `Engine` は `Send` だが `Sync` ではなく、変換は `&mut self` (同時呼び出しはコンパイル時に防がれる)。

## 11. エラー

すべての関数は `RVCN_OK` (0) か負のコードを返す。C++ の例外は境界を越えない。メッセージは `rvcn_last_error(NULL)`。

| コード | Rust | 例 |
|---|---|---|
| `RVCN_ERR_ARG` (−1) | `Error::Argument` | NULL、範囲外、0.01 の倍数でない秒数、範囲外のレート、`struct_size` の不一致 |
| `RVCN_ERR_LOAD` (−2) | `Error::Load` | ファイルが無い / 未対応のモデル (v1 など) / 壊れた index / F0 ありで `rmvpe_path` なし / GPU の構築失敗 |
| `RVCN_ERR_RUNTIME` (−3) | `Error::Runtime` | 変換中のバックエンドの失敗 (続ける前に `reset`) |
| `RVCN_ERR_UNSUPPORTED` (−4) | `Error::Unsupported` | このビルド / この環境に無いバックエンド、GPU での話者変更 (作り直しが必要) |

`rvcn_stream_output_bound` だけは個数 (0 以上) を返し、引数が不正なら負のコード。

## 12. バックエンド別の注意

| | cpu | tensorrt | directml | metal |
|---|---|---|---|---|
| 入る場所 | 常に本体 | 別ライブラリ `librvcn_trt.so` (実行時に読み込む。無ければ「使えない」) | Windows のビルド | macOS のビルド |
| `precision` DEFAULT | 演算 fp32、HuBERT / RMVPE の重みを fp16 で保持 | 全段 fp32 | fp32 | fp32 |
| `precision` FP16 | 全段の重みを fp16 で保持 (演算 fp32) | Flow + 生成器、F0 ありは RMVPE の畳み込み部も (F0 の有声 / 無声がまれに変わる) | 選べない (fp32 のまま。`description` に出る) | F0 あり: HuBERT + synth。F0 なし: Flow + 生成器 |
| `speaker_id` の変更 | 即時 | 作り直し | 作り直し | 作り直し |
| グラフの形 | — | 常に 4 グラフ (HuBERT / RMVPE / F0 の後処理 / synth。F0 なしは 2)。GPU 上でつなぐ。1 グラフにまとめた場合と同じ出力 (fp32 でビット一致) | 1 グラフ (index ありは 3 グラフ) | 1 グラフ (F0 ありは RMVPE を CPU) |
| HuBERT / RMVPE の使いまわし | なし | **あり** (4 節。生きているストリームと条件が同じなら) | コンパイル結果は使いまわさない (グラフを分けると変換が遅くなる)。グラフの部品を主記憶に保持して読み直しを省く (4 節) | なし |
| index あり | 同じ構成のまま検索 | 同じ 4 グラフのまま、HuBERT の出力を CPU に戻して検索 (少し遅い) | HuBERT / synth を別グラフにして間で CPU 検索 (ratio 0 でも少し遅い) | F0 あり: 構成そのまま。F0 なし: 2 グラフ |
| 出力の再現性 | 同じ種 + 同じ入力でビット一致。分け方によらずビット一致 | CPU とは数値が少し違う。分け方によらずビット一致 (fp32) | CPU とは少し違う。分け方 (チャンク / 素数長) で CPU との SNR が同じ | 同左 |
| `threads` | 全段 | 無視 | 無視 | AstraF0 / RMVPE (F0 あり) |
| 軽量化モード 2 | 因果的 HuBERT (CPU で逐次計算) | モード 1 で動く | モード 1 で動く | モード 1 で動く |
| `cache_dir` | 使わない | プラン (HuBERT と RMVPE は長さごとに 1 つで声のモデル間で共通、synth は声のモデルごとに 1 つ)。鍵はファイルの中身の指紋 + 長さ + 設定 (4 節) | — | — |

- **AstraF0** を渡したときは、どのバックエンドでも F0 の推定を CPU で行う (fp32。Metal 以外の GPU バックエンドでは 1 スレッド)。RMVPE のグラフは作らず、`description` に
  `astraf0=fp32(cpu)` と出る。TensorRT は 3 グラフになる。
- 周波数変換・チャンクへの分割・SOLA・クロスフェード・待ち行列は**全バックエンド共通の 1 か所** (`src/rvcn_stream.cpp`、CPU で実行)
  にあり、バックエンドは「16 kHz の窓 → モデルのレートの末尾」だけを担当する。任意長入力や周波数変換の挙動はバックエンドで変わらない。
- GPU バックエンドは作成時に 3 回空回ししてコンパイルを済ませてから返す。

## 13. ABI の互換方針

- `RVCN_ABI_VERSION` (= `rvcn_abi_version()`) は、既存の呼び出し側が**そのままでは動かなくなる**変更で 1 上げる。
  バインディングは起動時にこの値を照合し、違えば使わない (Rust の `Engine::new` は不一致をエラーにする)。
- 構造体は先頭の `struct_size` (呼び出し側が `rvcn_stream_config_init` で受け取る) でも照合し、合わなければ `RVCN_ERR_ARG`。
- 互換を保つ変更 (関数の追加、info 構造体の**末尾**への項目追加) では版を上げない方針。現在は、版が同じなら
  ヘッダも同じ、という運用にしている。
- 共有ライブラリが公開するシンボルは `rvcn_*` だけ (`src/rvcn.map`、Windows は `RVCN_API`)。C++ の型は境界を渡らない。
- 低レベル API (14 節) も同じ `RVCN_ABI_VERSION` に含まれる。

## 14. 低レベル API (コア API ではない)

`rvcn_config` / `rvcn_create` / `rvcn_process_window` / `rvcn_process_block` / `rvcn_reset` / `rvcn_set_pitch` /
`rvcn_set_speaker` / `rvcn_get_info` / `rvcn_get_times` / `rvcn_destroy`。

- CPU バックエンドのパイプラインを窓単位で直接呼ぶ。入力は 16 kHz の窓 (またはブロック)、出力は SOLA もクロスフェードも
  かけていない**生の窓末尾** (モデルのレート)。周波数変換なし、任意長入力なし。単位はサンプル数とフレーム数。
- 用途: 窓 1 つ分のモデルの出力をそのまま得たい場合 (エンジン単体の検証など)。`rvcn_capi_test` がこの入口を使う。
- アプリやバインディングはコア API を使う。

## 15. 確認方法

ツールのビルドは `src/engines/rvc/README.md`。モデルのファイルは各自で用意する。

| 確認 | 手順 |
|---|---|
| この環境で使えるバックエンド | `rvcn_stream_tool --backends` |
| コア API の動作 (全バックエンド) | `rvcn_stream_tool --backend cpu\|tensorrt\|directml\|metal --synth X.pth --hubert hubert_base.pt --rmvpe rmvpe.pt --wav in.wav` (`tools/rvcn_stream_tool.cpp`。C API だけを使う。`--in-rate` / `--out-rate`、`--index`、`--flush` など。引数の一覧はソースの先頭) |
| 分け方によらないこと | `rvcn_stream_tool --split chunk / all / prime / random / N --out x.f32` の出力を比べる (CPU ではビット一致) |
| バックエンド間の差 | CPU の出力を `--out ref.f32` で書き、GPU バックエンドで `--ref ref.f32` を付けて SNR を見る |
| 1 チャンクの処理時間 | `rvcn_stream_tool --iters N --warmup W [--period-ms P]` (`--lite-mode 1` で軽量化モード 1、`--lite-mode 2 --causal-hubert X.pt` で軽量化モード 2) |
| 軽量化モード 1 の計算の削減が出力を変えないこと (CPU、HiFi-GAN) | `rvcn_tail_check --synth X.pth --hubert hubert_base.pt --rmvpe rmvpe.pt --wav in.wav` (`tools/rvcn_tail_check.cpp`。末尾を省いた計算と、全部計算した場合の同じ区間がビット一致すること) |
| 軽量化モード 2 の逐次計算が、まとめて計算した場合と一致すること | `rvcn_causal_check --causal contentvec_causal.pt --wav in.wav` (`tools/rvcn_causal_check.cpp`) |
| チャンクのつなぎ目 (音量と波形のずれ) | `rvcn_sola --check` (モデル不要) |
| 周波数変換の特性 | `rvcn_resample --from HZ --to HZ` (`tools/rvcn_resample.cpp`)。対応レートをすべて変換できることは `rvcn_resample --check` |
| index ファイルの読み込みと検索 | `rvcn_index --index X.index` (`tools/rvcn_index.cpp`) |
| protect が効くフレーム | `rvcn_voicing 一時ファイル` (モデル不要) |
| 低レベル API (C からの呼び出し、エラーの返り方) | `rvcn_capi_test synth.pth hubert_base.pt [rmvpe.pt]` |
| Rust ラッパー (決定性、任意長入力、周波数変換、エラー、index) | `src/crates/rvcn` で `RVCN_TEST_ASSETS=<モデルを置いたフォルダ> cargo test --release` (フォルダの中の配置は `tests/engine.rs` の先頭。指定が無ければモデルを使うテストは何もせずに通る) |
| GPU バックエンド (Rust ラッパー経由) | 上に `RVCN_TEST_BACKEND=tensorrt\|directml\|metal` を足す (`directml` / `metal` は `--features` も)。TensorRT は `RVCN_BACKEND_DIR=<librvcn_trt.so のあるフォルダ>` も。プランの置き場は `RVCN_TEST_CACHE` |
| TensorRT の HuBERT / RMVPE の使いまわし、プランのキャッシュ | 同上 (`tensorrt_reuses_hubert_and_rmvpe_between_streams`、`tensorrt_plan_cache_follows_the_file_content`) |
| ストリームの作成の段ごとの時間 (TensorRT / DirectML) | 環境変数 `RVCN_BUILD_TRACE=1` で stderr に出る |

## 16. 最小の例

```c
rvcn_stream_config c; rvcn_stream_config_init(&c);
c.backend = RVCN_BACKEND_CPU;
c.synth_path = "voice.pth"; c.hubert_path = "hubert_base.pt"; c.rmvpe_path = "rmvpe.pt";
c.in_sample_rate = 48000; c.out_sample_rate = 48000;       /* デバイスのレートをそのまま渡す */
c.chunk_sec = 0.08; c.context_sec = 0.4; c.pitch_shift = 3.0f; c.index_ratio = 0.0f;
rvcn_stream* s;
if (rvcn_stream_create(&c, &s) != RVCN_OK) { puts(rvcn_last_error(NULL)); return 1; }
rvcn_stream_info info; rvcn_stream_get_info(s, &info);      /* chunk_in_samples = 3840, latency_sec = 0.0656 */
float out[4096]; int32_t n;
for (;;) {                                                  /* 変換スレッド */
  const float* in = read_from_device(info.chunk_in_samples);   /* 任意の長さでよい */
  if (rvcn_stream_process(s, in, info.chunk_in_samples, out, 4096, &n) != RVCN_OK) break;
  write_to_device(out, n);                                  /* n は 0 のこともある */
}
rvcn_stream_destroy(s);
```

```rust
let mut engine = rvcn::Engine::new(&rvcn::Config {
    synth: "voice.pth".into(), hubert: "hubert_base.pt".into(), rmvpe: Some("rmvpe.pt".into()),
    in_sample_rate: Some(48000), out_sample_rate: Some(48000),
    chunk_sec: 0.08, context_sec: 0.4, pitch_shift: 3.0,
    ..rvcn::Config::default()
})?;
let out: &[f32] = engine.process(&input)?;   // input: 任意の長さ。out: 変換できた分 (空のこともある)
engine.set_pitch_shift(5.0)?;                // 即時
let tail = engine.flush()?;                  // 入力の終わり
```
