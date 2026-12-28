//! rvc-native (src/engines/rvc) の **コア API** の安全なラッパー。
//!
//! コア API = 変換エンジンの層 (C の `rvcn_stream_*` と、それと同じ形のこの crate)。範囲は変換だけで、音声デバイス・
//! ネットワーク・モデル一覧の管理は含まない。仕様は `src/engines/rvc/docs/core_api.md`。
//!
//! - [`Engine`]: ストリーミング変換。任意の長さの入力 (`in_sample_rate`、既定 16 kHz) を渡すと、変換できた分の出力
//!   (`out_sample_rate`、既定はモデルのレート) が返る。周波数変換・チャンクへの分割・SOLA・クロスフェードはエンジンの中。
//!   CPU / TensorRT / DirectML / Metal で同じ API。
//! - [`backends`]: この環境で使えるバックエンドの一覧 (使えない場合は理由つき)。
//! - [`probe_model`]: 声のモデル (.pth) のサンプルレート・F0 の有無・話者数・特徴抽出モデルの種類だけを読む (エンジンは作らない)。
//! - [`probe_index`]: index ファイルの検査。
//!
//! `.pth` / `.pt` は自作ローダで読む (pickle のコードは実行しない)。
//!
//! スレッド: [`Engine`] は `Send` だが `Sync` ではなく、変換は `&mut self` なので同時呼び出しはコンパイル時に防がれる。
//! GPU バックエンドは作成したスレッドで使い続けるのが無難 (別スレッドへ移すこと自体は可能)。
//! CPU バックエンドでスレッドを CPU に固定する場合、`cpus[0]` は `Engine::new` を呼んだスレッドに適用される
//! (変換スレッドの上で作成すること)。
pub mod sys;

use std::{
    ffi::{CStr, CString, c_char},
    fmt,
    path::{Path, PathBuf},
    ptr::NonNull,
};

/// バックエンド。ビルドに入っていない / 実行時ライブラリが無いものを指定すると [`Error::Unsupported`]。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    Cpu,
    TensorRt,
    DirectMl,
    Metal,
    /// ROCm (HIP)。Linux + AMD の GPU。モデルごとのコンパイルをしない。
    Rocm,
}

impl Backend {
    pub const ALL: [Backend; 5] = [
        Backend::Cpu,
        Backend::TensorRt,
        Backend::DirectMl,
        Backend::Metal,
        Backend::Rocm,
    ];
    pub fn id(self) -> i32 {
        match self {
            Backend::Cpu => 0,
            Backend::TensorRt => 1,
            Backend::DirectMl => 2,
            Backend::Metal => 3,
            Backend::Rocm => 4,
        }
    }
    /// "cpu" / "tensorrt" / "directml" / "metal" / "rocm"
    pub fn name(self) -> &'static str {
        match self {
            Backend::Cpu => "cpu",
            Backend::TensorRt => "tensorrt",
            Backend::DirectMl => "directml",
            Backend::Metal => "metal",
            Backend::Rocm => "rocm",
        }
    }
    pub fn from_name(name: &str) -> Option<Backend> {
        Backend::ALL.into_iter().find(|b| b.name() == name)
    }
}

/// 精度の指定。`Default` は安全側の構成 (GPU は全段 fp32、CPU は演算 fp32 + HuBERT / RMVPE の重みを fp16 で保持)。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Precision {
    #[default]
    Default,
    Fp32,
    /// 速さ優先。どこが fp16 になるかはバックエンドごとに違い、`Info::description` に出る (`rvcn.h` の説明を参照)。
    Fp16,
}

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Precision::Default => "default",
            Precision::Fp32 => "fp32",
            Precision::Fp16 => "fp16",
        }
    }
    pub fn from_name(name: &str) -> Option<Precision> {
        [Precision::Default, Precision::Fp32, Precision::Fp16]
            .into_iter()
            .find(|p| p.name() == name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum F0Mode {
    /// 公式リアルタイムと同じ (新しい部分だけ推定して履歴につなぐ)。
    #[default]
    Rolling,
    /// 毎回、窓全体で推定する。
    Full,
}

/// 軽量化モード: つなぎのために保留する末尾 (`crossfade_sec + sola_sec`) の使い方。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum LiteMode {
    /// 保留した末尾をすべて音として使う (クロスフェードは `crossfade_sec` の長さ)。
    #[default]
    Original,
    /// クロスフェードを 0.01 秒にし、`crossfade_sec` の残りはモデルの右側の文脈としてだけ使う (音としては使わない)。
    /// 遅延は `Original` と同じ。CPU バックエンドは、使わない音のためだけの計算 (HiFi-GAN デコーダの一部) を省く。
    Lite1,
    /// `Lite1` に加えて、HuBERT を因果的 HuBERT ([`Config::causal_hubert`]) に置き換える。
    /// 因果的 HuBERT の特徴は過去の音だけで決まるので、チャンクごとに新しく確定したフレームだけを計算する。
    /// 特徴は通常の HuBERT のものとは少し違う (ContentVec から英語と日本語の音声で蒸留したモデル)。ContentVec で学習された
    /// 声のモデル専用。CPU バックエンドだけ (GPU バックエンドは `Lite1` で動く。[`Info::causal_hubert`] で分かる)。
    Lite2,
}

impl LiteMode {
    pub fn name(self) -> &'static str {
        match self {
            LiteMode::Original => "original",
            LiteMode::Lite1 => "lite1",
            LiteMode::Lite2 => "lite2",
        }
    }
    pub fn from_name(name: &str) -> Option<LiteMode> {
        [LiteMode::Original, LiteMode::Lite1, LiteMode::Lite2]
            .into_iter()
            .find(|m| m.name() == name)
    }
}

/// エンジンの構成。`Default` は CPU / チャンク 0.08 秒 / コンテキスト 0.4 秒 / 4 スレッド (パスは空)。
/// 長さは秒で、0.01 (10 ms) の倍数でなければエラー。「即時」と書いた項目は動作中に変えられる。それ以外は作り直し。
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub backend: Backend,
    /// 声のモデル (.pth、RVC v2、F0 あり / なし、32 / 40 / 48 kHz)。
    pub synth: PathBuf,
    /// HuBERT base の重み: fairseq の hubert_base.pt (ContentVec)、または transformers の pytorch_model.bin。
    /// 声のモデルが学習に使ったもの ([`ModelInfo::embedder`]) を渡す。
    pub hubert: PathBuf,
    /// 音高の推定: rmvpe.pt または astraf0.pt (エンジンが中身で見分ける)。F0 なしのモデルでは不要。
    pub rmvpe: Option<PathBuf>,
    /// GPU バックエンドがコンパイル結果を置く場所 (None: キャッシュしない)。
    pub cache_dir: Option<PathBuf>,
    /// 入力のサンプルレート (None: 16000 = 変換なし)。8000〜192000。即時 ([`Engine::set_sample_rates`])。
    pub in_sample_rate: Option<u32>,
    /// 出力のサンプルレート (None: モデルのレート = 変換なし)。8000〜192000。即時 ([`Engine::set_sample_rates`])。
    pub out_sample_rate: Option<u32>,
    /// 1 回の変換の長さ (秒)。0.01〜2。
    pub chunk_sec: f64,
    /// 変換対象より左に持つ文脈 (秒)。0〜10。
    pub context_sec: f64,
    /// つなぎ目のクロスフェード長 (秒)。0.01〜0.5、chunk_sec 以下。
    /// [`LiteMode::Lite1`] / [`LiteMode::Lite2`] では保留する長さを表し、クロスフェードそのものは 0.01 秒になる。
    pub crossfade_sec: f64,
    /// SOLA の探索幅 (秒)。0〜0.1、0 で探索なし。
    pub sola_sec: f64,
    /// 軽量化モード (既定: `Original`)。
    pub lite_mode: LiteMode,
    /// 因果的 HuBERT の重み。[`LiteMode::Lite2`] を使うときに必要 (無ければエラー)。
    /// それ以外では使わない。`hubert` は、このときも渡す。
    pub causal_hubert: Option<PathBuf>,
    /// 音高の移動 (半音、-48〜48)。F0 なしのモデルでは効果なし。即時 ([`Engine::set_pitch_shift`])。
    pub pitch_shift: f32,
    /// 話者 ID。CPU では即時 ([`Engine::set_speaker_id`])、GPU では作り直し。
    pub speaker_id: u32,
    /// 特徴 index (faiss IVF Flat、768 次元。RVC の学習が書く `added_*.index`)。None: 使わない。
    /// GPU バックエンドでは、index を渡すと HuBERT の出力を CPU に戻して検索する構成になる
    /// (`index_ratio` が 0 の間も、index なしより少し遅い)。最速にしたいときは None にする。
    pub index: Option<PathBuf>,
    /// index の混合率 (0〜1)。0 では検索を一切しない (index なしと同じ出力・同じ速さ)。即時 ([`Engine::set_index`])。
    pub index_ratio: f32,
    /// 無声フレームの保護 (0〜0.5、0.5 = 無効)。index があり F0 ありのモデルのときだけ効く:
    /// 無声フレームの特徴 = protect × 検索後 + (1 − protect) × 検索前。即時 ([`Engine::set_index`])。
    pub protect: f32,
    pub f0_mode: F0Mode,
    pub precision: Precision,
    /// GPU の番号 (None: 既定のデバイス)。
    pub device: Option<u32>,
    /// CPU スレッド数 (CPU: 全段、Metal: RMVPE、その他: 無視)。
    pub threads: u32,
    /// スレッドごとの論理 CPU (空なら固定しない)。`threads` 個以上あるときだけ使う。
    pub cpus: Vec<u32>,
    /// ワーカーが仕事の後に空回りして待つ時間 (None: エンジンの既定)。
    pub spin_us: Option<u32>,
    /// 乱数の種 (None: エンジンの既定)。CPU では同じ種と同じ入力から同じ出力になる。
    pub seed: Option<u64>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            backend: Backend::Cpu,
            synth: PathBuf::new(),
            hubert: PathBuf::new(),
            rmvpe: None,
            cache_dir: None,
            in_sample_rate: None,
            out_sample_rate: None,
            chunk_sec: 0.08,
            context_sec: 0.4,
            crossfade_sec: 0.05,
            sola_sec: 0.01,
            lite_mode: LiteMode::Original,
            causal_hubert: None,
            pitch_shift: 0.0,
            speaker_id: 0,
            index: None,
            index_ratio: 0.0,
            protect: 0.5,
            f0_mode: F0Mode::Rolling,
            precision: Precision::Default,
            device: None,
            threads: 4,
            cpus: Vec::new(),
            spin_us: None,
            seed: None,
        }
    }
}

/// 作成後に分かる情報 ([`Engine::set_sample_rates`] でレートに関わる項目は変わる)。
#[derive(Clone, Debug, PartialEq)]
pub struct Info {
    pub backend: Backend,
    /// 声のモデルのレート (32000 / 40000 / 48000)。
    pub model_sample_rate: u32,
    /// 実際の入力 / 出力のレート。
    pub in_sample_rate: u32,
    pub out_sample_rate: u32,
    pub has_f0: bool,
    pub n_speakers: u32,
    /// true: 話者 ID の変更にはエンジンの作り直しが必要 (GPU バックエンド)。
    pub speaker_needs_rebuild: bool,
    /// 推論窓の長さ (16 kHz のサンプル数)。
    pub window_samples: usize,
    /// 1 チャンク分の入力サンプル数 (入力レート、切り上げ)。リアルタイムではこの長さずつ渡すと遅延が最短。
    pub chunk_in_samples: usize,
    /// 1 チャンク分の出力サンプル数 (出力レート、切り上げ)。
    pub chunk_out_samples: usize,
    pub chunk_sec: f64,
    pub context_sec: f64,
    pub crossfade_sec: f64,
    pub sola_sec: f64,
    pub lite_mode: LiteMode,
    /// 実際にかけるクロスフェードの長さ (秒)。`crossfade_sec` と同じ。[`LiteMode::Lite1`] / [`LiteMode::Lite2`] では 0.01。
    pub join_crossfade_sec: f64,
    /// true: 特徴を因果的 HuBERT で計算している ([`LiteMode::Lite2`] で、バックエンドが CPU のとき)。
    pub causal_hubert: bool,
    /// エンジンが加える遅延 (秒) = クロスフェード + SOLA + 周波数変換の遅延。チャンクをためる時間と処理時間は別。
    pub latency_sec: f64,
    /// 入力側 / 出力側の周波数変換の群遅延 (秒。変換なしなら 0)。
    pub resample_delay_in_sec: f64,
    pub resample_delay_out_sec: f64,
    /// 作成にかかった時間。
    pub build_ms: f64,
    /// 実際の構成 (段ごとの精度など)。
    pub description: String,
    /// index を読み込んだか。
    pub index_loaded: bool,
    /// index のベクトル数 / リスト数 / 保持しているメモリ (バイト) / 読み込み時間 (ms。`build_ms` に含まれる)。
    pub index_vectors: u64,
    pub index_lists: u64,
    pub index_bytes: u64,
    pub index_load_ms: f64,
    /// 1 チャンクで検索する特徴フレーム数。
    pub index_queries: u32,
}

/// 作成 / 直近の [`Engine::reset`] からのサンプル数。入力は入力レート、出力は出力レートで数える。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Position {
    /// 受け取った入力。
    pub input_samples: u64,
    /// 呼び出し側に渡した出力。
    pub output_samples: u64,
    /// 変換したチャンク数。
    pub chunks: u64,
    /// ここまでに渡した出力は、入力の [0, input_end) から変換したもの (最後に渡したサンプルを生んだチャンクが
    /// 完成した時点の入力サンプル数。出力が無い間は 0)。
    pub input_end: u64,
    /// 受け取ったがまだ変換していない入力 (チャンクがたまるのを待っている分)。
    pub buffered_input: u64,
    /// 変換済みでまだ渡していない出力。
    pub pending_output: u64,
}

/// 直近に変換したチャンクの時間 (ms)。GPU の 1 グラフ構成では段ごとの値は 0。`total_ms` は周波数変換を含む
/// エンジン内の全処理、`calls` は作成からのチャンク数。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Times {
    pub hubert_ms: f64,
    pub f0_ms: f64,
    pub synth_ms: f64,
    pub total_ms: f64,
    pub calls: u64,
}

/// ノイズ対策 ([`Engine::set_noise`])。3 つの処理は独立で、既定はすべて無効 (無効なら変換結果は変わらない)。
///
/// ```text
/// 入力 → [16 kHz へ] → [ハイパス / ローパス] → [音量の測定] → [ゲート] → 変換 → [音量調整] → …
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NoiseConfig {
    /// ハイパスフィルタの遮断周波数 (Hz、20〜1000)。None で無効。16 kHz の入力に掛ける 4 次のバターワース。
    pub highpass_hz: Option<f32>,
    /// ローパスフィルタの遮断周波数 (Hz、1000〜7600)。None で無効。8 kHz より上は、もともと変換に入らない。
    pub lowpass_hz: Option<f32>,
    /// ノイズゲートのしきい値 (dBFS、−100〜0)。None で無効。チャンクの音量 (10 ms ごとの RMS の最大。フィルタの後)
    /// がこれより小さい状態が約 0.2 秒続くと、そのチャンクは変換せずに無音を出す (処理時間はほぼかからない)。
    /// 閉じている間も入力は窓に入るので、開いた最初のチャンクは直前の実際の音を文脈に持つ。
    pub gate_db: Option<f32>,
    /// 出力の音量を入力に合わせる割合 (0〜1)。None で無効。ゲイン = (入力の RMS ÷ 出力の RMS) ^ (1 − 値)。
    /// 公式 RVC の rms_mix_rate と同じ意味: 0 で入力の音量どおり、1 で変化なし。上限は +12 dB。
    pub level_match_rate: Option<f32>,
}

/// ノイズ対策の状態 ([`Engine::noise_state`])。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NoiseState {
    /// 直近のチャンクを変換しなかった (ゲートが閉じている)。
    pub gate_closed: bool,
    /// 作成 / reset から、変換しなかったチャンクの数。
    pub gated_chunks: u64,
    /// 直近のチャンクの音量 (dBFS。ゲートが判定に使う値。無音は −120。ゲートが無効でも測る)。
    pub level_db: f32,
    /// 音量調整が直近のチャンクの終わりで掛けていたゲイン (dB。無効、または変換しなかったときは 0)。
    pub gain_db: f32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// 引数の誤り。
    Argument(String),
    /// モデルの読み込み / エンジンの構築に失敗。
    Load(String),
    /// 実行時の失敗。
    Runtime(String),
    /// バックエンドがこのビルド / この環境で使えない、または作り直しが必要な操作。
    Unsupported(String),
}

impl Error {
    pub fn message(&self) -> &str {
        match self {
            Error::Argument(m) | Error::Load(m) | Error::Runtime(m) | Error::Unsupported(m) => m,
        }
    }
    /// "argument" / "load" / "runtime" / "unsupported"
    pub fn kind(&self) -> &'static str {
        match self {
            Error::Argument(_) => "argument",
            Error::Load(_) => "load",
            Error::Runtime(_) => "runtime",
            Error::Unsupported(_) => "unsupported",
        }
    }
    fn from_code(code: i32) -> Error {
        let message = last_error();
        match code {
            sys::RVCN_ERR_ARG => Error::Argument(message),
            sys::RVCN_ERR_LOAD => Error::Load(message),
            sys::RVCN_ERR_UNSUPPORTED => Error::Unsupported(message),
            _ => Error::Runtime(message),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rvcn {} error: {}", self.kind(), self.message())
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn last_error() -> String {
    // SAFETY: 常に NUL 終端のスレッドローカル文字列を返す。直後に複製する。
    unsafe { CStr::from_ptr(sys::rvcn_last_error(std::ptr::null())) }
        .to_string_lossy()
        .into_owned()
}

fn check(code: i32) -> Result<()> {
    if code == sys::RVCN_OK {
        Ok(())
    } else {
        Err(Error::from_code(code))
    }
}

fn c_path(path: &Path) -> Result<CString> {
    let text = path
        .to_str()
        .ok_or_else(|| Error::Argument(format!("path is not valid UTF-8: {}", path.display())))?;
    CString::new(text)
        .map_err(|_| Error::Argument(format!("path contains NUL: {}", path.display())))
}

/// エンジン (librvcn) の ABI バージョン。この crate は 7 を前提にしている。
pub fn abi_version() -> i32 {
    // SAFETY: 引数なしの純粋な関数。
    unsafe { sys::rvcn_abi_version() }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendStatus {
    pub backend: Backend,
    pub available: bool,
    /// 使えない理由 (使える場合は空)。
    pub reason: String,
}

/// 共有ライブラリをこのプロセスに先に読み込んでおく (Linux のみ。ほかの OS では [`Error::Unsupported`])。
/// 実行時に読み込むバックエンド (TensorRT) が頼るライブラリを、OS の検索パスに無い場所から使うためのもの。
/// 読み込んだものは同じ名前 (soname) の依存として使われるので、バックエンドを使う前に呼ぶ。閉じることはない。
pub fn preload_library(path: &Path) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let c = c_path(path)?;
        // SAFETY: NUL 終端のパス。返ったハンドルは閉じない (プロセスの終わりまで使う)。
        let handle = unsafe { dl::dlopen(c.as_ptr(), dl::RTLD_NOW | dl::RTLD_GLOBAL) };
        if handle.is_null() {
            return Err(Error::Unsupported(format!(
                "cannot load {}: {}",
                path.display(),
                dl::last_error()
            )));
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(Error::Unsupported(format!(
            "preloading {} is only supported on Linux",
            path.display()
        )))
    }
}

/// OS の検索パスにある共有ライブラリを読み込めるか (Linux のみ。ほかの OS では常に false)。
/// 例: `libcuda.so.1` (NVIDIA のドライバ)。確かめるだけで、読み込んだままにはしない。
pub fn library_loadable(name: &str) -> bool {
    #[cfg(target_os = "linux")]
    {
        let Ok(c) = CString::new(name) else {
            return false;
        };
        // SAFETY: NUL 終端の名前。開けたらすぐ閉じる。
        unsafe {
            let handle = dl::dlopen(c.as_ptr(), dl::RTLD_LAZY);
            if handle.is_null() {
                return false;
            }
            dl::dlclose(handle);
        }
        true
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = name;
        false
    }
}

#[cfg(target_os = "linux")]
mod dl {
    use std::ffi::{CStr, c_char, c_int, c_void};
    unsafe extern "C" {
        pub fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *mut c_char;
    }
    pub const RTLD_LAZY: c_int = 1;
    pub const RTLD_NOW: c_int = 2;
    pub const RTLD_GLOBAL: c_int = 0x100;
    pub fn last_error() -> String {
        // SAFETY: dlerror は NULL か NUL 終端の文字列を返す。直後に複製する。
        unsafe {
            let e = dlerror();
            if e.is_null() {
                String::new()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            }
        }
    }
}

/// 全バックエンドの状態。TensorRT は初回にバックエンドのライブラリの読み込みを試みる (デバイスは作らない)。
pub fn backends() -> Vec<BackendStatus> {
    Backend::ALL.into_iter().map(backend_status).collect()
}

pub fn backend_status(backend: Backend) -> BackendStatus {
    let mut reason = [0 as c_char; 1024];
    // SAFETY: 書き込み先とその長さを渡す。NUL 終端で返る。
    let ok = unsafe { sys::rvcn_backend_status(backend.id(), reason.as_mut_ptr(), reason.len()) };
    // SAFETY: 上で NUL 終端済み (初期値も 0)。
    let reason = unsafe { CStr::from_ptr(reason.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    BackendStatus {
        backend,
        available: ok == 1,
        reason,
    }
}

/// 声のモデルが学習に使った特徴抽出モデル (HuBERT base の重み)。ネットワークの形はどれも同じで、値だけが違う。
/// 変換には、声のモデルが指しているものと同じ重みを `hubert` に渡す。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Embedder {
    /// ContentVec (公式 RVC の hubert_base.pt)。.pth に記載が無いモデルもこれ。
    ContentVec,
    ChineseHubertBase,
    JapaneseHubertBase,
    KoreanHubertBase,
    Spin,
    SpinV2,
}

impl Embedder {
    pub const ALL: [Embedder; 6] = [
        Embedder::ContentVec,
        Embedder::ChineseHubertBase,
        Embedder::JapaneseHubertBase,
        Embedder::KoreanHubertBase,
        Embedder::Spin,
        Embedder::SpinV2,
    ];

    /// .pth の `embedder_model` に書かれる名前 (Applio の表記)。
    pub fn name(self) -> &'static str {
        match self {
            Embedder::ContentVec => "contentvec",
            Embedder::ChineseHubertBase => "chinese-hubert-base",
            Embedder::JapaneseHubertBase => "japanese-hubert-base",
            Embedder::KoreanHubertBase => "korean-hubert-base",
            Embedder::Spin => "spin",
            Embedder::SpinV2 => "spin-v2",
        }
    }

    pub fn from_name(name: &str) -> Option<Embedder> {
        Embedder::ALL.into_iter().find(|e| e.name() == name)
    }
}

/// 声のモデルのデコーダ (波形を作る部分)。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Vocoder {
    /// 公式 RVC の NSF-HiFiGAN。.pth に記載が無いモデルもこれ。
    HifiGan,
    /// Applio の RefineGAN。
    RefineGan,
}

impl Vocoder {
    /// .pth の `vocoder` に書かれる名前 (Applio の表記)。
    pub fn name(self) -> &'static str {
        match self {
            Vocoder::HifiGan => "HiFi-GAN",
            Vocoder::RefineGan => "RefineGAN",
        }
    }
}

/// 声のモデルの基本情報。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    pub sample_rate: u32,
    pub has_f0: bool,
    pub n_speakers: u32,
    /// 学習に使われた特徴抽出モデル。このライブラリが知らない名前 (Applio の "custom" など) は `None`。
    pub embedder: Option<Embedder>,
    pub vocoder: Vocoder,
}

/// 声のモデル (.pth) の構成だけを読む。未対応のファイル (v1 など) は [`Error::Load`]。
pub fn probe_model(synth: &Path) -> Result<ModelInfo> {
    let path = c_path(synth)?;
    let mut info = sys::rvcn_model_info::default();
    // SAFETY: path は呼び出しの間有効、info は書き込み先。
    check(unsafe { sys::rvcn_probe_model(path.as_ptr(), &mut info) })?;
    Ok(ModelInfo {
        sample_rate: info.sample_rate.max(0) as u32,
        has_f0: info.has_f0 != 0,
        n_speakers: info.n_speakers.max(0) as u32,
        embedder: usize::try_from(info.embedder)
            .ok()
            .and_then(|i| Embedder::ALL.get(i).copied()),
        vocoder: if info.vocoder == 1 {
            Vocoder::RefineGan
        } else {
            Vocoder::HifiGan
        },
    })
}

/// index ファイルの基本情報。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexInfo {
    pub vectors: u64,
    pub lists: u64,
    pub nprobe: u64,
    /// エンジンが読み込んだときに保持するメモリ (バイト)。
    pub memory_bytes: u64,
}

/// index ファイルを、ベクトルを読み込まずに検査する (種類・次元・リスト表とファイルの大きさの整合)。
/// 使えないファイル (IVF Flat 以外、768 次元以外、途中で切れている、空) は [`Error::Load`]。
pub fn probe_index(index: &Path) -> Result<IndexInfo> {
    let path = c_path(index)?;
    let mut info = sys::rvcn_index_info::default();
    // SAFETY: path は呼び出しの間有効、info は書き込み先。
    check(unsafe { sys::rvcn_probe_index(path.as_ptr(), &mut info) })?;
    Ok(IndexInfo {
        vectors: info.vectors.max(0) as u64,
        lists: info.lists.max(0) as u64,
        nprobe: info.nprobe.max(0) as u64,
        memory_bytes: info.memory_bytes.max(0) as u64,
    })
}

/// ストリーミング変換エンジン (コア API)。
pub struct Engine {
    raw: NonNull<sys::rvcn_stream>,
    info: Info,
    out: Vec<f32>,
}

// SAFETY: エンジンは内部にスレッドローカルな状態を持たず (エラー文字列だけがスレッドローカルで、呼び出し直後に複製している)、
// 呼び出しが重ならない限り別スレッドから使える。&mut self で排他される。Sync は実装しない。
unsafe impl Send for Engine {}

fn rate(v: Option<u32>, what: &str) -> Result<i32> {
    match v {
        None => Ok(0),
        Some(0) => Err(Error::Argument(format!(
            "{what} must not be 0 (use None for the default)"
        ))),
        Some(v) => i32::try_from(v).map_err(|_| Error::Argument(format!("{what} is out of range"))),
    }
}

impl Engine {
    /// エンジンを作る (モデルの読み込み、GPU はコンパイル)。
    ///
    /// TensorRT: コンパイル済みの HuBERT / RMVPE は、生きている `Engine` と条件 (GPU、ファイル、長さ、精度) が同じなら
    /// 使いまわす。声のモデルを切り替えるときは、**新しい `Engine` を作ってから古いものを drop する**と、声のモデルに
    /// 依存する部分だけの構築で済む (`info().description` の `reused=` に出る。詳細は `docs/core_api.md` 4 節)。
    pub fn new(config: &Config) -> Result<Engine> {
        if abi_version() != sys::RVCN_ABI_VERSION {
            return Err(Error::Load(format!(
                "librvcn ABI {} does not match this crate (expects {})",
                abi_version(),
                sys::RVCN_ABI_VERSION
            )));
        }
        let synth = c_path(&config.synth)?;
        let hubert = c_path(&config.hubert)?;
        let rmvpe = config.rmvpe.as_deref().map(c_path).transpose()?;
        let cache = config.cache_dir.as_deref().map(c_path).transpose()?;
        let index = config.index.as_deref().map(c_path).transpose()?;
        let causal_hubert = config.causal_hubert.as_deref().map(c_path).transpose()?;
        let cpus: Vec<i32> = config.cpus.iter().map(|&c| c as i32).collect();
        let int = |v: u32, what: &str| {
            i32::try_from(v).map_err(|_| Error::Argument(format!("{what} is out of range")))
        };
        // SAFETY: 構造体は rvcn.h と同じレイアウト (サイズは下で照合)。ポインタは rvcn_stream_create の間だけ参照される。
        let raw = unsafe {
            let mut c: sys::rvcn_stream_config = std::mem::zeroed();
            sys::rvcn_stream_config_init(&mut c);
            if c.struct_size as usize != std::mem::size_of::<sys::rvcn_stream_config>() {
                return Err(Error::Load(
                    "rvcn_stream_config size mismatch (header and FFI declaration differ)".into(),
                ));
            }
            c.backend = config.backend.id();
            c.synth_path = synth.as_ptr();
            c.hubert_path = hubert.as_ptr();
            c.rmvpe_path = rmvpe.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
            c.cache_dir = cache.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
            c.in_sample_rate = rate(config.in_sample_rate, "in_sample_rate")?;
            c.out_sample_rate = rate(config.out_sample_rate, "out_sample_rate")?;
            c.chunk_sec = config.chunk_sec;
            c.context_sec = config.context_sec;
            c.crossfade_sec = config.crossfade_sec;
            c.sola_sec = config.sola_sec;
            c.pitch_shift = config.pitch_shift;
            c.speaker_id = int(config.speaker_id, "speaker_id")?;
            c.index_path = index.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
            c.index_ratio = config.index_ratio;
            c.protect = config.protect;
            c.f0_mode = match config.f0_mode {
                F0Mode::Rolling => sys::RVCN_F0_ROLLING,
                F0Mode::Full => sys::RVCN_F0_FULL,
            };
            c.precision = match config.precision {
                Precision::Default => 0,
                Precision::Fp32 => 1,
                Precision::Fp16 => 2,
            };
            c.device = match config.device {
                Some(v) => int(v, "device")?,
                None => -1,
            };
            c.threads = int(config.threads, "threads")?;
            if !cpus.is_empty() && cpus.len() >= config.threads as usize {
                c.cpus = cpus.as_ptr();
                c.n_cpus = c.threads;
            }
            c.spin_us = match config.spin_us {
                Some(v) => int(v, "spin_us")?,
                None => -1,
            };
            c.seed = config.seed.unwrap_or(0);
            c.lite_mode = match config.lite_mode {
                LiteMode::Original => sys::RVCN_LITE_MODE_ORIGINAL,
                LiteMode::Lite1 => sys::RVCN_LITE_MODE_1,
                LiteMode::Lite2 => sys::RVCN_LITE_MODE_2,
            };
            c.causal_hubert_path = causal_hubert
                .as_ref()
                .map_or(std::ptr::null(), |p| p.as_ptr());
            let mut raw = std::ptr::null_mut();
            let code = sys::rvcn_stream_create(&c, &mut raw);
            if code != sys::RVCN_OK {
                return Err(Error::from_code(code));
            }
            NonNull::new(raw)
                .ok_or_else(|| Error::Load("rvcn_stream_create returned NULL".into()))?
        };
        let info = match Self::read_info(raw, config.backend) {
            Ok(info) => info,
            Err(e) => {
                // SAFETY: raw は有効で、ここでだけ解放する。
                unsafe { sys::rvcn_stream_destroy(raw.as_ptr()) };
                return Err(e);
            }
        };
        // 1 チャンクずつ渡す使い方では、以後の変換で確保が起きない大きさ
        let out = Vec::with_capacity(info.chunk_out_samples * 2 + 16);
        Ok(Engine { raw, info, out })
    }

    fn read_info(raw: NonNull<sys::rvcn_stream>, backend: Backend) -> Result<Info> {
        // SAFETY: raw は有効。info は書き込み先 (全ビット 0 が有効な値)。
        let info = unsafe {
            let mut i: sys::rvcn_stream_info = std::mem::zeroed();
            check(sys::rvcn_stream_get_info(raw.as_ptr(), &mut i))?;
            i
        };
        let description = {
            let bytes: Vec<u8> = info
                .description
                .iter()
                .take_while(|&&c| c != 0)
                .map(|&c| c as u8)
                .collect();
            String::from_utf8_lossy(&bytes).into_owned()
        };
        Ok(Info {
            backend,
            model_sample_rate: info.model_sample_rate.max(0) as u32,
            in_sample_rate: info.in_sample_rate.max(0) as u32,
            out_sample_rate: info.out_sample_rate.max(0) as u32,
            has_f0: info.has_f0 != 0,
            n_speakers: info.n_speakers.max(0) as u32,
            speaker_needs_rebuild: info.speaker_needs_rebuild != 0,
            window_samples: info.window_samples.max(0) as usize,
            chunk_in_samples: info.chunk_in_samples.max(0) as usize,
            chunk_out_samples: info.chunk_out_samples.max(0) as usize,
            chunk_sec: info.chunk_sec,
            context_sec: info.context_sec,
            crossfade_sec: info.crossfade_sec,
            sola_sec: info.sola_sec,
            lite_mode: match info.lite_mode {
                sys::RVCN_LITE_MODE_1 => LiteMode::Lite1,
                sys::RVCN_LITE_MODE_2 => LiteMode::Lite2,
                _ => LiteMode::Original,
            },
            join_crossfade_sec: info.join_crossfade_sec,
            causal_hubert: info.causal_hubert != 0,
            latency_sec: info.latency_sec,
            resample_delay_in_sec: info.resample_delay_in_sec,
            resample_delay_out_sec: info.resample_delay_out_sec,
            build_ms: info.build_ms,
            description,
            index_loaded: info.index_loaded != 0,
            index_vectors: info.index_vectors.max(0) as u64,
            index_lists: info.index_lists.max(0) as u64,
            index_bytes: info.index_bytes.max(0) as u64,
            index_load_ms: info.index_load_ms,
            index_queries: info.index_queries.max(0) as u32,
        })
    }

    pub fn info(&self) -> &Info {
        &self.info
    }

    fn len_i32(n: usize, what: &str) -> Result<i32> {
        i32::try_from(n).map_err(|_| Error::Argument(format!("{what} is too long for one call")))
    }

    /// `input`: 入力レートのモノラル、任意の長さ (空でもよい)。戻り値: 変換できた分すべて (出力レート。まだチャンクが
    /// たまっていなければ空)。次の呼び出しまで有効。入力で完成したチャンクはすべてこの呼び出しの中で変換するので、
    /// 呼び出しの時間は完成したチャンク数に比例する。1 チャンク以下ずつ渡す使い方では確保は行わない。
    pub fn process(&mut self, input: &[f32]) -> Result<&[f32]> {
        let n_in = Self::len_i32(input.len(), "input")?;
        let bound = self.output_bound(input.len());
        let cap = Self::len_i32(bound, "output")?;
        self.out.resize(bound, 0.0);
        let mut n_out = 0i32;
        // SAFETY: raw は有効。input は n_in 個、out は cap 個の長さ。&mut self で排他。
        let code = unsafe {
            sys::rvcn_stream_process(
                self.raw.as_ptr(),
                input.as_ptr(),
                n_in,
                self.out.as_mut_ptr(),
                cap,
                &mut n_out,
            )
        };
        if code != sys::RVCN_OK {
            self.out.clear();
            return Err(Error::from_code(code));
        }
        self.out.truncate(n_out.max(0) as usize);
        Ok(&self.out)
    }

    /// [`Engine::process`] と同じだが、呼び出し側のバッファに書く。戻り値: 書いたサンプル数。
    /// `output` に入りきらない分はエンジンが保持し、次の呼び出しで先に返る (`input` を空にすれば取り出しだけになる)。
    pub fn process_into(&mut self, input: &[f32], output: &mut [f32]) -> Result<usize> {
        let n_in = Self::len_i32(input.len(), "input")?;
        let cap = output.len().min(i32::MAX as usize) as i32;
        let mut n_out = 0i32;
        // SAFETY: 長さは上のとおり。
        check(unsafe {
            sys::rvcn_stream_process(
                self.raw.as_ptr(),
                input.as_ptr(),
                n_in,
                output.as_mut_ptr(),
                cap,
                &mut n_out,
            )
        })?;
        Ok(n_out.max(0) as usize)
    }

    /// 入力の終わり: ここまでの入力に対応する出力がすべて出るだけの無音を足して変換し、残りの出力をすべて返す
    /// (足した無音は [`Position::input_samples`] に数える)。その後も続けて使える。
    pub fn flush(&mut self) -> Result<&[f32]> {
        self.out.clear();
        let mut n_out = 0i32;
        // SAFETY: 容量 0 で呼ぶ (変換だけ行い、出力はエンジンに残る)。
        check(unsafe {
            sys::rvcn_stream_flush(self.raw.as_ptr(), std::ptr::null_mut(), 0, &mut n_out)
        })?;
        self.process(&[])
    }

    /// いま `n_in` サンプルを渡したときに受け取れる出力サンプル数 (保持中の出力を含む)。
    pub fn output_bound(&self, n_in: usize) -> usize {
        // SAFETY: raw は有効。
        unsafe {
            sys::rvcn_stream_output_bound(self.raw.as_ptr(), n_in.min(i64::MAX as usize) as i64)
        }
        .max(0) as usize
    }

    pub fn position(&self) -> Position {
        let mut p = sys::rvcn_stream_position::default();
        // SAFETY: raw は有効。p は書き込み先。
        unsafe { sys::rvcn_stream_get_position(self.raw.as_ptr(), &mut p) };
        Position {
            input_samples: p.input_samples.max(0) as u64,
            output_samples: p.output_samples.max(0) as u64,
            chunks: p.chunks.max(0) as u64,
            input_end: p.input_end.max(0) as u64,
            buffered_input: p.buffered_input.max(0) as u64,
            pending_output: p.pending_output.max(0) as u64,
        }
    }

    /// 過去の音声に依存する状態をすべて消す: ためた入力・未渡しの出力・周波数変換の状態・窓・F0 の履歴・
    /// クロスフェードの持ち越し・サンプル数 (入力元を切り替えたときなど)。設定は残る。
    pub fn reset(&mut self) -> Result<()> {
        // SAFETY: raw は有効。
        check(unsafe { sys::rvcn_stream_reset(self.raw.as_ptr()) })
    }

    /// 入力 / 出力のレートを変える (None: 既定)。モデルは作り直さない。[`Engine::reset`] と同じく状態を消す。
    pub fn set_sample_rates(
        &mut self,
        in_sample_rate: Option<u32>,
        out_sample_rate: Option<u32>,
    ) -> Result<()> {
        let (i, o) = (
            rate(in_sample_rate, "in_sample_rate")?,
            rate(out_sample_rate, "out_sample_rate")?,
        );
        // SAFETY: raw は有効。
        check(unsafe { sys::rvcn_stream_set_sample_rates(self.raw.as_ptr(), i, o) })?;
        self.info = Self::read_info(self.raw, self.info.backend)?;
        let want = self.info.chunk_out_samples * 2 + 16;
        self.out.clear();
        self.out.reserve(want);
        Ok(())
    }

    /// 次のチャンクから有効。F0 なしのモデルでは効果なし。
    pub fn set_pitch_shift(&mut self, semitones: f32) -> Result<()> {
        // SAFETY: raw は有効。
        check(unsafe { sys::rvcn_stream_set_pitch_shift(self.raw.as_ptr(), semitones) })
    }

    /// 話者 ID の変更。GPU バックエンドでは [`Error::Unsupported`] (作り直しが必要。`info().speaker_needs_rebuild`)。
    pub fn set_speaker_id(&mut self, speaker_id: u32) -> Result<()> {
        let speaker = i32::try_from(speaker_id)
            .map_err(|_| Error::Argument("speaker_id is out of range".into()))?;
        // SAFETY: raw は有効。
        check(unsafe { sys::rvcn_stream_set_speaker_id(self.raw.as_ptr(), speaker) })
    }

    /// index の混合率 (0〜1) と protect (0〜0.5)。次のチャンクから有効。index なしのエンジンでは受け付けるが効果なし。
    pub fn set_index(&mut self, index_ratio: f32, protect: f32) -> Result<()> {
        // SAFETY: raw は有効。
        check(unsafe { sys::rvcn_stream_set_index(self.raw.as_ptr(), index_ratio, protect) })
    }

    /// ノイズ対策の設定。次のチャンクから有効。
    pub fn set_noise(&mut self, noise: &NoiseConfig) -> Result<()> {
        let mut c = sys::rvcn_noise_config::default();
        // SAFETY: c は書き込み先。
        unsafe { sys::rvcn_noise_config_init(&mut c) };
        if let Some(hz) = noise.highpass_hz {
            (c.highpass, c.highpass_hz) = (1, hz);
        }
        if let Some(hz) = noise.lowpass_hz {
            (c.lowpass, c.lowpass_hz) = (1, hz);
        }
        if let Some(db) = noise.gate_db {
            (c.gate, c.gate_db) = (1, db);
        }
        if let Some(rate) = noise.level_match_rate {
            (c.level_match, c.level_match_rate) = (1, rate);
        }
        // SAFETY: raw は有効。c は呼び出しの間だけ参照される。
        check(unsafe { sys::rvcn_stream_set_noise(self.raw.as_ptr(), &c) })
    }

    pub fn noise_state(&self) -> NoiseState {
        let mut st = sys::rvcn_noise_state::default();
        // SAFETY: raw は有効。st は書き込み先。
        unsafe { sys::rvcn_stream_get_noise_state(self.raw.as_ptr(), &mut st) };
        NoiseState {
            gate_closed: st.gate_closed != 0,
            gated_chunks: st.gated_chunks.max(0) as u64,
            level_db: st.level_db,
            gain_db: st.gain_db,
        }
    }

    /// 直近のチャンクでの index 検索 + 混合の時間 (ms)。検索しなかったときは 0。
    pub fn index_ms(&self) -> f64 {
        // SAFETY: raw は有効。
        unsafe { sys::rvcn_stream_index_ms(self.raw.as_ptr()) }
    }

    /// 直近のチャンクでの周波数変換 (入力側 + 出力側) の時間 (ms)。変換なしなら 0。
    pub fn resample_ms(&self) -> f64 {
        // SAFETY: raw は有効。
        unsafe { sys::rvcn_stream_resample_ms(self.raw.as_ptr()) }
    }

    pub fn times(&self) -> Times {
        let mut t = sys::rvcn_times::default();
        // SAFETY: raw は有効。t は書き込み先。
        unsafe { sys::rvcn_stream_get_times(self.raw.as_ptr(), &mut t) };
        Times {
            hubert_ms: t.hubert_ms,
            f0_ms: t.f0_ms,
            synth_ms: t.synth_ms,
            total_ms: t.total_ms,
            calls: t.calls,
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: raw は rvcn_stream_create が返したもので、ここでだけ解放する。
        unsafe { sys::rvcn_stream_destroy(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine").field("info", &self.info).finish()
    }
}
