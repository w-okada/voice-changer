//! server-core の状態機械。REST などの制御側は「望む状態」(モデル・設定・経路・動作中か) を書き換えるだけで、
//! 専用の変換スレッドがそれに合わせてエンジンと音声経路を作り直し、チャンクごとの変換を回す。
//! エンジンと音声デバイスは変換スレッドだけが持つ (どちらも他スレッドと共有しない)。
//!
//! 変換はすべてコア API ([`rvcn::Engine`]) を通す。入出力の周波数変換もコア API の中で行う:
//! エンジンの入力レート = デバイスのレート (マイク) かクライアントのレート (ストリームポート)、出力レートも同様。
//! この層は、入力レートのまま 1 チャンク分ずつエンジンに渡し、返ってきた出力レートの音声をそのまま出力先へ渡す。
use crate::{
    cache,
    device::{self, AudioShared, Capture, Render},
    error::{ServerCoreError, ServerCoreResult},
    logging::Burst,
    models::{ModelMeta, ModelStore, write_atomic},
    os::{self, Affinity, ProcessPriority, SleepInhibitor, ThreadPriority},
    port::{StreamPort, Take},
    resample::Resampler,
    reset,
    ring::{self, Consumer, Producer},
    samples::{self, SampleProgress, SampleSpec, SampleState},
    settings::{self, Effect, GlobalSettings, ModelSettings, SettingsView},
    shared::{SharedModels, SharedOptions, SharedState, SharedStatus},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

#[derive(Clone, Debug)]
pub struct ServerCoreOptions {
    /// モデルと状態を置く場所。
    pub data_dir: PathBuf,
    /// 共用モデル。
    pub hubert: PathBuf,
    pub rmvpe: PathBuf,
    /// AstraF0 (`astraf0.pt`) の場所を明示する。None なら `<data-dir>/shared/astraf0.pt` (自動で取得する)。
    pub astraf0: Option<PathBuf>,
    /// 因果的 HuBERT のファイル (軽量化モード 2 が使う) の場所を明示する。None なら、軽量化モード 2 が選ばれたときに
    /// 自動で取得する (`<data-dir>/shared/causal_hubert/`)。明示したファイルは取得も照合もせず、データの初期化の対象にも
    /// しない。明示した場所にファイルが無ければ、軽量化モード 2 は選べない。
    pub causal_hubert: Option<PathBuf>,
    /// GPU バックエンドのコンパイル結果の置き場 (None: data_dir/cache)。
    pub cache_dir: Option<PathBuf>,
    /// 音声デバイスを開くレートと周期。レートは Linux (ALSA) でだけ使う: Windows (WASAPI 共有モード) と macOS
    /// (CoreAudio) ではデバイスの現在の形式のまま開き、エンジン (コア API) の周波数変換に任せる。
    pub device_rate: u32,
    pub device_period_ms: u32,
    /// 変換スレッドの優先度。
    pub thread_priority: ThreadPriority,
    /// プロセスの優先度 (Windows)。既定の auto は、CPU バックエンドで変換している間だけ HIGH にする。
    pub process_priority: ProcessPriority,
    /// 共用モデル (HuBERT / AstraF0 / RMVPE) の自動取得など。
    pub shared: SharedOptions,
    /// Linux: デバイスの一覧に、機器ごとの「共有 / 直接」に加えて ALSA の PCM をすべて出す (上級者向け)。
    pub all_audio_devices: bool,
}

/// エンジンに渡す音高の推定方法。選ばれたほう (`f0_estimator`) のファイルがまだ使えない間 (取得中、取得の失敗) は、
/// もう一方が使えればそれにする。
fn engine_f0_estimator(selected: &str, astraf0_ready: bool, rmvpe_ready: bool) -> &'static str {
    match (selected == "rmvpe", astraf0_ready, rmvpe_ready) {
        (true, true, false) => "astraf0",
        (false, false, true) => "rmvpe",
        (true, ..) => "rmvpe",
        (false, ..) => "astraf0",
    }
}

/// 軽量化モード 2 (`lite_mode` = "lite2") を選べるか。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Lite2Status {
    pub available: bool,
    /// 選べない理由: "file_not_found" = 明示した場所に因果的 HuBERT のファイルが無い。選べるなら null
    /// (場所を明示していなければ、選んだときに自動で取得するので、いつでも選べる。取得の状態は
    /// `status.shared_models.causal_huberts`)。
    pub reason: Option<&'static str>,
    /// 理由の説明 (英語)。選べるなら null。
    pub message: Option<String>,
}

impl Shared {
    /// 共用モデルの状態から、自動で取得する因果的 HuBERT が使えるかを写す。変わったら、変換スレッドに構成を見直させる
    /// (取得が終われば、軽量化モード 1 で動いていたエンジンを軽量化モード 2 で作り直す)。
    fn note_causal_huberts(&self, sm: &SharedStatus) {
        let ready = sm
            .causal_hubert("lite2")
            .is_some_and(|f| f.state == SharedState::Ready);
        if self.causal_ready.swap(ready, Ordering::AcqRel) != ready {
            self.desired.lock().unwrap().generation += 1;
            self.wake.notify_all();
        }
    }

    /// 音高の推定に使うファイルが使えるかを写す。変わったら、変換スレッドに構成を見直させる
    /// (取得が終われば、もう一方で動いていたエンジンを、選ばれた推定方法で作り直す)。
    fn note_f0(&self, sm: &SharedStatus) {
        let ready = [&sm.astraf0, &sm.rmvpe].map(|f| f.state == SharedState::Ready);
        let mut now = self.f0_ready.lock().unwrap();
        if *now != ready {
            *now = ready;
            drop(now);
            self.desired.lock().unwrap().generation += 1;
            self.wake.notify_all();
        }
    }

    /// エンジンに渡す音高の推定方法 ([`engine_f0_estimator`])。
    fn f0_estimator(&self, selected: &str) -> &'static str {
        let [astraf0, rmvpe] = *self.f0_ready.lock().unwrap();
        engine_f0_estimator(selected, astraf0, rmvpe)
    }

    /// `lite_mode` の因果的 HuBERT の場所 (明示した場所、または自動で取得する場所)。ほかのモードでは None。
    fn causal_hubert_path(&self, lite_mode: &str) -> Option<PathBuf> {
        let o = &self.opts;
        let (explicit, _) = o.causal_hubert_for(lite_mode)?;
        if explicit.is_some() {
            return explicit.clone();
        }
        let specs = o
            .shared
            .test_causal_hubert_specs
            .clone()
            .unwrap_or_else(crate::shared::causal_hubert_specs);
        let spec = specs.iter().find(|s| s.name == lite_mode)?;
        let dir = o
            .shared
            .causal_hubert_dir
            .clone()
            .unwrap_or_else(|| crate::shared::causal_hubert_dir(&o.data_dir));
        Some(dir.join(std::path::Path::new(spec.file).file_name()?))
    }

    /// `lite_mode` の因果的 HuBERT がいま使えるか。場所を明示しているときは、ファイルの有無。
    fn causal_hubert_ready(&self, lite_mode: &str) -> bool {
        match self.opts.causal_hubert_for(lite_mode) {
            Some((Some(path), _)) => path.is_file(),
            Some((None, _)) => self.causal_ready.load(Ordering::Acquire),
            None => false,
        }
    }
}

impl ServerCoreOptions {
    /// AstraF0 のファイルの場所 (明示した場所、または自動で取得する場所)。
    pub fn astraf0_path(&self) -> PathBuf {
        self.astraf0
            .clone()
            .unwrap_or_else(|| self.data_dir.join("shared").join("astraf0.pt"))
    }

    /// 軽量化モード 2 を選べるか。場所を明示しているときは、呼ぶたびにファイルの有無を見る。
    pub fn lite2_status(&self) -> Lite2Status {
        let (reason, message) = match &self.causal_hubert {
            Some(p) if !p.is_file() => (
                "file_not_found",
                format!(
                    "lite_mode lite2 needs the causal HuBERT file, but the file given with --causal-hubert is not found: {}",
                    p.display()
                ),
            ),
            _ => {
                return Lite2Status {
                    available: true,
                    reason: None,
                    message: None,
                };
            }
        };
        Lite2Status {
            available: false,
            reason: Some(reason),
            message: Some(message),
        }
    }

    /// `lite_mode` が因果的 HuBERT を使うモードなら、そのファイルの場所と、選べるか。ほかのモードでは None。
    fn causal_hubert_for(&self, lite_mode: &str) -> Option<(&Option<PathBuf>, Lite2Status)> {
        (lite_mode == "lite2").then(|| (&self.causal_hubert, self.lite2_status()))
    }
}

/// 設定がこの組み合わせのとき、因果的 HuBERT を使うか: 軽量化モード 2、CPU バックエンド、ContentVec で学習された
/// 声のモデル (因果的 HuBERT は ContentVec 用で、GPU バックエンドでは使わない)。
fn uses_causal_hubert(lite_mode: &str, backend: &str, embedder: &str) -> bool {
    lite_mode == "lite2" && backend == "cpu" && embedder == "contentvec"
}

/// エンジンに渡す軽量化モード。因果的 HuBERT を使わない組み合わせ ([`uses_causal_hubert`]) と、そのファイルがまだ
/// 使えない間 (取得中、取得の失敗) は、lite2 の代わりに lite1 を渡す。
fn engine_lite_mode<'a>(
    lite_mode: &'a str,
    backend: &str,
    embedder: &str,
    causal_ready: bool,
) -> &'a str {
    if lite_mode == "lite2" && !(uses_causal_hubert(lite_mode, backend, embedder) && causal_ready) {
        "lite1"
    } else {
        lite_mode
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InputKind {
    /// 音声デバイス (マイク)。
    Mic,
    /// ストリームポート (WebSocket)。
    Ws,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OutputKind {
    Speaker,
    Ws,
}

/// 音声の経路。入力と出力は独立に選べる。
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Route {
    pub input: InputKind,
    pub output: OutputKind,
    /// デバイスの ID か名前の一部 (null: "default")。
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    /// モニタ出力のデバイス (ID か名前の一部)。null: モニタなし。
    /// 変換後の音声を、主の出力 (スピーカー / ws) とは別のデバイスにも同時に流す (自分の声をヘッドホンで確かめる用)。
    #[serde(default)]
    pub monitor_device: Option<String>,
    /// 入力 / 出力のデバイスを排他モードで開く (Windows の WASAPI。ほかの OS では無視する)。
    /// 遅延が短くなる代わりに、開いている間はほかのアプリがそのデバイスを使えない。入力と出力は別のデバイスなので、
    /// 別々に選べる (片方だけほかのアプリと共用する使い方ができる)。モニタ出力は常に共有モード。
    #[serde(default)]
    pub input_exclusive: bool,
    #[serde(default)]
    pub output_exclusive: bool,
}

impl Route {
    /// 主の経路 (入力と出力) が同じか。モニタだけの変更では、主の経路を開き直さない。
    fn same_main(&self, other: &Route) -> bool {
        self.input == other.input
            && self.output == other.output
            && self.input_device == other.input_device
            && self.output_device == other.output_device
            && self.input_exclusive == other.input_exclusive
            && self.output_exclusive == other.output_exclusive
    }
}

impl Default for Route {
    fn default() -> Self {
        Route {
            input: InputKind::Ws,
            output: OutputKind::Ws,
            input_device: None,
            output_device: None,
            monitor_device: None,
            input_exclusive: false,
            output_exclusive: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Stopped,
    /// エンジンの構築中 / 経路の切り替え中。
    Loading,
    Running,
    /// 構築か経路の確立に失敗して止まった (last_error 参照)。
    Error,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct EngineStatus {
    pub model: String,
    pub backend: String,
    pub description: String,
    /// 声のモデルのレート。
    pub sample_rate: u32,
    /// エンジンの入力 / 出力のレート (経路と接続中のクライアントで決まる。周波数変換はエンジンの中)。
    pub in_sample_rate: u32,
    pub out_sample_rate: u32,
    pub has_f0: bool,
    pub n_speakers: u32,
    /// エンジンの構築にかかった時間 (モデルの読み込みを含む)。
    pub build_ms: f64,
    /// エンジンが加える遅延 (秒) = クロスフェード + SOLA + 周波数変換の遅延 (`resample_delay_sec`)。
    pub latency_sec: f64,
    /// 入力側 + 出力側の周波数変換の群遅延 (秒。どちらも変換なしなら 0)。
    pub resample_delay_sec: f64,
    /// このエンジンのチャンク長 (秒)。
    pub chunk_sec: f64,
    /// 特徴を因果的 HuBERT で計算しているか。`lite_mode` が "lite2" でも、ContentVec 以外の特徴抽出モデルで
    /// 学習された声のモデルと、GPU バックエンドでは false (軽量化モード 1 と同じ動作)。
    pub causal_hubert: bool,
    /// 音高の推定に使っているもの ("astraf0" / "rmvpe"。F0 なしのモデルでは null)。選ばれたほうのファイルがまだ使えない間は、
    /// 設定 `f0_estimator` と違うことがある。
    pub f0_estimator: Option<String>,
    /// このエンジンが読み込んでいる index (読み込んでいなければ null。モデルに index があっても、GPU バックエンドで
    /// `index_ratio` が 0 の間は読み込まない)。
    pub index: Option<EngineIndexStatus>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct EngineIndexStatus {
    pub vectors: u64,
    pub lists: u64,
    /// 保持しているメモリ (バイト)。
    pub memory_bytes: u64,
    /// 読み込みにかかった時間 (`build_ms` に含まれる)。
    pub load_ms: f64,
    /// 1 チャンクあたりの検索数 (出力に届く HuBERT フレームの数)。
    pub queries_per_block: u32,
}

#[derive(Clone, Debug, Serialize, PartialEq, Default)]
pub struct PerfStatus {
    /// 現在のエンジン / 経路になってから変換したブロック数。
    pub blocks: u64,
    /// 直近 (最大 512 ブロック) の 1 ブロックあたり処理時間 (変換 (周波数変換を含む) + 出力渡し)。
    pub proc_ms_p50: f64,
    pub proc_ms_p99: f64,
    pub proc_ms_max: f64,
    pub proc_ms_last: f64,
    /// 直近のブロックでの index 検索 + 混合の時間 (proc_ms に含まれる。検索しなかったブロックは 0)。
    pub index_ms_last: f64,
    /// 直近のブロックでの周波数変換 (入力側 + 出力側) の時間 (proc_ms に含まれる。変換なしなら 0)。
    pub resample_ms_last: f64,
    /// 処理時間がチャンク長を超えたブロック数。
    pub deadline_misses: u64,
    /// 滞留超過で捨てた入力 (ms)。
    pub input_dropped_ms: f64,
    /// デバイス入力の取りこぼし回数 / デバイス出力の不足回数。
    pub device_in_overruns: u64,
    pub device_out_underruns: u64,
    /// デバイス出力がたまりすぎて、古い分を捨てた回数 (出力デバイスの時計が入力より遅い)。
    pub device_out_overruns: u64,
    /// モニタ出力の不足回数 (デバイスが音を要求したときに足りなかった) と、たまりすぎて捨てた回数。
    pub monitor_underruns: u64,
    pub monitor_overruns: u64,
    /// 直近ブロックで、モニタ出力へ渡すのにかかった時間 (レートの変換を含む。`proc_ms` に含まれる)。
    pub monitor_ms_last: f64,
    /// 変換の順番を待っている入力の量 (ms)。マイク: デバイスから届いて、まだ変換に回っていない分 (1 ブロック取り出した後)。
    pub input_queue_ms: f64,
    /// スピーカーへ渡して、まだデバイスが取り出していない出力の量 (ms。このブロックを渡す前)。
    pub output_queue_ms: f64,
    /// 音声デバイスが報告する遅れ (ms。cpal の時刻印から: 入力 = 取り込みからコールバックまで、出力 = コールバックから再生まで)。
    /// 報告しないデバイスでは 0。
    pub device_in_delay_ms: f64,
    pub device_out_delay_ms: f64,
}

/// ノイズ対策の状態 (直近のブロック)。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct NoiseStatus {
    /// ノイズゲートが閉じている (直近のブロックを変換せず、無音を出した)。
    pub gate_closed: bool,
    /// 現在のエンジンになってから、変換しなかったブロックの数。
    pub gated_blocks: u64,
    /// ノイズゲートが見ている入力の音量 (dBFS。入力ゲインとフィルタの後で、10 ms ごとの RMS の最大。無音は -120)。
    /// しきい値 `noise_gate_db` を決める目安になる。ノイズ対策が無効でも測る。変換していない間 (素通しを含む) は -120。
    pub level_db: f32,
    /// 音量調整が掛けているゲイン (dB。無効なら 0)。
    pub gain_db: f32,
}

impl Default for NoiseStatus {
    fn default() -> Self {
        NoiseStatus {
            gate_closed: false,
            gated_blocks: 0,
            level_db: -120.0,
            gain_db: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Status {
    pub state: State,
    /// 変わるたびに増える (状態通知の差分検出用)。
    pub revision: u64,
    pub model: Option<String>,
    pub engine: Option<EngineStatus>,
    pub route: Route,
    /// 実際に開いているデバイス (デバイス経路のときだけ)。
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    pub perf: PerfStatus,
    /// 直近ブロックのピーク (dBFS、無音は -120)。
    pub input_level_db: f32,
    pub output_level_db: f32,
    pub noise: NoiseStatus,
    pub ws: Option<crate::port::PortStatus>,
    pub last_error: Option<String>,
    /// プロセスの実際の優先度クラス ("normal" / "high"。Windows 以外は常に "normal")。
    pub process_priority: String,
    /// 優先度を変えられなかったときの警告 (変換は続ける)。
    pub process_priority_warning: Option<String>,
    /// システムのアイドルスリープを抑止しているか (設定 `prevent_sleep` が有効で、変換が動いている間だけ true)。
    pub sleep_inhibited: bool,
    /// 抑止を取れなかったときの警告 (変換は続ける)。
    pub sleep_inhibit_warning: Option<String>,
    /// 共用モデル (HuBERT / AstraF0 / RMVPE) の状態 (取得の進み具合)。
    pub shared_models: SharedStatus,
    /// 開いているモニタ出力のデバイス (モニタなし、または開けなかったときは null)。
    pub monitor_device: Option<String>,
    /// モニタ出力を開けなかった / 途中で止まったときの警告 (変換と主の出力は続ける)。
    pub monitor_warning: Option<String>,
    /// 音声デバイスを開けずに止まったときの詳細 (種別 `kind`、向き、デバイス、勧める代替 `suggest`)。開けたら null。
    pub device_error: Option<device::DeviceError>,
    /// モニタ出力を開けなかったときの詳細 (同じ形)。
    pub monitor_error: Option<device::DeviceError>,
    /// 入力 / 出力を排他モードで開いているときの構成 (形式、周期、バッファ長)。共有モードや、開いていない間は null。
    pub input_exclusive: Option<device::ExclusiveInfo>,
    pub output_exclusive: Option<device::ExclusiveInfo>,
    /// 取得中 / 失敗したサンプルモデルの進み具合 (何もしていないものは入らない。一覧は `GET /samples`)。
    pub samples: Vec<SampleProgress>,
    /// GPU 用ライブラリ (TensorRT バックエンドが頼る NVIDIA のライブラリ) の状態。Linux (x86-64) 以外では null。
    pub gpu_runtime: Option<crate::gpu_runtime::GpuRuntimeStatus>,
    /// モデルの一覧 (追加・編集・削除・並べ替え) が変わるたびに増える。変わったら、クライアントは一覧を読み直す。
    pub models_rev: u64,
    /// エンジンを作っている間だけ入る: いつ始めたかと、**見込み**の所要時間 (進み具合そのものは測れない)。
    pub build: Option<BuildStatus>,
    /// データの初期化 (`POST /reset`) のたびに増える。変わったら、クライアントはモデルの一覧や設定を読み直す。
    pub data_epoch: u64,
}

/// エンジンの構築の見込み。コア API は進み具合を出さないので、同じ条件での前回の実績 (無ければバックエンドごとの初期値) を出す。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct BuildStatus {
    /// 構築を始めた時刻 (UNIX ミリ秒)。
    pub started_unix_ms: u64,
    /// 見込みの所要時間 (ms)。実際はこれより長いことも短いこともある。
    pub expected_ms: u64,
    /// "loading" = エンジンを作っている / "opening_devices" = 音声デバイスを開いている。
    pub stage: &'static str,
    /// 時間がかかる理由: "compile" = GPU 向けのコンパイルが要る見込み (TensorRT でキャッシュが無い)。無ければ null。
    pub reason: Option<&'static str>,
    /// 見込みが過去の実績に基づくか (false: 初期値)。
    pub measured: bool,
}

/// HuBERT / RMVPE の段をストリームの間で使いまわすバックエンドか。
fn reuses_stages(backend: &str) -> bool {
    matches!(backend, "tensorrt" | "rocm")
}

/// 見込みの初期値 (ms)。同じ条件での実績がまだ無いときに使う、控えめな値。
fn default_build_ms(backend: &str, cached: bool) -> u64 {
    match (backend, cached) {
        ("cpu", _) => 500,
        ("tensorrt", true) => 2000,
        ("tensorrt", false) => 9000,
        ("rocm", _) => 2000,
        ("directml", _) => 3000,
        ("metal", _) => 5000,
        _ => 3000,
    }
}

/// 構築時間の実績の置き場 (条件 → 直近の ms)。
const BUILD_TIMES_FILE: &str = "build_times.json";

fn load_build_times(data_dir: &std::path::Path) -> HashMap<String, u64> {
    std::fs::read(data_dir.join(BUILD_TIMES_FILE))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

/// 主の出力とモニタが同じ機器を取り合わないか。Err: 使えない組み合わせ (理由)。Ok(Some): 使えるが注意が要る。
/// Linux では別名 (`hw:CARD=2` / `plughw:` / `sysdefault:` …) と「共有 → 既定のシンク」を解決して、機器で比べる。
fn output_conflict(route: &Route) -> Result<Option<String>, String> {
    let Some(monitor) = route.monitor_device.as_deref() else {
        return Ok(None);
    };
    if route.output != OutputKind::Speaker {
        return Ok(None);
    }
    #[cfg(target_os = "linux")]
    {
        crate::audio_map::read_system().check_outputs(route.output_device.as_deref(), monitor)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let output = route.output_device.as_deref().unwrap_or("default");
        if monitor == output {
            return Err("the monitor output must differ from the main output device".into());
        }
        // 排他モードの出力は、別の指定の仕方 (既定 / 名前の一部) で同じデバイスを指していても、モニタからは開けない
        #[cfg(windows)]
        if route.output_exclusive && device::same_output_endpoint(output, monitor) {
            return Err(
                "the monitor output must differ from the main output device (the main output is opened in exclusive mode)"
                    .into(),
            );
        }
        Ok(None)
    }
}

#[derive(Clone)]
struct Desired {
    running: bool,
    model: Option<String>,
    /// 選択中のモデルの取り込み時刻。ID はモデルを消すと空き、別のモデルが使うことがあるので、ID と組で見分ける。
    model_created: u64,
    /// 選択中のモデルの設定 (モデル未選択の間は既定値で、使われない)。
    model_settings: ModelSettings,
    /// 選択中のモデルの index の版 (index が無ければ None)。変わるとエンジンを作り直す。
    index_rev: Option<u64>,
    /// 選択中のモデルの特徴抽出モデル。変わるとエンジンを作り直す。
    embedder: String,
    global: GlobalSettings,
    route: Route,
    /// モデルの並び順 (保存する)。
    model_order: Vec<String>,
    /// 増やすと、変換スレッドがエンジンを放す (データの初期化の前に、キャッシュや共用モデルのファイルを手放させる)。
    engine_epoch: u64,
    generation: u64,
}

/// このバックエンドと設定で、エンジンに index を持たせるか。
/// CPU: index があれば常に持たせる (`index_ratio` 0 では検索を省くので、持たせても出力はビット一致で速さも同じ)。
/// GPU: `index_ratio` が 0 の間は持たせない。index を渡すと HuBERT と synth を別グラフにして間を CPU に戻す構成になり、
///      1 グラフの最速構成でなくなるため (0 をまたぐ変更はエンジンの作り直しになる)。
fn index_in_engine(backend: &str, index_rev: Option<u64>, index_ratio: f64) -> Option<u64> {
    index_rev.filter(|_| backend == "cpu" || index_ratio > 0.0)
}

/// データディレクトリ直下の settings.json の中身。次回の起動時に復元する (変換の開始状態は復元しない)。
#[derive(Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(default)]
struct Persisted {
    selected_model: Option<String>,
    /// モデルの並び順 (ID)。ここに無いモデル (新しく取り込んだもの) は、取り込み順で末尾に並ぶ。
    model_order: Vec<String>,
    global: GlobalSettings,
    route: Route,
}

/// まだ書いていない変更。保存スレッドがまとめて書く (スライダー操作などで書き込みが連発しないように間引く)。
#[derive(Default)]
struct PendingSave {
    global: Option<Persisted>,
    /// モデル id → 設定 (最後の値だけ)。
    models: HashMap<String, ModelSettings>,
}

/// 変更から書き込みまでの待ち時間。この間の変更は 1 回の書き込みにまとまる。
const SAVE_DELAY: Duration = Duration::from_millis(300);

struct Shared {
    opts: ServerCoreOptions,
    /// 自動で取得する因果的 HuBERT が使える状態か。共用モデルの状態が変わるたびに写す。
    causal_ready: AtomicBool,
    /// AstraF0 / RMVPE のファイルが使える状態か。同じく写す。
    f0_ready: Mutex<[bool; 2]>,
    store: ModelStore,
    port: Arc<StreamPort>,
    desired: Mutex<Desired>,
    wake: Condvar,
    status: Mutex<Status>,
    /// 変換スレッドが反映し終えた世代。
    applied: Mutex<u64>,
    applied_cv: Condvar,
    shutdown: AtomicBool,
    /// 現在のエンジンで話者の変更に作り直しが要るか (設定変更の応答用)。
    speaker_rebuild: AtomicBool,
    pending: Mutex<PendingSave>,
    pending_cv: Condvar,
    /// 書き込み中は保持する (flush が書き込みの完了を待てるように)。
    save_io: Mutex<()>,
    /// 変換スレッドの優先度について実際に行ったこと。
    thread_note: Mutex<String>,
    /// いまのエンジンが使っている GPU キャッシュの組 (掃除で消さない)。
    cache_in_use: Mutex<HashSet<String>>,
    /// データの初期化を直列にする。
    reset_lock: Mutex<()>,
    /// サンプルモデルの取得の状態 (何もしていないものは入っていない) と、中止の依頼。取得は 1 つずつ行う。
    samples: Mutex<HashMap<String, SampleProgress>>,
    sample_cancel: Mutex<HashSet<String>>,
    sample_lock: Mutex<()>,
    /// GPU 用ライブラリの取得の進み具合 (何もしていなければ None) と、中止の依頼。
    gpu_runtime: Mutex<Option<GpuRuntimeProgress>>,
    gpu_runtime_cancel: AtomicBool,
    /// 状態通知用に覚えておく GPU 用ライブラリの状態と、調べた時刻 ([`GPU_STATUS_TTL`])。
    gpu_status: Mutex<Option<CachedGpuStatus>>,
    /// 並べ替えの回数 (`status.models_rev` に足す)。
    order_rev: std::sync::atomic::AtomicU64,
    /// 最後に保存した設定 (ログに「何が何から何へ」を書くため)。
    last_saved: Mutex<serde_json::Value>,
}

/// 状態通知に載せる GPU 用ライブラリの状態を調べ直す間隔 (取得や初期化で変わったときは、すぐ調べ直す)。
const GPU_STATUS_TTL: Duration = Duration::from_secs(5);
type CachedGpuStatus = (Instant, Option<crate::gpu_runtime::GpuRuntimeStatus>);

/// GPU 用ライブラリの取得の途中経過。
#[derive(Clone)]
struct GpuRuntimeProgress {
    state: crate::gpu_runtime::GpuRuntimeState,
    bytes: u64,
    file: Option<String>,
    error: Option<String>,
}

impl Shared {
    fn gpu_packages(&self) -> Vec<crate::gpu_runtime::Package> {
        let o = &self.opts.shared;
        o.test_gpu_packages
            .clone()
            .unwrap_or_else(|| crate::gpu_runtime::packages(o.gpu_runtime_base_url.as_deref()))
    }

    /// GPU 用ライブラリの状態 (対象外の OS では None)。
    fn gpu_runtime_status(&self) -> Option<crate::gpu_runtime::GpuRuntimeStatus> {
        use crate::gpu_runtime::{self as gr, GpuRuntimeState};
        if !gr::supported() {
            return None;
        }
        let packages = self.gpu_packages();
        let data = &self.opts.data_dir;
        let installed = gr::installed(data, &packages);
        let progress = self.gpu_runtime.lock().unwrap().clone();
        let (state, bytes, file, error) = match progress {
            Some(p) => (p.state, p.bytes, p.file, p.error),
            None if installed => (GpuRuntimeState::Installed, 0, None, None),
            None => (GpuRuntimeState::Missing, 0, None, None),
        };
        Some(gr::GpuRuntimeStatus {
            state,
            bytes,
            total: packages.iter().map(|p| p.bytes).sum(),
            file,
            error,
            installed_bytes: if installed {
                gr::installed_bytes(data, &packages)
            } else {
                0
            },
            version: if installed {
                gr::installed_version(data)
            } else {
                None
            },
            backend_available: rvcn::backend_status(rvcn::Backend::TensorRt).available,
            driver: rvcn::library_loadable("libcuda.so.1"),
        })
    }

    /// [`gpu_runtime_status`](Self::gpu_runtime_status) と同じ内容を、最長 [`GPU_STATUS_TTL`] の間は使い回す。
    /// 調べ直すたびに、バックエンドと NVIDIA のドライバを dlopen で探し、ファイルも見に行くので、
    /// 1 秒に何度も呼ばれる状態通知からはこちらを使う。
    fn gpu_runtime_status_cached(&self) -> Option<crate::gpu_runtime::GpuRuntimeStatus> {
        // 調べている間はロックを持ったままにして、同時に来た要求にも 1 回で済ませる
        let mut slot = self.gpu_status.lock().unwrap();
        if let Some((at, status)) = slot.as_ref()
            && at.elapsed() < GPU_STATUS_TTL
        {
            return status.clone();
        }
        let status = self.gpu_runtime_status();
        *slot = Some((Instant::now(), status.clone()));
        status
    }

    fn forget_gpu_status(&self) {
        *self.gpu_status.lock().unwrap() = None;
    }

    fn set_gpu_runtime(&self, progress: Option<GpuRuntimeProgress>) {
        *self.gpu_runtime.lock().unwrap() = progress;
        self.forget_gpu_status();
        self.status.lock().unwrap().revision += 1;
    }

    /// wheel を取得して照合し、ライブラリを取り出して、このプロセスに読み込む (取得用のスレッドの中)。
    fn install_gpu_runtime(&self) -> Result<(), String> {
        use crate::gpu_runtime::{self as gr, GpuRuntimeState};
        let o = &self.opts.shared;
        let packages = self.gpu_packages();
        let stop = || {
            self.shutdown.load(Ordering::Acquire) || self.gpu_runtime_cancel.load(Ordering::Acquire)
        };
        let staging = self.opts.data_dir.join("tmp").join("gpu-runtime");
        std::fs::create_dir_all(&staging)
            .map_err(|e| format!("cannot create {}: {e}", staging.display()))?;
        // 空き容量: 残りの取得分 + 取り出したあとの大きさの目安 (wheel の 3 倍) + 余裕 16 MiB
        let total: u64 = packages.iter().map(|p| p.bytes).sum();
        let have: u64 = packages
            .iter()
            .map(|p| {
                let size = |name: String| {
                    std::fs::metadata(staging.join(name))
                        .map(|m| m.len())
                        .unwrap_or(0)
                };
                size(p.wheel.clone())
                    .max(size(format!("{}.part", p.wheel)))
                    .min(p.bytes)
            })
            .sum();
        let need = (total - have) + 3 * total + (16 << 20);
        if let Some(free) = o.test_free_bytes.or_else(|| os::free_bytes(&staging))
            && free < need
        {
            return Err(format!(
                "not enough free disk space in {}: {} MiB free, {} MiB needed",
                self.opts.data_dir.display(),
                free >> 20,
                need >> 20
            ));
        }
        let mut before = 0u64;
        for package in &packages {
            let progress = |done: u64| {
                self.set_gpu_runtime(Some(GpuRuntimeProgress {
                    state: GpuRuntimeState::Downloading,
                    bytes: before + done,
                    file: Some(package.id.clone()),
                    error: None,
                }))
            };
            progress(0);
            log_info!(
                "gpu-runtime",
                "downloading package={} version={} url={} bytes={}",
                package.id,
                package.version,
                package.url,
                package.bytes
            );
            crate::fetch::fetch_verified(&crate::fetch::Job {
                url: &package.url,
                bytes: package.bytes,
                sha256: &package.sha256,
                dest: &staging.join(&package.wheel),
                allow_http: o.test_allow_http,
                fast_retry: o.test_fast_retry,
                stop: &stop,
                progress: &progress,
            })?;
            before += package.bytes;
        }
        if stop() {
            return Err("stopped".into());
        }
        self.set_gpu_runtime(Some(GpuRuntimeProgress {
            state: GpuRuntimeState::Installing,
            bytes: total,
            file: None,
            error: None,
        }));
        gr::install(&staging, &self.opts.data_dir, &packages, &stop)?;
        // 取り出し終えたら wheel は要らない
        let _ = std::fs::remove_dir_all(&staging);
        // このプロセスに読み込む (再起動なしで TensorRT が選べるようになる)
        gr::preload(&self.opts.data_dir, &packages)
            .map_err(|e| format!("the libraries were installed but cannot be loaded: {e}"))?;
        Ok(())
    }

    fn sample_progress(&self) -> Vec<SampleProgress> {
        let mut list: Vec<SampleProgress> =
            self.samples.lock().unwrap().values().cloned().collect();
        list.sort_by(|a, b| a.id.cmp(&b.id));
        list
    }

    /// サンプルの状態を書き換えて (None: 消す)、状態通知を進める。
    fn set_sample(&self, id: &str, progress: Option<SampleProgress>) {
        {
            let mut map = self.samples.lock().unwrap();
            match progress {
                Some(p) => map.insert(id.to_string(), p),
                None => map.remove(id),
            };
        }
        self.status.lock().unwrap().revision += 1;
    }

    /// サンプルを 1 つ取得して登録する (取得用のスレッドの中)。
    fn install_sample(&self, spec: &SampleSpec) -> Result<String, String> {
        let o = &self.opts.shared;
        let total = spec.total_bytes();
        let stop = || {
            self.shutdown.load(Ordering::Acquire)
                || self.sample_cancel.lock().unwrap().contains(&spec.id)
        };
        let staging = self
            .opts
            .data_dir
            .join("tmp")
            .join(format!("sample-{}", spec.id));
        std::fs::create_dir_all(&staging)
            .map_err(|e| format!("cannot create {}: {e}", staging.display()))?;
        // 空き容量: 残りの分 + 登録のときの複製 (モデルと index) + 余裕 16 MiB
        let have: u64 = spec
            .files()
            .iter()
            .map(|(kind, f)| {
                let done = std::fs::metadata(staging.join(kind))
                    .map(|m| m.len())
                    .unwrap_or(0);
                let part = std::fs::metadata(staging.join(format!("{kind}.part")))
                    .map(|m| m.len())
                    .unwrap_or(0);
                done.max(part).min(f.bytes)
            })
            .sum();
        let need = (total - have) + total + (16 << 20);
        if let Some(free) = o.test_free_bytes.or_else(|| os::free_bytes(&staging))
            && free < need
        {
            return Err(format!(
                "not enough free disk space in {}: {} MiB free, {} MiB needed",
                self.opts.data_dir.display(),
                free >> 20,
                need >> 20
            ));
        }
        let mut before = 0u64;
        for (kind, file) in spec.files() {
            let progress = |done: u64| {
                self.set_sample(
                    &spec.id,
                    Some(SampleProgress {
                        id: spec.id.clone(),
                        state: SampleState::Downloading,
                        bytes: before + done,
                        total,
                        file: Some(kind),
                        error: None,
                    }),
                )
            };
            progress(0);
            log_info!(
                "sample",
                "downloading sample={} file={kind} url={} bytes={}",
                spec.id,
                file.url,
                file.bytes
            );
            crate::fetch::fetch_verified(&crate::fetch::Job {
                url: &file.url,
                bytes: file.bytes,
                sha256: &file.sha256,
                dest: &staging.join(kind),
                allow_http: o.test_allow_http,
                fast_retry: o.test_fast_retry,
                stop: &stop,
                progress: &progress,
            })?;
            before += file.bytes;
        }
        if stop() {
            return Err("stopped".into());
        }
        self.set_sample(
            &spec.id,
            Some(SampleProgress {
                id: spec.id.clone(),
                state: SampleState::Installing,
                bytes: total,
                total,
                file: None,
                error: None,
            }),
        );
        // 通常の取り込みと同じ検査を通して登録する。途中で失敗したら、登録しかけたモデルは消す
        let meta = self
            .store
            .import_file(&staging.join("model"), &spec.name)
            .map_err(|e| e.to_string())?;
        let rest = (|| -> ServerCoreResult<()> {
            if spec.index.is_some() {
                self.store
                    .set_index_file(&meta.id, &staging.join("index"))?;
            }
            if spec.icon.is_some() {
                let bytes = std::fs::read(staging.join("icon"))
                    .map_err(|e| ServerCoreError::io("read icon", e))?;
                self.store.set_icon(&meta.id, &bytes)?;
            }
            self.store
                .set_origin(&meta.id, &spec.id, &spec.terms_url, &spec.credit)?;
            Ok(())
        })();
        if let Err(e) = rest {
            let _ = self.store.delete(&meta.id);
            return Err(e.to_string());
        }
        for (kind, _) in spec.files() {
            let _ = std::fs::remove_file(staging.join(kind));
        }
        let _ = std::fs::remove_dir(&staging);
        Ok(meta.id)
    }
}

/// オブジェクトから、指定のキーを除いたもの。
fn json_without(v: &serde_json::Value, keys: &[&str]) -> serde_json::Value {
    let mut out = v.clone();
    if let Some(o) = out.as_object_mut() {
        for k in keys {
            o.remove(*k);
        }
    }
    out
}

impl Shared {
    /// GPU バックエンドのキャッシュの置き場。
    fn cache_dir(&self) -> PathBuf {
        self.opts
            .cache_dir
            .clone()
            .unwrap_or_else(|| self.opts.data_dir.join("cache"))
    }

    /// たまっている変更を書く。
    fn write_pending(&self) {
        let _io = self.save_io.lock().unwrap();
        let pending = std::mem::take(&mut *self.pending.lock().unwrap());
        if let Some(p) = pending.global {
            // 一時ファイルに書いてから rename (途中で落ちても壊れた設定ファイルが残らない)
            let result = write_atomic(
                &self.opts.data_dir.join("settings.json"),
                &serde_json::to_vec_pretty(&p).unwrap(),
            );
            if let Err(e) = &result {
                log_warn!("settings", "cannot write settings.json error={e:?}");
            }
            self.log_saved(&p);
        }
        for (id, settings) in pending.models {
            // 消されたモデルの分は失敗するが、それでよい
            if self.store.set_settings(&id, &settings).is_ok() {
                log_info!(
                    "settings",
                    "model settings saved model={id:?} {}",
                    serde_json::to_string(&settings).unwrap_or_default()
                );
            }
        }
    }

    /// 保存した設定の、前回との違いを 1 行に書く (保存と同じ間引きなので、スライダーを動かしても 0.3 秒に 1 行まで)。
    fn log_saved(&self, p: &Persisted) {
        let new = serde_json::to_value(p).unwrap_or_default();
        let mut last = self.last_saved.lock().unwrap();
        let mut changes = Vec::new();
        let mut diff = |prefix: &str, a: &serde_json::Value, b: &serde_json::Value| {
            if let (Some(a), Some(b)) = (a.as_object(), b.as_object()) {
                for (k, v) in b {
                    let old = a.get(k).unwrap_or(&serde_json::Value::Null);
                    if old != v {
                        changes.push(format!("{prefix}{k}: {old} -> {v}"));
                    }
                }
            }
        };
        diff(
            "",
            &json_without(&last, &["global", "route", "model_order"]),
            &json_without(&new, &["global", "route", "model_order"]),
        );
        diff("global.", &last["global"], &new["global"]);
        diff("route.", &last["route"], &new["route"]);
        if !changes.is_empty() {
            log_info!("settings", "changed {}", changes.join("; "));
        }
        *last = new;
    }

    fn saver(&self) {
        loop {
            {
                let mut p = self.pending.lock().unwrap();
                while p.global.is_none() && p.models.is_empty() {
                    if self.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    p = self.pending_cv.wait(p).unwrap();
                }
            }
            if !self.shutdown.load(Ordering::Acquire) {
                std::thread::sleep(SAVE_DELAY);
            }
            self.write_pending();
        }
    }
}

/// server-core の本体。複製はできないが `&self` のメソッドはどのスレッドからでも呼べる。
pub struct ServerCore {
    /// 共用モデルの管理 (取得スレッド)。shared より先に止める。
    shared_models: SharedModels,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    saver: Option<JoinHandle<()>>,
}

/// モデルの編集 (`PATCH /models/:id`)。
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPatch {
    pub name: Option<String>,
    pub description: Option<String>,
    /// このモデルの設定の部分更新 (選択中のモデルなら動作中のエンジンにも反映される)。
    pub settings: Option<serde_json::Value>,
    /// 特徴抽出モデルの種類を変える (選択中のモデルならエンジンを作り直す)。
    pub embedder: Option<String>,
    /// デコーダの種類。重みと合う種類だけを受ける (合わなければ 400)。
    pub vocoder: Option<String>,
}

fn level_db(samples: &[f32]) -> f32 {
    let peak = samples.iter().fold(0f32, |a, x| a.max(x.abs()));
    if peak <= 1e-6 {
        -120.0
    } else {
        20.0 * peak.log10()
    }
}

impl ServerCore {
    pub fn new(opts: ServerCoreOptions) -> ServerCoreResult<ServerCore> {
        std::fs::create_dir_all(&opts.data_dir)
            .map_err(|e| ServerCoreError::io("create data directory", e))?;
        if opts.device_rate % 100 != 0
            || !(8000..=192_000).contains(&opts.device_rate)
            || !(1..=100).contains(&opts.device_period_ms)
        {
            return Err(ServerCoreError::invalid(
                "device_rate must be a multiple of 100 within 8000..192000, device_period_ms within 1..100",
            ));
        }
        // 取得してある GPU 用ライブラリは、バックエンドを使う前に読み込んでおく
        {
            let packages = opts.shared.test_gpu_packages.clone().unwrap_or_else(|| {
                crate::gpu_runtime::packages(opts.shared.gpu_runtime_base_url.as_deref())
            });
            match crate::gpu_runtime::preload(&opts.data_dir, &packages) {
                Ok(true) => log_info!(
                    "gpu-runtime",
                    "loaded from the data folder tensorrt_available={}",
                    rvcn::backend_status(rvcn::Backend::TensorRt).available
                ),
                Ok(false) => {}
                Err(e) => log_warn!(
                    "gpu-runtime",
                    "cannot load the installed libraries error={e:?}"
                ),
            }
        }
        let store = ModelStore::open(&opts.data_dir)?;
        // 前回の状態を復元する: 最後に選択したモデル (とその設定)、全体設定、経路。変換は自動では始めない。
        let persisted: Persisted = std::fs::read_to_string(opts.data_dir.join("settings.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        let mut global = persisted.global;
        if global.validate().is_err() {
            global = GlobalSettings::default();
        }
        // 軽量化モード 2 で保存されていても、因果的 HuBERT のファイルが無ければ軽量化モード 1 にする
        if let Some((_, st)) = opts.causal_hubert_for(&global.lite_mode)
            && let Some(message) = st.message
        {
            log_warn!(
                "settings",
                "lite_mode is changed from {} to lite1 reason={message:?}",
                global.lite_mode
            );
            global.lite_mode = "lite1".into();
        }
        let selected = persisted.selected_model.and_then(|id| store.get(&id).ok());
        let model = selected.as_ref().map(|m| m.id.clone());
        let model_created = selected.as_ref().map_or(0, |m| m.created_unix);
        let index_rev = selected
            .as_ref()
            .and_then(|m| m.has_index.then_some(m.index_rev));
        let embedder = selected
            .as_ref()
            .map_or("contentvec", |m| m.embedder_name())
            .to_string();
        let model_settings = selected
            .map(|m| {
                if m.settings.validate(Some(m.n_speakers)).is_ok() {
                    m.settings
                } else {
                    ModelSettings::default()
                }
            })
            .unwrap_or_default();
        let model_order = persisted.model_order.clone();
        let route = persisted.route;
        let placeholder = crate::shared::SharedFileStatus {
            state: SharedState::Missing,
            bytes: 0,
            total: 0,
            error: None,
        };
        let status = Status {
            state: State::Stopped,
            revision: 0,
            model: model.clone(),
            engine: None,
            route: route.clone(),
            input_device: None,
            output_device: None,
            perf: PerfStatus::default(),
            input_level_db: -120.0,
            output_level_db: -120.0,
            noise: NoiseStatus::default(),
            ws: None,
            last_error: None,
            process_priority: os::process_priority(),
            process_priority_warning: None,
            sleep_inhibited: false,
            sleep_inhibit_warning: None,
            shared_models: SharedStatus {
                hubert: placeholder.clone(),
                rmvpe: placeholder.clone(),
                astraf0: placeholder,
                embedders: Vec::new(),
                causal_huberts: Vec::new(),
            },
            monitor_device: None,
            monitor_warning: None,
            device_error: None,
            monitor_error: None,
            input_exclusive: None,
            output_exclusive: None,
            data_epoch: 0,
            build: None,
            models_rev: 0,
            samples: Vec::new(),
            gpu_runtime: None,
        };
        let saved_at_start = serde_json::to_value(Persisted {
            selected_model: model.clone(),
            model_order: persisted.model_order.clone(),
            global: global.clone(),
            route: route.clone(),
        })
        .unwrap_or_default();
        let shared = Arc::new(Shared {
            opts,
            causal_ready: AtomicBool::new(false),
            f0_ready: Mutex::new([false; 2]),
            store,
            port: Arc::new(StreamPort::new()),
            desired: Mutex::new(Desired {
                running: false,
                model,
                model_created,
                model_settings,
                index_rev,
                embedder,
                global,
                route,
                model_order,
                engine_epoch: 0,
                generation: 1,
            }),
            wake: Condvar::new(),
            status: Mutex::new(status),
            applied: Mutex::new(0),
            applied_cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            speaker_rebuild: AtomicBool::new(false),
            pending: Mutex::new(PendingSave::default()),
            pending_cv: Condvar::new(),
            save_io: Mutex::new(()),
            thread_note: Mutex::new(String::new()),
            cache_in_use: Mutex::new(HashSet::new()),
            reset_lock: Mutex::new(()),
            order_rev: std::sync::atomic::AtomicU64::new(0),
            samples: Mutex::new(HashMap::new()),
            sample_cancel: Mutex::new(HashSet::new()),
            sample_lock: Mutex::new(()),
            gpu_runtime: Mutex::new(None),
            gpu_runtime_cancel: AtomicBool::new(false),
            gpu_status: Mutex::new(None),
            last_saved: Mutex::new(saved_at_start),
        });
        // 共用モデル: 状態が変わるたびに status に写す (不足していれば、ここから取得が始まる)
        let for_status = Arc::downgrade(&shared);
        let mut shared_opts = shared.opts.shared.clone();
        shared_opts
            .embedder_dir
            .get_or_insert_with(|| crate::shared::embedder_dir(&shared.opts.data_dir));
        shared_opts
            .causal_hubert_dir
            .get_or_insert_with(|| crate::shared::causal_hubert_dir(&shared.opts.data_dir));
        shared_opts.causal_hubert_explicit = shared.opts.causal_hubert.clone();
        shared_opts.astraf0_explicit = shared.opts.astraf0.is_some();
        let shared_models = SharedModels::new(
            shared.opts.hubert.clone(),
            shared.opts.rmvpe.clone(),
            shared.opts.astraf0_path(),
            shared_opts,
            Box::new(move |sm: &SharedStatus| {
                if let Some(shared) = for_status.upgrade() {
                    {
                        let mut st = shared.status.lock().unwrap();
                        st.shared_models = sm.clone();
                        st.revision += 1;
                    }
                    shared.note_causal_huberts(sm);
                    shared.note_f0(sm);
                }
            }),
        );
        let sm = shared_models.status();
        shared.status.lock().unwrap().shared_models = sm.clone();
        shared.note_causal_huberts(&sm);
        shared.note_f0(&sm);
        let saver = shared.clone();
        let saver = std::thread::Builder::new()
            .name("vc-save".into())
            .spawn(move || saver.saver())
            .map_err(|e| ServerCoreError::io("spawn save thread", e))?;
        let worker = shared.clone();
        let thread = std::thread::Builder::new()
            .name("vc-convert".into())
            .spawn(move || Worker::new(worker).run())
            .map_err(|e| ServerCoreError::io("spawn conversion thread", e))?;
        let core = ServerCore {
            shared_models,
            shared,
            thread: Some(thread),
            saver: Some(saver),
        };
        // 選択中のモデルが ContentVec 以外の特徴抽出モデルを使うなら、ここで取得を頼む
        let selected = core.shared.desired.lock().unwrap().model.clone();
        if let Some(meta) = selected.and_then(|id| core.shared.store.get(&id).ok()) {
            let _ = core.embedder_ready(&meta);
        }
        core.want_causal_hubert();
        core.want_f0();
        Ok(core)
    }

    /// 設定で選ばれている音高の推定方法のファイルの取得を頼む (自動取得が無効なら「必要」の印だけが付く)。
    fn want_f0(&self) {
        let name = self
            .shared
            .desired
            .lock()
            .unwrap()
            .global
            .f0_estimator
            .clone();
        self.shared_models.want_f0(&name);
    }

    /// いまの設定が因果的 HuBERT を使うなら ([`uses_causal_hubert`])、その取得を頼む (自動取得が無効なら「必要」の印だけ
    /// が付き、`POST /shared-models/download` で取得する)。使えるようになるまでは軽量化モード 1 で動く。
    fn want_causal_hubert(&self) {
        let d = self.shared.desired.lock().unwrap();
        let (mode, backend) = (d.global.lite_mode.clone(), d.global.backend.clone());
        let embedder = d.embedder.clone();
        drop(d);
        if uses_causal_hubert(&mode, &backend, &embedder) {
            self.shared_models.want_causal_hubert(&mode);
        }
    }

    /// このモデルが学習に使った特徴抽出モデルを使えるか。ContentVec 以外で、まだ無ければ取得を頼む
    /// (自動取得が無効なら「必要」の印だけが付き、`POST /shared-models/download` で取得する)。
    fn embedder_ready(&self, meta: &ModelMeta) -> ServerCoreResult<()> {
        let name = meta.embedder_name();
        if name == "contentvec" {
            return Ok(());
        }
        if !self.shared_models.want_embedder(name) {
            return Err(ServerCoreError::invalid(format!(
                "this model was trained with a feature model this application does not have ({name})"
            )));
        }
        match self.shared_models.status().embedder(name).map(|f| f.state) {
            Some(SharedState::Ready) => Ok(()),
            Some(SharedState::Downloading | SharedState::Verifying) => Err(ServerCoreError::new(
                "conflict",
                format!(
                    "the feature model {name} used by this model is still being downloaded or verified"
                ),
            )),
            _ => Err(ServerCoreError::new(
                "conflict",
                format!(
                    "the feature model {name} used by this model is not available (see shared_models in the status)"
                ),
            )),
        }
    }

    pub fn options(&self) -> &ServerCoreOptions {
        &self.shared.opts
    }
    /// 変換スレッドの優先度について実際に行ったこと (例: "audio (MMCSS Pro Audio)")。
    pub fn thread_priority_applied(&self) -> String {
        self.shared.thread_note.lock().unwrap().clone()
    }
    pub fn models(&self) -> &ModelStore {
        &self.shared.store
    }
    /// WebSocket などの音声クライアントをつなぐ口。
    pub fn port(&self) -> Arc<StreamPort> {
        self.shared.port.clone()
    }

    /// 望む状態を書き換える。保存される内容 (選択モデル・全体設定・経路・選択中モデルの設定) が変わっていれば、
    /// 保存スレッドに書き込みを頼む。
    fn change(
        &self,
        f: impl FnOnce(&mut Desired) -> ServerCoreResult<()>,
    ) -> ServerCoreResult<u64> {
        let mut d = self.shared.desired.lock().unwrap();
        let snapshot = |d: &Desired| Persisted {
            selected_model: d.model.clone(),
            model_order: d.model_order.clone(),
            global: d.global.clone(),
            route: d.route.clone(),
        };
        let before = snapshot(&d);
        let (model_before, settings_before) = (d.model.clone(), d.model_settings.clone());
        f(&mut d)?;
        d.generation += 1;
        let generation = d.generation;
        let after = snapshot(&d);
        // モデルを選び直したときの model_settings は読み込んだだけの値なので、書き戻さない
        let model_save = (d.model == model_before && d.model_settings != settings_before)
            .then(|| d.model.clone().map(|id| (id, d.model_settings.clone())))
            .flatten();
        drop(d);
        if after != before || model_save.is_some() {
            let mut p = self.shared.pending.lock().unwrap();
            if after != before {
                p.global = Some(after);
            }
            if let Some((id, settings)) = model_save {
                p.models.insert(id, settings);
            }
            drop(p);
            self.shared.pending_cv.notify_all();
        }
        self.shared.wake.notify_all();
        Ok(generation)
    }

    /// まだ書いていない設定の変更を今すぐ書く (通常は変更の約 0.3 秒後にまとめて書かれる)。
    pub fn flush(&self) {
        self.shared.write_pending();
    }

    /// モデルを選ぶ。そのモデルに保存されている設定を読み込む。動作中ならエンジンを作り直す。
    pub fn select_model(&self, id: &str) -> ServerCoreResult<()> {
        // 選択中のモデルの未保存の設定を先に書いてから読む (同じモデルを選び直しても古い値に戻らないように)
        self.flush();
        let meta = self.shared.store.get(id)?;
        let settings = if meta.settings.validate(Some(meta.n_speakers)).is_ok() {
            meta.settings.clone()
        } else {
            ModelSettings::default()
        };
        log_info!(
            "model",
            "selected id={:?} name={:?} sample_rate={} f0={} index={}",
            meta.id,
            meta.name,
            meta.sample_rate,
            meta.has_f0,
            meta.has_index
        );
        self.change(|d| {
            d.model = Some(meta.id.clone());
            d.model_created = meta.created_unix;
            d.model_settings = settings;
            d.index_rev = meta.has_index.then_some(meta.index_rev);
            d.embedder = meta.embedder_name().to_string();
            Ok(())
        })?;
        // ContentVec 以外の特徴抽出モデルを使うモデルなら、選んだ時点で取得を始める (結果は変換を始めるときに見る)
        let _ = self.embedder_ready(&meta);
        self.want_causal_hubert();
        Ok(())
    }

    /// index の登録・差し替え・削除のあと: 選択中のモデルなら、動作中のエンジンに反映させる
    /// (index を持つ構成のエンジンは作り直しになる。GPU バックエンドで `index_ratio` が 0 の間は何も起きない)。
    fn index_changed(&self, meta: &ModelMeta) {
        log_info!(
            "model",
            "index changed id={:?} has_index={} vectors={} bytes={}",
            meta.id,
            meta.has_index,
            meta.index_vectors,
            meta.index_bytes
        );
        let selected =
            self.shared.desired.lock().unwrap().model.as_deref() == Some(meta.id.as_str());
        if selected {
            let _ = self.change(|d| {
                if d.model.as_deref() == Some(meta.id.as_str()) {
                    d.index_rev = meta.has_index.then_some(meta.index_rev);
                }
                Ok(())
            });
        }
    }

    /// [`ModelStore::temp_path`] に受けたアップロードをモデルの index にする (差し替え可)。合わないファイルなら何も変えない。
    pub fn set_index_temp(&self, id: &str, temp: &std::path::Path) -> ServerCoreResult<ModelMeta> {
        let meta = self.shared.store.set_index_temp(id, temp)?;
        self.index_changed(&meta);
        Ok(meta)
    }

    /// サーバ側のファイルを複製してモデルの index にする。読んでよい場所かどうかは呼び出し側が先に確認すること。
    pub fn set_index_file(
        &self,
        id: &str,
        source: &std::path::Path,
    ) -> ServerCoreResult<ModelMeta> {
        let meta = self.shared.store.set_index_file(id, source)?;
        self.index_changed(&meta);
        Ok(meta)
    }

    pub fn remove_index(&self, id: &str) -> ServerCoreResult<ModelMeta> {
        let meta = self.shared.store.remove_index(id)?;
        self.index_changed(&meta);
        Ok(meta)
    }

    /// サンプルモデルの定義。
    pub fn sample_specs(&self) -> Vec<SampleSpec> {
        let o = &self.shared.opts.shared;
        o.test_sample_specs
            .clone()
            .unwrap_or_else(|| samples::specs(o.sample_base_url.as_deref()))
    }

    /// サンプルの一覧と状態。取得中 / 失敗でなければ、登録済み (そのサンプルから作ったモデルがある) か未取得。
    pub fn samples(&self) -> ServerCoreResult<Vec<(SampleSpec, SampleProgress, Option<String>)>> {
        let models = self.shared.store.list()?;
        let active = self.shared.samples.lock().unwrap().clone();
        Ok(self
            .sample_specs()
            .into_iter()
            .map(|spec| {
                let model = models
                    .iter()
                    .find(|m| m.sample.as_deref() == Some(spec.id.as_str()))
                    .map(|m| m.id.clone());
                let progress = active
                    .get(&spec.id)
                    .cloned()
                    .unwrap_or_else(|| SampleProgress {
                        id: spec.id.clone(),
                        state: if model.is_some() {
                            SampleState::Installed
                        } else {
                            SampleState::Available
                        },
                        bytes: if model.is_some() {
                            spec.total_bytes()
                        } else {
                            0
                        },
                        total: spec.total_bytes(),
                        file: None,
                        error: None,
                    });
                (spec, progress, model)
            })
            .collect())
    }

    /// サンプルの取得を始める (すぐ返る。進み具合は `status.samples`)。利用者の明示の操作なので、自動取得が無効でも取得する。
    /// 既に登録済みなら conflict、取得中なら何もしない。失敗したあとに呼ぶと、続きから再試行する。
    pub fn sample_download(&self, id: &str) -> ServerCoreResult<()> {
        let (spec, progress, _) = self
            .samples()?
            .into_iter()
            .find(|s| s.0.id == id)
            .ok_or_else(|| ServerCoreError::not_found(format!("sample '{id}' does not exist")))?;
        match progress.state {
            SampleState::Installed => {
                return Err(ServerCoreError::new(
                    "conflict",
                    "this sample is already registered as a model",
                ));
            }
            SampleState::Queued | SampleState::Downloading | SampleState::Installing => {
                return Ok(());
            }
            SampleState::Available | SampleState::Error => {}
        }
        self.shared.sample_cancel.lock().unwrap().remove(id);
        self.shared.set_sample(
            id,
            Some(SampleProgress {
                id: id.to_string(),
                state: SampleState::Queued,
                bytes: 0,
                total: spec.total_bytes(),
                file: None,
                error: None,
            }),
        );
        let shared = self.shared.clone();
        std::thread::Builder::new()
            .name("vc-sample".into())
            .spawn(move || {
                let _one = shared.sample_lock.lock().unwrap();
                let t0 = Instant::now();
                match shared.install_sample(&spec) {
                    Ok(model) => {
                        log_info!(
                            "sample",
                            "registered sample={} model={model:?} bytes={} seconds={:.1}",
                            spec.id,
                            spec.total_bytes(),
                            t0.elapsed().as_secs_f64()
                        );
                        shared.set_sample(&spec.id, None);
                    }
                    Err(e) if e == "stopped" => {
                        log_info!(
                            "sample",
                            "download cancelled sample={} (the partial files are kept)",
                            spec.id
                        );
                        shared.set_sample(&spec.id, None);
                    }
                    Err(e) => {
                        log_warn!(
                            "sample",
                            "sample download failed sample={} error={e:?}",
                            spec.id
                        );
                        shared.set_sample(
                            &spec.id,
                            Some(SampleProgress {
                                id: spec.id.clone(),
                                state: SampleState::Error,
                                bytes: 0,
                                total: spec.total_bytes(),
                                file: None,
                                error: Some(e),
                            }),
                        );
                    }
                }
                shared.sample_cancel.lock().unwrap().remove(&spec.id);
            })
            .map_err(|e| ServerCoreError::io("spawn sample thread", e))?;
        Ok(())
    }

    /// GPU 用ライブラリの状態 (対象外の OS では None)。
    pub fn gpu_runtime_status(&self) -> Option<crate::gpu_runtime::GpuRuntimeStatus> {
        self.shared.gpu_runtime_status()
    }

    /// GPU 用ライブラリとして取得するもの (配布元、版、大きさ、許諾)。対象外の OS では空。
    pub fn gpu_runtime_packages(&self) -> Vec<crate::gpu_runtime::Package> {
        if crate::gpu_runtime::supported() {
            self.shared.gpu_packages()
        } else {
            Vec::new()
        }
    }

    /// 取り出したライブラリの置き場。
    pub fn gpu_runtime_dir(&self) -> PathBuf {
        crate::gpu_runtime::dir(&self.shared.opts.data_dir)
    }

    /// GPU 用ライブラリの取得を始める (すぐ返る。進み具合は `status.gpu_runtime`)。利用者の明示の操作でだけ呼ぶ。
    /// 取得中なら何もしない。失敗や中止のあとに呼ぶと、続きから再試行する。既に取り出してあれば conflict。
    pub fn gpu_runtime_download(&self) -> ServerCoreResult<()> {
        use crate::gpu_runtime::GpuRuntimeState;
        let status = self.shared.gpu_runtime_status().ok_or_else(|| {
            ServerCoreError::new(
                "unsupported",
                "the GPU runtime libraries are only used on Linux (x86-64)",
            )
        })?;
        match status.state {
            GpuRuntimeState::Installed => {
                return Err(ServerCoreError::new(
                    "conflict",
                    "the GPU runtime libraries are already installed",
                ));
            }
            GpuRuntimeState::Downloading | GpuRuntimeState::Installing => return Ok(()),
            GpuRuntimeState::Missing | GpuRuntimeState::Error => {}
        }
        self.shared
            .gpu_runtime_cancel
            .store(false, Ordering::Release);
        self.shared.set_gpu_runtime(Some(GpuRuntimeProgress {
            state: GpuRuntimeState::Downloading,
            bytes: 0,
            file: None,
            error: None,
        }));
        let shared = self.shared.clone();
        std::thread::Builder::new()
            .name("vc-gpu-runtime".into())
            .spawn(move || {
                let t0 = Instant::now();
                match shared.install_gpu_runtime() {
                    Ok(()) => {
                        log_info!(
                            "gpu-runtime",
                            "installed seconds={:.1} tensorrt_available={}",
                            t0.elapsed().as_secs_f64(),
                            rvcn::backend_status(rvcn::Backend::TensorRt).available
                        );
                        shared.set_gpu_runtime(None);
                    }
                    Err(e) if e == "stopped" => {
                        log_info!(
                            "gpu-runtime",
                            "download cancelled (the partial files are kept)"
                        );
                        shared.set_gpu_runtime(None);
                    }
                    Err(e) => {
                        log_warn!("gpu-runtime", "download failed error={e:?}");
                        shared.set_gpu_runtime(Some(GpuRuntimeProgress {
                            state: GpuRuntimeState::Error,
                            bytes: 0,
                            file: None,
                            error: Some(e),
                        }));
                    }
                }
            })
            .map_err(|e| ServerCoreError::io("spawn gpu runtime thread", e))?;
        Ok(())
    }

    /// GPU 用ライブラリの取得を中止する (途中のファイルは残り、次回は続きから)。失敗の表示を消すのにも使う。
    pub fn gpu_runtime_cancel(&self) {
        use crate::gpu_runtime::GpuRuntimeState;
        let state = self
            .shared
            .gpu_runtime
            .lock()
            .unwrap()
            .as_ref()
            .map(|p| p.state);
        match state {
            Some(GpuRuntimeState::Error) => self.shared.set_gpu_runtime(None),
            Some(_) => self
                .shared
                .gpu_runtime_cancel
                .store(true, Ordering::Release),
            None => {}
        }
    }

    /// 取得を中止する (途中のファイルは残り、次回は続きから)。失敗の表示を消すのにも使う。
    pub fn sample_cancel(&self, id: &str) {
        let state = self.shared.samples.lock().unwrap().get(id).map(|p| p.state);
        match state {
            Some(SampleState::Error) => self.shared.set_sample(id, None),
            Some(_) => {
                self.shared
                    .sample_cancel
                    .lock()
                    .unwrap()
                    .insert(id.to_string());
            }
            None => {}
        }
    }

    /// モデルの一覧を、並び順で返す。保存してある順 (`move_model` で変えた順) に並べ、そこに無いもの (新しく取り込んだもの) は
    /// 取り込み順で末尾に付ける。消されたモデルの ID は無視する。
    pub fn models_ordered(&self) -> ServerCoreResult<Vec<ModelMeta>> {
        let mut list = self.shared.store.list()?;
        let order = self.shared.desired.lock().unwrap().model_order.clone();
        if !order.is_empty() {
            let rank: HashMap<&str, usize> = order
                .iter()
                .enumerate()
                .map(|(i, id)| (id.as_str(), i))
                .collect();
            // 安定な並べ替え: 順序に無いものは、取り込み順のまま末尾
            list.sort_by_key(|m| rank.get(m.id.as_str()).copied().unwrap_or(usize::MAX));
        }
        Ok(list)
    }

    /// モデル `id` を、`before` の直前へ動かす (`None`: 末尾へ)。1 件ずつ動かすので、複数のクライアントが同時に並べ替えても
    /// 一覧が欠けたり重複したりしない。並び順は settings.json に保存する (データの初期化の「設定」で、取り込み順に戻る)。
    pub fn move_model(&self, id: &str, before: Option<&str>) -> ServerCoreResult<Vec<ModelMeta>> {
        if before == Some(id) {
            return self.models_ordered();
        }
        let mut ids: Vec<String> = self.models_ordered()?.into_iter().map(|m| m.id).collect();
        let from = ids
            .iter()
            .position(|x| x == id)
            .ok_or_else(|| ServerCoreError::not_found(format!("model '{id}' does not exist")))?;
        let moved = ids.remove(from);
        let to = match before {
            None => ids.len(),
            Some(b) => ids.iter().position(|x| x == b).ok_or_else(|| {
                ServerCoreError::not_found(format!("model '{b}' (before) does not exist"))
            })?,
        };
        ids.insert(to, moved);
        log_info!(
            "model",
            "moved id={id:?} from={from} to={to} of={}",
            ids.len()
        );
        self.change(|d| {
            d.model_order = ids;
            Ok(())
        })?;
        self.shared.order_rev.fetch_add(1, Ordering::Relaxed);
        self.shared.status.lock().unwrap().revision += 1;
        self.models_ordered()
    }

    /// モデルを消す。選択中なら選択を外して停止する。
    pub fn delete_model(&self, id: &str) -> ServerCoreResult<()> {
        self.shared.store.get(id)?;
        let selected = self.shared.desired.lock().unwrap().model.as_deref() == Some(id);
        if selected {
            let generation = self.change(|d| {
                d.model = None;
                d.running = false;
                Ok(())
            })?;
            self.wait_applied(generation, Duration::from_secs(30));
        }
        self.shared.store.delete(id)?;
        // 同じ ID になった新しいモデルが、このモデルの場所に並ばないように
        self.change(|d| {
            d.model_order.retain(|x| x != id);
            Ok(())
        })?;
        // このモデルだけが使っていた GPU キャッシュを消す
        let in_use = self.shared.cache_in_use.lock().unwrap().clone();
        let removed = cache::remove_model(&self.shared.cache_dir(), id, &in_use);
        log_info!(
            "model",
            "deleted id={id:?} was_selected={selected} gpu_cache_removed={} gpu_cache_bytes={}",
            removed.entries.len(),
            removed.bytes
        );
        Ok(())
    }

    /// GPU キャッシュの使用量と一覧。
    pub fn cache_info(&self) -> cache::CacheInfo {
        let max = self
            .shared
            .desired
            .lock()
            .unwrap()
            .global
            .gpu_cache_max_bytes();
        let in_use = self.shared.cache_in_use.lock().unwrap().clone();
        cache::info(&self.shared.cache_dir(), max, &in_use)
    }

    /// 使用中でない GPU キャッシュをすべて消す。
    pub fn cache_clear(&self) -> cache::Removed {
        let in_use = self.shared.cache_in_use.lock().unwrap().clone();
        let removed = cache::clear(&self.shared.cache_dir(), &in_use);
        log_info!(
            "cache",
            "cleared the GPU cache removed={} bytes={} kept_in_use={}",
            removed.entries.len(),
            removed.bytes,
            in_use.len()
        );
        removed
    }

    /// 現在の設定 (選択中のモデルの分と全体の分)。
    pub fn settings(&self) -> SettingsView {
        let d = self.shared.desired.lock().unwrap();
        SettingsView {
            model_id: d.model.clone(),
            model: d.model.as_ref().map(|_| d.model_settings.clone()),
            global: d.global.clone(),
        }
    }

    /// 設定の部分更新 (入口は 1 つ)。モデルごとの項目は選択中のモデルに、全体の項目は全体設定に、すぐ自動保存される。
    /// モデル未選択のままモデルごとの項目を変えようとすると conflict (保存先が無いため。何も変えない)。
    /// 戻り値: 新しい設定と、値が変わった項目ごとの反映のされ方。
    pub fn patch_settings(
        &self,
        patch: &serde_json::Value,
    ) -> ServerCoreResult<(SettingsView, Vec<(String, Effect)>)> {
        let (model_patch, global_patch) = settings::split_patch(patch)?;
        let gpu = self.shared.speaker_rebuild.load(Ordering::Relaxed);
        let mut changed = Vec::new();
        // 話者数の検査のために、選択中のモデルの情報を先に読む (選択が変わっていたら下でやり直しになる)
        let selected = self.shared.desired.lock().unwrap().model.clone();
        let meta = match (&selected, model_patch.is_empty()) {
            (Some(id), false) => Some(self.shared.store.get(id)?),
            _ => None,
        };
        self.change(|d| {
            let mut next_model = d.model_settings.clone();
            if !model_patch.is_empty() {
                let Some(meta) = meta.as_ref().filter(|m| d.model.as_deref() == Some(m.id.as_str())) else {
                    return Err(ServerCoreError::new(
                        "conflict",
                        "no model is selected: pitch_shift, index_ratio, chunk_sec, context_sec, speaker_id and protect are stored per model",
                    ));
                };
                let (next, keys) = settings::patched(&d.model_settings, &model_patch)?;
                next.validate(Some(meta.n_speakers))?;
                // index を持つ構成と持たない構成が入れ替わるか (GPU で index_ratio が 0 をまたぐとき)
                let index_swap = index_in_engine(&d.global.backend, d.index_rev, d.model_settings.index_ratio)
                    != index_in_engine(&d.global.backend, d.index_rev, next.index_ratio);
                changed.extend(keys.into_iter().map(|k| {
                    let e = if k == "index_ratio" && index_swap { Effect::Rebuild } else { ModelSettings::effect(&k, gpu) };
                    (k, e)
                }));
                next_model = next;
            }
            let (next_global, keys) = settings::patched(&d.global, &global_patch)?;
            next_global.validate()?;
            if let Some(backend) = rvcn::Backend::from_name(&next_global.backend) {
                let st = rvcn::backend_status(backend);
                if !st.available {
                    return Err(ServerCoreError::new("unsupported", format!("backend '{}' is not available: {}", next_global.backend, st.reason)));
                }
            }
            // 軽量化モード 2 は、因果的 HuBERT のファイルがあるときだけ選べる
            if keys.iter().any(|k| k == "lite_mode")
                && let Some((_, st)) = self.shared.opts.causal_hubert_for(&next_global.lite_mode)
                && let Some(message) = st.message
            {
                return Err(ServerCoreError::new("unsupported", message));
            }
            changed.extend(keys.into_iter().map(|k| {
                let e = GlobalSettings::effect(&k);
                (k, e)
            }));
            d.model_settings = next_model;
            d.global = next_global;
            Ok(())
        })?;
        self.want_causal_hubert();
        self.want_f0();
        Ok((self.settings(), changed))
    }

    /// モデルの名前・説明・設定を編集する。選択中のモデルの設定は [`patch_settings`](Self::patch_settings) と同じ扱い
    /// (動作中のエンジンにも反映)、それ以外のモデルの設定は保存だけされる。
    pub fn patch_model(&self, id: &str, patch: &ModelPatch) -> ServerCoreResult<ModelMeta> {
        let meta = self.shared.store.get(id)?;
        if let Some(sp) = &patch.settings {
            let obj = sp
                .as_object()
                .ok_or_else(|| ServerCoreError::invalid("'settings' must be a JSON object"))?;
            // 先に検査だけする (名前の変更と設定の変更のどちらかだけが通る、ということが無いように)
            let (next, _) = settings::patched(&meta.settings, obj)?;
            next.validate(Some(meta.n_speakers))?;
        }
        let embedder = match patch.embedder.as_deref() {
            Some(e) => Some(rvcn::Embedder::from_name(e).ok_or_else(|| {
                ServerCoreError::invalid(format!(
                    "unknown feature model '{e}' ({})",
                    rvcn::Embedder::ALL.map(|e| e.name()).join(", ")
                ))
            })?),
            None => None,
        };
        if embedder.is_some() || patch.vocoder.is_some() {
            let meta = self
                .shared
                .store
                .set_properties(id, embedder, patch.vocoder.as_deref())?;
            // 選択中のモデルなら、エンジンを作り直させる。ContentVec 以外なら取得も頼む
            let selected = self.shared.desired.lock().unwrap().model.as_deref() == Some(id);
            if selected {
                let _ = self.change(|d| {
                    if d.model.as_deref() == Some(id) {
                        d.embedder = meta.embedder_name().to_string();
                    }
                    Ok(())
                });
                let _ = self.embedder_ready(&meta);
                self.want_causal_hubert();
            }
        }
        if patch.name.is_some() || patch.description.is_some() {
            self.shared.store.update_info(
                id,
                patch.name.as_deref(),
                patch.description.as_deref(),
            )?;
        }
        if let Some(sp) = &patch.settings {
            let selected = self.shared.desired.lock().unwrap().model.as_deref() == Some(id);
            if selected {
                self.patch_settings(&serde_json::json!({ "model": sp }))?;
                self.flush();
            } else {
                let (next, _) = settings::patched(
                    &self.shared.store.get(id)?.settings,
                    sp.as_object().unwrap(),
                )?;
                self.shared.store.set_settings(id, &next)?;
            }
        }
        self.shared.store.get(id)
    }

    pub fn route(&self) -> Route {
        self.shared.desired.lock().unwrap().route.clone()
    }

    /// 経路の切り替え。動作中でも変換は止めず、切り替え時にエンジンの履歴を消す。
    pub fn set_route(&self, route: Route) -> ServerCoreResult<()> {
        // モニタに主の出力と同じデバイスは指定できない (同じ音が二重に出るだけで、開けないデバイスもある)
        if let Err(reason) = output_conflict(&route) {
            return Err(ServerCoreError::invalid(reason));
        }
        for d in [
            &route.input_device,
            &route.output_device,
            &route.monitor_device,
        ]
        .into_iter()
        .flatten()
        {
            if d.is_empty() || d.len() > 200 {
                return Err(ServerCoreError::invalid(
                    "device name must be 1..200 characters",
                ));
            }
        }
        self.change(|d| {
            d.route = route;
            Ok(())
        })?;
        Ok(())
    }

    /// 共用モデルの管理 (状態、取得元、取得のやり直し)。
    fn layout(&self) -> reset::Layout {
        let o = &self.shared.opts;
        reset::Layout {
            data_dir: o.data_dir.clone(),
            cache_dir: o.cache_dir.clone(),
            log_dir: crate::logging::options().and_then(|l| l.dir),
            hubert_explicit: o.shared.hubert_explicit,
            rmvpe_explicit: o.shared.rmvpe_explicit,
            astraf0_explicit: o.astraf0.is_some(),
        }
    }

    /// データディレクトリの、区分ごとの使用量と置き場。
    pub fn storage(&self) -> reset::StorageInfo {
        self.flush();
        reset::usage(&self.layout())
    }

    /// データの初期化 (区分と、消すもの / 消さないものは `reset.rs`)。
    ///
    /// 1. 変換を止め、エンジンとデバイスを放す (どの区分でも止める。動いたままファイルを消さない)。
    /// 2. メモリ上の状態を既定に戻す (`settings`: 全体設定・経路・モデルの選択、`models`: モデルの選択、
    ///    `model_settings`: 選択中のモデルの設定)。
    /// 3. ファイルを消す。途中で消せなかったものは、応答の `failed` に並ぶ (ほかは続ける)。
    ///
    /// 共用モデルを消しても、その場では取得し直さない (次回の起動時か、`shared_models().request_download()`)。
    /// HTTPS の証明書は、動作中のものは差し替えない (次回の起動時に作り直される)。
    pub fn reset(&self, targets: &BTreeSet<reset::Target>) -> ServerCoreResult<reset::ResetReport> {
        use crate::reset::Target;
        if targets.is_empty() {
            return Err(ServerCoreError::invalid("no reset target is given"));
        }
        // 同時に 2 つ走らせない
        let _one = self.shared.reset_lock.lock().unwrap();
        let names: Vec<&str> = targets.iter().map(|t| t.name()).collect();
        log_info!("reset", "data reset requested targets={}", names.join(","));
        let settings = targets.contains(&Target::Settings);
        let models = targets.contains(&Target::Models);
        let generation = self.change(|d| {
            d.running = false;
            d.engine_epoch += 1;
            if settings {
                d.global = GlobalSettings::default();
                d.route = Route::default();
            }
            if settings || models {
                d.model_order.clear();
                d.model = None;
                d.index_rev = None;
                d.embedder = "contentvec".into();
                d.model_settings = ModelSettings::default();
            }
            Ok(())
        })?;
        if !self.wait_applied(generation, Duration::from_secs(60)) {
            return Err(ServerCoreError::new(
                "conflict",
                "the conversion did not stop in time; nothing was removed",
            ));
        }
        let shared_models = targets.contains(&Target::SharedModels);
        if shared_models && !self.shared_models.begin_reset() {
            self.shared_models.end_reset();
            return Err(ServerCoreError::new(
                "conflict",
                "the shared model download did not stop in time; nothing was removed",
            ));
        }
        let report = {
            // 保存スレッドと重ならないようにして、まだ書いていない変更を捨てる (消したファイルを書き戻さない)
            let _io = self.shared.save_io.lock().unwrap();
            let _store = self.shared.store.guard();
            *self.shared.pending.lock().unwrap() = PendingSave::default();
            let report = reset::reset(&self.layout(), targets);
            self.shared.forget_gpu_status();
            if !settings {
                // 設定は残す: モデルの選択が外れたことなどを書いておく
                let d = self.shared.desired.lock().unwrap();
                let _ = write_atomic(
                    &self.shared.opts.data_dir.join("settings.json"),
                    &serde_json::to_vec_pretty(&Persisted {
                        selected_model: d.model.clone(),
                        model_order: d.model_order.clone(),
                        global: d.global.clone(),
                        route: d.route.clone(),
                    })
                    .unwrap(),
                );
            }
            report
        };
        if targets.contains(&Target::ModelSettings) && !settings && !models {
            // 選択中のモデルの、メモリ上の設定も既定に戻す (ファイルを書き直したあとに行う: 先に行うと、保存スレッドが
            // 既定値を書いてしまい、「書き直した件数」が実際より少なく数えられる)
            self.change(|d| {
                d.model_settings = ModelSettings::default();
                Ok(())
            })?;
        }
        if shared_models {
            self.shared_models.end_reset();
        }
        if targets.contains(&Target::Logs) {
            // ログのファイルを消したので、開き直してから結果を書く
            crate::logging::reopen();
        }
        // 設定を消したあとは、既定値との違いを次に書くときの基準も既定に戻す
        *self.shared.last_saved.lock().unwrap() = {
            let d = self.shared.desired.lock().unwrap();
            serde_json::to_value(Persisted {
                selected_model: d.model.clone(),
                model_order: d.model_order.clone(),
                global: d.global.clone(),
                route: d.route.clone(),
            })
            .unwrap_or_default()
        };
        for t in &report.done {
            log_info!(
                "reset",
                "done target={} files={} bytes={} items={}",
                t.target.name(),
                t.files,
                t.bytes,
                t.items
            );
        }
        for f in &report.failed {
            log_warn!(
                "reset",
                "could not remove path={:?} reason={:?}",
                f.path,
                f.reason
            );
        }
        if !report.kept.is_empty() {
            log_info!("reset", "left untouched count={}", report.kept.len());
        }
        {
            let mut st = self.shared.status.lock().unwrap();
            st.last_error = None;
            st.device_error = None;
            st.monitor_error = None;
            st.monitor_warning = None;
            if st.state == State::Error {
                st.state = State::Stopped;
            }
            st.data_epoch += 1;
            st.revision += 1;
        }
        Ok(report)
    }

    pub fn shared_models(&self) -> &SharedModels {
        &self.shared_models
    }

    pub fn start(&self) -> ServerCoreResult<()> {
        // 共用モデルがそろうまでは始めない: HuBERT は必ず要る。F0 ありのモデルには、AstraF0 か RMVPE のどちらかも要る
        // (選ばれたほうがまだ使えなくても、もう一方が使えれば始められる。engine_f0_estimator)。
        let sm = self.shared_models.status();
        let (selected, estimator) = {
            let d = self.shared.desired.lock().unwrap();
            let selected = d
                .model
                .as_deref()
                .and_then(|id| self.shared.store.get(id).ok());
            (selected, d.global.f0_estimator.clone())
        };
        let ready = |f: &crate::shared::SharedFileStatus| f.state == SharedState::Ready;
        let lacks_f0 =
            selected.as_ref().is_none_or(|m| m.has_f0) && !ready(&sm.astraf0) && !ready(&sm.rmvpe);
        // ContentVec 以外の特徴抽出モデルで学習されたモデルは、hubert_base.pt の代わりにそれを使う
        let own_embedder = selected
            .as_ref()
            .is_some_and(|m| m.embedder_name() != "contentvec");
        if sm.hubert.busy() || (lacks_f0 && sm.f0(&estimator).busy()) {
            return Err(ServerCoreError::new(
                "conflict",
                "the shared models (HuBERT / AstraF0 / RMVPE) are still being downloaded or verified",
            ));
        }
        if let Some(meta) = selected.as_ref().filter(|_| own_embedder) {
            self.embedder_ready(meta)?;
        }
        let lacks_hubert = !own_embedder && !ready(&sm.hubert);
        if lacks_hubert || lacks_f0 {
            let which = if lacks_hubert {
                "hubert_base.pt"
            } else if estimator == "rmvpe" {
                "rmvpe.pt"
            } else {
                "astraf0.pt"
            };
            return Err(ServerCoreError::new(
                "conflict",
                format!(
                    "the shared model {which} is not available (see shared_models in the status)"
                ),
            ));
        }
        self.change(|d| {
            if d.model.is_none() {
                return Err(ServerCoreError::new("conflict", "no model is selected"));
            }
            d.running = true;
            Ok(())
        })?;
        Ok(())
    }

    pub fn stop(&self) -> ServerCoreResult<()> {
        self.change(|d| {
            d.running = false;
            Ok(())
        })?;
        Ok(())
    }

    pub fn status(&self) -> Status {
        let mut s = self.shared.status.lock().unwrap().clone();
        s.ws = self.shared.port.status();
        s.samples = self.shared.sample_progress();
        s.gpu_runtime = self.shared.gpu_runtime_status_cached();
        s.models_rev = self.models_rev();
        s
    }

    fn models_rev(&self) -> u64 {
        self.shared.store.rev() + self.shared.order_rev.load(Ordering::Relaxed)
    }

    /// 状態が変わったかどうかだけを安く見るための値 (状態の版、ストリームポート、モデルの一覧の版)。
    /// 前回と同じなら、[`status`](Self::status) を作り直して送る必要はない。
    pub fn status_key(&self) -> (u64, Option<crate::port::PortStatus>, u64) {
        let revision = self.shared.status.lock().unwrap().revision;
        (revision, self.shared.port.status(), self.models_rev())
    }

    fn wait_applied(&self, generation: u64, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut applied = self.shared.applied.lock().unwrap();
        while *applied < generation {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            applied = self
                .shared
                .applied_cv
                .wait_timeout(applied, deadline - now)
                .unwrap()
                .0;
        }
        true
    }

    /// これまでの変更がすべて反映される (エンジンの構築や経路の切り替えが終わる) まで待つ。
    /// 時間内に終われば true。
    pub fn wait_settled(&self, timeout: Duration) -> bool {
        let generation = self.shared.desired.lock().unwrap().generation;
        self.wait_applied(generation, timeout)
    }

    pub fn devices(&self) -> ServerCoreResult<Vec<device::DeviceEntry>> {
        device::enumerate_devices(
            self.shared.opts.device_rate,
            self.shared.opts.all_audio_devices,
        )
        .map_err(|e| ServerCoreError::new("io", e))
    }
}

impl Drop for ServerCore {
    fn drop(&mut self) {
        {
            // 待つ側は時間切れなしで待つので、確かめてから待ちに入るまでの間に知らせて取りこぼさないよう、ロックの中で立てる
            let _desired = self.shared.desired.lock().unwrap();
            let _pending = self.shared.pending.lock().unwrap();
            self.shared.shutdown.store(true, Ordering::Release);
        }
        self.shared.wake.notify_all();
        self.shared.pending_cv.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        if let Some(t) = self.saver.take() {
            let _ = t.join();
        }
        self.shared.write_pending();
    }
}

// ------------------------------------------------------------------------------------------------- 変換スレッド

/// エンジンの作り直しが要るかどうかを決める組。
#[derive(Clone, PartialEq)]
struct EngineKey {
    model: String,
    /// モデルの取り込み時刻 (消したモデルと同じ ID の、別のモデルを見分ける)。
    model_created: u64,
    backend: String,
    precision: String,
    f0_mode: String,
    /// エンジンに渡す音高の推定方法 ([`engine_f0_estimator`])。
    f0_estimator: String,
    /// エンジンに渡す軽量化モード ([`engine_lite_mode`])。
    lite_mode: String,
    chunk_ms: u32,
    context_ms: u32,
    crossfade_ms: u32,
    sola_ms: u32,
    threads: u32,
    cpus: Vec<u32>,
    gpu: Option<u32>,
    /// GPU では話者がグラフに焼き込まれるので鍵に入れる (CPU では None)。
    speaker: Option<u32>,
    /// エンジンに持たせる index の版 (持たせないなら None)。[`index_in_engine`] 参照。
    index: Option<u64>,
    /// 特徴抽出モデルの種類 (モデルの編集で変わりうる)。
    embedder: String,
}

impl EngineKey {
    /// 推論窓の長さ (16 kHz のサンプル数)。HuBERT のコンパイル結果はこの長さごと。
    fn window_samples(&self) -> u32 {
        (self.context_ms + self.chunk_ms + self.crossfade_ms + self.sola_ms) * 16
    }

    /// RMVPE に入れる長さ (16 kHz のサンプル数。エンジンと同じ規則)。rolling ではチャンク長が 0.27 秒以下で
    /// 推論窓が 0.31 秒以上なら 4960 で一定、full では推論窓と同じ。
    fn f0_samples(&self) -> u32 {
        let window = self.window_samples();
        if self.f0_mode == "full" {
            window
        } else {
            window.min(5120 * ((self.chunk_ms * 16 + 800 - 1) / 5120 + 1) - 160)
        }
    }

    /// 推論窓の長さが同じか (HuBERT を使いまわせる)。
    fn same_lengths(&self, next: &EngineKey) -> bool {
        self.window_samples() == next.window_samples()
    }

    /// 新しいエンジン `next` が、このエンジンの HuBERT / RMVPE (コンパイル済みの段) を使いまわせるか。
    /// TensorRT / ROCm バックエンドは、GPU・精度が同じで、長さ (HuBERT: 推論窓、RMVPE: F0 の入力長) が同じ段を、
    /// 生きているストリームから引き継ぐ (`src/engines/rvc/src/rvcn_trt_plugin.cpp`、`src/engines/rvc/docs/core_api.md` 4 節)。
    /// AstraF0 は CPU で動くので、引き継ぐものは無い。どちらの長さも違うなら何も引き継げないので、残さない (GPU メモリが二重になるだけ)。
    fn shares_stages(&self, next: &EngineKey) -> bool {
        // HuBERT は精度によらず fp32。RMVPE は精度 (fp16 では畳み込み部が fp16) ごと。
        reuses_stages(&self.backend)
            && self.backend == next.backend
            && self.gpu == next.gpu
            && (self.same_lengths(next)
                || (self.f0_estimator == "rmvpe"
                    && next.f0_estimator == "rmvpe"
                    && self.precision == next.precision
                    && self.f0_samples() == next.f0_samples()))
    }
}

enum Source {
    Mic {
        consumer: Consumer,
        _stream: device::AudioStream,
    },
    Port,
}

enum Sink {
    Speaker {
        producer: Producer,
        _stream: device::AudioStream,
    },
    Port,
}

struct Io {
    route: Route,
    source: Source,
    sink: Sink,
    audio: Arc<AudioShared>,
    model_rate: u32,
    /// デバイスを実際に開いたレート (デバイスを使わない側は 0)。
    in_rate: u32,
    out_rate: u32,
    /// 排他モードで開いた側の構成。
    in_exclusive: Option<device::ExclusiveInfo>,
    out_exclusive: Option<device::ExclusiveInfo>,
}

/// REST に出す秒数の丸め (0.06280000000000001 のような 2 進小数の誤差を見せない。1 µs 単位)。
fn round_sec(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

/// モニタ出力: 変換後の音声を、主の出力とは別のデバイスにも流す。
struct Monitor {
    /// 指定された名前 (route.monitor_device)。
    name: String,
    producer: Producer,
    _stream: device::AudioStream,
    audio: Arc<AudioShared>,
    /// デバイスを開いたレート。
    rate: u32,
    resampler: Option<Resampler>,
    buf: Vec<f32>,
    overruns: u64,
}

/// 変換スレッドがログのために覚えておくもの (前回書いた状態と、連発を間引くための窓)。
struct WorkerLog {
    state: String,
    /// 「開始」を書いたあと、まだ「停止」を書いていない。
    running: bool,
    monitor: String,
    sleep: String,
    priority: String,
    miss: Burst,
    dropped: Burst,
    device: Burst,
    /// 前回見た数: 入力の取りこぼし + 出力の不足 + モニタの不足 + モニタの破棄。
    xruns: u64,
    dropped_ms: f64,
    summary_at: Instant,
    summary_blocks: u64,
    summary_misses: u64,
}

/// 連発する出来事をまとめる窓。
const BURST_WINDOW: Duration = Duration::from_secs(10);
/// 動作中の要約を書く間隔。
const SUMMARY_EVERY: Duration = Duration::from_secs(60);

struct Worker {
    log: WorkerLog,
    affinity: Affinity,
    /// 最後に GPU キャッシュを掃除したときの (上限, 使用中のもの)。
    cache_checked: Option<(u64, HashSet<String>)>,
    /// プロセスの優先度について最後に決めた値 (None: まだ何もしていない)。
    process_high: Option<bool>,
    /// スリープの抑止 (持っている間だけ有効)。
    sleep: Option<SleepInhibitor>,
    /// 取得に失敗した (止まるまで繰り返さない)。
    sleep_failed: bool,
    pending_applied: std::cell::Cell<Option<u64>>,
    /// 経路を開き直した (次に変換を始める前に、たまった入力を捨てる)。
    io_fresh: bool,
    /// モニタ出力 (開いている間だけ Some)。
    monitor: Option<Monitor>,
    /// 開けなかったモニタのデバイス名 (同じ指定の間は繰り返し試さない)。
    monitor_failed: Option<String>,
    shared: Arc<Shared>,
    seen: u64,
    engine_epoch: u64,
    desired: Desired,
    engine: Option<(EngineKey, rvcn::Engine)>,
    io: Option<Io>,
    /// 素通し用 (入力レート → 出力レート)。素通しはエンジンを通らないので、ここだけ自前で変換する。
    pass: Option<Resampler>,
    /// 直前のブロックが素通しだったか。
    passthrough: bool,
    /// エンジンに設定してある (入力レート, 出力レート)。
    rates: (u32, u32),
    /// いま相手にしているストリームポートの接続。
    session: Option<u64>,
    times: Vec<f64>,
    time_pos: usize,
    perf: PerfStatus,
    mic_dropped: u64,
    buf_in: Vec<f32>,
    buf_out: Vec<f32>,
    applied_pitch: f32,
    applied_speaker: u32,
    applied_index: (f32, f32),
    applied_noise: rvcn::NoiseConfig,
}

impl Worker {
    fn new(shared: Arc<Shared>) -> Worker {
        let desired = shared.desired.lock().unwrap().clone();
        Worker {
            log: WorkerLog {
                state: String::new(),
                running: false,
                monitor: String::new(),
                sleep: String::new(),
                priority: String::new(),
                miss: Burst::new(BURST_WINDOW),
                dropped: Burst::new(BURST_WINDOW),
                device: Burst::new(BURST_WINDOW),
                xruns: 0,
                dropped_ms: 0.0,
                summary_at: Instant::now(),
                summary_blocks: 0,
                summary_misses: 0,
            },
            affinity: Affinity::capture(),
            cache_checked: None,
            process_high: None,
            sleep: None,
            sleep_failed: false,
            pending_applied: std::cell::Cell::new(None),
            io_fresh: false,
            monitor: None,
            monitor_failed: None,
            shared,
            seen: 0,
            engine_epoch: 0,
            desired,
            engine: None,
            io: None,
            pass: None,
            passthrough: false,
            rates: (0, 0),
            session: None,
            times: Vec::with_capacity(512),
            time_pos: 0,
            perf: PerfStatus::default(),
            mic_dropped: 0,
            buf_in: Vec::new(),
            buf_out: Vec::new(),
            applied_pitch: 0.0,
            applied_speaker: 0,
            applied_index: (0.0, 0.5),
            applied_noise: rvcn::NoiseConfig::default(),
        }
    }

    fn set_status(&self, f: impl FnOnce(&mut Status)) {
        let mut s = self.shared.status.lock().unwrap();
        f(&mut s);
        s.revision += 1;
    }

    /// 「この世代まで反映した」と知らせる予約。実際に知らせるのは、状態変化の後始末 (モニタ出力、スリープの抑止、
    /// 優先度) が済んでから (`flush_applied`)。`wait_ms` で待っている側が、後始末の前の状態を見ないようにするため。
    fn mark_applied(&self, generation: u64) {
        // 反映が終わった (成功でも失敗でも): 構築中の表示を消す
        if self.shared.status.lock().unwrap().build.is_some() {
            self.set_status(|s| s.build = None);
        }
        self.pending_applied.set(Some(generation));
    }

    fn flush_applied(&self) {
        if let Some(generation) = self.pending_applied.take() {
            *self.shared.applied.lock().unwrap() = generation;
            self.shared.applied_cv.notify_all();
        }
    }

    fn reset_perf(&mut self) {
        self.log.xruns = 0;
        self.log.dropped_ms = 0.0;
        self.log.summary_at = Instant::now();
        self.log.summary_blocks = 0;
        self.log.summary_misses = 0;
        self.times.clear();
        self.time_pos = 0;
        self.perf = PerfStatus::default();
        self.mic_dropped = 0;
    }

    /// 状態が変わったあとの後始末: GPU キャッシュの掃除、スリープの抑止、プロセスの優先度。
    fn after_state_change(&mut self) {
        if self.engine.is_none() {
            self.shared.cache_in_use.lock().unwrap().clear();
        }
        let in_use = self.shared.cache_in_use.lock().unwrap().clone();
        // ここは設定の変更 (スライダーの操作) のたびに、変換スレッドの中で通る。上限も使用中のものも変わっていなければ、
        // ディスクを見に行かない
        let key = (self.desired.global.gpu_cache_max_bytes(), in_use);
        let removed = if self.cache_checked.as_ref() == Some(&key) {
            cache::Removed::default()
        } else {
            cache::enforce(&self.shared.cache_dir(), key.0, &key.1)
        };
        self.cache_checked = Some(key);
        if !removed.entries.is_empty() {
            log_info!(
                "cache",
                "removed old GPU cache entries count={} bytes={} names={:?}",
                removed.entries.len(),
                removed.bytes,
                removed.entries
            );
        }
        self.sync_exclusive_status();
        self.sync_monitor();
        self.sync_sleep();
        self.sync_process_priority();
        self.log_status_changes();
    }

    /// 状態の変わり目をログに書く (開始 / 停止 / エラー、モニタ、スリープの抑止、プロセスの優先度)。
    fn log_status_changes(&mut self) {
        let s = self.shared.status.lock().unwrap().clone();
        let state = format!(
            "{:?}|{:?}|{:?}|{:?}|{:?}",
            s.state, s.model, s.last_error, s.input_device, s.output_device
        );
        if state != self.log.state {
            self.log.state = state;
            let was_running = std::mem::replace(&mut self.log.running, s.state == State::Running);
            self.log.running |= was_running && s.state == State::Loading;
            match s.state {
                State::Running => log_info!(
                    "convert",
                    "started model={:?} input={} output={} input_device={:?} output_device={:?}",
                    s.model.as_deref().unwrap_or(""),
                    if s.route.input == InputKind::Mic {
                        "mic"
                    } else {
                        "ws"
                    },
                    if s.route.output == OutputKind::Speaker {
                        "speaker"
                    } else {
                        "ws"
                    },
                    s.input_device.as_deref().unwrap_or("-"),
                    s.output_device.as_deref().unwrap_or("-")
                ),
                State::Error => log_error!(
                    "convert",
                    "stopped with an error kind={} direction={} device={:?} message={:?}",
                    s.device_error.as_ref().map(|e| e.kind).unwrap_or("engine"),
                    s.device_error.as_ref().map(|e| e.direction).unwrap_or("-"),
                    s.device_error
                        .as_ref()
                        .map(|e| e.device.as_str())
                        .unwrap_or("-"),
                    s.last_error.as_deref().unwrap_or("")
                ),
                State::Stopped if was_running => log_info!(
                    "convert",
                    "stopped model={:?} blocks={} proc_ms_p50={:.1} proc_ms_max={:.1} overruns={} input_dropped_ms={:.0}",
                    s.model.as_deref().unwrap_or(""),
                    self.perf.blocks,
                    self.perf.proc_ms_p50,
                    self.perf.proc_ms_max,
                    self.perf.deadline_misses,
                    self.perf.input_dropped_ms
                ),
                _ => {}
            }
        }
        let monitor = format!("{:?}|{:?}", s.monitor_device, s.monitor_warning);
        if monitor != self.log.monitor {
            if let Some(w) = &s.monitor_warning {
                log_warn!(
                    "monitor",
                    "monitor output is not available kind={} message={w:?}",
                    s.monitor_error.as_ref().map(|e| e.kind).unwrap_or("-")
                );
            } else if let Some(d) = &s.monitor_device {
                log_info!("monitor", "monitor output opened device={d:?}");
            } else if !self.log.monitor.is_empty() && self.log.monitor != "None|None" {
                log_info!("monitor", "monitor output closed");
            }
            self.log.monitor = monitor;
        }
        let sleep = format!("{}|{:?}", s.sleep_inhibited, s.sleep_inhibit_warning);
        if sleep != self.log.sleep {
            if let Some(w) = &s.sleep_inhibit_warning {
                log_warn!(
                    "sleep",
                    "cannot prevent the system from sleeping message={w:?}"
                );
            } else if s.sleep_inhibited {
                log_info!("sleep", "sleep inhibition acquired");
            } else if !self.log.sleep.is_empty() {
                log_info!("sleep", "sleep inhibition released");
            }
            self.log.sleep = sleep;
        }
        let priority = format!("{}|{:?}", s.process_priority, s.process_priority_warning);
        if priority != self.log.priority {
            if let Some(w) = &s.process_priority_warning {
                log_warn!(
                    "priority",
                    "cannot change the process priority message={w:?}"
                );
            } else if !self.log.priority.is_empty() {
                log_info!("priority", "process priority is now {}", s.process_priority);
            }
            self.log.priority = priority;
        }
    }

    /// 性能に関わる出来事 (処理の超過、入力の破棄、デバイスの取りこぼし / 不足) と、動作中の定期的な要約。
    /// 出来事は発生時に 1 行。続くときは窓 (10 秒) の間は数えるだけにして、まとめて 1 行にする。
    /// ここは変換スレッドの中: 行を作ってキューに入れるだけで、待たない (`logging.rs`)。
    fn log_perf(&mut self, ms: f64, chunk_ms: u32) {
        let p = &self.perf;
        if ms > chunk_ms as f64 && self.log.miss.hit(1) {
            log_warn!(
                "perf",
                "processing overrun proc_ms={ms:.1} chunk_ms={chunk_ms} block={} total_overruns={}",
                p.blocks,
                p.deadline_misses
            );
        }
        if p.input_dropped_ms > self.log.dropped_ms {
            let add = p.input_dropped_ms - self.log.dropped_ms;
            if self.log.dropped.hit(add as u64) {
                log_warn!(
                    "perf",
                    "input dropped (backlog over the limit) ms={add:.0} total_ms={:.0}",
                    p.input_dropped_ms
                );
            }
        }
        self.log.dropped_ms = p.input_dropped_ms;
        let xruns = p.device_in_overruns
            + p.device_out_underruns
            + p.device_out_overruns
            + p.monitor_underruns
            + p.monitor_overruns;
        if xruns > self.log.xruns && self.log.device.hit(xruns - self.log.xruns) {
            log_warn!(
                "perf",
                "audio device overrun / underrun input_overruns={} output_underruns={} output_overruns={} monitor_underruns={} monitor_overruns={}",
                p.device_in_overruns,
                p.device_out_underruns,
                p.device_out_overruns,
                p.monitor_underruns,
                p.monitor_overruns
            );
        }
        self.log.xruns = xruns;
        if let Some((n, t)) = self.log.miss.drain()
            && n > 0
        {
            log_warn!(
                "perf",
                "processing overrun count={n} in the last {:.0} s",
                t.as_secs_f64()
            );
        }
        if let Some((n, t)) = self.log.dropped.drain()
            && n > 0
        {
            log_warn!(
                "perf",
                "input dropped ms={n} more in the last {:.0} s",
                t.as_secs_f64()
            );
        }
        if let Some((n, t)) = self.log.device.drain()
            && n > 0
        {
            log_warn!(
                "perf",
                "audio device overrun / underrun count={n} in the last {:.0} s",
                t.as_secs_f64()
            );
        }
        if self.log.summary_at.elapsed() >= SUMMARY_EVERY {
            log_info!(
                "perf",
                "summary blocks={} proc_ms_p50={:.1} proc_ms_p99={:.1} proc_ms_max={:.1} overruns={} input_dropped_ms={:.0} input_overruns={} output_underruns={} (last {:.0} s: blocks={} overruns={})",
                p.blocks,
                p.proc_ms_p50,
                p.proc_ms_p99,
                p.proc_ms_max,
                p.deadline_misses,
                p.input_dropped_ms,
                p.device_in_overruns,
                p.device_out_underruns,
                self.log.summary_at.elapsed().as_secs_f64(),
                p.blocks.saturating_sub(self.log.summary_blocks),
                p.deadline_misses.saturating_sub(self.log.summary_misses)
            );
            self.log.summary_at = Instant::now();
            self.log.summary_blocks = p.blocks;
            self.log.summary_misses = p.deadline_misses;
        }
    }

    /// 状態の「排他モードで開いている構成」を、いま開いている経路に合わせる (閉じていれば null)。
    fn sync_exclusive_status(&self) {
        let (input, output) = match &self.io {
            Some(io) => (io.in_exclusive.clone(), io.out_exclusive.clone()),
            None => (None, None),
        };
        let stale = {
            let s = self.shared.status.lock().unwrap();
            s.input_exclusive != input || s.output_exclusive != output
        };
        if stale {
            self.set_status(|s| {
                s.input_exclusive = input;
                s.output_exclusive = output;
            });
        }
    }

    /// モニタ出力を、いまの状態に合わせる: 変換が動いていて `route.monitor_device` があれば開き、無ければ閉じる。
    /// 開けなくても変換と主の出力は止めない (status.monitor_warning に理由を出す)。
    fn sync_monitor(&mut self) {
        let running = self.desired.running && self.io.is_some() && self.engine.is_some();
        let want = self
            .desired
            .route
            .monitor_device
            .clone()
            .filter(|_| running);
        if want.is_none() {
            self.monitor_failed = None;
        }
        if self.monitor.as_ref().map(|m| &m.name) == want.as_ref() {
            if want.is_none() && self.shared.status.lock().unwrap().monitor_warning.is_some() {
                self.set_status(|s| s.monitor_warning = None);
            }
            return;
        }
        self.monitor = None; // 先に閉じる
        let Some(name) = want else {
            self.set_status(|s| {
                s.monitor_device = None;
                s.monitor_warning = None;
                s.monitor_error = None;
            });
            return;
        };
        if self.monitor_failed.as_ref() == Some(&name) {
            return;
        }
        let audio = Arc::new(AudioShared::new(self.desired.global.monitor_gain_db as f32));
        let (producer, consumer) = ring::ring(192_000 * 2);
        // 主の経路と同じ理由で、デバイスを開く間だけ起動時の CPU 割り当てに戻す
        let pinned = Affinity::capture();
        self.affinity.restore();
        let opened = device::open_devices(
            None,
            Some(name.as_str()),
            self.shared.opts.device_rate,
            self.shared.opts.device_period_ms,
            None,
            Some(Render::new(consumer, audio.clone())),
            &audio,
        );
        pinned.restore();
        match opened {
            Ok(o) if o.output.is_some() => {
                let text = o.output_text.clone();
                self.monitor = Some(Monitor {
                    name,
                    producer,
                    _stream: o.output.unwrap(),
                    audio,
                    rate: o.output_rate,
                    resampler: None,
                    buf: Vec::new(),
                    overruns: 0,
                });
                // 主の出力と同じ機器を共有で使っている場合は、開けるが二重に聞こえるので知らせる
                let warning = self.output_conflict(&self.desired.route).ok().flatten();
                self.set_status(|s| {
                    s.monitor_device = Some(text);
                    s.monitor_warning = warning;
                    s.monitor_error = None;
                });
            }
            Ok(_) => {}
            Err(mut e) => {
                self.monitor_failed = Some(name);
                e.direction = "monitor";
                self.set_status(|s| {
                    s.monitor_device = None;
                    s.monitor_warning = Some(format!("monitor: {e}"));
                    s.monitor_error = Some(e);
                });
            }
        }
    }

    fn output_conflict(&self, route: &Route) -> Result<Option<String>, String> {
        output_conflict(route)
    }

    /// モニタ出力へ 1 ブロック渡す (`block` は出力レート、出力ゲインを掛ける前)。
    fn write_monitor(&mut self, block: &[f32], rate: u32) {
        let Some(m) = self.monitor.as_mut() else {
            return;
        };
        m.audio
            .set_gain_db(self.desired.global.monitor_gain_db as f32);
        // デバイスのレートが違えば変換する (素通し用と同じ変換器)
        if m.resampler.as_ref().is_none_or(|r| r.from_rate() != rate) {
            m.resampler = Some(Resampler::new(rate, m.rate));
        }
        let r = m.resampler.as_mut().unwrap();
        let data: &[f32] = if r.is_identity() {
            block
        } else {
            m.buf.clear();
            r.process(block, &mut m.buf);
            &m.buf
        };
        // モニタのデバイスの時計が遅いと、たまり続けて遅れが伸びる。0.25 秒 + 1 ブロックを超えていたら、たまった分を捨てる
        let queued = m.producer.len();
        if queued > m.rate as usize / 4 + data.len() {
            m.audio
                .trim_to
                .store(data.len() + m.rate as usize / 10, Ordering::Release);
            m.overruns += 1;
        }
        m.producer.push(data);
    }

    /// スリープの抑止を、いまの状態に合わせる: 設定が有効で、変換が動いている間 (開始〜停止) だけ持つ。
    /// 素通しの間も、WebSocket の入力を待っている間も「動いている」に含める (音声の経路は開いたままなので)。
    fn sync_sleep(&mut self) {
        let running = self.desired.running && self.io.is_some() && self.engine.is_some();
        let want = os::wants_sleep_inhibit(self.desired.global.prevent_sleep, running);
        if !want {
            self.sleep_failed = false;
            if self.sleep.take().is_some()
                || self
                    .shared
                    .status
                    .lock()
                    .unwrap()
                    .sleep_inhibit_warning
                    .is_some()
            {
                self.set_status(|s| {
                    s.sleep_inhibited = false;
                    s.sleep_inhibit_warning = None;
                });
            }
            return;
        }
        if self.sleep.is_some() || self.sleep_failed {
            return;
        }
        match SleepInhibitor::acquire("voice conversion is running") {
            Ok(guard) => {
                self.sleep = Some(guard);
                self.set_status(|s| {
                    s.sleep_inhibited = true;
                    s.sleep_inhibit_warning = None;
                });
            }
            Err(e) => {
                self.sleep_failed = true;
                self.set_status(|s| {
                    s.sleep_inhibited = false;
                    s.sleep_inhibit_warning = Some(e);
                });
                self.log_status_changes();
            }
        }
    }

    /// プロセスの優先度を、いまの状態 (動作中か、バックエンド、素通し) に合わせる。変わるときだけ OS を呼ぶ。
    fn sync_process_priority(&mut self) {
        let running = self.desired.running && self.io.is_some() && self.engine.is_some();
        let backend = self.engine.as_ref().map_or("", |(k, _)| k.backend.as_str());
        let high = os::wants_high_priority(
            self.shared.opts.process_priority,
            cfg!(windows),
            running,
            backend,
            self.desired.global.passthrough,
        );
        if self.process_high == Some(high) {
            return;
        }
        // normal の指定で、まだ一度も上げていないなら何もしない (起動元から引き継いだ優先度を触らない)
        let result = if !high && self.process_high.is_none() {
            Ok(())
        } else {
            os::set_process_priority(high)
        };
        self.process_high = Some(high);
        let actual = os::process_priority();
        self.set_status(|s| {
            s.process_priority = actual;
            s.process_priority_warning = result.err();
        });
    }

    fn fail(&mut self, message: String) {
        self.io = None;
        self.engine = None;
        // 失敗したら止める (同じ失敗を繰り返さない)。望む状態も書き換える。
        {
            let mut d = self.shared.desired.lock().unwrap();
            // 失敗したのは、いま反映していた世代。その間に新しい指示 (別のモデルを選んだ、設定を直した等) が来ていたら、
            // そちらの「動作中」は消さない (消すと、次の指示で始まるはずの変換が黙って止まる)
            if d.generation == self.seen {
                d.running = false;
            }
            self.desired.running = false;
        }
        self.set_status(|s| {
            s.state = State::Error;
            s.engine = None;
            s.input_device = None;
            s.output_device = None;
            s.last_error = Some(message);
        });
    }

    fn engine_key(&self, d: &Desired, model: &str) -> EngineKey {
        let (m, g) = (&d.model_settings, &d.global);
        let gpu = g.backend != "cpu";
        EngineKey {
            model: model.to_string(),
            model_created: d.model_created,
            backend: g.backend.clone(),
            precision: g.precision.clone(),
            f0_mode: g.f0_mode.clone(),
            f0_estimator: self.shared.f0_estimator(&g.f0_estimator).to_string(),
            lite_mode: engine_lite_mode(
                &g.lite_mode,
                &g.backend,
                &d.embedder,
                self.shared.causal_hubert_ready(&g.lite_mode),
            )
            .to_string(),
            chunk_ms: m.chunk_ms(),
            context_ms: m.context_ms(),
            crossfade_ms: g.effective_crossfade_ms(m.chunk_ms()),
            sola_ms: g.sola_ms(),
            threads: g.threads,
            cpus: g.cpu_affinity.clone(),
            gpu: g.gpu_device,
            speaker: gpu.then_some(m.speaker_id),
            index: index_in_engine(&g.backend, d.index_rev, m.index_ratio),
            embedder: d.embedder.clone(),
        }
    }

    fn build_engine(&self, d: &Desired, key: &EngineKey) -> ServerCoreResult<rvcn::Engine> {
        // エンジンは cpu_affinity の先頭をこのスレッドに適用し、ワーカーはこのスレッドの固定を引き継ぐ。
        // 前のエンジンの固定が残ったまま「固定なし」のエンジンを作ると全スレッドが 1 つの CPU に乗ってしまうので、
        // 作る前に必ず起動時の状態へ戻す。
        self.affinity.restore();
        let o = &self.shared.opts;
        let synth = self.shared.store.model_path(&key.model)?;
        let s = &d.model_settings;
        let cache = o
            .cache_dir
            .clone()
            .unwrap_or_else(|| o.data_dir.join("cache"));
        // 鍵を作ってからここまでの間に index が消されていたら index なしで作る (次の世代の reconcile で揃う)
        let index = if key.index.is_some() {
            self.shared.store.index_path(&key.model)?
        } else {
            None
        };
        if key.backend != "cpu" {
            std::fs::create_dir_all(&cache)
                .map_err(|e| ServerCoreError::io("create cache directory", e))?;
        }
        // 特徴抽出モデル: 声のモデルが学習に使ったもの (ContentVec なら hubert_base.pt)
        let hubert = match key.embedder.as_str() {
            "contentvec" => o.hubert.clone(),
            name => {
                let ready = self
                    .shared
                    .status
                    .lock()
                    .unwrap()
                    .shared_models
                    .embedder(name)
                    .is_some_and(|f| f.state == SharedState::Ready);
                if !ready {
                    return Err(ServerCoreError::new(
                        "conflict",
                        format!("the feature model {name} used by this model is not available"),
                    ));
                }
                o.shared
                    .embedder_dir
                    .clone()
                    .unwrap_or_else(|| crate::shared::embedder_dir(&o.data_dir))
                    .join(format!("{name}.bin"))
            }
        };
        let f0_file = if key.f0_estimator == "rmvpe" {
            o.rmvpe.clone()
        } else {
            o.astraf0_path()
        };
        // 因果的 HuBERT: 軽量化モード 2 のときだけ渡す
        let lite_mode = rvcn::LiteMode::from_name(&key.lite_mode).unwrap_or_default();
        let causal_hubert = self.shared.causal_hubert_path(lite_mode.name());
        let config = rvcn::Config {
            backend: rvcn::Backend::from_name(&key.backend)
                .ok_or_else(|| ServerCoreError::invalid("unknown backend"))?,
            synth,
            hubert,
            // エンジンは、渡されたファイルの中身で AstraF0 か RMVPE かを見分ける (F0 なしのモデルでは無くてよい)
            rmvpe: Some(f0_file).filter(|p| p.is_file()),
            cache_dir: (key.backend != "cpu").then_some(cache),
            // レートは経路と接続で決まるので、作成後に sync_rates が設定する
            in_sample_rate: None,
            out_sample_rate: None,
            chunk_sec: key.chunk_ms as f64 / 1000.0,
            context_sec: key.context_ms as f64 / 1000.0,
            crossfade_sec: key.crossfade_ms as f64 / 1000.0,
            sola_sec: key.sola_ms as f64 / 1000.0,
            lite_mode,
            causal_hubert,
            f0_mode: if key.f0_mode == "full" {
                rvcn::F0Mode::Full
            } else {
                rvcn::F0Mode::Rolling
            },
            threads: key.threads,
            cpus: key.cpus.clone(),
            spin_us: None,
            device: key.gpu,
            precision: rvcn::Precision::from_name(&key.precision).unwrap_or_default(),
            speaker_id: s.speaker_id,
            pitch_shift: s.pitch_shift as f32,
            index,
            index_ratio: s.index_ratio as f32,
            protect: s.protect as f32,
            seed: None,
        };
        Ok(rvcn::Engine::new(&config)?)
    }

    fn open_io(
        &self,
        route: &Route,
        model_rate: u32,
    ) -> Result<(Io, Option<String>, Option<String>), device::DeviceError> {
        let o = &self.shared.opts;
        let audio = Arc::new(AudioShared::new(0.0));
        let want_mic = route.input == InputKind::Mic;
        let want_spk = route.output == OutputKind::Speaker;
        // リングは 2 秒分 (滞留の上限は設定側で別に管理する)。デバイスのレートは開くまで分からないので、上限の 192 kHz で取る
        let (in_prod, in_cons) = ring::ring(if want_mic { 192_000 * 2 } else { 16 });
        let (out_prod, out_cons) = ring::ring(if want_spk { 192_000 * 2 } else { 16 });
        let in_name = route
            .input_device
            .clone()
            .unwrap_or_else(|| "default".into());
        let out_name = route
            .output_device
            .clone()
            .unwrap_or_else(|| "default".into());
        // 音声デバイスのスレッドは、この呼び出しの中で作られる。Linux では新しいスレッドが作成元の CPU 固定を引き継ぐので、
        // エンジンがこのスレッドを cpu_affinity の先頭に固定したままだと、デバイスのスレッドが変換スレッドと同じコアに乗る
        // (待たずに返るデバイスでは空回りしてコアを取り合い、変換が遅くなる)。開く間だけ起動時の割り当てに戻す。
        let pinned = Affinity::capture();
        self.affinity.restore();
        let opened = device::open_devices_with(
            want_mic.then_some(in_name.as_str()),
            want_spk.then_some(out_name.as_str()),
            o.device_rate,
            o.device_period_ms,
            want_mic.then(|| Capture::new(in_prod, audio.clone())),
            want_spk.then(|| Render::new(out_cons, audio.clone())),
            &audio,
            device::Exclusive {
                input: route.input_exclusive,
                output: route.output_exclusive,
            },
        );
        pinned.restore();
        let opened = opened?;
        for (direction, info) in [
            ("input", &opened.input_exclusive),
            ("output", &opened.output_exclusive),
        ] {
            if let Some(i) = info {
                log_info!(
                    "audio",
                    "exclusive mode {direction} opened sample_rate={} channels={} format={:?} period_ms={:.3} buffer_frames={} \
                     device_min_period_ms={:.3} device_default_period_ms={:.3} stream_latency_ms={:.3}",
                    i.sample_rate,
                    i.channels,
                    i.format,
                    i.period_ms,
                    i.buffer_frames,
                    i.min_period_ms,
                    i.default_period_ms,
                    i.stream_latency_ms
                );
            }
        }
        let (in_exclusive, out_exclusive) = (
            opened.input_exclusive.clone(),
            opened.output_exclusive.clone(),
        );
        audio.accepting.store(true, Ordering::Release);
        let (in_text, in_rate) = (opened.input_text, opened.input_rate);
        let (out_text, out_rate) = (opened.output_text, opened.output_rate);
        let source = match opened.input {
            Some(stream) => Source::Mic {
                consumer: in_cons,
                _stream: stream,
            },
            None => Source::Port,
        };
        let sink = match opened.output {
            Some(stream) => Sink::Speaker {
                producer: out_prod,
                _stream: stream,
            },
            None => Sink::Port,
        };
        Ok((
            Io {
                route: route.clone(),
                source,
                sink,
                audio,
                model_rate,
                in_rate,
                out_rate,
                in_exclusive,
                out_exclusive,
            },
            want_mic.then_some(in_text),
            want_spk.then_some(out_text),
        ))
    }

    /// 望む状態に合わせる。
    fn reconcile(&mut self) {
        let d = self.shared.desired.lock().unwrap().clone();
        let generation = d.generation;
        self.seen = generation;
        self.desired = d.clone();
        let Some(model) = d.model.clone().filter(|_| d.running) else {
            // 停止: デバイスを放す。エンジンはモデルと構成が同じなら次の開始で使い回す。
            self.io = None;
            if d.model.is_none() || d.engine_epoch != self.engine_epoch {
                self.engine = None;
                self.engine_epoch = d.engine_epoch;
            }
            self.set_status(|s| {
                if s.state != State::Error || d.model != s.model {
                    s.state = State::Stopped;
                }
                s.model = d.model.clone();
                s.route = d.route.clone();
                s.input_device = None;
                s.output_device = None;
                if self.engine.is_none() {
                    s.engine = None;
                }
            });
            self.mark_applied(generation);
            return;
        };
        if d.engine_epoch != self.engine_epoch {
            self.io = None;
            self.engine = None;
            self.engine_epoch = d.engine_epoch;
        }
        let key = self.engine_key(&d, &model);
        let mut rebuilt = false;
        if self.engine.as_ref().is_none_or(|(k, _)| *k != key) {
            self.set_status(|s| {
                s.state = State::Loading;
                s.model = Some(model.clone());
                s.route = d.route.clone();
                s.last_error = None;
            });
            // 先に経路を放す (デバイスを空ける)。
            self.io = None;
            // 古いエンジン: HuBERT / RMVPE を使いまわせる相手 (EngineKey::shares_stages) なら、新しいエンジンが
            // できるまで残す。エンジンは「生きているストリームと条件が同じ段」だけを使いまわすので、先に捨てると
            // 全部を作り直すことになる。残している間は声のモデルの分 (と、長さが違えば HuBERT の分) だけ GPU メモリが
            // 余計に要る。使いまわせない相手なら、先に捨てて GPU メモリを空ける。
            let mut previous = self.engine.take().filter(|(k, _)| k.shares_stages(&key));
            let reuse = previous.is_some();
            // 見込み: 同じ条件 (バックエンド、精度、F0、index、GPU のキャッシュの有無) での前回の実績
            let has_f0 = self
                .shared
                .store
                .get(&model)
                .map(|m| m.has_f0)
                .unwrap_or(true);
            let cached = key.backend == "tensorrt"
                && cache::info(&self.shared.cache_dir(), u64::MAX, &HashSet::new())
                    .entries
                    .iter()
                    .any(|e| e.models.iter().any(|m| *m == model));
            // 段を使いまわせる切り替えは桁違いに速いので、見込みの実績を分ける (同じ長さ / 長さも変わる)
            let reuse_kind = match &previous {
                Some((k, _)) if k.same_lengths(&key) => "|reuse:all",
                Some(_) => "|reuse:rmvpe",
                None => "",
            };
            let condition = |cached: bool| {
                format!(
                    "{}|{}|f0:{}|index:{}|cache:{}{}",
                    key.backend,
                    key.precision,
                    match (has_f0, key.f0_estimator.as_str()) {
                        (true, "rmvpe") => "true",
                        (true, name) => name,
                        (false, _) => "false",
                    },
                    key.index.is_some(),
                    if key.backend == "tensorrt" {
                        if cached { "hit" } else { "miss" }
                    } else {
                        "-"
                    },
                    reuse_kind
                )
            };
            let mut times = load_build_times(&self.shared.opts.data_dir);
            let known = times.get(&condition(cached)).copied();
            let build = BuildStatus {
                started_unix_ms: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0),
                expected_ms: known
                    .unwrap_or_else(|| default_build_ms(&key.backend, cached))
                    .max(100),
                stage: "loading",
                reason: (key.backend == "tensorrt" && !cached).then_some("compile"),
                measured: known.is_some(),
            };
            self.set_status(|s| s.build = Some(build));
            log_info!(
                "engine",
                "building model={model:?} backend={} precision={} chunk_ms={} threads={}",
                key.backend,
                key.precision,
                key.chunk_ms,
                key.threads
            );
            let t0 = Instant::now();
            let cache_before = cache::snapshot(&self.shared.cache_dir());
            self.shared.cache_in_use.lock().unwrap().clear();
            let mut built = self.build_engine(&d, &key);
            if built.is_err() && previous.is_some() {
                // 古いエンジンを残したせいで GPU メモリが足りなかった可能性がある: 捨ててからもう一度だけ試す
                log_info!(
                    "engine",
                    "build failed while the previous engine was kept ({}); retrying after releasing it",
                    built
                        .as_ref()
                        .err()
                        .map(|e| e.message.as_str())
                        .unwrap_or("")
                );
                previous = None;
                built = self.build_engine(&d, &key);
            }
            drop(previous);
            match built {
                Ok(engine) => {
                    if key.backend != "cpu" {
                        // この構築で作った / 読み込んだキャッシュ = いま使用中のもの
                        *self.shared.cache_in_use.lock().unwrap() =
                            cache::mark_used(&self.shared.cache_dir(), &cache_before, &model);
                    }
                    let info = engine.info().clone();
                    // 実績を残す (TensorRT は、実際にキャッシュを使えたかどうかで分ける)
                    let hit = info.description.ends_with("plan=cached");
                    times.insert(condition(hit), t0.elapsed().as_millis() as u64);
                    let _ = write_atomic(
                        &self.shared.opts.data_dir.join(BUILD_TIMES_FILE),
                        &serde_json::to_vec(&times).unwrap_or_default(),
                    );
                    self.shared
                        .speaker_rebuild
                        .store(info.speaker_needs_rebuild, Ordering::Relaxed);
                    let es = EngineStatus {
                        model: model.clone(),
                        backend: key.backend.clone(),
                        description: info.description.clone(),
                        sample_rate: info.model_sample_rate,
                        in_sample_rate: info.in_sample_rate,
                        out_sample_rate: info.out_sample_rate,
                        has_f0: info.has_f0,
                        n_speakers: info.n_speakers,
                        build_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        latency_sec: round_sec(info.latency_sec),
                        resample_delay_sec: round_sec(
                            info.resample_delay_in_sec + info.resample_delay_out_sec,
                        ),
                        chunk_sec: key.chunk_ms as f64 / 1000.0,
                        causal_hubert: info.causal_hubert,
                        f0_estimator: info.has_f0.then(|| key.f0_estimator.clone()),
                        index: info.index_loaded.then(|| EngineIndexStatus {
                            vectors: info.index_vectors,
                            lists: info.index_lists,
                            memory_bytes: info.index_bytes,
                            load_ms: info.index_load_ms,
                            queries_per_block: info.index_queries,
                        }),
                    };
                    log_info!(
                        "engine",
                        "built model={:?} backend={} precision={} lite_mode={} causal_hubert={} f0_estimator={} build_ms={:.0} previous_kept={} cache_entries_in_use={} index={} description={:?}",
                        es.model,
                        es.backend,
                        key.precision,
                        key.lite_mode,
                        es.causal_hubert,
                        es.f0_estimator.as_deref().unwrap_or("none"),
                        es.build_ms,
                        reuse,
                        self.shared.cache_in_use.lock().unwrap().len(),
                        es.index
                            .as_ref()
                            .map(|i| format!("vectors:{},load_ms:{:.0}", i.vectors, i.load_ms))
                            .unwrap_or_else(|| "none".into()),
                        es.description
                    );
                    self.set_status(|s| s.engine = Some(es));
                    self.applied_pitch = d.model_settings.pitch_shift as f32;
                    self.applied_speaker = d.model_settings.speaker_id;
                    self.applied_index = (
                        d.model_settings.index_ratio as f32,
                        d.model_settings.protect as f32,
                    );
                    self.applied_noise = rvcn::NoiseConfig::default();
                    self.rates = (info.in_sample_rate, info.out_sample_rate);
                    self.pass = None;
                    self.engine = Some((key, engine));
                    rebuilt = true;
                }
                Err(e) => {
                    self.fail(format!("engine: {}", e.message));
                    self.mark_applied(generation);
                    return;
                }
            }
        }
        let model_rate = self.engine.as_ref().unwrap().1.info().model_sample_rate;
        if rebuilt
            || self
                .io
                .as_ref()
                .is_none_or(|io| !io.route.same_main(&d.route) || io.model_rate != model_rate)
        {
            self.io = None; // 先に閉じる (同じデバイスを開き直せるように)
            self.set_status(|s| {
                if let Some(b) = s.build.as_mut() {
                    b.stage = "opening_devices";
                }
            });
            match self.open_io(&d.route, model_rate) {
                Ok((io, in_dev, out_dev)) => {
                    self.set_status(|s| s.device_error = None);
                    self.io = Some(io);
                    self.io_fresh = true;
                    self.session = None;
                    if let Some((_, engine)) = self.engine.as_mut() {
                        let _ = engine.reset();
                    }
                    if let Some(p) = self.pass.as_mut() {
                        p.reset();
                    }
                    self.sync_rates();
                    self.shared.port.discard_input();
                    self.reset_perf();
                    self.set_status(|s| {
                        s.input_device = in_dev;
                        s.output_device = out_dev;
                        s.perf = PerfStatus::default();
                    });
                }
                Err(e) => {
                    self.fail(format!("audio route: {e}"));
                    // 画面が種別と代替案 (共有に切り替える等) を使えるように、構造化した形でも出す
                    self.set_status(|s| s.device_error = Some(e));
                    self.mark_applied(generation);
                    return;
                }
            }
        }
        // 即時反映の項目
        if let Some((_, engine)) = self.engine.as_mut() {
            let (pitch, speaker) = (
                d.model_settings.pitch_shift as f32,
                d.model_settings.speaker_id,
            );
            if pitch != self.applied_pitch && engine.set_pitch_shift(pitch).is_ok() {
                self.applied_pitch = pitch;
            }
            if speaker != self.applied_speaker && engine.set_speaker_id(speaker).is_ok() {
                self.applied_speaker = speaker;
            }
            let index = (
                d.model_settings.index_ratio as f32,
                d.model_settings.protect as f32,
            );
            if index != self.applied_index && engine.set_index(index.0, index.1).is_ok() {
                self.applied_index = index;
            }
            let noise = d.global.noise_config();
            if noise != self.applied_noise && engine.set_noise(&noise).is_ok() {
                self.applied_noise = noise;
            }
        }
        self.set_status(|s| {
            s.state = State::Running;
            s.model = Some(model);
            s.route = d.route.clone();
            s.last_error = None;
        });
        self.mark_applied(generation);
    }

    /// エンジンの入出力レートを、いまの経路と接続に合わせる。ストリームポートの接続が替わったら履歴を消す。
    /// 入力レート = デバイスのレート (マイク) / クライアントの入力レート (ポート。未接続の間は 16 kHz)、
    /// 出力レート = デバイスのレート (スピーカー) / クライアントの出力レート (ポート。未接続の間はモデルのレート)。
    fn sync_rates(&mut self) {
        let Some(io) = self.io.as_ref() else { return };
        let uses_port = matches!(io.source, Source::Port) || matches!(io.sink, Sink::Port);
        let session = if uses_port {
            self.shared.port.session()
        } else {
            None
        };
        let in_rate = match (&io.source, session) {
            (Source::Mic { .. }, _) => io.in_rate,
            (Source::Port, Some((_, r, _))) => r,
            (Source::Port, None) => 16_000,
        };
        let out_rate = match (&io.sink, session) {
            (Sink::Speaker { .. }, _) => io.out_rate,
            (Sink::Port, Some((_, _, r))) => r,
            (Sink::Port, None) => io.model_rate,
        };
        let id = session.map(|s| s.0);
        let new_session = id != self.session;
        self.session = id;
        let Some((_, engine)) = self.engine.as_mut() else {
            return;
        };
        if (in_rate, out_rate) != self.rates {
            // レートの変更はエンジンの履歴も消す (モデルは作り直さない)
            let changed = engine
                .set_sample_rates(Some(in_rate), Some(out_rate))
                .map(|_| engine.info().clone());
            match changed {
                Ok(info) => {
                    self.rates = (in_rate, out_rate);
                    self.pass = None;
                    self.set_status(|s| {
                        if let Some(es) = s.engine.as_mut() {
                            es.in_sample_rate = info.in_sample_rate;
                            es.out_sample_rate = info.out_sample_rate;
                            es.latency_sec = round_sec(info.latency_sec);
                            es.resample_delay_sec =
                                round_sec(info.resample_delay_in_sec + info.resample_delay_out_sec);
                        }
                    });
                }
                Err(e) => {
                    self.fail(format!("engine: {}", e.message()));
                    return;
                }
            }
        } else if new_session && id.is_some() {
            // 新しいクライアント: 変換の履歴を消して始める
            let _ = engine.reset();
            if let Some(p) = self.pass.as_mut() {
                p.reset();
            }
        }
        if self.pass.is_none() {
            self.pass = Some(Resampler::new(in_rate, out_rate));
        }
    }

    /// 入力 1 チャンク (入力レート) を buf_in に用意する。戻り値: Some((input_end, dropped)) / None (まだ無い)。
    fn read_block(&mut self) -> Option<(u64, u64)> {
        let chunk_ms = self.desired.model_settings.chunk_ms() as usize;
        let max_backlog_ms = self.desired.global.max_backlog_ms() as usize;
        let in_rate = self.rates.0 as usize;
        // レートは 100 の倍数 (デバイスのレートは開くときに確かめている)、チャンクは 10 ms の倍数なので割り切れる
        let need = chunk_ms * in_rate / 1000;
        let per_ms = in_rate / 1000;
        let session = self.session;
        let io = self.io.as_mut()?;
        // 入力経路がポートでないときは、届いた入力をためない
        if !matches!(io.source, Source::Port) {
            self.shared.port.discard_input();
        }
        match &mut io.source {
            Source::Mic { consumer, .. } => {
                let have = consumer.len();
                if have < need {
                    // そろったら取り込み側が起こす。時間切れは、設定の変更やデバイスの停止を見に戻るため
                    io.audio
                        .wait_input(consumer, need, Duration::from_millis(10));
                    return None;
                }
                if have > need + max_backlog_ms * per_ms {
                    let drop = have - need;
                    consumer.skip(drop);
                    self.mic_dropped += drop as u64;
                    self.perf.input_dropped_ms = self.mic_dropped as f64 * 1000.0 / in_rate as f64;
                }
                self.buf_in.resize(need, 0.0);
                consumer.pop(&mut self.buf_in);
                self.perf.input_queue_ms = consumer.len() as f64 * 1000.0 / in_rate as f64;
                Some((0, 0))
            }
            Source::Port => {
                let Some(id) = session else {
                    self.shared.port.wait_session(Duration::from_millis(20));
                    return None;
                };
                match self.shared.port.take(
                    id,
                    need,
                    max_backlog_ms * per_ms,
                    &mut self.buf_in,
                    Duration::from_millis(20),
                ) {
                    Take::Ready(input_end, dropped) => {
                        self.perf.input_dropped_ms = dropped as f64 * 1000.0 / in_rate as f64;
                        Some((input_end, dropped))
                    }
                    Take::Wait => None,
                }
            }
        }
    }

    /// 出力 1 ブロック (出力レート) を出力先へ渡す。
    fn write_block(&mut self, block: &[f32], meta: (u64, u64)) {
        let Some(io) = self.io.as_mut() else { return };
        match &mut io.sink {
            Sink::Speaker { producer, .. } => {
                let rate = self.rates.1.max(1) as usize;
                let queued = producer.len();
                self.perf.output_queue_ms = queued as f64 * 1000.0 / rate as f64;
                producer.push(block);
                // 出力デバイスの時計が入力より遅いと、たまり続けて遅れが伸びる (リングは 2 秒以上ある)。入力の滞留を
                // まとめて変換した分 (max_backlog まで) は許し、それを超えたら古い分を捨てる
                let backlog_ms = self.desired.global.max_backlog_ms().max(250) as usize;
                if queued > backlog_ms * rate / 1000 + 2 * block.len() {
                    io.audio
                        .trim_to
                        .store(block.len() + rate / 10, Ordering::Release);
                    self.perf.device_out_overruns += 1;
                }
            }
            Sink::Port => {
                if let Some(id) = self.session {
                    self.shared.port.emit(id, block.to_vec(), meta.0, meta.1);
                }
            }
        }
    }

    fn one_block(&mut self) {
        self.sync_rates();
        if self.engine.is_none() {
            return; // sync_rates が失敗して止めた
        }
        let Some(meta) = self.read_block() else {
            return;
        };
        let t0 = Instant::now();
        let s = &self.desired.global;
        let (in_gain, out_gain, passthrough, chunk_ms) = (
            10f32.powf(s.input_gain_db as f32 / 20.0),
            10f32.powf(s.output_gain_db as f32 / 20.0),
            s.passthrough,
            self.desired.model_settings.chunk_ms(),
        );
        if in_gain != 1.0 {
            for v in &mut self.buf_in {
                *v *= in_gain;
            }
        }
        let in_db = level_db(&self.buf_in);
        let mut noise = NoiseStatus::default();
        let mut block = std::mem::take(&mut self.buf_out);
        block.clear();
        let mut error = None;
        // 素通しと変換を切り替えたら、使っていなかった側の古い履歴を消す (残すと、切り替え前の声の断片が混ざる)
        if passthrough != self.passthrough {
            self.passthrough = passthrough;
            if passthrough {
                if let Some(p) = self.pass.as_mut() {
                    p.reset();
                }
            } else if let Some((_, engine)) = self.engine.as_mut()
                && let Err(e) = engine.reset()
            {
                error = Some(e.to_string());
            }
        }
        if error.is_some() {
            // 下で止める
        } else if passthrough {
            if let Some(p) = self.pass.as_mut() {
                p.process(&self.buf_in, &mut block);
            }
        } else if let Some((_, engine)) = self.engine.as_mut() {
            // 1 チャンク分を渡すので、1 チャンク分の出力が返る (周波数変換・SOLA・クロスフェードはエンジンの中)
            match engine.process(&self.buf_in) {
                Ok(out) => block.extend_from_slice(out),
                Err(e) => error = Some(e.to_string()),
            }
            self.perf.index_ms_last = engine.index_ms();
            self.perf.resample_ms_last = engine.resample_ms();
            let n = engine.noise_state();
            noise = NoiseStatus {
                gate_closed: n.gate_closed,
                gated_blocks: n.gated_chunks,
                level_db: n.level_db,
                gain_db: n.gain_db,
            };
        }
        if let Some(e) = error {
            self.buf_out = block;
            self.fail(e);
            return;
        }
        // モニタには、出力ゲインを掛ける前の音声を渡す (モニタの音量は monitor_gain_db だけで決まる)
        let out_rate = self.rates.1;
        let t_monitor = Instant::now();
        self.write_monitor(&block, out_rate);
        self.perf.monitor_ms_last = if self.monitor.is_some() {
            t_monitor.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        for v in &mut block {
            *v = (*v * out_gain).clamp(-1.0, 1.0);
        }
        let out_db = level_db(&block);
        self.write_block(&block, meta);
        self.buf_out = block;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if self.times.len() < 512 {
            self.times.push(ms);
        } else {
            self.times[self.time_pos] = ms;
            self.time_pos = (self.time_pos + 1) % 512;
        }
        self.perf.blocks += 1;
        self.perf.proc_ms_last = ms;
        if ms > chunk_ms as f64 {
            self.perf.deadline_misses += 1;
        }
        let mut sorted = self.times.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        self.perf.proc_ms_p50 = sorted[sorted.len() / 2];
        self.perf.proc_ms_p99 =
            sorted[((sorted.len() as f64 * 0.99) as usize).min(sorted.len() - 1)];
        self.perf.proc_ms_max = self.perf.proc_ms_max.max(ms);
        if let Some(io) = &self.io {
            self.perf.device_in_overruns = io.audio.in_overruns.load(Ordering::Relaxed);
            self.perf.device_out_underruns = io.audio.out_underruns.load(Ordering::Relaxed);
            self.perf.device_in_delay_ms =
                io.audio.in_device_us.load(Ordering::Relaxed) as f64 / 1000.0;
            self.perf.device_out_delay_ms =
                io.audio.out_device_us.load(Ordering::Relaxed) as f64 / 1000.0;
        }
        if let Some(m) = &self.monitor {
            self.perf.monitor_underruns = m.audio.out_underruns.load(Ordering::Relaxed);
            self.perf.monitor_overruns = m.overruns;
        }
        self.log_perf(ms, chunk_ms);
        let perf = self.perf.clone();
        // レベルと計測は毎ブロック更新するが、revision は 4 ブロックに 1 回だけ進める (通知を間引く)
        let mut st = self.shared.status.lock().unwrap();
        st.perf = perf;
        st.input_level_db = in_db;
        st.output_level_db = out_db;
        st.noise = noise;
        if self.perf.blocks % 4 == 0 {
            st.revision += 1;
        }
    }

    fn device_error(&self) -> Option<String> {
        self.io
            .as_ref()
            .and_then(|io| io.audio.stream_error.lock().unwrap().take())
    }

    fn run(mut self) {
        *self.shared.thread_note.lock().unwrap() =
            os::promote_current_thread(self.shared.opts.thread_priority);
        self.after_state_change();
        while !self.shared.shutdown.load(Ordering::Acquire) {
            let generation = self.shared.desired.lock().unwrap().generation;
            if generation != self.seen {
                self.reconcile();
                self.after_state_change();
                // 経路を開き直した直後: 開いてからここまで (モニタを開く、後始末) の間にたまったマイク入力を捨ててから始める。
                // 残すと、その分だけ遅れが乗ったままになる。これは「入力の破棄」には数えない (動作中の処理落ちではない)。
                if std::mem::take(&mut self.io_fresh)
                    && let Some(Io {
                        source: Source::Mic { consumer, .. },
                        ..
                    }) = self.io.as_mut()
                {
                    consumer.skip(usize::MAX);
                }
                self.flush_applied();
                continue;
            }
            if self.io.is_none() || self.engine.is_none() || !self.desired.running {
                // 止まっている間は、望む状態が変わる (か終了する) まで眠る
                let seen = self.seen;
                let _unused = self
                    .shared
                    .wake
                    .wait_while(self.shared.desired.lock().unwrap(), |d| {
                        d.generation == seen && !self.shared.shutdown.load(Ordering::Acquire)
                    })
                    .unwrap();
                continue;
            }
            // モニタのデバイスが止まった (抜かれた等): モニタだけ閉じて警告を出し、変換は続ける
            if let Some(e) = self
                .monitor
                .as_ref()
                .and_then(|m| m.audio.stream_error.lock().unwrap().take())
            {
                self.monitor_failed = self.monitor.take().map(|m| m.name);
                self.set_status(|s| {
                    s.monitor_device = None;
                    s.monitor_warning = Some(format!("monitor: {e}"));
                });
                self.log_status_changes();
            }
            if let Some(e) = self.device_error() {
                self.fail(format!("audio device: {e}"));
                self.after_state_change();
                continue;
            }
            self.one_block();
            // スリープの抑止: 取得は待たずに返しているので、失敗していたらここで警告にする (約 5 秒ごとに確かめる)
            if self.perf.blocks % 64 == 1
                && let Some(e) = self.sleep.as_mut().and_then(|s| s.late_error())
            {
                self.sleep = None;
                self.sleep_failed = true;
                self.set_status(|s| {
                    s.sleep_inhibited = false;
                    s.sleep_inhibit_warning = Some(e);
                });
            }
            if self.engine.is_none() {
                self.after_state_change(); // 変換中の失敗で止まった
            }
        }
        // エンジンとデバイスはこのスレッドで解放する
        self.io = None;
        self.monitor = None;
        self.engine = None;
        self.sleep = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 因果的 HuBERT を使うのは、CPU バックエンド、ContentVec で学習された声のモデル、ファイルが使える状態、の
    /// すべてがそろったときだけ。それ以外では、lite2 の代わりに lite1 をエンジンに渡す。
    #[test]
    fn lite2_falls_back_to_lite1() {
        let mode = "lite2";
        assert_eq!(engine_lite_mode(mode, "cpu", "contentvec", true), mode);
        assert_eq!(engine_lite_mode(mode, "cpu", "contentvec", false), "lite1");
        assert_eq!(
            engine_lite_mode(mode, "cpu", "japanese-hubert-base", true),
            "lite1"
        );
        assert_eq!(engine_lite_mode(mode, "cpu", "spin-v2", true), "lite1");
        for backend in ["tensorrt", "directml", "metal", "rocm"] {
            assert_eq!(engine_lite_mode(mode, backend, "contentvec", true), "lite1");
            assert!(!uses_causal_hubert(mode, backend, "contentvec"));
        }
        assert!(uses_causal_hubert(mode, "cpu", "contentvec"));
        assert_eq!(engine_lite_mode("lite1", "cpu", "spin-v2", false), "lite1");
        assert_eq!(
            engine_lite_mode("original", "metal", "spin-v2", false),
            "original"
        );
        assert!(!uses_causal_hubert("lite1", "cpu", "contentvec"));
    }

    /// 選ばれた推定方法のファイルがまだ使えない間だけ、もう一方で動く。
    #[test]
    fn f0_estimator_falls_back_to_the_other_one() {
        for (selected, other) in [("astraf0", "rmvpe"), ("rmvpe", "astraf0")] {
            let f = |own: bool, other_ready: bool| {
                if selected == "astraf0" {
                    engine_f0_estimator(selected, own, other_ready)
                } else {
                    engine_f0_estimator(selected, other_ready, own)
                }
            };
            assert_eq!(f(true, true), selected);
            assert_eq!(f(true, false), selected);
            assert_eq!(f(false, true), other);
            assert_eq!(f(false, false), selected);
        }
    }
}
