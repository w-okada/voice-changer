// vcclient-server の REST / WebSocket の型。仕様は src/apps/vcclient-server/docs/api.md。
// このディレクトリ (src/api) は画面に依存しない: fetch と WebSocket だけを使う REST クライアントとして切り出せる。

export type EngineState = "stopped" | "loading" | "running" | "error";
export type BackendName = "cpu" | "tensorrt" | "directml" | "metal" | "rocm";
export type Precision = "default" | "fp32" | "fp16";
export type InputKind = "mic" | "ws";
export type OutputKind = "speaker" | "ws";
/** 設定の変更の反映のされ方。 */
export type Effect = "immediate" | "rebuild";

export interface ApiErrorBody {
  error: { code: string; message: string };
}

export interface ModelSettings {
  /** 半音 (−48〜48)。 */
  pitch_shift: number;
  /** index の混合率 (0〜1)。 */
  index_ratio: number;
  /** 秒 (0.01 刻み)。 */
  chunk_sec: number;
  context_sec: number;
  speaker_id: number;
  /** 0〜0.5 (0.5 = 無効)。 */
  protect: number;
}

export type F0Estimator = "astraf0" | "rmvpe";
export type LiteMode = "original" | "lite1" | "lite2";
/** 軽量化モード 2 を選べるか。選べないのは、サーバの起動時に場所を明示した因果的 HuBERT のファイルが無いときだけ。 */
export type LiteModeStatus = {
  available: boolean;
  reason: "file_not_found" | null;
  message: string | null;
};

export interface GlobalSettings {
  backend: BackendName;
  precision: Precision;
  f0_mode: "rolling" | "full";
  /** 音高の推定。古いサーバには無い。 */
  f0_estimator?: F0Estimator;
  threads: number;
  cpu_affinity: number[];
  gpu_device: number | null;
  /** 軽量化モード。古いサーバには無い (無ければ "original" として扱う)。 */
  lite_mode?: LiteMode;
  crossfade_sec: number;
  sola_sec: number;
  input_gain_db: number;
  output_gain_db: number;
  /** モニタ出力のゲイン (dB)。古いサーバには無い。 */
  monitor_gain_db?: number;
  max_backlog_sec: number;
  passthrough: boolean;
  /** ノイズ対策 (ここから level_match_rate まで)。古いサーバには無い。 */
  noise_control?: boolean;
  noise_filter?: boolean;
  highpass_hz?: number;
  lowpass_hz?: number;
  noise_gate?: boolean;
  noise_gate_db?: number;
  level_match?: boolean;
  level_match_rate?: number;
  prevent_sleep: boolean;
  gpu_cache_max_gb: number;
}

export interface Settings {
  model_id: string | null;
  model: ModelSettings | null;
  global: GlobalSettings;
}

export type SettingsPatch = Partial<ModelSettings & GlobalSettings>;

export interface Model {
  /** サンプルとして取得したモデルなら、サンプルの ID・利用規約の URL・クレジット (それ以外は null / 無い)。 */
  sample?: string | null;
  terms_url?: string | null;
  credit?: string | null;
  id: string;
  name: string;
  description: string;
  sample_rate: number;
  has_f0: boolean;
  n_speakers: number;
  /** 学習に使われた特徴抽出モデル ("contentvec" など。古いサーバには無い)。 */
  embedder?: string | null;
  /** デコーダの種類 ("HiFi-GAN" / "RefineGAN"。古いサーバには無い)。 */
  vocoder?: string | null;
  file_bytes: number;
  created_unix: number;
  has_index: boolean;
  index_bytes: number;
  index_vectors: number;
  index_lists: number;
  index_memory_bytes: number;
  index_rev: number;
  has_icon: boolean;
  icon_type: string | null;
  icon_rev: number;
  settings: ModelSettings;
}

export interface Route {
  input: InputKind;
  output: OutputKind;
  input_device: string | null;
  output_device: string | null;
  /** モニタ出力のデバイス (null: モニタなし)。古いサーバには項目そのものが無い。 */
  monitor_device?: string | null;
  /** 入力 / 出力のデバイスを排他モードで開く (Windows のサーバだけが使う)。古いサーバには項目そのものが無い。 */
  input_exclusive?: boolean;
  output_exclusive?: boolean;
}

/** 排他モードで開いているデバイスの構成。 */
export interface ExclusiveInfo {
  sample_rate: number;
  channels: number;
  format: string;
  period_ms: number;
  buffer_frames: number;
  min_period_ms: number;
  default_period_ms: number;
  stream_latency_ms: number;
}

export interface EngineStatus {
  model: string;
  backend: BackendName;
  description: string;
  sample_rate: number;
  in_sample_rate: number;
  out_sample_rate: number;
  has_f0: boolean;
  n_speakers: number;
  build_ms: number;
  latency_sec: number;
  resample_delay_sec: number;
  chunk_sec: number;
  /** 特徴を因果的 HuBERT で計算しているか (軽量化モード 2 + CPU バックエンド + ContentVec のモデル)。古いサーバには無い。 */
  causal_hubert?: boolean;
  /** 音高の推定に使っているもの (F0 なしのモデルでは null)。古いサーバには無い。 */
  f0_estimator?: F0Estimator | null;
  index: {
    vectors: number;
    lists: number;
    memory_bytes: number;
    load_ms: number;
    queries_per_block: number;
  } | null;
}

export interface PerfStatus {
  blocks: number;
  proc_ms_p50: number;
  proc_ms_p99: number;
  proc_ms_max: number;
  proc_ms_last: number;
  index_ms_last: number;
  resample_ms_last: number;
  deadline_misses: number;
  input_dropped_ms: number;
  device_in_overruns: number;
  device_out_underruns: number;
  device_out_overruns?: number;
  // 以下は古いサーバには無い
  monitor_underruns?: number;
  monitor_overruns?: number;
  monitor_ms_last?: number;
  /** 変換待ちの入力 (ms) / デバイスが取り出していない出力 (ms)。 */
  input_queue_ms?: number;
  output_queue_ms?: number;
  /** 音声デバイスが報告する遅れ (ms)。報告しないデバイスでは 0。 */
  device_in_delay_ms?: number;
  device_out_delay_ms?: number;
}

export interface WsClientStatus {
  session: number;
  in_sample_rate: number;
  out_sample_rate: number;
  queued_ms: number;
  dropped_ms: number;
  blocks_sent: number;
}

export type SharedState = "missing" | "downloading" | "verifying" | "ready" | "error";

/** 共用モデル 1 つ分の状態。 */
export interface SharedFile {
  state: SharedState;
  bytes: number;
  total: number;
  error: string | null;
}

export interface SharedModelsStatus {
  hubert: SharedFile;
  rmvpe: SharedFile;
  /** 音高の推定は、設定 (f0_estimator) で選ばれているほうを取得する。古いサーバには無い。 */
  astraf0?: SharedFile;
  /** ContentVec 以外の特徴抽出モデル (使う声のモデルがあるときにだけ取得する)。古いサーバには無い。 */
  embedders?: (SharedFile & { name: string })[];
  /** 因果的 HuBERT (軽量化モード 2 が選ばれたときにだけ取得する)。name は軽量化モードの名前。古いサーバには無い。 */
  causal_huberts?: (SharedFile & { name: string })[];
}

/** 共用モデルの置き場と取得元 (`GET /shared-models`、`info.shared_model_files`)。 */
export interface SharedModelFiles {
  status: SharedModelsStatus;
  auto_download: boolean;
  /** 実際に使う場所 (`sources` と同じ順: hubert、rmvpe、astraf0、特徴抽出モデル、因果的 HuBERT)。手で置く場合はここに置く。 */
  paths: string[];
  sources: { name: string; file: string; url: string; bytes: number; sha256: string; license: string }[];
  repository: string;
  revision: string;
  license: string;
}

export interface NoiseStatus {
  gate_closed: boolean;
  gated_blocks: number;
  /** ノイズゲートが見ている入力の音量 (dBFS、無音は -120)。 */
  level_db: number;
  gain_db: number;
}

export interface Status {
  state: EngineState;
  revision: number;
  model: string | null;
  engine: EngineStatus | null;
  route: Route;
  input_device: string | null;
  output_device: string | null;
  perf: PerfStatus;
  input_level_db: number;
  output_level_db: number;
  /** ノイズ対策の状態。古いサーバには無い。 */
  noise?: NoiseStatus;
  ws: WsClientStatus | null;
  last_error: string | null;
  process_priority: string;
  process_priority_warning: string | null;
  sleep_inhibited: boolean;
  sleep_inhibit_warning: string | null;
  shared_models: SharedModelsStatus;
  /** 開いているモニタ出力 / 開けなかったときの警告。古いサーバには無い。 */
  monitor_device?: string | null;
  monitor_warning?: string | null;
  device_error?: DeviceError | null;
  monitor_error?: DeviceError | null;
  /** 入力 / 出力を排他モードで開いているときの構成 (共有モードや、開いていない間は null)。古いサーバには無い。 */
  input_exclusive?: ExclusiveInfo | null;
  output_exclusive?: ExclusiveInfo | null;
  /** 取得中 / 失敗したサンプルモデルの進み具合 (古いサーバには無い)。 */
  samples?: SampleProgress[];
  /** モデルの一覧 (追加・編集・削除・並べ替え) が変わるたびに増える (古いサーバには無い)。 */
  models_rev?: number;
  /** エンジンを作っている間だけ入る: 始めた時刻と、見込みの所要時間 (古いサーバには無い)。 */
  build?: {
    started_unix_ms: number;
    expected_ms: number;
    stage: "loading" | "opening_devices";
    reason: "compile" | null;
    measured: boolean;
  } | null;
  /** データの初期化のたびに増える (変わったら、モデルの一覧や設定を読み直す)。古いサーバには無い。 */
  data_epoch?: number;
  /** GPU 用ライブラリの状態。対象外の OS では null (古いサーバには無い)。 */
  gpu_runtime?: GpuRuntimeStatus | null;
}

// ---- GPU 用ライブラリ (NVIDIA の TensorRT / CUDA)
export type GpuRuntimeState = "missing" | "downloading" | "installing" | "installed" | "error";
export interface GpuRuntimeStatus {
  state: GpuRuntimeState;
  /** 取得中の進み具合 (取得するファイルの合計)。 */
  bytes: number;
  total: number;
  file: "tensorrt" | "cuda" | null;
  error: string | null;
  installed_bytes: number;
  version: string | null;
  /** tensorrt がいま使えるか (OS に入っているライブラリで使える場合も true)。 */
  backend_available: boolean;
  /** NVIDIA のドライバがあるか。false なら、取得しても tensorrt は使えない。 */
  driver: boolean;
}
export interface GpuRuntimePackage {
  id: "cuda" | "tensorrt";
  name: string;
  version: string;
  wheel: string;
  bytes: number;
  sha256: string;
  url: string;
  /** 配布元のページ。 */
  page: string;
  license: string;
  license_url: string;
}
/** GPU 用ライブラリの状態・取得するもの・取り出し先 (`GET /gpu-runtime`)。 */
export interface GpuRuntimeInfo {
  gpu_runtime: GpuRuntimeStatus | null;
  packages: GpuRuntimePackage[];
  path: string | null;
}

export interface BackendInfo {
  name: BackendName;
  available: boolean;
  /** この配布物に入っているか。false のものは選択肢に出さない (古いサーバには無い = 入っている扱い)。 */
  packaged?: boolean;
  reason: string | null;
}

export interface Info {
  name: string;
  version: string;
  api: string;
  os: string;
  arch: string;
  backends: BackendInfo[];
  default_backend: BackendName;
  recommended_backend: BackendName;
  priority: { process: string; process_mode: string; conversion_thread: string };
  gpu_cache: { bytes: number; max_bytes: number; entries: number };
  shared_model_files: SharedModelFiles;
  device_rate: number;
  shared_models: { hubert: boolean; rmvpe: boolean; astraf0?: boolean };
  /** 軽量化モード 2 を選べるか (選べないのは、場所を明示した因果的 HuBERT のファイルが無いときだけ) と、選べない理由。古いサーバには無い。 */
  lite2?: LiteModeStatus;
  max_upload_bytes: number;
  max_index_bytes: number;
  max_icon_bytes: number;
  path_import: boolean;
  /** exclusive_mode: 音声デバイスを排他モードで開けるサーバか (古いサーバには無い)。 */
  capabilities: { index: boolean; protect: boolean; icon: boolean; exclusive_mode?: boolean };
  defaults: { model: ModelSettings; global: GlobalSettings };
}

export interface AudioDevice {
  id: string;
  name: string;
  /** その向きで開くときの構成 ("48000 Hz / 2 ch / f32")。使えない向きは null。 */
  input: string | null;
  output: string | null;
  default_input: boolean;
  default_output: boolean;
  // 以下は古いサーバには無い
  /** 方式: default (システムの既定。共有) / shared (ほかのアプリと同時に使える) / direct (占有・低遅延) / raw (ALSA の PCM 名)。 */
  mode?: "default" | "shared" | "direct" | "raw";
  /** 物理的な機器の名前 (同じ機器の項目を見分ける用)。 */
  device?: string | null;
  /** mode が default のとき: いまの既定の出力 / 入力の機器名。 */
  current_output?: string | null;
  current_input?: string | null;
}

/** デバイスを開けなかった理由。 */
export interface DeviceError {
  kind:
    | "device_busy"
    | "device_unsupported_config"
    | "device_not_found"
    | "device_error"
    | "exclusive_not_allowed";
  direction: "input" | "output" | "monitor";
  device: string;
  message: string;
  /** 代わりに勧めるデバイスの ID。 */
  suggest: string | null;
  /** 排他モードで開こうとして失敗した (排他モードを無効にすれば開ける見込みがある)。古いサーバには無い。 */
  exclusive?: boolean;
}

export interface CacheEntry {
  name: string;
  backend: string;
  bytes: number;
  last_used: number;
  in_use: boolean;
  models: string[];
}

export interface CacheInfo {
  dir: string;
  max_bytes: number;
  total_bytes: number;
  in_use_bytes: number;
  backends: Record<string, { bytes: number; entries: number }>;
  entries: CacheEntry[];
}

/** 変更系の応答に共通で付く項目。 */
export interface Settled {
  settled: boolean | null;
  status: Status;
}

export interface SettingsPatchResult extends Settled {
  settings: Settings;
  applied: Record<string, Effect>;
  rebuild: boolean;
}

// ---- データの初期化と使用量
export type ResetTarget =
  "settings" | "model_settings" | "models" | "cache" | "shared_models" | "gpu_runtime" | "tls" | "logs";

export interface StorageTarget {
  target: ResetTarget;
  /** この区分のファイルの置き場。 */
  path: string;
  files: number;
  bytes: number;
  /** モデルの数 / 既定値でない設定を持つモデルの数 / キャッシュの組の数 / ファイルの数。 */
  items: number;
  /** 対象外の理由 (場所を明示した共用モデルなど)。 */
  note: string | null;
}
export interface StorageNote {
  path: string;
  reason: string;
}
export interface StorageInfo {
  data_dir: string;
  targets: StorageTarget[];
  tmp_bytes: number;
  /** データの置き場にある、このソフトのものではない名前 (初期化では触らない)。 */
  other: string[];
  kept: StorageNote[];
}
export interface ResetReport {
  done: StorageTarget[];
  freed_bytes: number;
  kept: StorageNote[];
  failed: StorageNote[];
}

// ---- ログ
export type LogLevel = "error" | "warn" | "info" | "debug";
export interface LogLine {
  seq: number;
  level: LogLevel;
  text: string;
}
export interface LogsResult {
  lines: LogLine[];
  last_seq: number;
  level: LogLevel | null;
  /** ログのファイルの置き場 (ファイルに書いていなければ null)。 */
  dir: string | null;
  file: string;
}

// ---- サンプルモデル
export type SampleState = "available" | "queued" | "downloading" | "installing" | "installed" | "error";
export interface SampleProgress {
  id: string;
  state: SampleState;
  bytes: number;
  total: number;
  file: "model" | "index" | "icon" | null;
  error: string | null;
}
export interface Sample {
  id: string;
  name: string;
  credit: string;
  terms_url: string;
  has_index: boolean;
  /** アイコンの画像 (配布元の URL)。無いサンプルは null。 */
  icon_url?: string | null;
  /** モデル + index + アイコンの合計。 */
  bytes: number;
  state: SampleState;
  progress: SampleProgress;
  model_id: string | null;
}
