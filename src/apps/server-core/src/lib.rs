//! server-core: ボイスチェンジャーのサーバの中核 (モデル管理・設定・経路・変換スレッド。GUI なし、ネットワークなし)。
//!
//! 用語: 「コア API」は変換エンジンの層 (C の `rvcn_stream_*` とそのバインディング [`rvcn`]。
//! `src/engines/rvc/docs/core_api.md`) を指す。
//! この crate (server-core) はコア API ではなく、その上のアプリ層で、変換はすべてコア API を通して行う。
//!
//! - [`ServerCore`]: 状態機械。モデル管理・設定・経路・変換スレッド・計測を持つ。制御は `&self` のメソッドで、
//!   REST などの制御層はこれを呼ぶだけ。
//! - 音声の経路は入力と出力を独立に選ぶ: デバイス (マイク / スピーカー、[`device`]) か、
//!   ストリームポート ([`port::StreamPort`]。WebSocket などネットワーク側の実装をつなぐ口。同時 1 接続)。
//! - エンジンは [`rvcn`] (src/engines/rvc の Rust ラッパー)。
#[macro_use]
pub mod logging;
#[cfg(target_os = "linux")]
pub mod audio_map;
pub mod cache;
pub mod device;
pub mod error;
pub mod fetch;
pub mod gpu_runtime;
pub mod models;
pub mod os;
pub mod port;
pub mod resample;
pub mod reset;
mod ring;
pub mod samples;
pub mod service;
pub mod settings;
pub mod shared;
pub mod wasapi_exclusive;

pub use crate::service::{
    BuildStatus, EngineIndexStatus, EngineStatus, InputKind, Lite2Status, ModelPatch, OutputKind,
    PerfStatus, Route, ServerCore, ServerCoreOptions, State, Status,
};
pub use error::{ServerCoreError, ServerCoreResult};
pub use gpu_runtime::{GpuRuntimeState, GpuRuntimeStatus};
pub use models::{INDEX_DIM, ModelMeta, ModelStore, check_index};
pub use os::{ProcessPriority, ThreadPriority};
pub use port::{OutBlock, PortStatus, StreamPort};
pub use reset::{ResetReport, StorageInfo, Target as ResetTarget};
/// 変換エンジンのラッパー (特徴抽出モデルの種類 [`rvcn::Embedder`] など、アプリの層でも使う型のため)。
pub use rvcn;
pub use samples::{SampleProgress, SampleSpec, SampleState};
pub use settings::{Effect, GlobalSettings, ModelSettings, SettingsView};
pub use shared::{SharedOptions, SharedSpec, SharedState, SharedStatus};

/// このビルドの server-core が持つ機能 (`GET /info` の capabilities)。
/// index / protect: 検索と保護の処理がエンジンに入っているか (どのバックエンドでも使える。GPU では検索だけ CPU で行う)。
pub const CAPABILITY_INDEX: bool = true;
pub const CAPABILITY_PROTECT: bool = true;
/// exclusive_mode: 音声デバイスを排他モードで開けるか (Windows の WASAPI だけ)。false の OS では、経路の
/// `input_exclusive` / `output_exclusive` は受け付けるが無視する。
pub const CAPABILITY_EXCLUSIVE_MODE: bool = device::EXCLUSIVE_MODE_AVAILABLE;

/// バックエンドの一覧 (使えない場合は理由つき)。
pub fn backends() -> Vec<rvcn::BackendStatus> {
    rvcn::backends()
}
