//! rvcn.h (src/engines/rvc/include/rvcn/rvcn.h、ABI 7) の宣言をそのまま写したもの。
//! 通常は [`crate::Engine`] (コア API) を使う。ここには、コア API ではない窓単位の低レベル API (`rvcn_create` /
//! `rvcn_process_window` など。計測・検証用) の宣言も含まれる。
#![allow(non_camel_case_types)]
use std::ffi::c_char;

pub const RVCN_ABI_VERSION: i32 = 7;
pub const RVCN_OK: i32 = 0;
pub const RVCN_ERR_ARG: i32 = -1;
pub const RVCN_ERR_LOAD: i32 = -2;
pub const RVCN_ERR_RUNTIME: i32 = -3;
pub const RVCN_ERR_UNSUPPORTED: i32 = -4;
pub const RVCN_F0_ROLLING: i32 = 0;
pub const RVCN_F0_FULL: i32 = 1;
pub const RVCN_LITE_MODE_ORIGINAL: i32 = 0;
pub const RVCN_LITE_MODE_1: i32 = 1;
pub const RVCN_LITE_MODE_2: i32 = 2;
pub const RVCN_BACKEND_COUNT: i32 = 4;

#[repr(C)]
pub struct rvcn_engine {
    _private: [u8; 0],
}
#[repr(C)]
pub struct rvcn_stream {
    _private: [u8; 0],
}

#[repr(C)]
pub struct rvcn_config {
    pub struct_size: u32,
    pub synth_path: *const c_char,
    pub hubert_path: *const c_char,
    pub rmvpe_path: *const c_char,
    pub window_samples: i32,
    pub block_samples: i32,
    pub skip_head_frames: i32,
    pub f0_mode: i32,
    pub threads: i32,
    pub cpus: *const i32,
    pub n_cpus: i32,
    pub spin_us: i32,
    pub speaker: i32,
    pub pitch_semitones: f32,
    pub fp16_storage: u32,
    pub seed: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct rvcn_info {
    pub sample_rate: i32,
    pub out_samples: i32,
    pub frames: i32,
    pub hubert_frames: i32,
    pub f0_samples: i32,
    pub n_speakers: i32,
    pub arena_bytes: u64,
    pub load_ms_hubert: f64,
    pub load_ms_rmvpe: f64,
    pub load_ms_synth: f64,
    pub has_f0: i32,
    pub samples_per_frame: i32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct rvcn_times {
    pub hubert_ms: f64,
    pub f0_ms: f64,
    pub synth_ms: f64,
    pub total_ms: f64,
    pub calls: u64,
}

#[repr(C)]
pub struct rvcn_stream_config {
    pub struct_size: u32,
    pub backend: i32,
    pub synth_path: *const c_char,
    pub hubert_path: *const c_char,
    pub rmvpe_path: *const c_char,
    pub cache_dir: *const c_char,
    pub in_sample_rate: i32,
    pub out_sample_rate: i32,
    pub chunk_sec: f64,
    pub context_sec: f64,
    pub crossfade_sec: f64,
    pub sola_sec: f64,
    pub pitch_shift: f32,
    pub speaker_id: i32,
    pub index_path: *const c_char,
    pub index_ratio: f32,
    pub protect: f32,
    pub f0_mode: i32,
    pub precision: i32,
    pub device: i32,
    pub threads: i32,
    pub cpus: *const i32,
    pub n_cpus: i32,
    pub spin_us: i32,
    pub seed: u64,
    pub lite_mode: i32,
    pub causal_hubert_path: *const c_char,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct rvcn_index_info {
    pub vectors: i64,
    pub lists: i64,
    pub nprobe: i64,
    pub memory_bytes: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct rvcn_stream_info {
    pub backend: i32,
    pub model_sample_rate: i32,
    pub in_sample_rate: i32,
    pub out_sample_rate: i32,
    pub has_f0: i32,
    pub n_speakers: i32,
    pub speaker_needs_rebuild: i32,
    pub window_samples: i32,
    pub chunk_in_samples: i32,
    pub chunk_out_samples: i32,
    pub chunk_sec: f64,
    pub context_sec: f64,
    pub crossfade_sec: f64,
    pub sola_sec: f64,
    pub latency_sec: f64,
    pub resample_delay_in_sec: f64,
    pub resample_delay_out_sec: f64,
    pub build_ms: f64,
    pub description: [c_char; 192],
    pub index_loaded: i32,
    pub index_queries: i32,
    pub index_vectors: i64,
    pub index_lists: i64,
    pub index_bytes: i64,
    pub index_load_ms: f64,
    pub lite_mode: i32,
    pub join_crossfade_sec: f64,
    pub causal_hubert: i32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct rvcn_stream_position {
    pub input_samples: i64,
    pub output_samples: i64,
    pub chunks: i64,
    pub input_end: i64,
    pub buffered_input: i64,
    pub pending_output: i64,
}

unsafe extern "C" {
    pub fn rvcn_abi_version() -> i32;
    pub fn rvcn_last_error(e: *const rvcn_engine) -> *const c_char;

    pub fn rvcn_config_init(cfg: *mut rvcn_config);
    pub fn rvcn_create(cfg: *const rvcn_config, out: *mut *mut rvcn_engine) -> i32;
    pub fn rvcn_destroy(e: *mut rvcn_engine);
    pub fn rvcn_get_info(e: *const rvcn_engine, info: *mut rvcn_info) -> i32;
    pub fn rvcn_process_window(
        e: *mut rvcn_engine,
        window: *const f32,
        out: *mut f32,
        cap: i32,
    ) -> i32;
    pub fn rvcn_process_block(
        e: *mut rvcn_engine,
        block: *const f32,
        out: *mut f32,
        cap: i32,
    ) -> i32;
    pub fn rvcn_reset(e: *mut rvcn_engine) -> i32;
    pub fn rvcn_set_pitch(e: *mut rvcn_engine, semitones: f32) -> i32;
    pub fn rvcn_set_speaker(e: *mut rvcn_engine, speaker: i32) -> i32;
    pub fn rvcn_get_times(e: *const rvcn_engine, t: *mut rvcn_times) -> i32;

    pub fn rvcn_stream_config_init(cfg: *mut rvcn_stream_config);
    pub fn rvcn_stream_create(cfg: *const rvcn_stream_config, out: *mut *mut rvcn_stream) -> i32;
    pub fn rvcn_stream_destroy(s: *mut rvcn_stream);
    pub fn rvcn_stream_get_info(s: *const rvcn_stream, info: *mut rvcn_stream_info) -> i32;
    pub fn rvcn_stream_process(
        s: *mut rvcn_stream,
        input: *const f32,
        n_in: i32,
        out: *mut f32,
        cap: i32,
        n_out: *mut i32,
    ) -> i32;
    pub fn rvcn_stream_flush(s: *mut rvcn_stream, out: *mut f32, cap: i32, n_out: *mut i32) -> i32;
    pub fn rvcn_stream_output_bound(s: *const rvcn_stream, n_in: i64) -> i64;
    pub fn rvcn_stream_get_position(s: *const rvcn_stream, pos: *mut rvcn_stream_position) -> i32;
    pub fn rvcn_stream_reset(s: *mut rvcn_stream) -> i32;
    pub fn rvcn_stream_set_sample_rates(
        s: *mut rvcn_stream,
        in_sample_rate: i32,
        out_sample_rate: i32,
    ) -> i32;
    pub fn rvcn_stream_set_pitch_shift(s: *mut rvcn_stream, semitones: f32) -> i32;
    pub fn rvcn_stream_set_speaker_id(s: *mut rvcn_stream, speaker_id: i32) -> i32;
    pub fn rvcn_stream_get_times(s: *const rvcn_stream, t: *mut rvcn_times) -> i32;
    pub fn rvcn_stream_set_index(s: *mut rvcn_stream, index_ratio: f32, protect: f32) -> i32;
    pub fn rvcn_stream_index_ms(s: *const rvcn_stream) -> f64;
    pub fn rvcn_stream_resample_ms(s: *const rvcn_stream) -> f64;
    pub fn rvcn_probe_index(index_path: *const c_char, info: *mut rvcn_index_info) -> i32;

    pub fn rvcn_backend_name(backend: i32) -> *const c_char;
    pub fn rvcn_backend_status(backend: i32, reason: *mut c_char, reason_size: usize) -> i32;
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct rvcn_noise_config {
    pub struct_size: u32,
    pub highpass: i32,
    pub highpass_hz: f32,
    pub lowpass: i32,
    pub lowpass_hz: f32,
    pub gate: i32,
    pub gate_db: f32,
    pub level_match: i32,
    pub level_match_rate: f32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct rvcn_noise_state {
    pub gate_closed: i32,
    pub gated_chunks: i64,
    pub level_db: f32,
    pub gain_db: f32,
}

unsafe extern "C" {
    pub fn rvcn_noise_config_init(cfg: *mut rvcn_noise_config);
    pub fn rvcn_stream_set_noise(s: *mut rvcn_stream, cfg: *const rvcn_noise_config) -> i32;
    pub fn rvcn_stream_get_noise_state(s: *const rvcn_stream, st: *mut rvcn_noise_state) -> i32;
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct rvcn_model_info {
    pub sample_rate: i32,
    pub has_f0: i32,
    pub n_speakers: i32,
    /// RVCN_EMBEDDER_* (0: ContentVec、1〜5: Applio で選べるもの、-1: 不明)。
    pub embedder: i32,
    /// RVCN_VOCODER_* (0: HiFi-GAN、1: RefineGAN)。
    pub vocoder: i32,
}

unsafe extern "C" {
    pub fn rvcn_probe_model(synth_path: *const c_char, info: *mut rvcn_model_info) -> i32;
}
