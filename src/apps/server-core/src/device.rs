//! 音声デバイスの入出力 (cpal: Linux = ALSA、Windows = WASAPI 共有モード、macOS = CoreAudio)。
//!
//! OS による違いはこのファイルの中だけ:
//! - **レート**: Linux は指定のレート (既定 48 kHz) で開く (plughw が変換する)。Windows と macOS は、デバイスの現在の形式
//!   (WASAPI の混合形式 / CoreAudio の公称レート) のまま開く。別のレートを指定すると、WASAPI の共有モードは開けず、
//!   CoreAudio はデバイスの設定 (ほかのアプリにも見える) を書き換えてしまうため。レートの違いはコア API の周波数変換が吸収する。
//! - **バッファ**: Linux は周期を指定する。Windows と macOS は OS の既定 (CoreAudio のバッファ長はデバイスの設定なので触らない)。
//! - **既定のデバイス**: Linux は ALSA の `default`。Windows と macOS は OS の既定の入力 / 出力デバイス。
//! - **音声スレッドの優先度**: Windows は cpal が MMCSS に登録する (Cargo.toml の realtime feature)。macOS は CoreAudio の
//!   実時間スレッド。Linux は通常のスレッド。
//! - **排他モード** (Windows): 主の入力 / 出力は、指定があれば WASAPI の排他モードで開く ([`crate::wasapi_exclusive`])。
//!   開けなかったときは共有モードへ切り替えず、理由を返す (遅延が変わるので、利用者が自分で選ぶ)。
//! コールバック側 (Capture / Render) は確保もロックもしない。
use crate::ring::{Consumer, Producer};
pub use crate::wasapi_exclusive::ExclusiveInfo;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

pub struct AudioShared {
    /// false の間、入力は捨てる (エンジン準備中)。
    pub accepting: AtomicBool,
    /// 推論スレッドが増やすと、出力側がリングを空にして応答する。
    pub flush_req: AtomicU64,
    pub flush_ack: AtomicU64,
    /// 0 以外にすると、出力側が次のコールバックで、新しい方からこのサンプル数だけ残して古い分を捨てる (0 に戻して応答する)。
    pub trim_to: AtomicUsize,
    /// 入力を待っている変換スレッドと、待っているサンプル数 (0: 待っていない)。そろったら取り込み側が 1 回だけ起こす。
    reader: std::thread::Thread,
    want: AtomicUsize,
    pub in_overruns: AtomicU64,
    pub in_dropped_frames: AtomicU64,
    pub out_underruns: AtomicU64,
    pub out_underrun_frames: AtomicU64,
    /// 表示用ピーク (f32 のビット表現)。読んだ側が 0 に戻す。
    pub in_peak: AtomicU32,
    pub out_peak: AtomicU32,
    /// 出力ゲイン (線形、f32 のビット表現)。
    pub gain: AtomicU32,
    /// デバイス側の遅延 (cpal のタイムスタンプ由来、µs)。0 は不明。
    pub in_device_us: AtomicU32,
    pub out_device_us: AtomicU32,
    pub in_callback_frames: AtomicU32,
    pub out_callback_frames: AtomicU32,
    pub device_xruns: AtomicU64,
    pub stream_error: Mutex<Option<String>>,
}
impl AudioShared {
    pub fn new(gain_db: f32) -> Self {
        Self {
            accepting: AtomicBool::new(false),
            flush_req: AtomicU64::new(0),
            flush_ack: AtomicU64::new(0),
            trim_to: AtomicUsize::new(0),
            reader: std::thread::current(),
            want: AtomicUsize::new(0),
            in_overruns: AtomicU64::new(0),
            in_dropped_frames: AtomicU64::new(0),
            out_underruns: AtomicU64::new(0),
            out_underrun_frames: AtomicU64::new(0),
            in_peak: AtomicU32::new(0),
            out_peak: AtomicU32::new(0),
            gain: AtomicU32::new(db_to_linear(gain_db).to_bits()),
            in_device_us: AtomicU32::new(0),
            out_device_us: AtomicU32::new(0),
            in_callback_frames: AtomicU32::new(0),
            out_callback_frames: AtomicU32::new(0),
            device_xruns: AtomicU64::new(0),
            stream_error: Mutex::new(None),
        }
    }
    /// 入力が `samples` たまるまで待つ (最長 `timeout`。早めに返ることもあるので、呼び出し側が量を確かめ直す)。
    /// この `AudioShared` を作ったスレッドから呼ぶこと。
    pub fn wait_input(&self, consumer: &Consumer, samples: usize, timeout: Duration) {
        self.want.store(samples, Ordering::SeqCst);
        // 印を付ける直前に届いていたら待たない (それでも行き違ったときは timeout で戻る)
        if consumer.len() < samples {
            std::thread::park_timeout(timeout);
        }
        self.want.store(0, Ordering::SeqCst);
    }
    /// 取り込み側: 待っている量がそろっていたら起こす (確保もロックもしない)。
    fn wake_reader(&self, queued: usize) {
        let want = self.want.load(Ordering::SeqCst);
        if want != 0 && queued >= want && self.want.swap(0, Ordering::SeqCst) != 0 {
            self.reader.unpark();
        }
    }
    pub fn set_gain_db(&self, db: f32) {
        self.gain
            .store(db_to_linear(db).to_bits(), Ordering::Relaxed);
    }
    /// 前回の呼び出し以降のピーク (線形) を取り出す。
    pub fn take_peak(slot: &AtomicU32) -> f32 {
        f32::from_bits(slot.swap(0, Ordering::Relaxed))
    }
}
pub fn db_to_linear(db: f32) -> f32 {
    10f32.powf(db / 20.)
}
pub fn linear_to_db(value: f32) -> f32 {
    if value <= 1e-6 {
        -120.
    } else {
        20. * value.log10()
    }
}

fn raise_peak(slot: &AtomicU32, peak: f32) {
    if peak > f32::from_bits(slot.load(Ordering::Relaxed)) {
        slot.store(peak.to_bits(), Ordering::Relaxed);
    }
}

/// 入力コールバック側。モノラル f32 を受け取ってリングへ入れる。
pub struct Capture {
    producer: Producer,
    shared: Arc<AudioShared>,
}
impl Capture {
    pub fn new(producer: Producer, shared: Arc<AudioShared>) -> Self {
        Self { producer, shared }
    }
    pub fn free(&self) -> usize {
        self.producer.free()
    }
    pub fn feed(&mut self, mono: &[f32]) {
        let peak = mono.iter().fold(0f32, |a, x| a.max(x.abs()));
        raise_peak(&self.shared.in_peak, peak);
        if !self.shared.accepting.load(Ordering::Acquire) {
            return;
        }
        let written = self.producer.push(mono);
        if written < mono.len() {
            self.shared.in_overruns.fetch_add(1, Ordering::Relaxed);
            self.shared
                .in_dropped_frames
                .fetch_add((mono.len() - written) as u64, Ordering::Relaxed);
        }
        self.shared.wake_reader(self.producer.len());
    }
}

/// 出力コールバック側。リングからモノラル f32 を取り出す。足りない分は無音にして underrun として数える。
pub struct Render {
    consumer: Consumer,
    shared: Arc<AudioShared>,
    /// flush 以降に 1 サンプルでも再生したか (再生開始前の無音は underrun に数えない)。
    started: bool,
    seen_flush: u64,
}
impl Render {
    pub fn new(consumer: Consumer, shared: Arc<AudioShared>) -> Self {
        Self {
            consumer,
            shared,
            started: false,
            seen_flush: 0,
        }
    }
    fn handle_flush(&mut self) {
        let request = self.shared.flush_req.load(Ordering::Acquire);
        if request != self.seen_flush {
            self.consumer.skip(usize::MAX);
            self.started = false;
            self.seen_flush = request;
            self.shared.flush_ack.store(request, Ordering::Release);
        }
        if self.shared.trim_to.load(Ordering::Relaxed) != 0 {
            let keep = self.shared.trim_to.swap(0, Ordering::AcqRel);
            self.consumer.skip(self.consumer.len().saturating_sub(keep));
        }
    }
    fn finish(&self, out: &mut [f32]) {
        let gain = f32::from_bits(self.shared.gain.load(Ordering::Relaxed));
        let mut peak = 0f32;
        for sample in out.iter_mut() {
            *sample = (*sample * gain).clamp(-1., 1.);
            peak = peak.max(sample.abs());
        }
        raise_peak(&self.shared.out_peak, peak);
    }
    /// 実時間の出力: 必ず out.len() サンプル埋める。
    pub fn fill(&mut self, out: &mut [f32]) {
        self.handle_flush();
        let n = self.consumer.pop(out);
        if n > 0 {
            self.started = true;
        }
        if n < out.len() {
            out[n..].fill(0.);
            if self.started {
                self.shared.out_underruns.fetch_add(1, Ordering::Relaxed);
                self.shared
                    .out_underrun_frames
                    .fetch_add((out.len() - n) as u64, Ordering::Relaxed);
            }
        }
        self.finish(out);
    }
    /// 実時間でないファイル処理用: あるだけ取り出す (underrun の概念なし)。
    pub fn take_available(&mut self, out: &mut [f32]) -> usize {
        self.handle_flush();
        let n = self.consumer.pop(out);
        self.finish(&mut out[..n]);
        n
    }
}

// ---------------------------------------------------------------------------------------------
// デバイス (cpal / ALSA)

trait Pcm: cpal::SizedSample + Send + 'static {
    fn to_f32(self) -> f32;
    fn from_f32(value: f32) -> Self;
}
impl Pcm for f32 {
    fn to_f32(self) -> f32 {
        self
    }
    fn from_f32(value: f32) -> Self {
        value
    }
}
impl Pcm for i16 {
    fn to_f32(self) -> f32 {
        self as f32 / 32768.
    }
    fn from_f32(value: f32) -> Self {
        (value * 32767.).round() as i16
    }
}
impl Pcm for i32 {
    fn to_f32(self) -> f32 {
        self as f32 / 2_147_483_648.
    }
    fn from_f32(value: f32) -> Self {
        (value as f64 * 2_147_483_647.).round() as i32
    }
}

/// コールバック内で使う作業バッファの長さ (フレーム)。これより大きいコールバックは分割して処理する。
const SCRATCH_FRAMES: usize = 8192;

fn device_label(device: &cpal::Device) -> (String, String) {
    let id = device
        .id()
        .map(|id| id.id().to_string())
        .unwrap_or_else(|_| "?".into());
    let name = device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_default();
    (id, name)
}

fn config_text(config: &cpal::SupportedStreamConfig) -> String {
    format!(
        "{} Hz / {} ch / {}",
        config.sample_rate(),
        config.channels(),
        config.sample_format()
    )
}

/// デバイスの現在の形式のまま開くか (Windows / macOS)。false なら指定のレートで開く (Linux)。
const FOLLOW_DEVICE_FORMAT: bool = cfg!(not(target_os = "linux"));

fn usable_format(format: cpal::SampleFormat) -> bool {
    matches!(
        format,
        cpal::SampleFormat::F32 | cpal::SampleFormat::I16 | cpal::SampleFormat::I32
    )
}

/// このデバイスを開くときの構成。Ok(None): この向きでは使えない。
fn device_config(
    device: &cpal::Device,
    input: bool,
    rate: u32,
) -> Result<Option<cpal::SupportedStreamConfig>, cpal::Error> {
    if FOLLOW_DEVICE_FORMAT {
        let config = if input {
            device.default_input_config()?
        } else {
            device.default_output_config()?
        };
        // コア API のレートの範囲、かつ 10 ms がサンプルの整数個になるレートだけ
        let r = config.sample_rate();
        let ok =
            usable_format(config.sample_format()) && (8000..=192_000).contains(&r) && r % 100 == 0;
        Ok(ok.then_some(config))
    } else if input {
        Ok(choose_config(device.supported_input_configs()?, rate, 1))
    } else {
        Ok(choose_config(device.supported_output_configs()?, rate, 2))
    }
}

/// 指定レートで開ける構成のうち、チャネル数とサンプル形式が最も都合の良いもの。
fn choose_config(
    ranges: impl Iterator<Item = cpal::SupportedStreamConfigRange>,
    rate: u32,
    preferred_channels: u16,
) -> Option<cpal::SupportedStreamConfig> {
    ranges
        .filter(|range| usable_format(range.sample_format()))
        .filter_map(|range| range.try_with_sample_rate(rate))
        .min_by_key(|config| {
            let channels = config.channels();
            let channel_score = if channels == preferred_channels {
                0
            } else {
                1 + channels.abs_diff(preferred_channels) as u32
            };
            let format_score = match config.sample_format() {
                cpal::SampleFormat::F32 => 0,
                cpal::SampleFormat::I16 => 1,
                _ => 2,
            };
            channel_score * 10 + format_score
        })
}

/// ALSA の列挙は使えない PCM ごとに stderr へエラーを出すので、その間だけ黙らせる。
fn quiet_alsa<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(target_os = "linux")]
    let _guard = alsa::Output::local_error_handler().ok();
    f()
}

/// 主に使う cpal のホスト: Linux は ALSA (cpal の既定は、PulseAudio の機能を有効にすると PulseAudio になるので明示する)。
fn main_host() -> cpal::Host {
    #[cfg(target_os = "linux")]
    if let Ok(host) = cpal::host_from_id(cpal::HostId::Alsa) {
        return host;
    }
    cpal::default_host()
}

/// デバイスを開けなかった理由 (機械可読な種別つき)。
#[derive(Clone, Debug, serde::Serialize, PartialEq)]
pub struct DeviceError {
    /// "device_busy" / "device_unsupported_config" / "device_not_found" / "device_error" /
    /// "exclusive_not_allowed" (デバイスの設定で排他モードが許可されていない)
    pub kind: &'static str,
    /// "input" / "output" / "monitor" (monitor は呼び出し側が書き換える)
    pub direction: &'static str,
    /// 指定されたデバイス。
    pub device: String,
    pub message: String,
    /// 代わりに勧めるデバイスの ID (例: 直接が使用中のときの、同じ機器の「共有」)。
    pub suggest: Option<String>,
    /// 排他モードで開こうとして失敗した (その向きの排他モードを無効にすれば、共有モードで開ける見込みがある)。
    pub exclusive: bool,
}

impl std::fmt::Display for DeviceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

fn device_error(
    input: bool,
    device: &str,
    error: Option<&cpal::Error>,
    detail: &str,
) -> DeviceError {
    let direction = if input { "input" } else { "output" };
    let kind = match error.map(|e| e.kind()) {
        Some(cpal::ErrorKind::DeviceBusy) => "device_busy",
        Some(cpal::ErrorKind::UnsupportedConfig) => "device_unsupported_config",
        Some(cpal::ErrorKind::DeviceNotAvailable) => "device_not_found",
        None if detail.starts_with("no ") => "device_not_found",
        _ => "device_error",
    };
    // 直接の指定が使用中: 同じ機器の「共有」を勧める (Linux)
    #[cfg(target_os = "linux")]
    let suggest = (kind == "device_busy" && !device.starts_with("shared:") && device != "default")
        .then(|| crate::audio_map::read_system().shared_alternative(device, input));
    #[cfg(not(target_os = "linux"))]
    let suggest = None;
    let reason = match kind {
        "device_busy" => {
            "the device is in use: another application is using it, or the sound server (PipeWire) is still holding it \
             (it lets go about 5 seconds after the sound stops). Use the shared entry of the device, or wait a few seconds and try again"
                .to_string()
        }
        "device_unsupported_config" => {
            "the device does not accept this sample rate / buffer size; use the direct or shared entry of the device".to_string()
        }
        "device_not_found" => "the device was not found (unplugged, or the saved name is no longer valid)".to_string(),
        _ => "the device could not be opened".to_string(),
    };
    let raw = error.map(|e| e.to_string()).unwrap_or_default();
    DeviceError {
        kind,
        direction,
        device: device.to_string(),
        message: format!(
            "{direction} device {device}: {reason}{}{}",
            if detail.is_empty() {
                String::new()
            } else {
                format!(" ({detail})")
            },
            if raw.is_empty() {
                String::new()
            } else {
                format!(" [{raw}]")
            }
        ),
        suggest,
        exclusive: false,
    }
}

/// 指定 (`pattern`) のデバイスを選ぶ。戻り値は (ホスト, デバイス, 構成, 表示名)。ホストはストリームと一緒に持っておく。
/// - Linux: `shared:<ノード名>` = PipeWire / PulseAudio 経由 (cpal の PulseAudio ホスト)、`direct:<カード>,<デバイス>` =
///   ALSA の `plughw:`、`default` = ALSA の既定 (= 既定のシンク / ソース)。それ以外は ALSA の PCM 名 (完全一致を優先し、
///   無ければ ID か名前に含むものから plughw を優先して選ぶ)。
/// - Windows / macOS: `default` は OS の既定のデバイス。それ以外は ID の完全一致か、ID / 名前に含むもの。
fn pick_device(
    pattern: &str,
    input: bool,
    rate: u32,
) -> Result<
    (
        cpal::Host,
        cpal::Device,
        cpal::SupportedStreamConfig,
        String,
    ),
    DeviceError,
> {
    let fail =
        |error: Option<&cpal::Error>, detail: &str| device_error(input, pattern, error, detail);
    #[cfg(target_os = "linux")]
    if let Some(node) = pattern.strip_prefix("shared:") {
        let host = cpal::host_from_id(cpal::HostId::PulseAudio).map_err(|e| {
            fail(
                Some(&e),
                "the PulseAudio / PipeWire sound server is not reachable",
            )
        })?;
        let device = host
            .devices()
            .map_err(|e| fail(Some(&e), ""))?
            .find(|d| device_label(d).0 == node)
            .ok_or_else(|| fail(None, "no such shared device"))?;
        let config = if input {
            device.default_input_config()
        } else {
            device.default_output_config()
        }
        .map_err(|e| fail(Some(&e), ""))?;
        let name = device_label(&device).1;
        return Ok((host, device, config, name));
    }
    let host = main_host();
    #[cfg(target_os = "linux")]
    let wanted = match pattern
        .strip_prefix("direct:")
        .and_then(|r| r.split_once(','))
    {
        Some((card, dev)) => format!("plughw:CARD={card},DEV={dev}"),
        None => pattern.to_string(),
    };
    #[cfg(not(target_os = "linux"))]
    let wanted = pattern.to_string();
    if FOLLOW_DEVICE_FORMAT && pattern == "default" {
        let device = if input {
            host.default_input_device()
        } else {
            host.default_output_device()
        }
        .ok_or_else(|| fail(None, "no default device"))?;
        let name = device_label(&device).1;
        return match device_config(&device, input, rate) {
            Ok(Some(config)) => Ok((host, device, config, name)),
            Ok(None) => Err(device_error(
                input,
                pattern,
                Some(&cpal::ErrorKind::UnsupportedConfig.into()),
                "",
            )),
            Err(error) => Err(fail(Some(&error), "")),
        };
    }
    let needle = wanted.to_lowercase();
    let mut best: Option<(u32, cpal::Device, cpal::SupportedStreamConfig, String)> = None;
    let mut failure: Option<cpal::Error> = None;
    let mut matched = false;
    let devices = host.devices().map_err(|e| fail(Some(&e), ""))?;
    for device in devices {
        let (id, name) = device_label(&device);
        let exact = id.eq_ignore_ascii_case(&wanted);
        if !exact && !id.to_lowercase().contains(&needle) && !name.to_lowercase().contains(&needle)
        {
            continue;
        }
        matched = true;
        let config = match device_config(&device, input, rate) {
            Ok(Some(config)) => config,
            Ok(None) => continue,
            Err(error) => {
                // 完全一致のデバイスが使用中なら、別の PCM へ黙って切り替えない
                if exact || failure.is_none() {
                    failure = Some(error);
                }
                if exact {
                    best = None;
                    break;
                }
                continue;
            }
        };
        let score = if exact {
            0
        } else if id.starts_with("plughw:") {
            1
        } else if id.starts_with("hw:") {
            2
        } else {
            5
        };
        if best.as_ref().is_none_or(|(s, ..)| score < *s) {
            let label = if FOLLOW_DEVICE_FORMAT { name } else { id };
            best = Some((score, device, config, label));
        }
        if exact {
            break;
        }
    }
    match best {
        Some((_, device, config, label)) => Ok((host, device, config, label)),
        None if !matched => Err(fail(None, "no such device")),
        None => Err(match &failure {
            Some(e) => fail(Some(e), ""),
            None => device_error(
                input,
                pattern,
                Some(&cpal::ErrorKind::UnsupportedConfig.into()),
                "",
            ),
        }),
    }
}

fn stream_error(
    shared: &Arc<AudioShared>,
    direction: &'static str,
) -> impl FnMut(cpal::Error) + Send + 'static + use<> {
    let shared = shared.clone();
    move |error: cpal::Error| {
        if error.kind() == cpal::ErrorKind::Xrun {
            shared.device_xruns.fetch_add(1, Ordering::Relaxed);
        } else if let Ok(mut slot) = shared.stream_error.lock() {
            *slot = Some(format!("{direction}ストリーム: {error}"));
        }
    }
}

fn build_input<T: Pcm>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    mut capture: Capture,
    shared: Arc<AudioShared>,
) -> Result<cpal::Stream, cpal::Error> {
    let channels = config.channels.max(1) as usize;
    let mut scratch = vec![0f32; SCRATCH_FRAMES];
    let errors = stream_error(&shared, "入力");
    device.build_input_stream(
        config,
        move |data: &[T], info: &cpal::InputCallbackInfo| {
            let stamp = info.timestamp();
            let delay = stamp.callback.saturating_duration_since(stamp.capture);
            shared
                .in_device_us
                .store(delay.as_micros() as u32, Ordering::Relaxed);
            shared
                .in_callback_frames
                .store((data.len() / channels) as u32, Ordering::Relaxed);
            for block in data.chunks(SCRATCH_FRAMES * channels) {
                let frames = block.len() / channels;
                if channels == 1 {
                    for (dst, src) in scratch.iter_mut().zip(block) {
                        *dst = src.to_f32();
                    }
                } else {
                    for (dst, frame) in scratch.iter_mut().zip(block.chunks_exact(channels)) {
                        *dst = frame.iter().map(|s| s.to_f32()).sum::<f32>() / channels as f32;
                    }
                }
                capture.feed(&scratch[..frames]);
            }
        },
        errors,
        Some(Duration::from_secs(3)),
    )
}

fn build_output<T: Pcm>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    mut render: Render,
    shared: Arc<AudioShared>,
) -> Result<cpal::Stream, cpal::Error> {
    let channels = config.channels.max(1) as usize;
    let mut scratch = vec![0f32; SCRATCH_FRAMES];
    let errors = stream_error(&shared, "出力");
    let rate = config.sample_rate.max(1) as f64;
    let mut pace: Option<(std::time::Instant, u64)> = None;
    device.build_output_stream(
        config,
        move |data: &mut [T], info: &cpal::OutputCallbackInfo| {
            // 待たずに返るデバイス (ALSA の `null` など) への備え: 実時間より 1 秒以上先まで要求されたら、その分だけ待つ。
            // そうしないと音声スレッドが空回りして 1 コアを使い切る。実デバイスは実時間でしか要求しないので、ここには入らない。
            let (start, frames) = pace.get_or_insert_with(|| (std::time::Instant::now(), 0));
            *frames += (data.len() / channels) as u64;
            let ahead = *frames as f64 / rate - start.elapsed().as_secs_f64();
            if ahead > 1.0 {
                std::thread::sleep(Duration::from_secs_f64((ahead - 1.0).min(0.05)));
            }
            let stamp = info.timestamp();
            let delay = stamp.playback.saturating_duration_since(stamp.callback);
            shared
                .out_device_us
                .store(delay.as_micros() as u32, Ordering::Relaxed);
            shared
                .out_callback_frames
                .store((data.len() / channels) as u32, Ordering::Relaxed);
            for block in data.chunks_mut(SCRATCH_FRAMES * channels) {
                let frames = block.len() / channels;
                render.fill(&mut scratch[..frames]);
                for (frame, &value) in block.chunks_exact_mut(channels).zip(&scratch[..frames]) {
                    frame.fill(T::from_f32(value));
                }
            }
        },
        errors,
        Some(Duration::from_secs(3)),
    )
}

/// 開いているストリーム (drop で閉じる)。
pub enum AudioStream {
    Cpal(cpal::Stream),
    /// WASAPI の排他モード。
    #[cfg(windows)]
    Exclusive(crate::wasapi_exclusive::Stream),
}

/// 主の入力 / 出力を排他モードで開くか (Windows だけ。ほかの OS では無視する)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Exclusive {
    pub input: bool,
    pub output: bool,
}

/// 開いたデバイス。
pub struct Opened {
    pub input: Option<AudioStream>,
    pub output: Option<AudioStream>,
    /// 表示用 ("名前 (48000 Hz / 2 ch / f32)")。
    pub input_text: String,
    pub output_text: String,
    /// 実際に開いたレート (開いていない側は 0)。入力と出力で違ってよい。
    pub input_rate: u32,
    pub output_rate: u32,
    /// 排他モードで開いた側の構成 (共有モードの側は None)。
    pub input_exclusive: Option<ExclusiveInfo>,
    pub output_exclusive: Option<ExclusiveInfo>,
    /// ストリームが生きている間、ホストも持っておく。
    _hosts: Vec<cpal::Host>,
}

/// バッファ長: Linux は周期 (`period_ms`) を、デバイスが許す範囲に丸めて指定する (範囲が 1024 固定の PCM などで、
/// 範囲外の値を求めて開けなくなるのを防ぐ)。Windows / macOS は OS の既定。
fn stream_config(supported: &cpal::SupportedStreamConfig, period_ms: u32) -> cpal::StreamConfig {
    let mut config = supported.config();
    config.buffer_size = if FOLLOW_DEVICE_FORMAT {
        cpal::BufferSize::Default
    } else {
        let want = supported.sample_rate() / 1000 * period_ms;
        match supported.buffer_size() {
            cpal::SupportedBufferSize::Range { min, max } => {
                cpal::BufferSize::Fixed(want.clamp(*min, *max))
            }
            cpal::SupportedBufferSize::Unknown => cpal::BufferSize::Default,
        }
    };
    config
}

/// 入出力デバイスを共有モードで開き、コールバックを開始する。`rate` は Linux の ALSA でだけ使う (ファイル冒頭の説明)。
pub fn open_devices(
    input_pattern: Option<&str>,
    output_pattern: Option<&str>,
    rate: u32,
    period_ms: u32,
    capture: Option<Capture>,
    render: Option<Render>,
    shared: &Arc<AudioShared>,
) -> Result<Opened, DeviceError> {
    open_devices_with(
        input_pattern,
        output_pattern,
        rate,
        period_ms,
        capture,
        render,
        shared,
        Exclusive::default(),
    )
}

/// [`open_devices`] と同じ。`exclusive` で指定した側は、Windows では WASAPI の排他モードで開く。
#[allow(clippy::too_many_arguments)]
pub fn open_devices_with(
    input_pattern: Option<&str>,
    output_pattern: Option<&str>,
    rate: u32,
    period_ms: u32,
    capture: Option<Capture>,
    render: Option<Render>,
    shared: &Arc<AudioShared>,
    exclusive: Exclusive,
) -> Result<Opened, DeviceError> {
    quiet_alsa(|| {
        let mut opened = Opened {
            input: None,
            output: None,
            input_text: String::new(),
            output_text: String::new(),
            input_rate: 0,
            output_rate: 0,
            input_exclusive: None,
            output_exclusive: None,
            _hosts: Vec::new(),
        };
        // 排他モードの側を先に開く (開いた時点で動き始める)。残った側は、下で共有モードで開く。
        #[cfg(windows)]
        let (capture, render) = exclusive_streams::open(
            &mut opened,
            exclusive,
            (input_pattern, output_pattern),
            (capture, render),
            shared,
        )?;
        #[cfg(not(windows))]
        let _ = exclusive;
        if let (Some(capture), Some(pattern)) = (capture, input_pattern) {
            let (host, device, supported, id) = pick_device(pattern, true, rate)?;
            let config = stream_config(&supported, period_ms);
            let stream = match supported.sample_format() {
                cpal::SampleFormat::F32 => {
                    build_input::<f32>(&device, config, capture, shared.clone())
                }
                cpal::SampleFormat::I16 => {
                    build_input::<i16>(&device, config, capture, shared.clone())
                }
                _ => build_input::<i32>(&device, config, capture, shared.clone()),
            }
            .map_err(|e| device_error(true, pattern, Some(&e), ""))?;
            opened.input_text = format!("{id} ({})", config_text(&supported));
            opened.input_rate = supported.sample_rate();
            opened.input = Some(AudioStream::Cpal(stream));
            opened._hosts.push(host);
        }
        if let (Some(render), Some(pattern)) = (render, output_pattern) {
            let (host, device, supported, id) = pick_device(pattern, false, rate)?;
            let config = stream_config(&supported, period_ms);
            let stream = match supported.sample_format() {
                cpal::SampleFormat::F32 => {
                    build_output::<f32>(&device, config, render, shared.clone())
                }
                cpal::SampleFormat::I16 => {
                    build_output::<i16>(&device, config, render, shared.clone())
                }
                _ => build_output::<i32>(&device, config, render, shared.clone()),
            }
            .map_err(|e| device_error(false, pattern, Some(&e), ""))?;
            opened.output_text = format!("{id} ({})", config_text(&supported));
            opened.output_rate = supported.sample_rate();
            opened.output = Some(AudioStream::Cpal(stream));
            opened._hosts.push(host);
        }
        let start = |e: cpal::Error, input: bool, pattern: Option<&str>| {
            device_error(
                input,
                pattern.unwrap_or(""),
                Some(&e),
                "the stream could not be started",
            )
        };
        // 出力を先に走らせてから入力を始める。
        if let Some(AudioStream::Cpal(stream)) = &opened.output {
            stream.play().map_err(|e| start(e, false, output_pattern))?;
        }
        if let Some(AudioStream::Cpal(stream)) = &opened.input {
            stream.play().map_err(|e| start(e, true, input_pattern))?;
        }
        Ok(opened)
    })
}

/// デバイス 1 つ分の情報 (REST の一覧用)。
#[derive(Clone, Debug, serde::Serialize)]
pub struct DeviceEntry {
    pub id: String,
    pub name: String,
    /// 開くときの入力構成 (入力に使えなければ None)。
    pub input: Option<String>,
    pub output: Option<String>,
    /// OS の既定の入力 / 出力デバイスか (Linux では ID が `default` のもの)。
    pub default_input: bool,
    pub default_output: bool,
    /// 方式: "default" (システムの既定。共有) / "shared" (ほかのアプリと同時に使える) / "direct" (占有・低遅延。Linux の ALSA) /
    /// "raw" (Linux の ALSA の PCM 名そのまま。`--all-audio-devices` のときだけ)。Windows / macOS はすべて "shared"。
    pub mode: &'static str,
    /// 物理的な機器の名前 (同じ機器の項目をまとめる用)。分からなければ null。
    pub device: Option<String>,
    /// `mode` が "default" のとき: いまの既定の出力 / 入力の機器名 (分かる場合)。
    pub current_output: Option<String>,
    pub current_input: Option<String>,
}

fn entry(id: String, name: String, mode: &'static str) -> DeviceEntry {
    DeviceEntry {
        id,
        name,
        input: None,
        output: None,
        default_input: false,
        default_output: false,
        mode,
        device: None,
        current_output: None,
        current_input: None,
    }
}

/// 開ける入出力デバイスの一覧。
/// Linux: 機器ごとに「共有」と「直接」だけを出す (`all` のときは ALSA の PCM もすべて足す)。列挙ではデバイスを開かない。
#[cfg(target_os = "linux")]
pub fn enumerate_devices(rate: u32, all: bool) -> Result<Vec<DeviceEntry>, String> {
    use crate::audio_map::read_system;
    let system = read_system();
    let card_name = |index: Option<u32>| {
        index.and_then(|i| {
            system
                .cards
                .iter()
                .find(|c| c.index == i)
                .map(|c| c.name.clone())
        })
    };
    let mut list = Vec::new();
    // システムの既定 (共有)
    let mut d = entry("default".into(), "System default".into(), "default");
    let (out, inp) = (system.resolve(None, false), system.resolve(None, true));
    d.output = Some("shared".into());
    d.input = Some("shared".into());
    d.default_output = true;
    d.default_input = true;
    d.device = card_name(out.card);
    d.current_output = system.default_sink.as_ref().map(|_| out.label);
    d.current_input = system.default_source.as_ref().map(|_| inp.label);
    list.push(d);
    // 共有: PipeWire のシンク / ソース
    for n in &system.nodes {
        let mut e = entry(
            format!("shared:{}", n.name),
            n.description.clone(),
            "shared",
        );
        e.device = card_name(n.card).or_else(|| Some(n.description.clone()));
        if n.sink {
            e.output = Some("shared".into());
        } else {
            e.input = Some("shared".into());
        }
        list.push(e);
    }
    // 直接: ALSA のカードの PCM (plughw)
    for p in &system.pcms {
        let Some(card) = system.cards.iter().find(|c| c.index == p.card) else {
            continue;
        };
        let mut e = entry(
            format!("direct:{},{}", card.id, p.device),
            format!("{} — {}", card.name, p.name),
            "direct",
        );
        e.device = Some(card.name.clone());
        let text = format!("{rate} Hz");
        e.output = p.playback.then(|| text.clone());
        e.input = p.capture.then(|| text.clone());
        list.push(e);
    }
    if all {
        quiet_alsa(|| {
            let host = main_host();
            for device in host.devices().map_err(|e| e.to_string())? {
                let (id, name) = device_label(&device);
                if id == "default" {
                    continue;
                }
                let mut e = entry(id.clone(), name, "raw");
                e.device = Some(system.resolve(Some(&id), false).label);
                // 構成は問い合わせない (問い合わせは PCM を一瞬開くので、使用中のデバイスの邪魔をしない)
                e.input = Some("ALSA".into());
                e.output = Some("ALSA".into());
                list.push(e);
            }
            Ok::<(), String>(())
        })?;
    }
    Ok(list)
}

#[cfg(not(target_os = "linux"))]
pub fn enumerate_devices(rate: u32, _all: bool) -> Result<Vec<DeviceEntry>, String> {
    let host = main_host();
    let default_in = host.default_input_device().map(|d| device_label(&d).0);
    let default_out = host.default_output_device().map(|d| device_label(&d).0);
    let mut list = Vec::new();
    for device in host.devices().map_err(|e| e.to_string())? {
        let (id, name) = device_label(&device);
        let input = device_config(&device, true, rate).ok().flatten();
        let output = device_config(&device, false, rate).ok().flatten();
        if input.is_none() && output.is_none() {
            continue;
        }
        let mut e = entry(id.clone(), name.clone(), "shared");
        e.default_input = input.is_some() && default_in.as_deref() == Some(id.as_str());
        e.default_output = output.is_some() && default_out.as_deref() == Some(id.as_str());
        e.input = input.as_ref().map(config_text);
        e.output = output.as_ref().map(config_text);
        e.device = Some(name);
        list.push(e);
    }
    Ok(list)
}

/// このビルドで排他モードが使えるか。
pub const EXCLUSIVE_MODE_AVAILABLE: bool = cfg!(windows);

/// 2 つの出力の指定が同じデバイスに行き着くか (既定のデバイスと名前の一部の指定を解決して比べる)。
/// 解決できない指定は、文字列が同じときだけ同じとみなす。
#[cfg(windows)]
pub fn same_output_endpoint(a: &str, b: &str) -> bool {
    match (
        exclusive_streams::resolve(a, false),
        exclusive_streams::resolve(b, false),
    ) {
        (Ok(a), Ok(b)) => a.0 == b.0,
        _ => a == b,
    }
}

/// WASAPI の排他モードのストリームを、共有モードと同じ Capture / Render につなぐ。
#[cfg(windows)]
mod exclusive_streams {
    use super::*;
    use crate::wasapi_exclusive::{self as wx, OpenError, OpenErrorKind};

    /// 指定 (`default` / ID / ID か名前の一部) をエンドポイントの (ID, 表示名) にする。共有モードと同じ規則。
    pub(super) fn resolve(pattern: &str, input: bool) -> Result<(String, String), DeviceError> {
        let fail =
            |error: Option<&cpal::Error>, detail: &str| device_error(input, pattern, error, detail);
        let host = main_host();
        if pattern == "default" {
            let device = if input {
                host.default_input_device()
            } else {
                host.default_output_device()
            }
            .ok_or_else(|| fail(None, "no default device"))?;
            return Ok(device_label(&device));
        }
        let needle = pattern.to_lowercase();
        let mut partial = None;
        for device in host.devices().map_err(|e| fail(Some(&e), ""))? {
            if input != device.supports_input() {
                continue;
            }
            let (id, name) = device_label(&device);
            if id.eq_ignore_ascii_case(pattern) {
                return Ok((id, name));
            }
            if partial.is_none()
                && (id.to_lowercase().contains(&needle) || name.to_lowercase().contains(&needle))
            {
                partial = Some((id, name));
            }
        }
        partial.ok_or_else(|| fail(None, "no such device"))
    }

    fn open_error(input: bool, pattern: &str, error: OpenError) -> DeviceError {
        let direction = if input { "input" } else { "output" };
        let kind = match error.kind {
            OpenErrorKind::InUse => "device_busy",
            OpenErrorKind::NotAllowed => "exclusive_not_allowed",
            OpenErrorKind::UnsupportedFormat => "device_unsupported_config",
            OpenErrorKind::NotFound => "device_not_found",
            OpenErrorKind::Other => "device_error",
        };
        DeviceError {
            kind,
            direction,
            device: pattern.to_string(),
            message: format!(
                "{direction} device {pattern}: exclusive mode could not be used: {}. \
                 Turn off exclusive mode for the {direction} to open the device in shared mode",
                error.message
            ),
            suggest: None,
            // デバイスが無い場合は、排他モードをやめても開けない
            exclusive: error.kind != OpenErrorKind::NotFound,
        }
    }

    fn events(shared: &Arc<AudioShared>, direction: &'static str) -> wx::Events {
        let (on_error, on_glitch) = (shared.clone(), shared.clone());
        wx::Events {
            error: Box::new(move |message| {
                if let Ok(mut slot) = on_error.stream_error.lock() {
                    *slot = Some(format!("{direction}ストリーム: {message}"));
                }
            }),
            glitch: Box::new(move || {
                on_glitch.device_xruns.fetch_add(1, Ordering::Relaxed);
            }),
        }
    }

    /// 排他モードの指定がある側を開いて `opened` に入れる。戻り値は、共有モードで開く側に残った Capture / Render。
    /// 出力を先に走らせてから入力を始める。
    pub(super) fn open(
        opened: &mut Opened,
        exclusive: Exclusive,
        (input_pattern, output_pattern): (Option<&str>, Option<&str>),
        (mut capture, mut render): (Option<Capture>, Option<Render>),
        shared: &Arc<AudioShared>,
    ) -> Result<(Option<Capture>, Option<Render>), DeviceError> {
        if exclusive.output
            && let Some(pattern) = output_pattern
            && let Some(mut render) = render.take()
        {
            let (id, name) = resolve(pattern, false)?;
            let stats = shared.clone();
            let stream = wx::open_output(
                &id,
                Box::new(move |out: &mut [f32]| {
                    stats
                        .out_callback_frames
                        .store(out.len() as u32, Ordering::Relaxed);
                    render.fill(out);
                }),
                events(shared, "出力"),
            )
            .map_err(|e| open_error(false, pattern, e))?;
            let info = stream.info().clone();
            // 書いた音が鳴り始めるまで: 1 周期 (書いた次の周期に再生される) とデバイスの申告する遅延
            shared.out_device_us.store(
                ((info.period_ms + info.stream_latency_ms) * 1000.) as u32,
                Ordering::Relaxed,
            );
            opened.output_text = format!("{name} ({})", info.text());
            opened.output_rate = info.sample_rate;
            opened.output_exclusive = Some(info);
            opened.output = Some(AudioStream::Exclusive(stream));
        }
        if exclusive.input
            && let Some(pattern) = input_pattern
            && let Some(mut capture) = capture.take()
        {
            let (id, name) = resolve(pattern, true)?;
            let stats = shared.clone();
            let stream = wx::open_input(
                &id,
                Box::new(move |mono: &[f32]| {
                    stats
                        .in_callback_frames
                        .store(mono.len() as u32, Ordering::Relaxed);
                    capture.feed(mono);
                }),
                events(shared, "入力"),
            )
            .map_err(|e| open_error(true, pattern, e))?;
            let info = stream.info().clone();
            // 録った音が届くまで: 1 周期 (周期の終わりにまとめて届く) とデバイスの申告する遅延
            shared.in_device_us.store(
                ((info.period_ms + info.stream_latency_ms) * 1000.) as u32,
                Ordering::Relaxed,
            );
            opened.input_text = format!("{name} ({})", info.text());
            opened.input_rate = info.sample_rate;
            opened.input_exclusive = Some(info);
            opened.input = Some(AudioStream::Exclusive(stream));
        }
        Ok((capture, render))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn trimming_keeps_the_newest_samples_without_an_underrun() {
        let shared = Arc::new(AudioShared::new(0.0));
        let (mut producer, consumer) = crate::ring::ring(64);
        let mut render = Render::new(consumer, shared.clone());
        let data: Vec<f32> = (0..40).map(|i| i as f32 / 100.0).collect();
        producer.push(&data);
        shared.trim_to.store(8, Ordering::Release);
        let mut out = [0f32; 4];
        render.fill(&mut out);
        assert_eq!(out, data[32..36]);
        assert_eq!(producer.len(), 4);
        // 依頼は 1 回だけ効く
        render.fill(&mut out);
        assert_eq!(out, data[36..40]);
        assert_eq!(shared.out_underruns.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn capture_wakes_the_waiting_reader_once_enough_has_arrived() {
        let shared = Arc::new(AudioShared::new(0.0));
        shared.accepting.store(true, Ordering::Release);
        let (producer, consumer) = crate::ring::ring(1024);
        let mut capture = Capture::new(producer, shared.clone());
        let feeder = std::thread::spawn(move || {
            for _ in 0..10 {
                std::thread::sleep(Duration::from_millis(5));
                capture.feed(&[0.1; 10]);
            }
        });
        let t0 = Instant::now();
        while consumer.len() < 100 {
            assert!(t0.elapsed() < Duration::from_secs(10));
            shared.wait_input(&consumer, 100, Duration::from_secs(5));
        }
        // timeout (5 秒) まで寝過ごさずに起きる
        assert!(t0.elapsed() < Duration::from_secs(4));
        feeder.join().unwrap();
    }
}
