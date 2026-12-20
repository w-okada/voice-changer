//! WASAPI の排他モードの入出力 (Windows)。
//!
//! 共有モードは OS の混合エンジンを通るので、その周期 (およそ 10 ms) とバッファの分だけ遅れる。排他モードはデバイスを
//! 1 つのアプリで占有し、デバイスが許す最小の周期で直接やりとりする (その間、ほかのアプリはそのデバイスを使えない)。
//!
//! - **スレッド**: ストリーム 1 本につき専用のスレッドを 1 つ作り、COM の初期化・デバイスを開く・音声の受け渡し・後始末を
//!   すべてそのスレッドの中で行う (COM のオブジェクトをスレッドの外へ出さない)。スレッドは MMCSS の "Pro Audio" に登録する。
//! - **形式**: 排他モードには形式の変換が無いので、デバイスが受け付ける形式をこちらで探す ([`candidates`] の順に
//!   `IsFormatSupported` で確かめる)。レートの違いはコア API の周波数変換が、チャネル数とサンプル形式の違いはこのファイルが吸収する
//!   (入力は全チャネルの平均をモノラルに、出力はモノラルを全チャネルに)。
//! - **周期**: デバイスの最小周期で開く。その周期で開けないデバイスは既定の周期で開く。イベント駆動で、周期ごとにバッファ 1 つ分を
//!   受け渡す。
//! - **止め方**: [`Stream`] を drop すると、スレッドに停止を知らせて終了を待つ。デバイスが抜かれた・無効になった場合は、
//!   スレッドが自分で後始末をして終わり、理由を `on_error` で知らせる。
//!
//! 形式の候補とサンプルの変換は OS に依らないので、どの OS でもコンパイルしてテストする。デバイスを扱う部分は Windows だけ。
#![cfg_attr(not(windows), allow(dead_code))]

/// 排他モードで開いたストリームの構成 (状態の表示とログ用)。
#[derive(Clone, Debug, serde::Serialize, PartialEq)]
pub struct ExclusiveInfo {
    pub sample_rate: u32,
    pub channels: u16,
    /// "f32" / "i24 (32-bit container)" / "i24" / "i16" / "i32"
    pub format: &'static str,
    /// 周期 (ms)。デバイスとのやりとり 1 回分。
    pub period_ms: f64,
    /// バッファ長 (フレーム)。排他モードのイベント駆動では 1 周期分。
    pub buffer_frames: u32,
    /// デバイスの最小周期と既定の周期 (ms)。既定の周期は共有モードの混合エンジンの周期でもある。
    pub min_period_ms: f64,
    pub default_period_ms: f64,
    /// デバイスが申告するストリームの遅延 (ms)。
    pub stream_latency_ms: f64,
}

impl ExclusiveInfo {
    /// 表示用 ("48000 Hz / 2 ch / i16, exclusive, period 3.00 ms, buffer 144 frames")。
    pub fn text(&self) -> String {
        format!(
            "{} Hz / {} ch / {}, exclusive, period {:.2} ms, buffer {} frames",
            self.sample_rate, self.channels, self.format, self.period_ms, self.buffer_frames
        )
    }
}

/// 開けなかった理由の種別。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenErrorKind {
    /// ほかのアプリがデバイスを使っている。
    InUse,
    /// デバイスの設定で、アプリによる排他の使用が許可されていない。
    NotAllowed,
    /// 受け付ける形式の中に、扱えるものが無い。
    UnsupportedFormat,
    /// デバイスが無い (抜かれた、無効)。
    NotFound,
    Other,
}

#[derive(Clone, Debug)]
pub struct OpenError {
    pub kind: OpenErrorKind,
    pub message: String,
}

/// サンプル形式 (すべてリトルエンディアン)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    F32,
    /// 24 bit を 32 bit の入れ物に上位詰めで入れたもの。
    I24In32,
    /// 24 bit を 3 バイトに詰めたもの。
    I24Packed,
    I16,
    I32,
}

impl SampleFormat {
    /// 1 サンプルのバイト数。
    pub fn bytes(self) -> usize {
        match self {
            SampleFormat::F32 | SampleFormat::I24In32 | SampleFormat::I32 => 4,
            SampleFormat::I24Packed => 3,
            SampleFormat::I16 => 2,
        }
    }
    pub fn valid_bits(self) -> u16 {
        match self {
            SampleFormat::F32 | SampleFormat::I32 => 32,
            SampleFormat::I24In32 | SampleFormat::I24Packed => 24,
            SampleFormat::I16 => 16,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            SampleFormat::F32 => "f32",
            SampleFormat::I24In32 => "i24 (32-bit container)",
            SampleFormat::I24Packed => "i24",
            SampleFormat::I16 => "i16",
            SampleFormat::I32 => "i32",
        }
    }
    fn read(self, b: &[u8]) -> f32 {
        match self {
            SampleFormat::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            SampleFormat::I24In32 | SampleFormat::I32 => {
                i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.
            }
            SampleFormat::I24Packed => {
                let v = (b[2] as i8 as i32) << 16 | (b[1] as i32) << 8 | b[0] as i32;
                v as f32 / 8_388_608.
            }
            SampleFormat::I16 => i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.,
        }
    }
    fn write(self, value: f32, b: &mut [u8]) {
        let value = value.clamp(-1., 1.);
        match self {
            SampleFormat::F32 => b[..4].copy_from_slice(&value.to_le_bytes()),
            SampleFormat::I24In32 => {
                let v = ((value * 8_388_607.).round() as i32) << 8;
                b[..4].copy_from_slice(&v.to_le_bytes());
            }
            SampleFormat::I32 => {
                let v = (value as f64 * 2_147_483_647.).round() as i32;
                b[..4].copy_from_slice(&v.to_le_bytes());
            }
            SampleFormat::I24Packed => {
                let v = (value * 8_388_607.).round() as i32;
                b[..3].copy_from_slice(&v.to_le_bytes()[..3]);
            }
            SampleFormat::I16 => {
                let v = (value * 32767.).round() as i16;
                b[..2].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
}

/// デバイスのバイト列 (チャネルを交互に並べたもの) を、全チャネルの平均のモノラルにする。戻り値は書いたフレーム数。
pub fn decode_mono(format: SampleFormat, channels: usize, bytes: &[u8], out: &mut [f32]) -> usize {
    let size = format.bytes();
    let mut frames = 0;
    for (dst, frame) in out.iter_mut().zip(bytes.chunks_exact(size * channels)) {
        let sum: f32 = frame.chunks_exact(size).map(|s| format.read(s)).sum();
        *dst = sum / channels as f32;
        frames += 1;
    }
    frames
}

/// モノラルを、デバイスのバイト列の全チャネルに書く。
pub fn encode_mono(format: SampleFormat, channels: usize, mono: &[f32], bytes: &mut [u8]) {
    let size = format.bytes();
    for (&value, frame) in mono.iter().zip(bytes.chunks_exact_mut(size * channels)) {
        let (first, rest) = frame.split_at_mut(size);
        format.write(value, first);
        for other in rest.chunks_exact_mut(size) {
            other.copy_from_slice(first);
        }
    }
}

/// 試す形式 1 つ。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub sample_rate: u32,
    pub channels: u16,
    pub format: SampleFormat,
    /// true: `WAVEFORMATEXTENSIBLE`。false: 古い形の `WAVEFORMATEX` (16 bit の 2 チャネル以下でだけ使う)。
    pub extensible: bool,
}

/// 変換エンジンと相性のよい順のレート。48 kHz と 44.1 kHz はモデルのレートと整数比かそれに近く、それ以外は高いものから。
const PREFERRED_RATES: [u32; 9] = [
    48_000, 44_100, 96_000, 88_200, 192_000, 176_400, 32_000, 24_000, 16_000,
];

/// コア API が扱えるレートか (範囲内で、10 ms がサンプルの整数個になる)。
pub fn usable_rate(rate: u32) -> bool {
    (8000..=192_000).contains(&rate) && rate.is_multiple_of(100)
}

/// 試す形式の一覧 (先頭ほど優先)。レート → チャネル数 → サンプル形式の順に決める。
/// `device_rate` / `device_channels` はデバイスの現在の設定 (共有モードの混合形式)。チャネル数はまずデバイスの設定に合わせ、
/// 受け付けなければ 2 と 1 を試す。
pub fn candidates(device_rate: u32, device_channels: u16, input: bool) -> Vec<Candidate> {
    let mut rates: Vec<u32> = PREFERRED_RATES.to_vec();
    if usable_rate(device_rate) && !rates.contains(&device_rate) {
        rates.push(device_rate);
    }
    let mut channel_counts = vec![device_channels.max(1)];
    for extra in if input { [1, 2] } else { [2, 1] } {
        if !channel_counts.contains(&extra) {
            channel_counts.push(extra);
        }
    }
    let formats = [
        SampleFormat::F32,
        SampleFormat::I24In32,
        SampleFormat::I24Packed,
        SampleFormat::I16,
        SampleFormat::I32,
    ];
    let mut list = Vec::new();
    for &sample_rate in &rates {
        for &channels in &channel_counts {
            for &format in &formats {
                list.push(Candidate {
                    sample_rate,
                    channels,
                    format,
                    extensible: true,
                });
            }
            if channels <= 2 {
                list.push(Candidate {
                    sample_rate,
                    channels,
                    format: SampleFormat::I16,
                    extensible: false,
                });
            }
        }
    }
    list
}

/// チャネル数に対する既定のスピーカー配置 (`dwChannelMask`)。
pub fn default_channel_mask(channels: u16) -> u32 {
    match channels {
        1 => 0x4,   // FRONT_CENTER
        2 => 0x3,   // FRONT_LEFT | FRONT_RIGHT
        4 => 0x33,  // quad
        6 => 0x3F,  // 5.1
        8 => 0x63F, // 7.1
        n if n < 32 => (1u32 << n) - 1,
        _ => 0,
    }
}

/// フレーム数ちょうどの周期 (100 ns 単位)。バッファ長がデバイスの整列に合わなかったときに、整列後のフレーム数から求め直す。
pub fn aligned_period_hns(frames: u32, sample_rate: u32) -> i64 {
    (10_000_000f64 * frames as f64 / sample_rate as f64 + 0.5) as i64
}

fn hns_to_ms(hns: i64) -> f64 {
    hns as f64 / 10_000.
}

/// 入力のコールバック: デバイスから届いた 1 周期分 (モノラル)。
pub type InputCallback = Box<dyn FnMut(&[f32]) + Send + 'static>;
/// 出力のコールバック: 1 周期分 (モノラル) を必ず埋める。
pub type OutputCallback = Box<dyn FnMut(&mut [f32]) + Send + 'static>;

/// ストリームからの通知。
pub struct Events {
    /// 動作中にストリームが止まった (デバイスが抜かれた等)。このあとコールバックは呼ばれない。
    pub error: Box<dyn FnMut(String) + Send + 'static>,
    /// 入力の取りこぼし (デバイスが知らせた不連続)。
    pub glitch: Box<dyn FnMut() + Send + 'static>,
}

#[cfg(windows)]
pub use imp::{Stream, open_input, open_output};

#[cfg(windows)]
mod imp {
    use super::*;
    use std::{
        sync::mpsc,
        thread::JoinHandle,
        time::{Duration, Instant},
    };
    use windows::{
        Win32::{
            Foundation::{
                CloseHandle, HANDLE, RPC_E_CHANGED_MODE, S_OK, WAIT_OBJECT_0, WAIT_TIMEOUT,
            },
            Media::{
                Audio::{
                    AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY, AUDCLNT_BUFFERFLAGS_SILENT,
                    AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED, AUDCLNT_E_DEVICE_IN_USE,
                    AUDCLNT_E_DEVICE_INVALIDATED, AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED,
                    AUDCLNT_E_UNSUPPORTED_FORMAT, AUDCLNT_SHAREMODE_EXCLUSIVE,
                    AUDCLNT_STREAMFLAGS_EVENTCALLBACK, IAudioCaptureClient, IAudioClient,
                    IAudioRenderClient, IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator,
                    WAVEFORMATEX, WAVEFORMATEXTENSIBLE, WAVEFORMATEXTENSIBLE_0,
                },
                KernelStreaming::{KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_EXTENSIBLE},
                Multimedia::KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
            },
            System::{
                Com::{
                    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
                    CoTaskMemFree, CoUninitialize,
                },
                Threading::{
                    AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW, CreateEventW,
                    SetEvent, WaitForMultipleObjects,
                },
            },
        },
        core::{HRESULT, HSTRING, PCWSTR, w},
    };

    const WAVE_FORMAT_PCM: u16 = 1;
    /// デバイスを開くのを待つ上限。
    const OPEN_TIMEOUT: Duration = Duration::from_secs(10);
    /// デバイスからの合図がこの時間来なければ、止まったとみなす。
    const STALL_TIMEOUT_MS: u32 = 2000;
    /// 停止のとき、スレッドの終了を待つ上限。
    const JOIN_TIMEOUT: Duration = Duration::from_secs(3);

    /// イベントのハンドル。作った側と音声スレッドの両方から使う (イベントの操作はどのスレッドからでもよい)。
    #[derive(Clone, Copy)]
    struct EventHandle(HANDLE);
    unsafe impl Send for EventHandle {}

    /// 開いている排他モードのストリーム。drop で止めて、デバイスを放す。
    pub struct Stream {
        stop: EventHandle,
        thread: Option<JoinHandle<()>>,
        info: ExclusiveInfo,
    }

    impl Stream {
        pub fn info(&self) -> &ExclusiveInfo {
            &self.info
        }
    }

    impl Drop for Stream {
        fn drop(&mut self) {
            unsafe {
                let _ = SetEvent(self.stop.0);
            }
            let Some(thread) = self.thread.take() else {
                return;
            };
            let deadline = Instant::now() + JOIN_TIMEOUT;
            while !thread.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            if thread.is_finished() {
                let _ = thread.join();
                unsafe {
                    let _ = CloseHandle(self.stop.0);
                }
            }
            // 終わらなかったスレッドは待たない (呼び出し側を固めない)。スレッドがまだ使うので、イベントは閉じずに残す。
        }
    }

    enum Callback {
        Input(InputCallback),
        Output(OutputCallback),
    }

    /// 入力デバイス (エンドポイント ID) を排他モードで開いて、取り込みを始める。
    pub fn open_input(
        endpoint_id: &str,
        callback: InputCallback,
        events: Events,
    ) -> Result<Stream, OpenError> {
        open(endpoint_id, Callback::Input(callback), events)
    }

    /// 出力デバイス (エンドポイント ID) を排他モードで開いて、再生を始める。
    pub fn open_output(
        endpoint_id: &str,
        callback: OutputCallback,
        events: Events,
    ) -> Result<Stream, OpenError> {
        open(endpoint_id, Callback::Output(callback), events)
    }

    fn other(message: impl Into<String>) -> OpenError {
        OpenError {
            kind: OpenErrorKind::Other,
            message: message.into(),
        }
    }

    fn open(endpoint_id: &str, callback: Callback, events: Events) -> Result<Stream, OpenError> {
        let stop = unsafe { CreateEventW(None, true, false, PCWSTR::null()) }
            .map(EventHandle)
            .map_err(|e| other(format!("CreateEvent: {e}")))?;
        let (tx, rx) = mpsc::channel::<Result<ExclusiveInfo, OpenError>>();
        let id = endpoint_id.to_string();
        let name = match callback {
            Callback::Input(_) => "wasapi-exclusive-in",
            Callback::Output(_) => "wasapi-exclusive-out",
        };
        let thread = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || audio_thread(id, callback, events, stop, tx))
            .map_err(|e| {
                unsafe {
                    let _ = CloseHandle(stop.0);
                }
                other(format!("cannot start the audio thread: {e}"))
            })?;
        match rx.recv_timeout(OPEN_TIMEOUT) {
            Ok(Ok(info)) => Ok(Stream {
                stop,
                thread: Some(thread),
                info,
            }),
            Ok(Err(error)) => {
                let _ = thread.join();
                unsafe {
                    let _ = CloseHandle(stop.0);
                }
                Err(error)
            }
            // 開くのが終わらない: 停止を知らせて、スレッドは待たずに手放す (イベントはスレッドが使うので閉じない)
            Err(_) => {
                unsafe {
                    let _ = SetEvent(stop.0);
                }
                Err(other("the device did not respond while opening"))
            }
        }
    }

    /// 排他モードの失敗を種別に分ける。
    fn classify(context: &str, code: HRESULT) -> OpenError {
        let (kind, reason) = if code == AUDCLNT_E_DEVICE_IN_USE {
            (
                OpenErrorKind::InUse,
                "the device is in use by another application",
            )
        } else if code == AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED {
            (
                OpenErrorKind::NotAllowed,
                "the device does not allow applications to take exclusive control of it",
            )
        } else if code == AUDCLNT_E_UNSUPPORTED_FORMAT {
            (
                OpenErrorKind::UnsupportedFormat,
                "the device accepts none of the usable formats",
            )
        } else if code == AUDCLNT_E_DEVICE_INVALIDATED {
            (
                OpenErrorKind::NotFound,
                "the device was removed or disabled",
            )
        } else {
            (OpenErrorKind::Other, "the device could not be opened")
        };
        OpenError {
            kind,
            message: format!("{reason} ({context}: 0x{:08X})", code.0 as u32),
        }
    }

    /// `WAVEFORMATEXTENSIBLE` を組み立てる (`extensible` が false の候補は、先頭の `WAVEFORMATEX` の部分だけが使われる)。
    fn wave_format(c: &Candidate, channel_mask: u32) -> WAVEFORMATEXTENSIBLE {
        let bytes = c.format.bytes() as u16;
        let block = bytes * c.channels;
        WAVEFORMATEXTENSIBLE {
            Format: WAVEFORMATEX {
                wFormatTag: if c.extensible {
                    WAVE_FORMAT_EXTENSIBLE as u16
                } else {
                    WAVE_FORMAT_PCM
                },
                nChannels: c.channels,
                nSamplesPerSec: c.sample_rate,
                nAvgBytesPerSec: c.sample_rate * block as u32,
                nBlockAlign: block,
                wBitsPerSample: bytes * 8,
                cbSize: if c.extensible { 22 } else { 0 },
            },
            Samples: WAVEFORMATEXTENSIBLE_0 {
                wValidBitsPerSample: c.format.valid_bits(),
            },
            dwChannelMask: channel_mask,
            SubFormat: if c.format == SampleFormat::F32 {
                KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
            } else {
                KSDATAFORMAT_SUBTYPE_PCM
            },
        }
    }

    struct Opened {
        client: IAudioClient,
        candidate: Candidate,
        buffer_frames: u32,
        info: ExclusiveInfo,
    }

    /// デバイスの現在の設定 (混合形式) のレート、チャネル数、スピーカー配置。
    unsafe fn device_setting(client: &IAudioClient) -> (u32, u16, Option<u32>) {
        unsafe {
            let Ok(mix) = client.GetMixFormat() else {
                return (48_000, 2, None);
            };
            if mix.is_null() {
                return (48_000, 2, None);
            }
            let format = mix.read_unaligned();
            let mask = (format.wFormatTag == WAVE_FORMAT_EXTENSIBLE as u16 && format.cbSize >= 22)
                .then(|| {
                    (mix as *const WAVEFORMATEXTENSIBLE)
                        .read_unaligned()
                        .dwChannelMask
                });
            CoTaskMemFree(Some(mix as *const _));
            (format.nSamplesPerSec, format.nChannels, mask)
        }
    }

    /// 1 つの形式と周期で初期化する。バッファ長がデバイスの整列に合わないと言われたら、整列後のフレーム数から周期を求め直して
    /// 新しいクライアントでやり直す。戻り値は (クライアント, 実際の周期)。
    unsafe fn initialize(
        device: &IMMDevice,
        format: &WAVEFORMATEXTENSIBLE,
        period: i64,
    ) -> Result<(IAudioClient, i64), HRESULT> {
        unsafe {
            let pformat = format as *const WAVEFORMATEXTENSIBLE as *const WAVEFORMATEX;
            let rate = format.Format.nSamplesPerSec;
            let mut period = period;
            for _ in 0..2 {
                let client: IAudioClient =
                    device.Activate(CLSCTX_ALL, None).map_err(|e| e.code())?;
                match client.Initialize(
                    AUDCLNT_SHAREMODE_EXCLUSIVE,
                    AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                    period,
                    period,
                    pformat,
                    None,
                ) {
                    Ok(()) => return Ok((client, period)),
                    Err(e) if e.code() == AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED => {
                        let frames = client.GetBufferSize().map_err(|e| e.code())?;
                        period = aligned_period_hns(frames, rate);
                    }
                    Err(e) => return Err(e.code()),
                }
            }
            Err(AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED)
        }
    }

    /// 形式を探して、排他モードで初期化する。
    unsafe fn negotiate(device: &IMMDevice, input: bool) -> Result<Opened, OpenError> {
        unsafe {
            let probe: IAudioClient = device
                .Activate(CLSCTX_ALL, None)
                .map_err(|e| classify("Activate", e.code()))?;
            let (device_rate, device_channels, device_mask) = device_setting(&probe);
            let (mut default_period, mut min_period) = (0i64, 0i64);
            probe
                .GetDevicePeriod(Some(&mut default_period), Some(&mut min_period))
                .map_err(|e| classify("GetDevicePeriod", e.code()))?;
            // 形式が合わない以外の理由で断られたときの理由 (使用中、排他の禁止)。どの形式も通らなかったときに使う。
            let mut refusal: Option<HRESULT> = None;
            let mut last: Option<HRESULT> = None;
            for candidate in candidates(device_rate, device_channels, input) {
                let mask = match device_mask {
                    Some(mask) if candidate.channels == device_channels => mask,
                    _ => default_channel_mask(candidate.channels),
                };
                let format = wave_format(&candidate, mask);
                let supported = probe.IsFormatSupported(
                    AUDCLNT_SHAREMODE_EXCLUSIVE,
                    &format as *const WAVEFORMATEXTENSIBLE as *const WAVEFORMATEX,
                    None,
                );
                if supported != S_OK {
                    if supported == AUDCLNT_E_DEVICE_IN_USE
                        || supported == AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED
                    {
                        refusal = Some(supported);
                    }
                    continue;
                }
                // 最小周期で開けないデバイスは既定の周期で開く
                let mut periods = vec![min_period];
                if default_period != min_period {
                    periods.push(default_period);
                }
                for period in periods {
                    match initialize(device, &format, period) {
                        Ok((client, period)) => {
                            let buffer_frames = client
                                .GetBufferSize()
                                .map_err(|e| classify("GetBufferSize", e.code()))?;
                            let latency = client.GetStreamLatency().unwrap_or(0);
                            let info = ExclusiveInfo {
                                sample_rate: candidate.sample_rate,
                                channels: candidate.channels,
                                format: candidate.format.label(),
                                period_ms: hns_to_ms(period),
                                buffer_frames,
                                min_period_ms: hns_to_ms(min_period),
                                default_period_ms: hns_to_ms(default_period),
                                stream_latency_ms: hns_to_ms(latency),
                            };
                            return Ok(Opened {
                                client,
                                candidate,
                                buffer_frames,
                                info,
                            });
                        }
                        Err(code)
                            if code == AUDCLNT_E_DEVICE_IN_USE
                                || code == AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED
                                || code == AUDCLNT_E_DEVICE_INVALIDATED =>
                        {
                            return Err(classify("Initialize", code));
                        }
                        Err(code) => {
                            last = Some(code);
                            // 形式そのものを断られたら、周期を変えても同じ
                            if code == AUDCLNT_E_UNSUPPORTED_FORMAT {
                                break;
                            }
                        }
                    }
                }
            }
            Err(match (refusal, last) {
                (Some(code), _) => classify("IsFormatSupported", code),
                (None, Some(code)) => classify("Initialize", code),
                (None, None) => classify("IsFormatSupported", AUDCLNT_E_UNSUPPORTED_FORMAT),
            })
        }
    }

    /// このスレッドの COM の初期化 (終わるときに元へ戻す)。
    struct ComGuard(bool);
    impl ComGuard {
        fn new() -> Result<ComGuard, OpenError> {
            let result = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            if result.is_ok() {
                Ok(ComGuard(true))
            } else if result == RPC_E_CHANGED_MODE {
                Ok(ComGuard(false))
            } else {
                Err(other(format!("CoInitializeEx: 0x{:08X}", result.0 as u32)))
            }
        }
    }
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    /// MMCSS への登録 (終わるときに外す)。登録できなくても続ける。
    struct MmcssGuard(Option<HANDLE>);
    impl MmcssGuard {
        fn new() -> MmcssGuard {
            let mut index = 0u32;
            MmcssGuard(unsafe { AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut index) }.ok())
        }
    }
    impl Drop for MmcssGuard {
        fn drop(&mut self) {
            if let Some(handle) = self.0.take() {
                unsafe {
                    let _ = AvRevertMmThreadCharacteristics(handle);
                }
            }
        }
    }

    struct OwnedEvent(HANDLE);
    impl Drop for OwnedEvent {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    enum Service {
        Capture(IAudioCaptureClient, InputCallback),
        Render(IAudioRenderClient, OutputCallback),
    }

    fn audio_thread(
        endpoint_id: String,
        callback: Callback,
        mut events: Events,
        stop: EventHandle,
        tx: mpsc::Sender<Result<ExclusiveInfo, OpenError>>,
    ) {
        // 宣言の逆順に片付く: 音声のオブジェクト → MMCSS → COM
        let _com = match ComGuard::new() {
            Ok(guard) => guard,
            Err(error) => {
                let _ = tx.send(Err(error));
                return;
            }
        };
        let _mmcss = MmcssGuard::new();
        let input = matches!(callback, Callback::Input(_));
        let setup = unsafe {
            (|| {
                let enumerator: IMMDeviceEnumerator =
                    CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                        .map_err(|e| classify("MMDeviceEnumerator", e.code()))?;
                let device = enumerator
                    .GetDevice(&HSTRING::from(endpoint_id.as_str()))
                    .map_err(|e| OpenError {
                        kind: OpenErrorKind::NotFound,
                        message: format!(
                            "the device was not found (GetDevice: 0x{:08X})",
                            e.code().0 as u32
                        ),
                    })?;
                let opened = negotiate(&device, input)?;
                let event = CreateEventW(None, false, false, PCWSTR::null())
                    .map(OwnedEvent)
                    .map_err(|e| other(format!("CreateEvent: {e}")))?;
                opened
                    .client
                    .SetEventHandle(event.0)
                    .map_err(|e| classify("SetEventHandle", e.code()))?;
                let service = match callback {
                    Callback::Input(f) => Service::Capture(
                        opened
                            .client
                            .GetService()
                            .map_err(|e| classify("GetService", e.code()))?,
                        f,
                    ),
                    Callback::Output(f) => {
                        let render: IAudioRenderClient = opened
                            .client
                            .GetService()
                            .map_err(|e| classify("GetService", e.code()))?;
                        // 最初の周期は無音で埋めてから始める
                        render
                            .GetBuffer(opened.buffer_frames)
                            .map_err(|e| classify("GetBuffer", e.code()))?;
                        render
                            .ReleaseBuffer(
                                opened.buffer_frames,
                                AUDCLNT_BUFFERFLAGS_SILENT.0 as u32,
                            )
                            .map_err(|e| classify("ReleaseBuffer", e.code()))?;
                        Service::Render(render, f)
                    }
                };
                opened
                    .client
                    .Start()
                    .map_err(|e| classify("Start", e.code()))?;
                Ok::<_, OpenError>((opened, event, service))
            })()
        };
        let (opened, event, mut service) = match setup {
            Ok(parts) => parts,
            Err(error) => {
                let _ = tx.send(Err(error));
                return;
            }
        };
        let _ = tx.send(Ok(opened.info.clone()));
        drop(tx);

        let format = opened.candidate.format;
        let channels = opened.candidate.channels as usize;
        let block = format.bytes() * channels;
        let mut scratch = vec![0f32; opened.buffer_frames.max(1) as usize];
        let handles = [stop.0, event.0];
        let failure: Option<String> = loop {
            let wait = unsafe { WaitForMultipleObjects(&handles, false, STALL_TIMEOUT_MS) };
            if wait == WAIT_OBJECT_0 {
                break None;
            }
            if wait == WAIT_TIMEOUT {
                break Some("the device stopped delivering audio".into());
            }
            if wait.0 != WAIT_OBJECT_0.0 + 1 {
                break Some(format!("waiting for the device failed ({})", wait.0));
            }
            let step = unsafe {
                match &mut service {
                    Service::Capture(capture, f) => capture_packets(
                        capture,
                        f,
                        &mut events,
                        format,
                        channels,
                        block,
                        &mut scratch,
                    ),
                    Service::Render(render, f) => {
                        render_period(render, f, format, channels, block, &mut scratch)
                    }
                }
            };
            if let Err(code) = step {
                break Some(if code == AUDCLNT_E_DEVICE_INVALIDATED {
                    "the device was removed or disabled".to_string()
                } else {
                    format!("the stream stopped (0x{:08X})", code.0 as u32)
                });
            }
        };
        unsafe {
            let _ = opened.client.Stop();
        }
        if let Some(message) = failure {
            (events.error)(message);
        }
    }

    /// たまっている入力をすべて渡す。
    unsafe fn capture_packets(
        capture: &IAudioCaptureClient,
        callback: &mut InputCallback,
        events: &mut Events,
        format: SampleFormat,
        channels: usize,
        block: usize,
        scratch: &mut [f32],
    ) -> Result<(), HRESULT> {
        unsafe {
            loop {
                if capture.GetNextPacketSize().map_err(|e| e.code())? == 0 {
                    return Ok(());
                }
                let mut data: *mut u8 = std::ptr::null_mut();
                let (mut frames, mut flags) = (0u32, 0u32);
                capture
                    .GetBuffer(&mut data, &mut frames, &mut flags, None, None)
                    .map_err(|e| e.code())?;
                if flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY.0 as u32 != 0 {
                    (events.glitch)();
                }
                let silent = flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 || data.is_null();
                let bytes: &[u8] = if silent {
                    &[]
                } else {
                    std::slice::from_raw_parts(data, frames as usize * block)
                };
                let mut done = 0usize;
                while done < frames as usize {
                    let n = (frames as usize - done).min(scratch.len());
                    if silent {
                        scratch[..n].fill(0.);
                    } else {
                        decode_mono(
                            format,
                            channels,
                            &bytes[done * block..(done + n) * block],
                            &mut scratch[..n],
                        );
                    }
                    callback(&scratch[..n]);
                    done += n;
                }
                capture.ReleaseBuffer(frames).map_err(|e| e.code())?;
            }
        }
    }

    /// 出力の 1 周期分 (バッファ全体) を埋める。
    unsafe fn render_period(
        render: &IAudioRenderClient,
        callback: &mut OutputCallback,
        format: SampleFormat,
        channels: usize,
        block: usize,
        scratch: &mut [f32],
    ) -> Result<(), HRESULT> {
        unsafe {
            let frames = scratch.len();
            let data = render.GetBuffer(frames as u32).map_err(|e| e.code())?;
            callback(scratch);
            let bytes = std::slice::from_raw_parts_mut(data, frames * block);
            encode_mono(format, channels, scratch, bytes);
            render.ReleaseBuffer(frames as u32, 0).map_err(|e| e.code())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidates_prefer_engine_friendly_rates_and_device_channels() {
        let list = candidates(44_100, 2, false);
        assert_eq!(
            list[0],
            Candidate {
                sample_rate: 48_000,
                channels: 2,
                format: SampleFormat::F32,
                extensible: true
            }
        );
        // 同じレートの中では、デバイスのチャネル数の形式をすべて試してから別のチャネル数へ
        let first_other = list.iter().position(|c| c.channels != 2).unwrap();
        assert!(
            list[..first_other]
                .iter()
                .all(|c| c.sample_rate == 48_000 && c.channels == 2)
        );
        assert!(list[..first_other].iter().any(|c| !c.extensible));
        // デバイスの設定のレートが一覧に無ければ最後に足す (扱えないレートは足さない)
        assert!(
            candidates(64_000, 2, false)
                .iter()
                .any(|c| c.sample_rate == 64_000)
        );
        assert!(
            !candidates(11_025, 2, false)
                .iter()
                .any(|c| c.sample_rate == 11_025)
        );
        // 入力はモノラルを先に試す
        let input = candidates(48_000, 4, true);
        let order: Vec<u16> = input
            .iter()
            .map(|c| c.channels)
            .fold(Vec::new(), |mut v, c| {
                if v.last() != Some(&c) {
                    v.push(c);
                }
                v
            });
        assert_eq!(&order[..3], &[4, 1, 2]);
        assert!(input.iter().all(|c| usable_rate(c.sample_rate)));
    }

    #[test]
    fn samples_round_trip_in_every_format() {
        let mono = [0.0f32, 0.5, -0.5, 1.0, -1.0, 0.123];
        for format in [
            SampleFormat::F32,
            SampleFormat::I24In32,
            SampleFormat::I24Packed,
            SampleFormat::I16,
            SampleFormat::I32,
        ] {
            for channels in [1usize, 2, 6] {
                let mut bytes = vec![0u8; mono.len() * channels * format.bytes()];
                encode_mono(format, channels, &mono, &mut bytes);
                let mut back = [0f32; 6];
                assert_eq!(decode_mono(format, channels, &bytes, &mut back), mono.len());
                for (a, b) in mono.iter().zip(&back) {
                    assert!((a - b).abs() < 1e-4, "{format:?} {channels} ch: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn known_byte_patterns() {
        // 24 bit: 3 バイト詰めと、32 bit の入れ物の上位詰め
        let mut b = [0u8; 3];
        encode_mono(SampleFormat::I24Packed, 1, &[-1.0], &mut b);
        assert_eq!(b, [0x01, 0x00, 0x80]);
        let mut b = [0u8; 4];
        encode_mono(SampleFormat::I24In32, 1, &[1.0], &mut b);
        assert_eq!(b, [0x00, 0xFF, 0xFF, 0x7F]);
        // 範囲外は切り詰める
        let mut b = [0u8; 2];
        encode_mono(SampleFormat::I16, 1, &[2.0], &mut b);
        assert_eq!(i16::from_le_bytes(b), 32767);
        // 入力は全チャネルの平均
        let stereo: Vec<u8> = [16384i16, -16384, 32767, 32767]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut out = [9f32; 2];
        decode_mono(SampleFormat::I16, 2, &stereo, &mut out);
        assert_eq!(out[0], 0.0);
        assert!((out[1] - 32767. / 32768.).abs() < 1e-6);
    }

    #[test]
    fn period_is_recomputed_from_aligned_frames() {
        assert_eq!(aligned_period_hns(480, 48_000), 100_000);
        assert_eq!(aligned_period_hns(128, 44_100), 29_025);
        assert_eq!(default_channel_mask(2), 0x3);
        assert_eq!(default_channel_mask(3), 0x7);
    }
}
