//! OS ごとに違う部分 (データの置き場、スレッド / プロセスの優先度、CPU 固定) をここに集める。
//! ほかのモジュールは `cfg` を直接書かず、ここの関数を呼ぶ (音声デバイスの差は device.rs の中)。
use std::path::PathBuf;

/// "linux" / "windows" / "macos"。
pub fn os_name() -> &'static str {
    std::env::consts::OS
}

/// CPU の型番と論理コア数 (ログと不具合報告用。分からなければ型番は "unknown")。
pub fn cpu_summary() -> String {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").ok();
    // Linux: /proc/cpuinfo の数 (このプロセスの CPU 固定に左右されない)。ほか: OS が返す並列数
    let cores = cpuinfo
        .as_ref()
        .map(|t| t.lines().filter(|l| l.starts_with("processor")).count())
        .filter(|n| *n > 0)
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(0);
    let model = cpuinfo
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split_once(':'))
                .map(|x| x.1.trim().to_string())
        })
        .or_else(|| std::env::var("PROCESSOR_IDENTIFIER").ok())
        .or_else(|| {
            if cfg!(target_os = "macos") {
                std::process::Command::new("sysctl")
                    .args(["-n", "machdep.cpu.brand_string"])
                    .output()
                    .ok()
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .filter(|s| !s.is_empty())
            } else {
                None
            }
        })
        .unwrap_or_else(|| "unknown".into());
    format!("{model} ({cores} logical cores)")
}

/// GPU の名前 (取得できる範囲: Linux の NVIDIA ドライバが出す情報だけ。ほかは None)。
pub fn gpu_summary() -> Option<String> {
    let mut names = Vec::new();
    for e in std::fs::read_dir("/proc/driver/nvidia/gpus")
        .ok()?
        .flatten()
    {
        if let Ok(t) = std::fs::read_to_string(e.path().join("information"))
            && let Some(m) = t.lines().find(|l| l.starts_with("Model:"))
        {
            names.push(m.trim_start_matches("Model:").trim().to_string());
        }
    }
    (!names.is_empty()).then(|| names.join(", "))
}

/// データディレクトリの既定の場所 (アプリ名のディレクトリまで)。
/// Linux: `$XDG_DATA_HOME/vcclient` (無ければ `~/.local/share/vcclient`)、Windows: `%APPDATA%\vcclient`、
/// macOS: `~/Library/Application Support/vcclient`。
pub fn default_data_dir() -> Option<PathBuf> {
    let var = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let base = if cfg!(windows) {
        var("APPDATA")
    } else if cfg!(target_os = "macos") {
        var("HOME").map(|h| h.join("Library/Application Support"))
    } else {
        var("XDG_DATA_HOME").or_else(|| var("HOME").map(|h| h.join(".local/share")))
    };
    base.map(|b| b.join("vcclient"))
}

/// この計算機で勧めるバックエンド (使えるものの中から)。Windows: directml、macOS: metal、Linux: tensorrt、次に rocm。
/// 無ければ cpu。
pub fn recommended_backend(available: &[String]) -> &'static str {
    let preferred: &[&'static str] = if cfg!(windows) {
        &["directml"]
    } else if cfg!(target_os = "macos") {
        &["metal"]
    } else {
        &["tensorrt", "rocm"]
    };
    preferred
        .iter()
        .find(|p| available.iter().any(|b| b == *p))
        .copied()
        .unwrap_or("cpu")
}

/// 変換スレッドの優先度の指定。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThreadPriority {
    /// 何もしない。
    #[default]
    Normal,
    /// 音声処理向けに上げる。Windows: MMCSS の "Pro Audio" に登録、macOS: QoS を USER_INTERACTIVE に。
    /// Linux: 何もしない (実時間スケジューリングは権限が要るので扱わない)。
    Audio,
}

impl ThreadPriority {
    pub fn from_name(name: &str) -> Option<ThreadPriority> {
        match name {
            "normal" => Some(ThreadPriority::Normal),
            "audio" => Some(ThreadPriority::Audio),
            _ => None,
        }
    }
}

/// 呼び出したスレッドの優先度を上げる。戻り値は、実際に行ったことの説明 (`GET /info` に出す)。
pub fn promote_current_thread(priority: ThreadPriority) -> String {
    if priority == ThreadPriority::Normal {
        return "normal".into();
    }
    imp::promote_current_thread()
}

/// プロセスの優先度の指定 (`--process-priority`)。意味を持つのは Windows だけ。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProcessPriority {
    /// Windows で、CPU バックエンドで変換している間だけ HIGH_PRIORITY_CLASS にする。それ以外は NORMAL。
    #[default]
    Auto,
    /// 触らない。
    Normal,
    /// 起動時から HIGH_PRIORITY_CLASS (Windows)。
    High,
}

impl ProcessPriority {
    pub fn from_name(name: &str) -> Option<ProcessPriority> {
        match name {
            "auto" => Some(ProcessPriority::Auto),
            "normal" => Some(ProcessPriority::Normal),
            "high" => Some(ProcessPriority::High),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            ProcessPriority::Auto => "auto",
            ProcessPriority::Normal => "normal",
            ProcessPriority::High => "high",
        }
    }
}

/// いまの状態で、プロセスを HIGH にすべきか。
/// `auto`: Windows で、変換が動いていて、エンジンが CPU バックエンドで、素通しでないときだけ true。
/// (CPU バックエンドはエンジンのワーカースレッドが通常の優先度で動くので、ほかのプロセスに割り込まれると 1 ブロックの
/// 処理時間が大きく伸びることがある。GPU バックエンドと素通しはほとんど CPU を使わないので上げない。)
pub fn wants_high_priority(
    mode: ProcessPriority,
    windows: bool,
    running: bool,
    backend: &str,
    passthrough: bool,
) -> bool {
    match mode {
        ProcessPriority::Normal => false,
        ProcessPriority::High => windows,
        ProcessPriority::Auto => windows && running && backend == "cpu" && !passthrough,
    }
}

/// プロセスの優先度クラスを HIGH / NORMAL にする (Windows)。ほかの OS では何もしないで Ok。
pub fn set_process_priority(high: bool) -> Result<(), String> {
    imp::set_process_priority(high)
}

/// 実際の優先度クラス (Windows は GetPriorityClass の値: "high" / "normal" / "other(0x..)"。ほかの OS は常に "normal")。
pub fn process_priority() -> String {
    imp::process_priority()
}

/// システムのアイドルスリープの抑止。持っている間だけ有効で、手放す (drop) か、プロセスが終わる (異常終了を含む) と解除される。
/// 画面の消灯は抑止しない。ふたを閉じる・電源ボタン・電池切れなどによるスリープは抑止できない。
/// - macOS: IOKit の電源アサーション `PreventUserIdleSystemSleep` (プロセスに紐づく)。
/// - Windows: `PowerCreateRequest` + `PowerSetRequest(PowerRequestSystemRequired)` (ハンドルに紐づく。スレッドに紐づく
///   `SetThreadExecutionState` と違い、どのスレッドから解除してもよい)。
/// - Linux: logind の抑止ロック (what = `idle`、mode = `block`) を、`systemd-inhibit` を子プロセスにして保持する。
///   子は標準入力 (こちらが持つパイプ) が閉じると終わるので、こちらが異常終了しても残らない。
///   `idle` は「アイドルによる自動スリープ」だけを止める。`sleep` (利用者が明示したスリープやふたを閉じたときも止める) は
///   取らない: 目的に合わないうえ、ログインセッションの外 (SSH やサービス) からは polkit に拒否される。
///   D-Bus を直接話す crate (zbus など) は依存が大きいので使っていない。
pub struct SleepInhibitor(#[allow(dead_code)] imp::SleepImpl);

impl SleepInhibitor {
    /// 失敗したら理由を返す (logind が無い環境など。呼ぶ側は警告として出して続ける)。
    pub fn acquire(reason: &str) -> Result<SleepInhibitor, String> {
        imp::SleepImpl::acquire(reason).map(SleepInhibitor)
    }

    /// 取得したあとで失敗が分かった場合の理由 (Linux: `systemd-inhibit` がすぐ終わった = logind が無い、権限が無い)。
    /// 取得は変換スレッドを待たせないよう結果を待たずに返すので、少し後でこれを呼んで確かめる。
    pub fn late_error(&mut self) -> Option<String> {
        self.0.late_error()
    }
}

/// スリープを抑止すべきか: 設定が有効で、変換が動いている間 (開始〜停止。素通し中と、WebSocket の入力待ちの間も含む)。
pub fn wants_sleep_inhibit(prevent_sleep: bool, running: bool) -> bool {
    prevent_sleep && running
}

/// `path` のあるファイルシステムの空き容量 (バイト)。分からなければ None。
pub fn free_bytes(path: &std::path::Path) -> Option<u64> {
    imp::free_bytes(path)
}

/// 呼び出したスレッドの CPU 割り当て (Linux のみ意味を持つ。ほかの OS では空)。
/// Linux では新しいスレッドが作成元の割り当てを引き継ぐので、エンジンが変換スレッドを 1 つの CPU に固定したあとで
/// 別のスレッド (エンジンのワーカー、音声デバイスのスレッド) を作る前に、起動時の割り当てへ戻すために使う。
/// Windows の新しいスレッドはプロセスの割り当てで始まり、macOS には固定が無いので、どちらも対処は要らない。
pub struct Affinity(imp::AffinityImpl);

impl Affinity {
    pub fn capture() -> Affinity {
        Affinity(imp::AffinityImpl::capture())
    }
    pub fn restore(&self) {
        self.0.restore();
    }
}

#[cfg(target_os = "linux")]
mod imp {
    pub fn free_bytes(path: &std::path::Path) -> Option<u64> {
        use std::os::unix::ffi::OsStrExt;
        let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
        // SAFETY: c は 0 終端のパス。v は全ビット 0 で始めてよい構造体で、成功時だけ読む。
        unsafe {
            let mut v: libc::statvfs = std::mem::zeroed();
            (libc::statvfs(c.as_ptr(), &mut v) == 0).then(|| v.f_bavail as u64 * v.f_frsize as u64)
        }
    }

    /// `systemd-inhibit ... cat` を子プロセスにして持つ。cat は標準入力が閉じるまで待つだけ。
    pub struct SleepImpl(std::process::Child);
    impl SleepImpl {
        pub fn acquire(reason: &str) -> Result<Self, String> {
            use std::process::{Command, Stdio};
            let mut child = Command::new("systemd-inhibit")
                .args(["--what=idle", "--mode=block", "--who=vcclient-server"])
                .arg(format!("--why={reason}"))
                .arg("cat")
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| format!("systemd-inhibit could not be started: {e}"))?;
            // 取得に失敗したとき (logind が無い、権限が無い) は子がすぐ終わる。ここでは待たない (変換スレッドを止めないため)。
            // 失敗は late_error で後から確かめる。
            let _ = &mut child;
            Ok(SleepImpl(child))
        }
        pub fn late_error(&mut self) -> Option<String> {
            match self.0.try_wait() {
                Ok(None) => None,
                _ => {
                    let mut text = String::new();
                    if let Some(mut e) = self.0.stderr.take() {
                        use std::io::Read;
                        let _ = e.read_to_string(&mut text);
                    }
                    Some(format!(
                        "systemd-inhibit failed: {}",
                        text.trim().lines().next().unwrap_or("exited")
                    ))
                }
            }
        }
    }
    impl Drop for SleepImpl {
        fn drop(&mut self) {
            drop(self.0.stdin.take()); // cat が終わり、systemd-inhibit がロックを放す
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    pub struct AffinityImpl(Option<libc::cpu_set_t>);
    impl AffinityImpl {
        pub fn capture() -> Self {
            // SAFETY: cpu_set_t は全ビット 0 が有効な値。0 は呼び出しスレッド自身。
            let set = unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                (libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0)
                    .then_some(set)
            };
            AffinityImpl(set)
        }
        pub fn restore(&self) {
            if let Some(set) = &self.0 {
                // SAFETY: 取得した集合をそのまま渡す。
                unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), set) };
            }
        }
    }
    pub fn promote_current_thread() -> String {
        "normal (thread priority 'audio' is not implemented on Linux)".into()
    }
    pub fn set_process_priority(_high: bool) -> Result<(), String> {
        Ok(())
    }
    pub fn process_priority() -> String {
        "normal".into()
    }
}

#[cfg(target_os = "macos")]
mod imp {
    pub fn free_bytes(path: &std::path::Path) -> Option<u64> {
        use std::os::unix::ffi::OsStrExt;
        let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
        // SAFETY: c は 0 終端のパス。v は全ビット 0 で始めてよい構造体で、成功時だけ読む。
        unsafe {
            let mut v: libc::statvfs = std::mem::zeroed();
            (libc::statvfs(c.as_ptr(), &mut v) == 0).then(|| v.f_bavail as u64 * v.f_frsize as u64)
        }
    }

    type CFStringRef = *const std::ffi::c_void;
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringCreateWithCString(
            alloc: *const std::ffi::c_void,
            c_str: *const std::ffi::c_char,
            encoding: u32,
        ) -> CFStringRef;
        fn CFRelease(cf: *const std::ffi::c_void);
    }
    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOPMAssertionCreateWithName(
            assertion_type: CFStringRef,
            level: u32,
            name: CFStringRef,
            id: *mut u32,
        ) -> i32;
        fn IOPMAssertionRelease(id: u32) -> i32;
    }
    const UTF8: u32 = 0x0800_0100;
    const LEVEL_ON: u32 = 255;

    pub struct SleepImpl(u32);
    impl SleepImpl {
        pub fn acquire(reason: &str) -> Result<Self, String> {
            let kind = std::ffi::CString::new("PreventUserIdleSystemSleep").unwrap();
            let name = std::ffi::CString::new(reason.replace('\0', " ")).unwrap();
            let mut id = 0u32;
            // SAFETY: どちらも 0 終端の UTF-8。作った CFString はこの中で解放する。id は有効な出力先。
            let rc = unsafe {
                let k = CFStringCreateWithCString(std::ptr::null(), kind.as_ptr(), UTF8);
                let n = CFStringCreateWithCString(std::ptr::null(), name.as_ptr(), UTF8);
                let rc = if k.is_null() || n.is_null() {
                    -1
                } else {
                    IOPMAssertionCreateWithName(k, LEVEL_ON, n, &mut id)
                };
                if !k.is_null() {
                    CFRelease(k);
                }
                if !n.is_null() {
                    CFRelease(n);
                }
                rc
            };
            if rc == 0 {
                Ok(SleepImpl(id))
            } else {
                Err(format!("IOPMAssertionCreateWithName failed: {rc}"))
            }
        }
        pub fn late_error(&mut self) -> Option<String> {
            None
        }
    }
    impl Drop for SleepImpl {
        fn drop(&mut self) {
            // SAFETY: 自分が作ったアサーションの ID。
            unsafe { IOPMAssertionRelease(self.0) };
        }
    }

    pub struct AffinityImpl;
    impl AffinityImpl {
        pub fn capture() -> Self {
            AffinityImpl
        }
        pub fn restore(&self) {}
    }
    pub fn promote_current_thread() -> String {
        // SAFETY: 呼び出しスレッド自身の QoS を変えるだけ。
        let rc = unsafe {
            libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0)
        };
        if rc == 0 {
            "audio (QoS USER_INTERACTIVE)".into()
        } else {
            format!("normal (pthread_set_qos_class_self_np failed: {rc})")
        }
    }
    pub fn set_process_priority(_high: bool) -> Result<(), String> {
        Ok(())
    }
    pub fn process_priority() -> String {
        "normal".into()
    }
}

#[cfg(windows)]
mod imp {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            directory: *const u16,
            free_to_caller: *mut u64,
            total: *mut u64,
            total_free: *mut u64,
        ) -> i32;
    }
    pub fn free_bytes(path: &std::path::Path) -> Option<u64> {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        let mut free = 0u64;
        // SAFETY: wide は 0 終端の UTF-16。free は有効な出力先で、ほかの出力は不要なので NULL。
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        (ok != 0).then_some(free)
    }

    #[repr(C)]
    struct ReasonContext {
        version: u32,
        flags: u32,
        simple_reason_string: *const u16,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn PowerCreateRequest(context: *const ReasonContext) -> *mut c_void;
        fn PowerSetRequest(request: *mut c_void, request_type: i32) -> i32;
        fn PowerClearRequest(request: *mut c_void, request_type: i32) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }
    const POWER_REQUEST_CONTEXT_SIMPLE_STRING: u32 = 1;
    const POWER_REQUEST_SYSTEM_REQUIRED: i32 = 1;
    /// モダンスタンバイの機種で、画面が消えたあともプロセスを動かし続けるための要求 (それ以外の機種では SystemRequired と同じ扱い)。
    const POWER_REQUEST_EXECUTION_REQUIRED: i32 = 3;

    pub struct SleepImpl(*mut c_void);
    // SAFETY: 電源要求のハンドルはどのスレッドから使ってもよい。
    unsafe impl Send for SleepImpl {}
    impl SleepImpl {
        pub fn acquire(reason: &str) -> Result<Self, String> {
            let text: Vec<u16> = reason.encode_utf16().chain(Some(0)).collect();
            let context = ReasonContext {
                version: 0,
                flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
                simple_reason_string: text.as_ptr(),
            };
            // SAFETY: context と文字列は呼び出しの間だけ参照される (OS が写しを持つ)。
            let handle = unsafe { PowerCreateRequest(&context) };
            if handle.is_null() || handle as isize == -1 {
                // SAFETY: 直前の呼び出しのエラーコードを読むだけ。
                return Err(format!("PowerCreateRequest failed: error {}", unsafe {
                    GetLastError()
                }));
            }
            // SAFETY: 上で得た有効なハンドル。
            unsafe {
                if PowerSetRequest(handle, POWER_REQUEST_SYSTEM_REQUIRED) == 0 {
                    let e = GetLastError();
                    CloseHandle(handle);
                    return Err(format!("PowerSetRequest failed: error {e}"));
                }
                // 対応していない版の Windows では失敗するが、SystemRequired が取れていれば足りる
                PowerSetRequest(handle, POWER_REQUEST_EXECUTION_REQUIRED);
            }
            Ok(SleepImpl(handle))
        }
        pub fn late_error(&mut self) -> Option<String> {
            None
        }
    }
    impl Drop for SleepImpl {
        fn drop(&mut self) {
            // SAFETY: 自分が作ったハンドル。閉じれば要求も消える。
            unsafe {
                PowerClearRequest(self.0, POWER_REQUEST_EXECUTION_REQUIRED);
                PowerClearRequest(self.0, POWER_REQUEST_SYSTEM_REQUIRED);
                CloseHandle(self.0);
            }
        }
    }

    use std::ffi::c_void;
    pub struct AffinityImpl;
    impl AffinityImpl {
        pub fn capture() -> Self {
            AffinityImpl
        }
        pub fn restore(&self) {}
    }
    #[link(name = "avrt")]
    unsafe extern "system" {
        fn AvSetMmThreadCharacteristicsW(
            task_name: *const u16,
            task_index: *mut u32,
        ) -> *mut c_void;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn SetPriorityClass(process: *mut c_void, priority_class: u32) -> i32;
        fn GetPriorityClass(process: *mut c_void) -> u32;
        fn GetLastError() -> u32;
    }
    const HIGH_PRIORITY_CLASS: u32 = 0x80;
    const NORMAL_PRIORITY_CLASS: u32 = 0x20;

    pub fn promote_current_thread() -> String {
        let name: Vec<u16> = "Pro Audio".encode_utf16().chain(Some(0)).collect();
        let mut index = 0u32;
        // SAFETY: name は 0 終端の UTF-16、index は有効な出力先。返ったハンドルはスレッドの終了まで保持する
        // (AvRevertMmThreadCharacteristics を呼ばない = スレッドが終わるまで登録したまま)。
        let handle = unsafe { AvSetMmThreadCharacteristicsW(name.as_ptr(), &mut index) };
        if handle.is_null() {
            // SAFETY: 直前の呼び出しのエラーコードを読むだけ。
            format!("normal (MMCSS registration failed: error {})", unsafe {
                GetLastError()
            })
        } else {
            "audio (MMCSS Pro Audio)".into()
        }
    }
    pub fn set_process_priority(high: bool) -> Result<(), String> {
        let class = if high {
            HIGH_PRIORITY_CLASS
        } else {
            NORMAL_PRIORITY_CLASS
        };
        // SAFETY: 自プロセスの擬似ハンドルに対する呼び出し。
        if unsafe { SetPriorityClass(GetCurrentProcess(), class) } != 0 {
            Ok(())
        } else {
            // SAFETY: 直前の呼び出しのエラーコードを読むだけ。
            Err(format!("SetPriorityClass failed: error {}", unsafe {
                GetLastError()
            }))
        }
    }
    pub fn process_priority() -> String {
        // SAFETY: 同上。
        match unsafe { GetPriorityClass(GetCurrentProcess()) } {
            HIGH_PRIORITY_CLASS => "high".into(),
            NORMAL_PRIORITY_CLASS => "normal".into(),
            other => format!("other(0x{other:x})"),
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
mod imp {
    pub fn free_bytes(_path: &std::path::Path) -> Option<u64> {
        None
    }

    pub struct SleepImpl;
    impl SleepImpl {
        pub fn acquire(_reason: &str) -> Result<Self, String> {
            Err("sleep inhibition is not implemented on this OS".into())
        }
        pub fn late_error(&mut self) -> Option<String> {
            None
        }
    }

    pub struct AffinityImpl;
    impl AffinityImpl {
        pub fn capture() -> Self {
            AffinityImpl
        }
        pub fn restore(&self) {}
    }
    pub fn promote_current_thread() -> String {
        "normal".into()
    }
    pub fn set_process_priority(_high: bool) -> Result<(), String> {
        Ok(())
    }
    pub fn process_priority() -> String {
        "normal".into()
    }
}

#[cfg(test)]
mod tests {
    use super::{ProcessPriority::*, wants_high_priority as w};

    #[test]
    fn auto_raises_only_for_cpu_conversion_on_windows() {
        // auto: Windows + 動作中 + cpu + 素通しでない、のときだけ
        assert!(w(Auto, true, true, "cpu", false));
        assert!(!w(Auto, true, true, "directml", false));
        assert!(!w(Auto, true, true, "tensorrt", false));
        assert!(!w(Auto, true, false, "cpu", false)); // 停止中 / モデル未選択
        assert!(!w(Auto, true, true, "cpu", true)); // 素通し
        // Linux / macOS では何もしない
        assert!(!w(Auto, false, true, "cpu", false));
        assert!(!w(High, false, true, "cpu", false));
        // 明示した値は状態によらない
        for running in [false, true] {
            for backend in ["cpu", "directml"] {
                assert!(w(High, true, running, backend, false));
                assert!(!w(Normal, true, running, backend, false));
            }
        }
        assert_eq!(super::ProcessPriority::from_name("auto"), Some(Auto));
        assert_eq!(super::ProcessPriority::from_name("x"), None);
        assert_eq!(super::ProcessPriority::default().name(), "auto");
    }

    #[test]
    fn sleep_is_inhibited_only_while_running_and_enabled() {
        use super::wants_sleep_inhibit as s;
        assert!(s(true, true));
        assert!(!s(true, false)); // 停止中
        assert!(!s(false, true)); // 設定で無効
        assert!(!s(false, false));
    }
}
