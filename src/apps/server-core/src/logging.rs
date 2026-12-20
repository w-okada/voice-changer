//! ログ (外部の crate を使わない小さな実装)。
//!
//! - 1 行 1 件のプレーンテキスト: `時刻 レベル 対象 メッセージ`。時刻は UTC の ISO 8601 (ミリ秒、末尾 `Z`)。
//!   メッセージの中の値は `key=value` の形で書く (本文は英語)。改行は `\n` に置き換える。
//! - 呼び出し側 (変換スレッドを含む) は、行を作って**固定長のキューに `try_send` するだけ**。ファイルや標準エラーへの書き込み、
//!   伏せ字、ローテーションは、すべて書き込み用のスレッド (`vc-log`) が行う。キューがいっぱいなら、その行は捨てて件数を数え、
//!   あとで「dropped N lines」と 1 行だけ書く (呼び出し側は待たない)。
//! - 出力先: ファイル (`<log-dir>/vcclient-server.log`。大きさで世代交代: `.log.1` が 1 つ前、`.log.N` がいちばん古い) と
//!   標準エラー。直近の行はメモリにも持つ (`GET /api/v1/logs` 用)。
//! - 記録しないもの: 音声、トークン、証明書の鍵。`add_secret` で登録した文字列は `***` に、データディレクトリは `<data>` に、
//!   ホームディレクトリは `~` に置き換えてから書く (利用者名をログに残さない)。
//! - `init` を呼ぶまでは、何も書かない (テストやライブラリとしての利用では、黙っている)。
use serde::Serialize;
use std::{
    collections::VecDeque,
    fs::{File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU8, AtomicU64, Ordering},
        mpsc::{Receiver, SyncSender, TrySendError, sync_channel},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub const FILE_NAME: &str = "vcclient-server.log";
/// キューの長さ (行)。
const QUEUE: usize = 2048;
/// メモリに持つ直近の行数。
const RECENT: usize = 2000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Error = 1,
    Warn = 2,
    Info = 3,
    Debug = 4,
}

impl Level {
    pub fn name(self) -> &'static str {
        match self {
            Level::Error => "ERROR",
            Level::Warn => "WARN",
            Level::Info => "INFO",
            Level::Debug => "DEBUG",
        }
    }
    pub fn from_name(name: &str) -> Option<Level> {
        match name.to_ascii_lowercase().as_str() {
            "error" => Some(Level::Error),
            "warn" | "warning" => Some(Level::Warn),
            "info" => Some(Level::Info),
            "debug" => Some(Level::Debug),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LogOptions {
    /// ファイルの置き場 (None: ファイルには書かない)。
    pub dir: Option<PathBuf>,
    /// これより詳しいものは捨てる (ファイル、標準エラー、メモリに共通)。
    pub level: Level,
    /// 標準エラーにも書くか。
    pub stderr: bool,
    /// 1 ファイルの上限 (これを超える前に世代交代する) と、残す古い世代の数。
    pub max_bytes: u64,
    pub generations: u32,
    /// `<data>` に置き換える場所。
    pub data_dir: Option<PathBuf>,
}

impl Default for LogOptions {
    fn default() -> Self {
        LogOptions {
            dir: None,
            level: Level::Info,
            stderr: true,
            max_bytes: 5 << 20,
            generations: 3,
            data_dir: None,
        }
    }
}

/// メモリに持つ 1 行。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Line {
    /// 通し番号 (起動からの行数。続きを取るときに使う)。
    pub seq: u64,
    pub level: Level,
    pub text: String,
}

enum Msg {
    Line {
        time: SystemTime,
        level: Level,
        target: &'static str,
        text: String,
    },
    Flush(SyncSender<()>),
    /// ファイルを開き直す (ログの初期化でファイルが消されたあと)。
    Reopen,
    /// テスト用: 書き込みスレッドを止めておく (キューをあふれさせる)。
    Stall(Duration),
}

struct Logger {
    tx: SyncSender<Msg>,
    dropped: AtomicU64,
    recent: Mutex<VecDeque<Line>>,
    secrets: Mutex<Vec<String>>,
    opts: LogOptions,
}

static LOGGER: OnceLock<Arc<Logger>> = OnceLock::new();
/// 0 = まだ init していない (何も書かない)。
static LEVEL: AtomicU8 = AtomicU8::new(0);

/// このレベルが書かれるか (高くつく値の計算を省くため)。
pub fn enabled(level: Level) -> bool {
    level as u8 <= LEVEL.load(Ordering::Relaxed)
}

/// 1 行を書く。待たない: キューがいっぱいなら捨てる。
pub fn write(level: Level, target: &'static str, text: String) {
    if !enabled(level) {
        return;
    }
    let Some(logger) = LOGGER.get() else { return };
    let msg = Msg::Line {
        time: SystemTime::now(),
        level,
        target,
        text,
    };
    if let Err(TrySendError::Full(_)) = logger.tx.try_send(msg) {
        logger.dropped.fetch_add(1, Ordering::Relaxed);
    }
}

#[macro_export]
macro_rules! log_at {
    ($level:expr, $target:expr, $($arg:tt)+) => {
        if $crate::logging::enabled($level) {
            $crate::logging::write($level, $target, format!($($arg)+));
        }
    };
}
#[macro_export]
macro_rules! log_error { ($target:expr, $($arg:tt)+) => { $crate::log_at!($crate::logging::Level::Error, $target, $($arg)+) }; }
#[macro_export]
macro_rules! log_warn { ($target:expr, $($arg:tt)+) => { $crate::log_at!($crate::logging::Level::Warn, $target, $($arg)+) }; }
#[macro_export]
macro_rules! log_info { ($target:expr, $($arg:tt)+) => { $crate::log_at!($crate::logging::Level::Info, $target, $($arg)+) }; }
#[macro_export]
macro_rules! log_debug { ($target:expr, $($arg:tt)+) => { $crate::log_at!($crate::logging::Level::Debug, $target, $($arg)+) }; }

/// 日数 (1970-01-01 から) → (年, 月, 日)。
fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// `2026-12-19T04:38:01.234Z`
pub fn timestamp(t: SystemTime) -> String {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO);
    let secs = d.as_secs() as i64;
    let (y, mo, da) = civil(secs.div_euclid(86_400));
    let s = secs.rem_euclid(86_400);
    format!(
        "{y:04}-{mo:02}-{da:02}T{:02}:{:02}:{:02}.{:03}Z",
        s / 3600,
        s / 60 % 60,
        s % 60,
        d.subsec_millis()
    )
}

/// 伏せ字と場所の置き換え。`secrets` → `***`、`data_dir` → `<data>`、`home` → `~`。改行は `\n` にする。
pub fn scrub(text: &str, secrets: &[String], data_dir: Option<&str>, home: Option<&str>) -> String {
    let mut out = text.to_string();
    for s in secrets {
        if s.len() >= 4 {
            out = out.replace(s.as_str(), "***");
        }
    }
    // 長いほう (データディレクトリは、たいていホームの下) を先に置き換える
    let mut places: Vec<(&str, &str)> = Vec::new();
    if let Some(d) = data_dir.filter(|d| d.len() > 1) {
        places.push((d, "<data>"));
    }
    if let Some(h) = home.filter(|h| h.len() > 1) {
        places.push((h, "~"));
    }
    places.sort_by_key(|p| std::cmp::Reverse(p.0.len()));
    for (from, to) in places {
        out = out.replace(from, to);
    }
    if out.contains(['\n', '\r']) {
        out = out.replace("\r\n", "\\n").replace(['\n', '\r'], "\\n");
    }
    out
}

fn home_dir() -> Option<String> {
    std::env::var("HOME")
        .ok()
        .or_else(|| std::env::var("USERPROFILE").ok())
        .filter(|h| h.len() > 1)
}

/// 大きさで世代交代するファイル。
pub struct Rotating {
    path: PathBuf,
    file: Option<File>,
    size: u64,
    max_bytes: u64,
    generations: u32,
    /// 世代交代に失敗した (ほかのプロセスが開いている等) あと、次に試す大きさ。
    retry_at: u64,
}

impl Rotating {
    pub fn open(dir: &Path, max_bytes: u64, generations: u32) -> std::io::Result<Rotating> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join(FILE_NAME);
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let size = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Rotating {
            path,
            file: Some(file),
            size,
            max_bytes: max_bytes.max(1024),
            generations,
            retry_at: 0,
        })
    }

    fn generation(&self, n: u32) -> PathBuf {
        let mut p = self.path.as_os_str().to_owned();
        p.push(format!(".{n}"));
        PathBuf::from(p)
    }

    /// `.log` → `.log.1` → … → `.log.N` (いちばん古いものは消える)。Windows では開いたままのファイルを改名できないので、
    /// 先に自分のハンドルを閉じる。それでも失敗したら (ほかのプロセスが開いている)、いまのファイルに書き続けて、あとでまた試す。
    fn rotate(&mut self) {
        self.file = None;
        let result = (|| -> std::io::Result<()> {
            if self.generations == 0 {
                return std::fs::remove_file(&self.path);
            }
            let _ = std::fs::remove_file(self.generation(self.generations));
            for n in (1..self.generations).rev() {
                let from = self.generation(n);
                if from.exists() {
                    std::fs::rename(from, self.generation(n + 1))?;
                }
            }
            std::fs::rename(&self.path, self.generation(1))
        })();
        self.file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .ok();
        self.size = self
            .file
            .as_ref()
            .and_then(|f| f.metadata().ok())
            .map(|m| m.len())
            .unwrap_or(0);
        self.retry_at = if result.is_err() {
            self.size + self.max_bytes / 4
        } else {
            0
        };
    }

    pub fn write_line(&mut self, line: &str) {
        let add = line.len() as u64 + 1;
        if self.size > 0 && self.size + add > self.max_bytes && self.size >= self.retry_at {
            self.rotate();
        }
        if let Some(f) = &mut self.file
            && f.write_all(line.as_bytes()).is_ok()
            && f.write_all(b"\n").is_ok()
        {
            self.size += add;
        }
    }

    /// 現行と古い世代の場所 (古い順)。
    pub fn files(dir: &Path, generations: u32) -> Vec<PathBuf> {
        let path = dir.join(FILE_NAME);
        let mut out: Vec<PathBuf> = (1..=generations.min(99))
            .rev()
            .map(|n| {
                let mut p = path.as_os_str().to_owned();
                p.push(format!(".{n}"));
                PathBuf::from(p)
            })
            .filter(|p| p.is_file())
            .collect();
        if path.is_file() {
            out.push(path);
        }
        out
    }
}

fn writer(logger: Arc<Logger>, rx: Receiver<Msg>, mut file: Option<Rotating>) {
    let log_file = file.is_some();
    let data_dir = logger
        .opts
        .data_dir
        .as_ref()
        .map(|d| d.display().to_string());
    let home = home_dir();
    let mut seq = 0u64;
    let mut emit =
        |file: &mut Option<Rotating>, time: SystemTime, level: Level, target: &str, text: &str| {
            let secrets = logger.secrets.lock().unwrap().clone();
            let body = scrub(text, &secrets, data_dir.as_deref(), home.as_deref());
            let line = format!(
                "{} {:<5} {} {}",
                timestamp(time),
                level.name(),
                target,
                body
            );
            if let Some(f) = file {
                f.write_line(&line);
            }
            if logger.opts.stderr {
                let _ = writeln!(std::io::stderr().lock(), "{line}");
            }
            seq += 1;
            let mut recent = logger.recent.lock().unwrap();
            if recent.len() >= RECENT {
                recent.pop_front();
            }
            recent.push_back(Line {
                seq,
                level,
                text: line,
            });
        };
    while let Ok(msg) = rx.recv() {
        let dropped = logger.dropped.swap(0, Ordering::Relaxed);
        if dropped > 0 {
            emit(
                &mut file,
                SystemTime::now(),
                Level::Warn,
                "log",
                &format!("dropped {dropped} lines (the log queue was full)"),
            );
        }
        match msg {
            Msg::Line {
                time,
                level,
                target,
                text,
            } => emit(&mut file, time, level, target, &text),
            Msg::Flush(done) => {
                let _ = done.send(());
            }
            Msg::Reopen => {
                // 先に閉じる (Windows では、開いたままだと同じ名前で作り直せない)
                file = None;
                if log_file && let Some(dir) = &logger.opts.dir {
                    file = Rotating::open(dir, logger.opts.max_bytes, logger.opts.generations).ok();
                }
            }
            Msg::Stall(d) => std::thread::sleep(d),
        }
    }
}

/// ログを始める (プロセスで 1 回。2 回目以降は何もしない)。ファイルを開けなければ、理由を返して標準エラーとメモリだけに書く。
pub fn init(opts: LogOptions) -> Result<(), String> {
    let mut problem = None;
    let file = opts.dir.as_ref().and_then(|dir| {
        Rotating::open(dir, opts.max_bytes, opts.generations)
            .map_err(|e| {
                problem = Some(format!(
                    "cannot open the log file in {}: {e}",
                    dir.display()
                ))
            })
            .ok()
    });
    let (tx, rx) = sync_channel(QUEUE);
    let logger = Arc::new(Logger {
        tx,
        dropped: AtomicU64::new(0),
        recent: Mutex::new(VecDeque::with_capacity(RECENT)),
        secrets: Mutex::new(Vec::new()),
        opts,
    });
    if LOGGER.set(logger.clone()).is_err() {
        return Ok(());
    }
    LEVEL.store(logger.opts.level as u8, Ordering::Relaxed);
    let for_thread = logger.clone();
    let _ = std::thread::Builder::new()
        .name("vc-log".into())
        .spawn(move || writer(for_thread, rx, file));
    match problem {
        Some(p) => {
            write(Level::Warn, "log", p.clone());
            Err(p)
        }
        None => Ok(()),
    }
}

/// これ以降、この文字列をログに出さない (`***` にする)。4 文字未満は登録しない。
pub fn add_secret(secret: &str) {
    if let Some(l) = LOGGER.get()
        && secret.len() >= 4
    {
        l.secrets.lock().unwrap().push(secret.to_string());
    }
}

/// ログのファイルを開き直す (ファイルが消されたあとに呼ぶ)。
pub fn reopen() {
    if let Some(l) = LOGGER.get() {
        let _ = l.tx.send(Msg::Reopen);
    }
}

#[doc(hidden)]
pub fn test_stall(d: Duration) {
    if let Some(l) = LOGGER.get() {
        let _ = l.tx.send(Msg::Stall(d));
    }
}

/// キューにたまっている行が書かれるまで待つ (最長 `timeout`)。
pub fn flush(timeout: Duration) {
    let Some(l) = LOGGER.get() else { return };
    let (tx, rx) = sync_channel(1);
    if l.tx.send(Msg::Flush(tx)).is_ok() {
        let _ = rx.recv_timeout(timeout);
    }
}

/// 直近の行 (古い順)。`level` より詳しい行は除く。`after` より新しい通し番号だけ。最後の `lines` 行。
pub fn recent(lines: usize, level: Level, after: u64) -> Vec<Line> {
    let Some(l) = LOGGER.get() else {
        return Vec::new();
    };
    let recent = l.recent.lock().unwrap();
    let picked: Vec<&Line> = recent
        .iter()
        .filter(|x| x.level <= level && x.seq > after)
        .collect();
    picked[picked.len().saturating_sub(lines)..]
        .iter()
        .map(|x| (*x).clone())
        .collect()
}

/// ファイルの置き場と設定 (init していなければ None)。
pub fn options() -> Option<LogOptions> {
    LOGGER.get().map(|l| l.opts.clone())
}

/// 現行と古い世代のファイル (古い順)。ファイルに書いていなければ空。
pub fn files() -> Vec<PathBuf> {
    options()
        .and_then(|o| o.dir.map(|d| Rotating::files(&d, o.generations)))
        .unwrap_or_default()
}

/// パニックを、ログに書いてから元の処理 (標準エラーへの表示など) に渡す。
pub fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let message = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "(no message)".into());
        let place = info
            .location()
            .map(|l| format!("{}:{}", l.file(), l.line()))
            .unwrap_or_default();
        let thread = std::thread::current();
        write(
            Level::Error,
            "panic",
            format!(
                "thread={} at={place} message={message:?}",
                thread.name().unwrap_or("?")
            ),
        );
        flush(Duration::from_secs(2));
        previous(info);
    }));
}

/// 同じ出来事が続くときに、行を間引く: 最初の 1 回はすぐ書き、そのあと `window` の間は数えるだけにして、
/// 窓が明けたときに「その間に何回あったか」を 1 行で書く。変換スレッドから使う (時計を読むだけで、待たない)。
pub struct Burst {
    window: Duration,
    since: Option<std::time::Instant>,
    count: u64,
}

impl Burst {
    pub const fn new(window: Duration) -> Burst {
        Burst {
            window,
            since: None,
            count: 0,
        }
    }

    /// 出来事が `n` 回あった。すぐ書くべきなら true (呼び出し側が 1 行書く)。
    pub fn hit(&mut self, n: u64) -> bool {
        match self.since {
            None => {
                self.since = Some(std::time::Instant::now());
                self.count = 0;
                true
            }
            Some(_) => {
                self.count += n;
                false
            }
        }
    }

    /// 窓が明けていれば、その間に数えた回数 (0 のこともある) を返して、次の出来事をまたすぐ書けるようにする。
    pub fn drain(&mut self) -> Option<(u64, Duration)> {
        let since = self.since?;
        let elapsed = since.elapsed();
        if elapsed < self.window {
            return None;
        }
        self.since = None;
        Some((std::mem::take(&mut self.count), elapsed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "server-core-log-{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn timestamp_is_iso_8601_utc() {
        assert_eq!(timestamp(UNIX_EPOCH), "1970-01-01T00:00:00.000Z");
        // 2026-12-19 04:38:01.234 UTC
        let t = UNIX_EPOCH + Duration::from_millis(1_797_655_081_234);
        assert_eq!(timestamp(t), "2026-12-19T04:38:01.234Z");
        // うるう年の 2 月 29 日
        let t = UNIX_EPOCH + Duration::from_secs(1_709_210_096);
        assert_eq!(timestamp(t), "2024-02-29T12:34:56.000Z");
    }

    #[test]
    fn secrets_and_places_are_replaced() {
        let secrets = vec!["s3cr3t-token".to_string(), "ab".to_string()];
        let s = scrub(
            "args --token s3cr3t-token --data-dir /home/alice/.local/share/vcclient model=/home/alice/.local/share/vcclient/models/a/model.pth src=/home/alice/voices/a.pth ab",
            &secrets,
            Some("/home/alice/.local/share/vcclient"),
            Some("/home/alice"),
        );
        assert_eq!(
            s,
            "args --token *** --data-dir <data> model=<data>/models/a/model.pth src=~/voices/a.pth ab"
        );
        assert!(!s.contains("alice"));
        // Windows の表記
        let s = scrub(
            r"open C:\Users\bob\AppData\Roaming\vcclient\models\x and C:\Users\bob\Desktop\v.pth",
            &[],
            Some(r"C:\Users\bob\AppData\Roaming\vcclient"),
            Some(r"C:\Users\bob"),
        );
        assert_eq!(s, r"open <data>\models\x and ~\Desktop\v.pth");
        // 改行は 1 行に収める
        assert_eq!(scrub("a\nb\r\nc", &[], None, None), "a\\nb\\nc");
    }

    #[test]
    fn rotation_keeps_the_configured_generations() {
        let d = dir("rotate");
        let mut f = Rotating::open(&d, 1024, 2).unwrap();
        let line = "x".repeat(99); // 1 行 100 バイト
        for _ in 0..35 {
            f.write_line(&line);
        }
        drop(f);
        // 10 行で 1000 バイト: 11 行目の前に世代交代。35 行 → 古い 2 世代 + 現行 (いちばん古い 5 行は消える)
        let files = Rotating::files(&d, 2);
        let names: Vec<String> = files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec![
                format!("{FILE_NAME}.2"),
                format!("{FILE_NAME}.1"),
                FILE_NAME.to_string()
            ]
        );
        let sizes: Vec<u64> = files
            .iter()
            .map(|p| std::fs::metadata(p).unwrap().len())
            .collect();
        assert_eq!(sizes, vec![1000, 1000, 500]);
        assert!(!d.join(format!("{FILE_NAME}.3")).exists());
        // 開き直すと、続きに書く
        let mut f = Rotating::open(&d, 1024, 2).unwrap();
        f.write_line(&line);
        drop(f);
        assert_eq!(std::fs::metadata(d.join(FILE_NAME)).unwrap().len(), 600);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// 世代交代の改名に失敗しても (行き先がフォルダで置き換えられない)、止まらずに書き続ける。
    #[test]
    fn rotation_failure_does_not_stop_logging() {
        let d = dir("rotate-fail");
        std::fs::create_dir_all(d.join(format!("{FILE_NAME}.1")).join("x")).unwrap();
        let mut f = Rotating::open(&d, 1024, 1).unwrap();
        let line = "y".repeat(99);
        for _ in 0..30 {
            f.write_line(&line);
        }
        drop(f);
        assert_eq!(std::fs::metadata(d.join(FILE_NAME)).unwrap().len(), 3000);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn burst_reports_the_first_event_and_then_a_summary() {
        let mut b = Burst::new(Duration::from_millis(30));
        assert!(b.hit(1));
        assert!(!b.hit(1));
        assert!(!b.hit(3));
        assert_eq!(b.drain(), None);
        std::thread::sleep(Duration::from_millis(40));
        let (count, _) = b.drain().unwrap();
        assert_eq!(count, 4);
        assert_eq!(b.drain(), None);
        assert!(b.hit(1));
    }
}
