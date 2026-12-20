//! 1 つのファイルを HTTPS で取得して SHA-256 で照合する (サンプルモデルの取得用)。
//!
//! 共用モデルの取得 (`shared.rs`) と同じ規則: HTTPS のみ (リダイレクト先も)、`<名前>.part` に書いて切れたら Range で続きから、
//! 大きさと SHA-256 が合ってから rename、合わなければ捨てる。`shared.rs` の取得はファイルごとの状態の管理と一体になっているので、
//! ここは同じ手順を、状態を持たない関数として書いてある (共通化は今後の整理)。
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

pub struct Job<'a> {
    pub url: &'a str,
    pub bytes: u64,
    /// 16 進 64 文字。
    pub sha256: &'a str,
    /// 置き場 (取得中は `<dest>.part`)。
    pub dest: &'a Path,
    /// テスト用: http:// を許す、再試行を速くする。
    pub allow_http: bool,
    pub fast_retry: bool,
    /// true を返したら打ち切る (途中のファイルは残り、次回は続きから)。
    pub stop: &'a dyn Fn() -> bool,
    /// 取得済みのバイト数を知らせる (約 0.2 秒ごと)。
    pub progress: &'a dyn Fn(u64),
}

enum Step {
    Done,
    Retry(String),
    Fatal(String),
}

pub fn sha256_file(path: &Path, stop: &dyn Fn() -> bool) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if stop() {
            return Err(std::io::Error::other("stopped"));
        }
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn part_path(dest: &Path) -> PathBuf {
    let mut p = dest.as_os_str().to_owned();
    p.push(".part");
    PathBuf::from(p)
}

/// 取得して照合し、`dest` に置く。既に `dest` があって大きさと SHA-256 が合えば、何も取得しない。
pub fn fetch_verified(job: &Job) -> Result<(), String> {
    if std::fs::metadata(job.dest).is_ok_and(|m| m.len() == job.bytes)
        && sha256_file(job.dest, job.stop).is_ok_and(|h| h == job.sha256)
    {
        (job.progress)(job.bytes);
        return Ok(());
    }
    let part = part_path(job.dest);
    if std::fs::metadata(&part).is_ok_and(|m| m.len() > job.bytes) {
        let _ = std::fs::remove_file(&part);
    }
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(30))
        .redirects(0) // リダイレクトは自分でたどる (行き先も HTTPS だけにするため)
        .try_proxy_from_env(true)
        .user_agent(concat!("vcclient/", env!("CARGO_PKG_VERSION")))
        .build();
    const ATTEMPTS: u32 = 6;
    let mut attempt = 0;
    loop {
        let before = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        match once(job, &agent, &part) {
            Step::Done => break,
            Step::Fatal(e) => return Err(e),
            Step::Retry(e) => {
                if (job.stop)() {
                    return Err("stopped".into());
                }
                // 進んでいれば数え直す
                let after = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
                attempt = if after > before { 1 } else { attempt + 1 };
                if attempt >= ATTEMPTS {
                    return Err(format!(
                        "{e} (gave up after {ATTEMPTS} attempts; the partial file is kept and the next try resumes)"
                    ));
                }
                let wait = if job.fast_retry {
                    Duration::from_millis(20)
                } else {
                    Duration::from_secs(1 << (attempt - 1).min(4))
                };
                let until = Instant::now() + wait;
                while Instant::now() < until && !(job.stop)() {
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        }
    }
    // 照合してから置く。合わなければ捨てる
    match sha256_file(&part, job.stop) {
        Ok(h) if h == job.sha256 => std::fs::rename(&part, job.dest)
            .map_err(|e| format!("cannot move the file into place: {e}")),
        Ok(_) => {
            let _ = std::fs::remove_file(&part);
            Err("the downloaded file does not have the expected SHA-256 (discarded)".into())
        }
        Err(e) => Err(format!("cannot read {}: {e}", part.display())),
    }
}

/// 1 回の接続: 続きから取れるだけ取る。
fn once(job: &Job, agent: &ureq::Agent, part: &Path) -> Step {
    let have = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    if have == job.bytes {
        return Step::Done;
    }
    let mut url = job.url.to_string();
    let mut response = None;
    for _hop in 0..6 {
        let secure = url.starts_with("https://") || (job.allow_http && url.starts_with("http://"));
        if !secure {
            return Step::Fatal(format!(
                "refusing a non-HTTPS URL: {}",
                url.split('?').next().unwrap_or("")
            ));
        }
        let mut request = agent.get(&url);
        if have > 0 {
            request = request.set("Range", &format!("bytes={have}-"));
        }
        match request.call() {
            Ok(r) if (300..400).contains(&r.status()) => match r.header("location") {
                Some(next) => {
                    url = if next.starts_with('/') {
                        let start = url.find("://").map_or(0, |i| i + 3);
                        let end = url[start..].find('/').map_or(url.len(), |i| i + start);
                        format!("{}{next}", &url[..end])
                    } else {
                        next.to_string()
                    };
                }
                None => return Step::Fatal("redirect without a Location header".into()),
            },
            Ok(r) => {
                response = Some(r);
                break;
            }
            Err(ureq::Error::Status(416, _)) => {
                let _ = std::fs::remove_file(part);
                return Step::Retry("the server rejected the resume position".into());
            }
            Err(ureq::Error::Status(code, _))
                if (400..500).contains(&code) && code != 408 && code != 429 =>
            {
                return Step::Fatal(format!("the server answered HTTP {code}"));
            }
            Err(ureq::Error::Status(code, _)) => {
                return Step::Retry(format!("the server answered HTTP {code}"));
            }
            Err(e) => return Step::Retry(format!("connection failed: {e}")),
        }
    }
    let Some(response) = response else {
        return Step::Fatal("too many redirects".into());
    };
    // 206: 続きから。200: 最初から (Range を無視された)
    let resumed = response.status() == 206;
    let mut file = match std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(part)
    {
        Ok(f) => f,
        Err(e) => return Step::Fatal(format!("cannot write {}: {e}", part.display())),
    };
    let mut done = if resumed { have } else { 0 };
    if file.set_len(done).is_err() || file.seek(SeekFrom::Start(done)).is_err() {
        return Step::Fatal("cannot position the partial file".into());
    }
    let mut reader = response.into_reader();
    let mut buf = vec![0u8; 256 << 10];
    let mut last = Instant::now();
    loop {
        if (job.stop)() {
            let _ = file.flush();
            return Step::Retry("stopped".into());
        }
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if done + n as u64 > job.bytes {
                    drop(file);
                    let _ = std::fs::remove_file(part);
                    return Step::Fatal("the server sent more data than expected".into());
                }
                if let Err(e) = file.write_all(&buf[..n]) {
                    return Step::Fatal(format!("cannot write {}: {e}", part.display()));
                }
                done += n as u64;
                if last.elapsed() > Duration::from_millis(200) {
                    last = Instant::now();
                    (job.progress)(done);
                }
            }
            Err(e) => {
                let _ = file.flush();
                (job.progress)(done);
                return Step::Retry(format!("the connection was interrupted: {e}"));
            }
        }
    }
    let _ = file.flush();
    (job.progress)(done);
    if done == job.bytes {
        Step::Done
    } else {
        Step::Retry(format!(
            "the connection closed early ({done} of {} bytes)",
            job.bytes
        ))
    }
}
