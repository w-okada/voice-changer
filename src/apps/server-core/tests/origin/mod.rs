//! テスト用の取得元: 127.0.0.1 に立てる小さな HTTP サーバ (実際の配布元にはアクセスしない)。
#![allow(dead_code)]
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpListener},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

/// テスト用の取得元。
#[derive(Default)]
pub struct Origin {
    /// パス → 中身。
    pub files: Mutex<Vec<(String, Vec<u8>)>>,
    /// 最初の何回かの応答を、このバイト数で打ち切る (途中切断)。
    pub cut_after: AtomicUsize,
    pub cuts_left: AtomicUsize,
    /// 1 回の書き込みごとの待ち (ms)。取得中の状態を観察するため。
    pub slow_ms: AtomicUsize,
    pub requests: Mutex<Vec<String>>,
    pub stop: AtomicBool,
}

pub fn serve(origin: Arc<Origin>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            if origin.stop.load(Ordering::Acquire) {
                break;
            }
            let Ok(mut s) = stream else { continue };
            let origin = origin.clone();
            std::thread::spawn(move || {
                let mut buf = [0u8; 4096];
                let n = s.read(&mut buf).unwrap_or(0);
                let head = String::from_utf8_lossy(&buf[..n]).into_owned();
                let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
                let range = head
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("range: bytes=")
                            .map(str::to_string)
                    })
                    .and_then(|r| r.trim_end_matches('-').parse::<usize>().ok());
                origin.requests.lock().unwrap().push(format!(
                    "{path} range={range:?} ua={}",
                    head.lines()
                        .find(|l| l.to_ascii_lowercase().starts_with("user-agent:"))
                        .unwrap_or("")
                ));
                if let Some(target) = path.strip_prefix("/redirect?to=") {
                    let _ = write!(
                        s,
                        "HTTP/1.1 302 Found\r\nLocation: {target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    return;
                }
                let body = origin
                    .files
                    .lock()
                    .unwrap()
                    .iter()
                    .find(|(p, _)| *p == path)
                    .map(|(_, b)| b.clone());
                let Some(body) = body else {
                    let _ = write!(
                        s,
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    return;
                };
                let from = range.unwrap_or(0).min(body.len());
                let part = &body[from..];
                let status = if range.is_some() {
                    "206 Partial Content"
                } else {
                    "200 OK"
                };
                let _ = write!(
                    s,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    part.len()
                );
                let cut = if origin.cuts_left.load(Ordering::Acquire) > 0 {
                    origin.cuts_left.fetch_sub(1, Ordering::AcqRel);
                    origin.cut_after.load(Ordering::Acquire).min(part.len())
                } else {
                    part.len()
                };
                let slow = origin.slow_ms.load(Ordering::Acquire) as u64;
                for piece in part[..cut].chunks(4096) {
                    if s.write_all(piece).is_err() {
                        return;
                    }
                    if slow > 0 {
                        let _ = s.flush();
                        std::thread::sleep(Duration::from_millis(slow));
                    }
                }
                // cut < part.len() のときは、ここで接続を閉じる (Content-Length より短い = 途中切断)
            });
        }
    });
    addr
}

pub fn dummy(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[1] ^ seed)
        .collect()
}

pub fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
