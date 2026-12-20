//! HTTPS 用の自己署名証明書と、この計算機の名前 / アドレス。
//!
//! ブラウザのマイク (getUserMedia) と AudioWorklet は、HTTPS か localhost でしか使えない。LAN の別の PC のブラウザから
//! 音声を送るには HTTPS が要るので、証明書の指定が無ければ自己署名の証明書を作ってデータディレクトリに置く。
//! 自己署名なので、ブラウザは最初に警告を出す (利用者が一度「詳細設定 → アクセスする」を選ぶ必要がある)。
use std::{
    net::{IpAddr, UdpSocket},
    path::Path,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// この計算機のホスト名 (分からなければ None)。
pub fn hostname() -> Option<String> {
    let clean = |s: String| {
        let s = s.trim().to_string();
        (!s.is_empty() && s.len() < 254 && !s.contains(char::is_whitespace)).then_some(s)
    };
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .and_then(clean)
        .or_else(|| std::env::var("COMPUTERNAME").ok().and_then(clean))
        .or_else(|| {
            std::process::Command::new("hostname")
                .output()
                .ok()
                .and_then(|o| clean(String::from_utf8_lossy(&o.stdout).into_owned()))
        })
}

/// 外向きの通信に使われる、この計算機のアドレス (LAN のアドレス)。何も送らない: UDP ソケットを「接続」して、
/// OS が選んだ送信元アドレスを読むだけ。
pub fn lan_addresses() -> Vec<IpAddr> {
    let mut out = Vec::new();
    for (bind, target) in [("0.0.0.0:0", "192.0.2.1:9"), ("[::]:0", "[2001:db8::1]:9")] {
        if let Ok(s) = UdpSocket::bind(bind)
            && s.connect(target).is_ok()
            && let Ok(a) = s.local_addr()
            && !a.ip().is_unspecified()
            && !a.ip().is_loopback()
        {
            out.push(a.ip());
        }
    }
    out
}

/// 日数 (1970-01-01 から) → (年, 月, 日)。
fn civil(days: i64) -> (i32, u8, u8) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u8;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u8;
    ((yoe + era * 400 + i64::from(m <= 2)) as i32, m, d)
}

/// 自己署名の証明書 (PEM) と秘密鍵 (PEM)。`dir` に保存し、次回は同じものを使う。
/// 名前 (SAN) の集合が変わったとき (アドレスが変わった等) と、期限の 30 日前を過ぎたときは作り直す。有効期間は 397 日。
pub fn self_signed(dir: &Path, names: &[String]) -> std::io::Result<(Vec<u8>, Vec<u8>)> {
    let other = |e: String| std::io::Error::other(e);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs() as i64;
    let mut names: Vec<String> = names.to_vec();
    names.sort();
    names.dedup();
    let (cert_path, key_path, info_path) = (
        dir.join("cert.pem"),
        dir.join("key.pem"),
        dir.join("info.txt"),
    );
    // info.txt: 1 行目 = 期限 (UNIX 秒)、2 行目以降 = 名前
    if let (Ok(cert), Ok(key), Ok(info)) = (
        std::fs::read(&cert_path),
        std::fs::read(&key_path),
        std::fs::read_to_string(&info_path),
    ) {
        let mut lines = info.lines();
        let expires: i64 = lines.next().and_then(|l| l.parse().ok()).unwrap_or(0);
        let saved: Vec<&str> = lines.collect();
        if expires - now > 30 * 86_400
            && saved == names.iter().map(String::as_str).collect::<Vec<_>>()
        {
            return Ok((cert, key));
        }
    }
    server_core::log_info!(
        "tls",
        "generating a self-signed certificate names={}",
        names.join(",")
    );
    let mut params =
        rcgen::CertificateParams::new(names.clone()).map_err(|e| other(e.to_string()))?;
    params
        .distinguished_name
        .push(rcgen::DnType::CommonName, "vcclient-server (self-signed)");
    let day = |secs: i64| {
        let (y, m, d) = civil(secs.div_euclid(86_400));
        rcgen::date_time_ymd(y, m, d)
    };
    let expires = now + 397 * 86_400;
    params.not_before = day(now - 86_400);
    params.not_after = day(expires);
    let key = rcgen::KeyPair::generate().map_err(|e| other(e.to_string()))?;
    let cert = params.self_signed(&key).map_err(|e| other(e.to_string()))?;
    let (cert, key) = (cert.pem().into_bytes(), key.serialize_pem().into_bytes());
    std::fs::create_dir_all(dir)?;
    std::fs::write(&cert_path, &cert)?;
    std::fs::write(&key_path, &key)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::write(&info_path, format!("{expires}\n{}\n", names.join("\n")))?;
    Ok((cert, key))
}
