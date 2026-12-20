//! 音声用 WebSocket (/ws/audio) のテストクライアント。
//! WAV を実時間のペースで送り、返ってきた音声を WAV に保存する。出力フレームの input_end (どこまでの入力から作ったか) と
//! 自分がそのサンプルを送った時刻から、往復遅延 (送信 → 変換結果の受信) を測る。
//!
//!   cargo run --release --example ws_client -- --url ws://127.0.0.1:18888 --wav in.wav --out out.wav
//!     [--send-ms 20]        1 回に送る長さ (サーバのブロック長とは無関係でよい)
//!     [--format i16|f32]    送受信の形式 (既定 i16)
//!     [--out-rate HZ]       受け取るレート (既定: 入力と同じ)
//!     [--seconds S]         送る長さ (既定: ファイル全体。ファイルより長ければ繰り返す)
//!     [--speed X]           実時間の X 倍で送る (既定 1。滞留の破棄を試すときに 2 以上にする)
//!     [--token TEXT]
//!     [--nagle on]          TCP_NODELAY を付けない (Nagle の影響を見るため。既定は付ける)
use futures_util::{SinkExt, StreamExt};
use std::time::{Duration, Instant};
use tokio_tungstenite::tungstenite::Message;

fn arg(name: &str) -> Option<String> {
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        if a == name {
            return it.next();
        }
    }
    None
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let url = arg("--url").unwrap_or_else(|| "ws://127.0.0.1:18888".into());
    let wav = arg("--wav").ok_or("--wav is required")?;
    let out_path = arg("--out");
    let send_ms: usize = arg("--send-ms")
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(20);
    let format = arg("--format").unwrap_or_else(|| "i16".into());
    let speed: f64 = arg("--speed")
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(1.0);
    let mut reader = hound::WavReader::open(&wav)?;
    let spec = reader.spec();
    let rate = spec.sample_rate;
    let ch = spec.channels as usize;
    let all: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    };
    let mono: Vec<f32> = all
        .chunks(ch)
        .map(|f| f.iter().sum::<f32>() / ch as f32)
        .collect();
    let seconds: f64 = arg("--seconds")
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(mono.len() as f64 / rate as f64);
    let total = (seconds * rate as f64) as usize;
    let out_rate: u32 = arg("--out-rate")
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(rate);
    let token = arg("--token")
        .map(|t| format!("?token={t}"))
        .unwrap_or_default();

    // 第 3 引数 true = TCP_NODELAY。付けないと、小さな送信が Nagle + 遅延 ACK で大きく遅れる。
    let nodelay = arg("--nagle").is_none();
    let (ws, _) = tokio_tungstenite::connect_async_with_config(
        format!("{url}/ws/audio{token}"),
        None,
        nodelay,
    )
    .await?;
    let (mut tx, mut rx) = ws.split();
    tx.send(Message::Text(
        serde_json::json!({"type": "hello", "sample_rate": rate, "format": format, "channels": 1, "out_sample_rate": out_rate}).to_string(),
    ))
    .await?;
    let ready = match rx.next().await.ok_or("closed before ready")?? {
        Message::Text(t) => serde_json::from_str::<serde_json::Value>(&t)?,
        other => return Err(format!("unexpected first message: {other:?}").into()),
    };
    if ready["type"] != "ready" {
        return Err(format!("server refused: {ready}").into());
    }
    println!("ready: {ready}");
    let i16_format = format == "i16";
    let chunk = rate as usize * send_ms / 1000;
    let start = Instant::now();
    // 送信側: 予定では i 番目のサンプルを start + i / (rate * speed) に送り終える。実際に送った時刻をチャンクごとに記録して、
    // 往復遅延はそこから測る (Windows では tokio のタイマーが既定で約 15.6 ms 刻みなので、予定の時刻で測ると
    // クライアント自身の送信の遅れ 0〜16 ms が往復遅延に乗ってしまう)。
    let send_times = std::sync::Arc::new(std::sync::Mutex::new(Vec::<f64>::new()));
    let send_times_tx = send_times.clone();
    let sender = tokio::spawn(async move {
        let mut sent = 0usize;
        let mut next = tokio::time::Instant::now();
        while sent < total {
            let n = chunk.min(total - sent);
            let bytes: Vec<u8> = (sent..sent + n)
                .flat_map(|i| {
                    let v = mono[i % mono.len()];
                    if i16_format {
                        ((v.clamp(-1.0, 1.0) * 32767.0) as i16)
                            .to_le_bytes()
                            .to_vec()
                    } else {
                        v.to_le_bytes().to_vec()
                    }
                })
                .collect();
            next += Duration::from_secs_f64(n as f64 / rate as f64 / speed);
            tokio::time::sleep_until(next).await;
            send_times_tx
                .lock()
                .unwrap()
                .push(start.elapsed().as_secs_f64());
            if tx.send(Message::Binary(bytes)).await.is_err() {
                break;
            }
            sent += n;
        }
        // 最後のブロックの変換結果を待ってから閉じる
        tokio::time::sleep(Duration::from_millis(1500)).await;
        let _ = tx.send(Message::Close(None)).await;
        sent
    });
    let mut out: Vec<f32> = Vec::new();
    let mut delays: Vec<f64> = Vec::new();
    let (mut frames, mut last_seq, mut seq_gaps, mut dropped) = (0u32, None::<u32>, 0u32, 0u64);
    while let Some(msg) = rx.next().await {
        // 読み取りの失敗 (相手が先に切った場合など) は終わりとして扱い、そこまでの結果を出す
        let msg = match msg {
            Ok(m) => m,
            Err(e) => {
                println!("connection ended: {e}");
                break;
            }
        };
        match msg {
            Message::Binary(b) if b.len() >= 24 => {
                let now = start.elapsed().as_secs_f64();
                let seq = u32::from_le_bytes(b[0..4].try_into()?);
                let input_end = u64::from_le_bytes(b[8..16].try_into()?);
                dropped = u64::from_le_bytes(b[16..24].try_into()?);
                if last_seq.is_some_and(|p| seq != p.wrapping_add(1)) {
                    seq_gaps += 1;
                }
                last_seq = Some(seq);
                frames += 1;
                // このフレームを作るのに使った最後の入力サンプルは、送信チャンクの終わり (input_end を chunk に切り上げ) で送った
                let sent_chunks = (input_end as usize).div_ceil(chunk);
                let scheduled = (sent_chunks * chunk) as f64 / rate as f64 / speed;
                let sent_at = sent_chunks
                    .checked_sub(1)
                    .and_then(|i| send_times.lock().unwrap().get(i).copied())
                    .unwrap_or(scheduled);
                delays.push((now - sent_at) * 1000.0);
                let pcm = &b[24..];
                if i16_format {
                    out.extend(
                        pcm.chunks_exact(2)
                            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0),
                    );
                } else {
                    out.extend(
                        pcm.chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                }
            }
            Message::Text(t) => println!("server: {t}"),
            Message::Close(_) => break,
            _ => {}
        }
    }
    let sent = sender.await?;
    let wall = start.elapsed().as_secs_f64();
    let peak = out.iter().fold(0f32, |a, v| a.max(v.abs()));
    println!(
        "sent {:.2} s ({rate} Hz {format}, {send_ms} ms chunks, speed x{speed}) in {wall:.2} s | received {frames} frames = {:.2} s at {out_rate} Hz, peak {peak:.4}, sequence gaps {seq_gaps}, input dropped by server {:.0} ms",
        sent as f64 / rate as f64,
        out.len() as f64 / out_rate as f64,
        dropped as f64 * 1000.0 / rate as f64
    );
    if !delays.is_empty() {
        // 最初の数フレームは接続直後で安定しないので、全体と、先頭 5 フレームを除いた値の両方を出す
        let stats = |v: &[f64]| {
            let mut s = v.to_vec();
            s.sort_by(|a, b| a.total_cmp(b));
            (
                s[s.len() / 2],
                s[((s.len() as f64 * 0.99) as usize).min(s.len() - 1)],
                s[s.len() - 1],
                s[0],
            )
        };
        let (p50, p99, max, min) = stats(&delays);
        println!(
            "round trip (last input sample sent -> converted block received): p50 {p50:.1} ms  p99 {p99:.1} ms  max {max:.1} ms  min {min:.1} ms  ({} frames)",
            delays.len()
        );
        if delays.len() > 10 {
            let (p50, p99, max, min) = stats(&delays[5..]);
            println!(
                "  without the first 5 frames: p50 {p50:.1} ms  p99 {p99:.1} ms  max {max:.1} ms  min {min:.1} ms"
            );
        }
    }
    if let Some(path) = out_path {
        let mut w = hound::WavWriter::create(
            &path,
            hound::WavSpec {
                channels: 1,
                sample_rate: out_rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        for v in &out {
            w.write_sample((v.clamp(-1.0, 1.0) * 32767.0) as i16)?;
        }
        w.finalize()?;
        println!("wrote {path}");
    }
    Ok(())
}
