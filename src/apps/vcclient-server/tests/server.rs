//! サーバの結合テスト。127.0.0.1 の空きポートでプロセス内に立て、本物の HTTP / WebSocket で話す。
//! モデルは環境変数 RVCN_TEST_ASSETS が指すフォルダから読む (その下に `models/rvc/test_voice_v2_*.pth`、
//! `downloads/hf/hubert_base.pt`、`downloads/hf/rmvpe.pt` を置く。`index/test_10k.index` は任意)。無ければスキップする。
//! データは target/tmp の下。音声デバイスは使わない。
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use server_core::{ServerCore, ServerCoreOptions};
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};
use tokio_tungstenite::tungstenite::{self, Message, client::IntoClientRequest};
use vcclient_server::ServerConfig;

/// この OS のビルドに入っていないバックエンド (「使えないバックエンドは断る」の確認用)。
const UNAVAILABLE_BACKEND: &str = if cfg!(target_os = "macos") {
    "directml"
} else {
    "metal"
};

fn assets() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("RVCN_TEST_ASSETS")?);
    dir.join("downloads/hf/hubert_base.pt")
        .is_file()
        .then_some(dir)
}

fn data_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("server-{name}-{}", std::process::id()))
}

/// エンジンを動かすテストは 1 つずつ走らせる (処理時間の期限を見る検査があり、並走すると CPU の取り合いで落ちる)。
static ENGINE_TESTS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct Server {
    addr: SocketAddr,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl Server {
    async fn start(name: &str, assets: &PathBuf, cfg: ServerConfig) -> Server {
        let data = data_dir(name);
        let _ = std::fs::remove_dir_all(&data);
        Server::open(data, assets, cfg).await
    }
    /// 既にあるデータディレクトリで立てる (再起動の再現)。
    async fn open(data: PathBuf, assets: &PathBuf, cfg: ServerConfig) -> Server {
        let server_core = ServerCore::new(ServerCoreOptions {
            data_dir: data,
            hubert: assets.join("downloads/hf/hubert_base.pt"),
            rmvpe: assets.join("downloads/hf/rmvpe.pt"),
            astraf0: Some(assets.join("downloads/hf/astraf0.pt")),
            causal_hubert: None,
            cache_dir: None,
            device_rate: 48_000,
            device_period_ms: 10,
            thread_priority: Default::default(),
            process_priority: Default::default(),
            shared: server_core::SharedOptions {
                hubert_explicit: true,
                rmvpe_explicit: true,
                ..Default::default()
            },
            all_audio_devices: false,
        })
        .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            vcclient_server::serve(listener, Arc::new(server_core), cfg, async {
                let _ = rx.await;
            })
            .await
            .unwrap();
        });
        Server {
            addr,
            stop: Some(tx),
            task: Some(task),
        }
    }
    async fn shutdown(mut self) {
        let _ = self.stop.take().unwrap().send(());
        let _ = tokio::time::timeout(Duration::from_secs(10), self.task.take().unwrap()).await;
    }
}

/// 最小限の HTTP/1.1 クライアント (Connection: close)。
fn http_raw(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> (u16, Value) {
    let (status, _, body) = http_bytes(addr, method, path, headers, body);
    (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
}

/// 応答のヘッダ (小文字の名前: 値) と本文をそのまま返す版。
fn http_bytes(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> (u16, Vec<(String, String)>, Vec<u8>) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nConnection: close\r\nContent-Length: {}\r\n",
        body.len()
    );
    if !headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("host")) {
        head.push_str(&format!("Host: 127.0.0.1:{}\r\n", addr.port()));
    }
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    s.write_all(head.as_bytes()).unwrap();
    // 上限超過のときはサーバが本文の途中で応答して閉じることがあるので、書き込みの失敗は無視して応答を読む
    let _ = s.write_all(body);
    let mut buf = Vec::new();
    let _ = s.read_to_end(&mut buf);
    let split = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| panic!("bad response: {:?}", String::from_utf8_lossy(&buf)));
    let head = String::from_utf8_lossy(&buf[..split]).into_owned();
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .unwrap_or_else(|| panic!("bad response: {head:?}"));
    let headers = head
        .lines()
        .skip(1)
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    (status, headers, buf[split + 4..].to_vec())
}

/// faiss の IndexIVFFlat (IVF1,Flat、L2) の書式どおりのファイルを作る。`ntotal` はヘッダとリスト表に書く本数、
/// `stored` は実際に入れる本数 (違えば「途中で切れたファイル」になる)。ベクトルは決まった擬似乱数。
fn fake_index(fourcc: &[u8; 4], d: i32, ntotal: i64, stored: usize) -> Vec<u8> {
    let header = |v: &mut Vec<u8>, cc: &[u8; 4], n: i64| {
        v.extend_from_slice(cc);
        v.extend_from_slice(&d.to_le_bytes());
        v.extend_from_slice(&n.to_le_bytes());
        v.extend_from_slice(&(1i64 << 20).to_le_bytes());
        v.extend_from_slice(&(1i64 << 20).to_le_bytes());
        v.push(1); // is_trained
        v.extend_from_slice(&1i32.to_le_bytes()); // METRIC_L2
    };
    let mut seed = 12345u32;
    let mut floats = |v: &mut Vec<u8>, n: usize| {
        for _ in 0..n {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            v.extend_from_slice(&((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5).to_le_bytes());
        }
    };
    let mut v = Vec::new();
    header(&mut v, fourcc, ntotal);
    v.extend_from_slice(&1u64.to_le_bytes()); // nlist
    v.extend_from_slice(&1u64.to_le_bytes()); // nprobe
    header(&mut v, b"IxF2", 1); // 粗い量子化器: 重心 1 個
    v.extend_from_slice(&768u64.to_le_bytes());
    floats(&mut v, 768);
    v.push(0); // direct map なし
    v.extend_from_slice(&0u64.to_le_bytes());
    v.extend_from_slice(b"ilar");
    v.extend_from_slice(&1u64.to_le_bytes());
    v.extend_from_slice(&(768u64 * 4).to_le_bytes());
    v.extend_from_slice(b"full");
    v.extend_from_slice(&1u64.to_le_bytes());
    v.extend_from_slice(&(ntotal as u64).to_le_bytes());
    floats(&mut v, stored * 768);
    for i in 0..stored as i64 {
        v.extend_from_slice(&i.to_le_bytes());
    }
    v
}

async fn send(
    addr: SocketAddr,
    method: &'static str,
    path: &str,
    headers: Vec<(&'static str, String)>,
    body: Vec<u8>,
) -> (u16, Vec<(String, String)>, Vec<u8>) {
    let path = path.to_string();
    tokio::task::spawn_blocking(move || {
        let h: Vec<(&str, &str)> = headers.iter().map(|(k, v)| (*k, v.as_str())).collect();
        http_bytes(addr, method, &path, &h, &body)
    })
    .await
    .unwrap()
}

fn json_of(r: &(u16, Vec<(String, String)>, Vec<u8>)) -> Value {
    serde_json::from_slice(&r.2).unwrap_or(Value::Null)
}

async fn http(
    addr: SocketAddr,
    method: &'static str,
    path: &str,
    body: Option<Value>,
) -> (u16, Value) {
    let path = path.to_string();
    tokio::task::spawn_blocking(move || {
        let bytes = body.map(|b| b.to_string().into_bytes()).unwrap_or_default();
        http_raw(
            addr,
            method,
            &path,
            &[("Content-Type", "application/json")],
            &bytes,
        )
    })
    .await
    .unwrap()
}

fn tone(n: usize, f: f32) -> Vec<f32> {
    (0..n)
        .map(|i| 0.25 * (i as f32 * f).sin() * (0.6 + 0.4 * (i as f32 * 0.0011).sin()))
        .collect()
}

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn ws_audio(addr: SocketAddr, hello: Value) -> (Ws, Value) {
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws/audio"))
        .await
        .unwrap();
    ws.send(Message::Text(hello.to_string())).await.unwrap();
    let ready = match ws.next().await.unwrap().unwrap() {
        Message::Text(t) => serde_json::from_str::<Value>(&t).unwrap(),
        other => panic!("unexpected {other:?}"),
    };
    (ws, ready)
}

/// (seq, n, input_end, dropped, samples as f32)
fn parse_frame(bytes: &[u8], i16_format: bool) -> (u32, usize, u64, u64, Vec<f32>) {
    let seq = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let n = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let input_end = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let dropped = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let pcm = &bytes[24..];
    let samples: Vec<f32> = if i16_format {
        pcm.chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect()
    } else {
        pcm.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    assert_eq!(samples.len(), n);
    (seq, n, input_end, dropped, samples)
}

async fn next_frame(ws: &mut Ws, i16_format: bool) -> (u32, usize, u64, u64, Vec<f32>) {
    loop {
        match tokio::time::timeout(Duration::from_secs(30), ws.next())
            .await
            .expect("timeout waiting for audio")
            .unwrap()
            .unwrap()
        {
            Message::Binary(b) => return parse_frame(&b, i16_format),
            Message::Text(_) | Message::Ping(_) | Message::Pong(_) => {}
            other => panic!("unexpected {other:?}"),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rest_flow_and_websocket_audio() {
    let Some(a) = assets() else { return };
    let _serial = ENGINE_TESTS.lock().await;
    let srv = Server::start(
        "flow",
        &a,
        ServerConfig {
            import_dirs: vec![a.join("models/rvc")],
            ..ServerConfig::default()
        },
    )
    .await;
    let addr = srv.addr;

    // --- info / 空の一覧 / 誤った要求
    let (code, info) = http(addr, "GET", "/api/v1/info", None).await;
    assert_eq!(code, 200);
    // OS と、勧めるバックエンド (使えるものの中から選ばれる)。設定の初期値は全 OS で cpu
    assert_eq!(info["os"], std::env::consts::OS, "{info}");
    assert_eq!(info["default_backend"], "cpu");
    // 軽量化モード 2 は、因果的 HuBERT の場所を明示していなければ選べる (選んだときに自動で取得する。
    // ここでは自動取得が無効なので取得しない)。取得の状態は status.shared_models.causal_huberts に出る
    assert_eq!(
        info["lite2"],
        json!({"available": true, "reason": null, "message": null})
    );
    let (code, r) = http(
        addr,
        "PATCH",
        "/api/v1/settings",
        Some(json!({"lite_mode": "lite2"})),
    )
    .await;
    assert_eq!(code, 200, "{r}");
    let (_, st) = http(addr, "GET", "/api/v1/status", None).await;
    let files = st["shared_models"]["causal_huberts"]
        .as_array()
        .unwrap_or_else(|| panic!("{st}"));
    assert!(
        files
            .iter()
            .any(|f| f["name"] == "lite2" && f["state"] == "missing"),
        "{st}"
    );
    let (code, _) = http(
        addr,
        "PATCH",
        "/api/v1/settings",
        Some(json!({"lite_mode": "original"})),
    )
    .await;
    assert_eq!(code, 200);
    // 取得元の一覧に、因果的 HuBERT も並ぶ
    let sources = info["shared_model_files"]["sources"].as_array().unwrap();
    let url = format!(
        "{}/resolve/{}/v3/causal_hubert/contentvec_causal_2a.pt",
        server_core::shared::CAUSAL_HUBERT_REPOSITORY,
        server_core::shared::CAUSAL_HUBERT_REVISION
    );
    assert!(sources.iter().any(|s| s["url"] == url.as_str()), "{info}");
    let recommended = info["recommended_backend"].as_str().unwrap().to_string();
    assert!(
        info["backends"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b["name"] == recommended.as_str() && b["available"] == true),
        "{info}"
    );
    assert!(info["priority"]["conversion_thread"].is_string());
    // GPU キャッシュ: 空の状態。上限は既定の 4 GB
    assert_eq!(info["gpu_cache"]["bytes"], 0, "{info}");
    let (code, c) = http(addr, "GET", "/api/v1/cache", None).await;
    assert_eq!(code, 200);
    assert_eq!(
        (
            c["cache"]["total_bytes"].as_u64(),
            c["cache"]["max_bytes"].as_u64()
        ),
        (Some(0), Some(4 << 30)),
        "{c}"
    );
    let (code, c) = http(addr, "DELETE", "/api/v1/cache", None).await;
    assert_eq!(code, 200);
    assert_eq!(c["removed"]["entries"], json!([]), "{c}");
    // 共用モデル: テストでは場所を明示しているので ready。取得元 (URL、SHA-256、ライセンス) が見える
    let (code, sm) = http(addr, "GET", "/api/v1/shared-models", None).await;
    assert_eq!(code, 200);
    let sm = &sm["shared_models"];
    assert_eq!(sm["status"]["hubert"]["state"], "ready", "{sm}");
    assert_eq!(sm["auto_download"], false);
    assert_eq!(sm["license"], "MIT");
    assert!(
        sm["sources"][0]["url"]
            .as_str()
            .unwrap()
            .starts_with("https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da0"),
        "{sm}"
    );
    assert_eq!(sm["sources"][1]["sha256"].as_str().unwrap().len(), 64);
    assert_eq!(
        info["shared_model_files"]["sources"][0]["bytes"],
        189_507_909
    );
    // 停止中はスリープを抑止していない
    let (_, st) = http(addr, "GET", "/api/v1/status", None).await;
    assert_eq!(st["sleep_inhibited"], false, "{st}");
    // プロセスの優先度: 既定は auto。Windows 以外では何もせず、実際の値は normal のまま
    assert_eq!(info["priority"]["process_mode"], "auto");
    #[cfg(not(windows))]
    assert_eq!(info["priority"]["process"], "normal");
    assert_eq!(code, 200);
    assert_eq!(
        info["backends"][0],
        json!({"name": "cpu", "available": true, "packaged": true, "reason": ""})
    );
    assert_eq!(info["backends"].as_array().unwrap().len(), 5);
    assert_eq!(
        http(addr, "GET", "/api/v1/models", None).await.1["models"],
        json!([])
    );
    let (code, e) = http(addr, "GET", "/api/v1/nope", None).await;
    assert_eq!(
        (code, e["error"]["code"].as_str()),
        (404, Some("not_found"))
    );
    let (code, e) = http(addr, "POST", "/api/v1/start", None).await;
    assert_eq!((code, e["error"]["code"].as_str()), (409, Some("conflict"))); // モデル未選択
    assert_eq!(
        info["capabilities"],
        json!({"index": true, "protect": true, "icon": true, "exclusive_mode": cfg!(windows)})
    );
    assert_eq!(
        info["defaults"]["model"],
        json!({"pitch_shift": 0.0, "index_ratio": 0.0, "chunk_sec": 0.08, "context_sec": 0.4, "speaker_id": 0, "protect": 0.5})
    );
    let (code, e) = http(
        addr,
        "PATCH",
        "/api/v1/settings",
        Some(json!({"crossfade_sec": 0.045})),
    )
    .await;
    assert_eq!(
        (code, e["error"]["code"].as_str()),
        (400, Some("invalid_argument"))
    );
    // モデル未選択の間、モデルごとの項目は 409 (保存先が無い)。GET は model: null
    let (code, e) = http(
        addr,
        "PATCH",
        "/api/v1/settings",
        Some(json!({"pitch_shift": 1})),
    )
    .await;
    assert_eq!((code, e["error"]["code"].as_str()), (409, Some("conflict")));
    let (_, g) = http(addr, "GET", "/api/v1/settings", None).await;
    assert_eq!(
        (
            g["settings"]["model_id"].is_null(),
            g["settings"]["model"].is_null(),
            g["settings"]["global"]["backend"].as_str()
        ),
        (true, true, Some("cpu"))
    );
    let (code, e) = http(
        addr,
        "PATCH",
        "/api/v1/settings",
        Some(json!({"backend": UNAVAILABLE_BACKEND})),
    )
    .await;
    assert_eq!(
        (code, e["error"]["code"].as_str()),
        (422, Some("unsupported"))
    );

    // --- (i) 取り込み (アップロード / サーバ側パス) → 編集 → 選択 → 開始 → 状態 → 停止
    let bytes = std::fs::read(a.join("models/rvc/test_voice_v2_40k_nof0.pth")).unwrap();
    let (code, up) = tokio::task::spawn_blocking(move || {
        http_raw(
            addr,
            "POST",
            "/api/v1/models/upload?name=uploaded",
            &[("Content-Type", "application/octet-stream")],
            &bytes,
        )
    })
    .await
    .unwrap();
    assert_eq!(code, 201, "{up}");
    assert_eq!(
        (
            up["model"]["id"].as_str(),
            up["model"]["sample_rate"].as_u64(),
            up["model"]["has_f0"].as_bool()
        ),
        (Some("uploaded"), Some(40000), Some(false))
    );
    let path = a.join("models/rvc/test_voice_v2_48k.pth");
    let (code, imp) = http(
        addr,
        "POST",
        "/api/v1/models",
        Some(json!({"path": path, "name": "By Path 48k"})),
    )
    .await;
    assert_eq!(code, 201, "{imp}");
    assert_eq!(
        (
            imp["model"]["id"].as_str(),
            imp["model"]["sample_rate"].as_u64(),
            imp["model"]["has_f0"].as_bool()
        ),
        (Some("by-path-48k"), Some(48000), Some(true))
    );
    // 許可された場所の外 / 存在しないファイル / モデルでないファイル
    let (code, e) = http(
        addr,
        "POST",
        "/api/v1/models",
        Some(json!({"path": a.join("downloads/hf/rmvpe.pt")})),
    )
    .await;
    assert_eq!(
        (code, e["error"]["code"].as_str()),
        (403, Some("forbidden"))
    );
    let (code, e) = http(
        addr,
        "POST",
        "/api/v1/models",
        Some(json!({"path": a.join("models/rvc/../../downloads/hf/rmvpe.pt")})),
    )
    .await;
    assert_eq!(
        (code, e["error"]["code"].as_str()),
        (403, Some("forbidden"))
    );
    let (code, _) = http(
        addr,
        "POST",
        "/api/v1/models",
        Some(json!({"path": "/no/such/file.pth"})),
    )
    .await;
    assert_eq!(code, 404);
    let (code, e) = tokio::task::spawn_blocking(move || {
        http_raw(
            addr,
            "POST",
            "/api/v1/models/upload?name=junk",
            &[],
            b"this is not a model",
        )
    })
    .await
    .unwrap();
    assert_eq!(
        (code, e["error"]["code"].as_str()),
        (400, Some("invalid_argument"))
    );
    // id にパスを混ぜても外には出られない
    for bad in [
        "/api/v1/models/..%2F..%2Fstate.json",
        "/api/v1/models/a%2Fb",
        "/api/v1/models/%2E%2E",
    ] {
        let (code, _) = http(addr, "DELETE", bad, None).await;
        assert!(code == 400 || code == 404, "{bad}: {code}");
    }
    let (code, m) = http(
        addr,
        "PATCH",
        "/api/v1/models/uploaded",
        Some(json!({"name": "Renamed", "description": "test"})),
    )
    .await;
    assert_eq!((code, m["model"]["name"].as_str()), (200, Some("Renamed")));
    assert_eq!(
        http(addr, "GET", "/api/v1/models", None).await.1["models"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    assert_eq!(
        (
            m["model"]["has_index"].as_bool(),
            m["model"]["has_icon"].as_bool(),
            m["model"]["icon_rev"].as_u64()
        ),
        (Some(false), Some(false), Some(0))
    );
    assert_eq!(m["model"]["settings"]["chunk_sec"], json!(0.08));
    let (code, r) = http(
        addr,
        "PATCH",
        "/api/v1/settings",
        Some(json!({"threads": 2})),
    )
    .await;
    assert_eq!((code, &r["applied"]), (200, &json!({"threads": "rebuild"})));
    let (code, r) = http(addr, "POST", "/api/v1/models/uploaded/select", None).await;
    assert_eq!(
        (code, r["selected"].as_str(), r["status"]["state"].as_str()),
        (200, Some("uploaded"), Some("stopped"))
    );
    assert_eq!(
        (
            r["settings"]["model_id"].as_str(),
            &r["settings"]["model"]["pitch_shift"],
            r["settings"]["global"]["threads"].as_u64()
        ),
        (Some("uploaded"), &json!(0.0), Some(2))
    );
    let (code, r) = http(
        addr,
        "PUT",
        "/api/v1/route",
        Some(json!({"input": "ws", "output": "ws"})),
    )
    .await;
    assert_eq!((code, r["route"]["input"].as_str()), (200, Some("ws")));
    // 排他モードの指定はどの OS でも受け付けて保存する (使うのは Windows だけ)。既定は無効。真偽値以外は断る
    assert_eq!(
        (
            &r["route"]["input_exclusive"],
            &r["route"]["output_exclusive"]
        ),
        (&json!(false), &json!(false))
    );
    let (code, r) = http(
        addr,
        "PUT",
        "/api/v1/route",
        Some(json!({"input_exclusive": true})),
    )
    .await;
    assert_eq!(
        (
            code,
            &r["route"]["input_exclusive"],
            &r["route"]["output_exclusive"]
        ),
        (200, &json!(true), &json!(false))
    );
    assert_eq!(r["status"]["input_exclusive"], Value::Null);
    let (code, _) = http(
        addr,
        "PUT",
        "/api/v1/route",
        Some(json!({"output_exclusive": "yes"})),
    )
    .await;
    assert_eq!(code, 400);
    let (code, r) = http(
        addr,
        "PUT",
        "/api/v1/route",
        Some(json!({"input_exclusive": false})),
    )
    .await;
    assert_eq!((code, &r["route"]["input_exclusive"]), (200, &json!(false)));
    let (code, r) = http(addr, "PUT", "/api/v1/route", Some(json!({"input": "line"}))).await;
    assert_eq!(
        (code, r["error"]["code"].as_str()),
        (400, Some("invalid_argument"))
    );
    let (code, r) = http(addr, "POST", "/api/v1/start?wait_ms=60000", None).await;
    assert_eq!(
        (code, r["settled"].as_bool(), r["status"]["state"].as_str()),
        (200, Some(true), Some("running")),
        "{r}"
    );
    assert_eq!(r["status"]["engine"]["sample_rate"], 40000);
    assert!(r["status"]["engine"]["build_ms"].as_f64().unwrap() > 0.0);

    // --- 状態通知
    let (mut events, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws/events"))
        .await
        .unwrap();
    let first = match events.next().await.unwrap().unwrap() {
        Message::Text(t) => serde_json::from_str::<Value>(&t).unwrap(),
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(
        (
            first["type"].as_str(),
            first["state"].as_str(),
            first["model"].as_str()
        ),
        (Some("status"), Some("running"), Some("uploaded"))
    );

    // --- (iii) WS 入力 → WS 出力。16 kHz f32 で送りモデルのレートで受けると、同じエンジンに同じブロック列を渡した結果とビット一致
    let (mut ws, ready) = ws_audio(
        addr,
        json!({"type": "hello", "sample_rate": 16000, "format": "f32", "out_sample_rate": 40000}),
    )
    .await;
    assert_eq!(
        (
            ready["type"].as_str(),
            ready["chunk_sec"].as_f64(),
            ready["out_format"].as_str()
        ),
        (Some("ready"), Some(0.08), Some("f32"))
    );
    // (v) 2 つ目の音声接続は断られる (HTTP 409)
    match tokio_tungstenite::connect_async(format!("ws://{addr}/ws/audio")).await {
        Err(tungstenite::Error::Http(resp)) => assert_eq!(resp.status(), 409),
        other => panic!(
            "second audio connection was not rejected: {:?}",
            other.map(|_| ())
        ),
    }
    let input = tone(1280 * 5, 0.05);
    let mut reference = rvcn::Engine::new(&rvcn::Config {
        synth: a.join("models/rvc/test_voice_v2_40k_nof0.pth"),
        hubert: a.join("downloads/hf/hubert_base.pt"),
        rmvpe: None,
        threads: 2,
        ..rvcn::Config::default()
    })
    .unwrap();
    // 塊の大きさは自由: 1 ブロック (1280) を 700 + 580 に分けて送る
    for (i, block) in input.chunks(1280).enumerate() {
        for part in [&block[..700], &block[700..]] {
            let bytes: Vec<u8> = part.iter().flat_map(|v| v.to_le_bytes()).collect();
            ws.send(Message::Binary(bytes)).await.unwrap();
        }
        let (seq, n, input_end, dropped, samples) = next_frame(&mut ws, false).await;
        assert_eq!(
            (seq as usize, n, input_end as usize, dropped),
            (i, 3200, (i + 1) * 1280, 0)
        );
        assert_eq!(
            samples,
            reference.process(block).unwrap(),
            "block {i} differs from the offline conversion"
        );
    }
    // ping → pong
    ws.send(Message::Text(json!({"type": "ping", "t": 123}).to_string()))
        .await
        .unwrap();
    match ws.next().await.unwrap().unwrap() {
        Message::Text(t) => assert_eq!(
            serde_json::from_str::<Value>(&t).unwrap(),
            json!({"type": "pong", "t": 123})
        ),
        other => panic!("unexpected {other:?}"),
    }
    let st = http(addr, "GET", "/api/v1/status", None).await.1;
    assert_eq!(
        (
            st["perf"]["blocks"].as_u64(),
            st["ws"]["in_sample_rate"].as_u64()
        ),
        (Some(5), Some(16000))
    );
    // 期限 (1 ブロック 80 ms) に間に合ったかは PC の速さで変わるので、値があることだけを見る
    assert!(st["perf"]["deadline_misses"].is_u64(), "{st}");
    assert!(
        st["input_level_db"].as_f64().unwrap() > -40.0
            && st["perf"]["proc_ms_p50"].as_f64().unwrap() > 0.0
    );
    ws.close(None).await.unwrap();
    drop(ws);

    // --- (iv) 動作中のモデル切り替え (40k F0 なし → 48k F0 あり)。その後 48 kHz i16 のクライアントで流す
    let (code, r) = http(
        addr,
        "POST",
        "/api/v1/models/by-path-48k/select?wait_ms=60000",
        None,
    )
    .await;
    assert_eq!(
        (code, r["settled"].as_bool(), r["status"]["state"].as_str()),
        (200, Some(true), Some("running")),
        "{r}"
    );
    assert_eq!(
        (
            r["status"]["engine"]["sample_rate"].as_u64(),
            r["status"]["engine"]["has_f0"].as_bool()
        ),
        (Some(48000), Some(true))
    );
    // 前の接続が閉じ切るのを待ってつなぐ
    let mut tries = 0;
    let (mut ws, ready) = loop {
        match tokio_tungstenite::connect_async(format!("ws://{addr}/ws/audio")).await {
            Ok((mut ws, _)) => {
                ws.send(Message::Text(
                    json!({"type": "hello", "sample_rate": 48000, "format": "i16"}).to_string(),
                ))
                .await
                .unwrap();
                let ready = match ws.next().await.unwrap().unwrap() {
                    Message::Text(t) => serde_json::from_str::<Value>(&t).unwrap(),
                    other => panic!("unexpected {other:?}"),
                };
                break (ws, ready);
            }
            Err(_) if tries < 50 => {
                tries += 1;
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            Err(e) => panic!("{e}"),
        }
    };
    assert_eq!(
        (
            ready["out_sample_rate"].as_u64(),
            ready["out_format"].as_str()
        ),
        (Some(48000), Some("i16"))
    );
    let pcm: Vec<u8> = tone(3840 * 3, 0.02)
        .iter()
        .flat_map(|v| ((v * 32767.0) as i16).to_le_bytes())
        .collect();
    for chunk in pcm.chunks(1000) {
        ws.send(Message::Binary(chunk.to_vec())).await.unwrap();
    }
    let mut peak = 0f32;
    for i in 0..3 {
        let (seq, n, input_end, _, samples) = next_frame(&mut ws, true).await;
        assert_eq!((seq, n, input_end), (i, 3840, (i as u64 + 1) * 3840));
        peak = samples.iter().fold(peak, |a, v| a.max(v.abs()));
    }
    assert!(peak > 0.001, "converted audio is silent");
    // 周波数変換はエンジン (コア API) の中で行われ、その遅延と時間が状態に出る
    let (_, st) = http(addr, "GET", "/api/v1/status", None).await;
    let eng = &st["engine"];
    assert_eq!(
        (
            eng["sample_rate"].as_u64(),
            eng["in_sample_rate"].as_u64(),
            eng["out_sample_rate"].as_u64()
        ),
        (Some(48000), Some(48000), Some(48000)),
        "{st}"
    );
    let (latency, delay) = (
        eng["latency_sec"].as_f64().unwrap(),
        eng["resample_delay_sec"].as_f64().unwrap(),
    );
    // 48 kHz → 16 kHz の変換だけが入る (出力はモデルのレートと同じなので変換なし)
    assert!(
        (delay - 0.004).abs() < 1e-9 && (latency - 0.064).abs() < 1e-9,
        "{st}"
    );
    // 秒の値は 1 µs に丸めて出す (0.06560000000000001 のような表示にしない)
    assert_eq!(eng["latency_sec"].to_string(), "0.064", "{st}");
    assert!(
        st["perf"]["resample_ms_last"].as_f64().unwrap() > 0.0,
        "{st}"
    );
    // 即時の設定変更 (ピッチ) と、サンプル数が半端なバイナリ
    let (code, r) = http(
        addr,
        "PATCH",
        "/api/v1/settings?wait_ms=5000",
        Some(json!({"pitch_shift": 5})),
    )
    .await;
    assert_eq!(
        (code, &r["applied"], r["rebuild"].as_bool()),
        (200, &json!({"pitch_shift": "immediate"}), Some(false))
    );
    assert_eq!(r["settings"]["model"]["pitch_shift"], json!(5.0));
    ws.send(Message::Binary(vec![0u8; 3])).await.unwrap();
    let mut saw_error = false;
    while let Ok(Some(Ok(m))) = tokio::time::timeout(Duration::from_secs(5), ws.next()).await {
        if let Message::Text(t) = m {
            saw_error |= serde_json::from_str::<Value>(&t).unwrap()["type"] == "error";
        }
    }
    assert!(saw_error);

    // --- 経路: 無いデバイスへ切り替えるとエラー状態 (サーバは動き続ける)。ws に戻して再開できる
    let (code, r) = http(
        addr,
        "PUT",
        "/api/v1/route?wait_ms=60000",
        Some(json!({"input": "mic", "input_device": "no-such-device-xyz"})),
    )
    .await;
    assert_eq!(
        (code, r["status"]["state"].as_str()),
        (200, Some("error")),
        "{r}"
    );
    assert!(
        r["status"]["last_error"]
            .as_str()
            .unwrap()
            .contains("audio route")
    );
    http(
        addr,
        "PUT",
        "/api/v1/route",
        Some(json!({"input": "ws", "input_device": null})),
    )
    .await;
    let (_, r) = http(addr, "POST", "/api/v1/start?wait_ms=60000", None).await;
    assert_eq!(r["status"]["state"], "running");

    // --- 停止、削除
    let (code, r) = http(addr, "POST", "/api/v1/stop?wait_ms=10000", None).await;
    assert_eq!(
        (code, r["status"]["state"].as_str()),
        (200, Some("stopped"))
    );
    let (code, r) = http(addr, "DELETE", "/api/v1/models/by-path-48k", None).await;
    assert_eq!(
        (code, r["deleted"].as_bool(), r["status"]["model"].is_null()),
        (200, Some(true), true)
    );
    assert_eq!(
        http(addr, "DELETE", "/api/v1/models/by-path-48k", None)
            .await
            .0,
        404
    );
    assert_eq!(
        http(addr, "GET", "/api/v1/models", None).await.1["models"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    drop(events);
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn origin_host_token_and_upload_limit() {
    let Some(a) = assets() else { return };
    // GUI のファイルの置き場 (--web-dir 相当)
    let web =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("web-{}", std::process::id()));
    std::fs::create_dir_all(web.join("assets")).unwrap();
    std::fs::write(web.join("index.html"), "<!doctype html><title>gui</title>").unwrap();
    std::fs::write(web.join("assets/app.js"), "console.log(1)").unwrap();
    let cfg = ServerConfig {
        allowed_origins: vec!["https://app.example".into()],
        token: Some("s3cret".into()),
        max_upload_bytes: 4096,
        web_dir: Some(web.clone()),
        ..ServerConfig::default()
    };
    let srv = Server::start("guard", &a, cfg).await;
    let addr = srv.addr;
    // 画面のファイル: トークンなしで読める (API は要る)。無いパスは index.html、ディレクトリの外へは出られない
    {
        let get = |path: &'static str| {
            tokio::task::spawn_blocking(move || http_raw(addr, "GET", path, &[], b""))
        };
        assert_eq!(get("/").await.unwrap().0, 200);
        assert_eq!(get("/assets/app.js").await.unwrap().0, 200);
        assert_eq!(get("/some/screen").await.unwrap().0, 200); // 画面側のルーティング用
        assert_eq!(get("/assets/none.js").await.unwrap().0, 404);
        assert_eq!(get("/../Cargo.toml").await.unwrap().0, 404);
        assert_eq!(get("/assets/%2e%2e/index.html").await.unwrap().0, 404);
        assert_eq!(get("/api/v1/nothing").await.unwrap().0, 401);
        // 別オリジンの画面 (Tauri) からの事前確認: 許可したオリジンにだけ答える
        let preflight = |origin: &'static str| {
            tokio::task::spawn_blocking(move || {
                http_raw(
                    addr,
                    "OPTIONS",
                    "/api/v1/settings",
                    &[
                        ("Origin", origin),
                        ("Access-Control-Request-Method", "PATCH"),
                        (
                            "Access-Control-Request-Headers",
                            "authorization,content-type",
                        ),
                    ],
                    b"",
                )
            })
        };
        assert_eq!(preflight("tauri://localhost").await.unwrap().0, 204);
        assert_eq!(preflight("https://evil.example").await.unwrap().0, 403);
    }
    let _ = std::fs::remove_dir_all(&web);
    let call = move |headers: Vec<(&'static str, String)>, path: &'static str| async move {
        tokio::task::spawn_blocking(move || {
            let h: Vec<(&str, &str)> = headers.iter().map(|(k, v)| (*k, v.as_str())).collect();
            http_raw(addr, "GET", path, &h, b"")
        })
        .await
        .unwrap()
    };
    let auth = ("Authorization", "Bearer s3cret".to_string());
    // トークン
    assert_eq!(call(vec![], "/api/v1/status").await.0, 401);
    assert_eq!(
        call(
            vec![("Authorization", "Bearer wrong!".into())],
            "/api/v1/status"
        )
        .await
        .0,
        401
    );
    assert_eq!(call(vec![auth.clone()], "/api/v1/status").await.0, 200);
    assert_eq!(call(vec![], "/api/v1/status?token=s3cret").await.0, 200);
    // Origin: 無し (ブラウザ以外) は可。自分自身・Tauri・許可リストは可。それ以外は 403
    let own = format!("http://127.0.0.1:{}", addr.port());
    for (origin, expect) in [
        (own.as_str(), 200),
        ("tauri://localhost", 200),
        ("https://app.example", 200),
        ("https://evil.example", 403),
        ("null", 403),
    ] {
        let (code, body) = call(
            vec![auth.clone(), ("Origin", origin.to_string())],
            "/api/v1/status",
        )
        .await;
        assert_eq!(code, expect, "origin {origin}: {body}");
    }
    // Host: ループバックで待ち受け中は localhost 系だけ (DNS リバインディング対策)
    assert_eq!(
        call(
            vec![auth.clone(), ("Host", "evil.example:80".into())],
            "/api/v1/status"
        )
        .await
        .0,
        403
    );
    assert_eq!(
        call(
            vec![auth.clone(), ("Host", format!("localhost:{}", addr.port()))],
            "/api/v1/status"
        )
        .await
        .0,
        200
    );
    // WebSocket も同じ検査を通る
    let mut req = format!("ws://{addr}/ws/events?token=s3cret")
        .into_client_request()
        .unwrap();
    req.headers_mut()
        .insert("Origin", "https://evil.example".parse().unwrap());
    match tokio_tungstenite::connect_async(req).await {
        Err(tungstenite::Error::Http(resp)) => assert_eq!(resp.status(), 403),
        other => panic!(
            "cross-origin websocket was not rejected: {:?}",
            other.map(|_| ())
        ),
    }
    match tokio_tungstenite::connect_async(format!("ws://{addr}/ws/audio")).await {
        Err(tungstenite::Error::Http(resp)) => assert_eq!(resp.status(), 401),
        other => panic!(
            "websocket without token was not rejected: {:?}",
            other.map(|_| ())
        ),
    }
    assert!(
        tokio_tungstenite::connect_async(format!("ws://{addr}/ws/events?token=s3cret"))
            .await
            .is_ok()
    );
    // アップロードの上限 (4096 バイト) と、パス指定の取り込み (--import-dir なし → 不可)
    let (code, e) = tokio::task::spawn_blocking(move || {
        http_raw(
            addr,
            "POST",
            "/api/v1/models/upload?name=big",
            &[("Authorization", "Bearer s3cret")],
            &vec![0u8; 10_000],
        )
    })
    .await
    .unwrap();
    assert_eq!(
        (code, e["error"]["code"].as_str()),
        (413, Some("too_large")),
        "{e}"
    );
    let (code, e) = tokio::task::spawn_blocking(move || {
        http_raw(
            addr,
            "POST",
            "/api/v1/models",
            &[
                ("Authorization", "Bearer s3cret"),
                ("Content-Type", "application/json"),
            ],
            br#"{"path":"/etc/hostname"}"#,
        )
    })
    .await
    .unwrap();
    assert_eq!(
        (code, e["error"]["code"].as_str()),
        (403, Some("forbidden"))
    );
    srv.shutdown().await;
}

/// モデルのスロット: index とアイコンの登録・差し替え・削除・検査、設定の自動保存、モデル切り替えでの入れ替わり、再起動後の復元。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn model_slot_files_settings_and_restart() {
    let Some(a) = assets() else { return };
    let _serial = ENGINE_TESTS.lock().await;
    let files = data_dir("slot-files");
    let _ = std::fs::remove_dir_all(&files);
    std::fs::create_dir_all(&files).unwrap();
    let cfg = || ServerConfig {
        import_dirs: vec![a.join("models/rvc"), files.clone()],
        max_index_bytes: 64 << 10,
        max_icon_bytes: 4096,
        ..ServerConfig::default()
    };
    let srv = Server::start("slot", &a, cfg()).await;
    let addr = srv.addr;
    for (m, name) in [("40k_nof0", "one"), ("32k", "two")] {
        let (code, r) = http(
            addr,
            "POST",
            "/api/v1/models",
            Some(
                json!({"path": a.join(format!("models/rvc/test_voice_v2_{m}.pth")), "name": name}),
            ),
        )
        .await;
        assert_eq!(code, 201, "{r}");
    }
    let bin = |b: Vec<u8>| {
        (
            vec![("Content-Type", "application/octet-stream".to_string())],
            b,
        )
    };

    // --- index: アップロード → 差し替え → 検査で落ちる例 → 上限 → サーバ側パス → 削除
    let (h, b) = bin(fake_index(b"IwFl", 768, 4, 4));
    let r = send(addr, "PUT", "/api/v1/models/one/index", h, b).await;
    let m = json_of(&r);
    assert_eq!(
        (
            r.0,
            m["model"]["has_index"].as_bool(),
            m["model"]["index_vectors"].as_u64(),
            m["model"]["index_bytes"].as_u64()
        ),
        (
            200,
            Some(true),
            Some(4),
            Some(fake_index(b"IwFl", 768, 4, 4).len() as u64)
        ),
        "{m}"
    );
    let (h, b) = bin(fake_index(b"IwFl", 768, 2, 2));
    assert_eq!(
        json_of(&send(addr, "PUT", "/api/v1/models/one/index", h, b).await)["model"]["index_vectors"],
        2
    );
    for (what, bytes) in [
        ("dimension", fake_index(b"IwFl", 256, 2, 2)),
        ("type", fake_index(b"IxF2", 768, 2, 2)),
        ("truncated", fake_index(b"IwFl", 768, 100, 2)),
        ("garbage", b"hello".to_vec()),
    ] {
        let (h, b) = bin(bytes);
        let r = send(addr, "PUT", "/api/v1/models/one/index", h, b).await;
        assert_eq!(
            (r.0, json_of(&r)["error"]["code"].as_str()),
            (400, Some("invalid_argument")),
            "{what}"
        );
    }
    let (h, b) = bin(fake_index(b"IwFl", 768, 30, 30)); // 93 KiB > 上限 64 KiB
    let r = send(addr, "PUT", "/api/v1/models/one/index", h, b).await;
    assert_eq!(
        (r.0, json_of(&r)["error"]["code"].as_str()),
        (413, Some("too_large"))
    );
    let (h, b) = bin(fake_index(b"IwFl", 768, 1, 1));
    assert_eq!(
        send(addr, "PUT", "/api/v1/models/nope/index", h, b).await.0,
        404
    );
    // 失敗した差し替えは元の index を残す
    assert_eq!(
        http(addr, "GET", "/api/v1/models/one", None).await.1["model"]["index_vectors"],
        2
    );
    // サーバ側パス (--import-dir の下だけ)
    std::fs::write(files.join("ok.index"), fake_index(b"IwFl", 768, 7, 7)).unwrap();
    let (code, r) = http(
        addr,
        "POST",
        "/api/v1/models/two/index",
        Some(json!({"path": files.join("ok.index")})),
    )
    .await;
    assert_eq!(
        (code, r["model"]["index_vectors"].as_u64()),
        (200, Some(7)),
        "{r}"
    );
    let (code, r) = http(
        addr,
        "POST",
        "/api/v1/models/two/index",
        Some(json!({"path": a.join("downloads/hf/rmvpe.pt")})),
    )
    .await;
    assert_eq!(
        (code, r["error"]["code"].as_str()),
        (403, Some("forbidden"))
    );
    let (code, r) = http(
        addr,
        "POST",
        "/api/v1/models/two/index",
        Some(json!({"path": a.join("models/rvc/test_voice_v2_32k.pth")})),
    )
    .await;
    assert_eq!(
        (code, r["error"]["code"].as_str()),
        (400, Some("invalid_argument"))
    ); // 許可された場所にあるが index ではない
    let (code, r) = http(addr, "DELETE", "/api/v1/models/two/index", None).await;
    assert_eq!(
        (
            code,
            r["model"]["has_index"].as_bool(),
            r["model"]["index_bytes"].as_u64()
        ),
        (200, Some(false), Some(0))
    );
    assert_eq!(
        http(addr, "DELETE", "/api/v1/models/two/index", None)
            .await
            .0,
        404
    );
    // 一時ファイルは残っていない
    let tmp_left = std::fs::read_dir(data_dir("slot").join("tmp"))
        .unwrap()
        .count();
    assert_eq!(tmp_left, 0);

    // --- アイコン: PNG / JPEG / WebP だけ。GET は画像そのもの + 正しい Content-Type + nosniff + ETag
    let png = [
        &[0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A][..],
        &[7u8; 100],
    ]
    .concat();
    let jpeg = [&[0xFFu8, 0xD8, 0xFF, 0xE0][..], &[9u8; 50]].concat();
    assert_eq!(
        send(addr, "GET", "/api/v1/models/one/icon", vec![], vec![])
            .await
            .0,
        404
    );
    // 申告 (Content-Type) は信用しない: image/svg+xml と言って PNG を送っても PNG として扱う
    let r = send(
        addr,
        "PUT",
        "/api/v1/models/one/icon",
        vec![("Content-Type", "image/svg+xml".into())],
        png.clone(),
    )
    .await;
    let m = json_of(&r);
    assert_eq!(
        (
            r.0,
            m["model"]["has_icon"].as_bool(),
            m["model"]["icon_type"].as_str(),
            m["model"]["icon_rev"].as_u64()
        ),
        (200, Some(true), Some("image/png"), Some(1)),
        "{m}"
    );
    let r = send(addr, "GET", "/api/v1/models/one/icon", vec![], vec![]).await;
    let header = |r: &(u16, Vec<(String, String)>, Vec<u8>), name: &str| {
        r.1.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone())
    };
    assert_eq!(
        (
            r.0,
            header(&r, "content-type").as_deref(),
            header(&r, "x-content-type-options").as_deref()
        ),
        (200, Some("image/png"), Some("nosniff"))
    );
    assert_eq!(r.2, png);
    let etag = header(&r, "etag").unwrap();
    let r = send(
        addr,
        "GET",
        "/api/v1/models/one/icon",
        vec![("If-None-Match", etag.clone())],
        vec![],
    )
    .await;
    assert_eq!((r.0, r.2.len()), (304, 0));
    // 差し替えると icon_rev と ETag が変わる
    let r = send(addr, "PUT", "/api/v1/models/one/icon", vec![], jpeg.clone()).await;
    assert_eq!(
        (
            json_of(&r)["model"]["icon_type"].as_str(),
            json_of(&r)["model"]["icon_rev"].as_u64()
        ),
        (Some("image/jpeg"), Some(2))
    );
    let r = send(
        addr,
        "GET",
        "/api/v1/models/one/icon",
        vec![("If-None-Match", etag.clone())],
        vec![],
    )
    .await;
    assert_eq!(
        (
            r.0,
            header(&r, "content-type").as_deref(),
            r.2 == jpeg,
            header(&r, "etag") != Some(etag)
        ),
        (200, Some("image/jpeg"), true, true)
    );
    // SVG・GIF・HTML・上限超過は不可で、元のアイコンが残る
    for (what, bytes, expect) in [
        (
            "svg",
            b"<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>".to_vec(),
            400,
        ),
        ("gif", b"GIF89a\x01\x00\x01\x00".to_vec(), 400),
        (
            "html",
            b"<!doctype html><script>alert(1)</script>".to_vec(),
            400,
        ),
        (
            "big",
            [
                &[0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A][..],
                &vec![0u8; 5000],
            ]
            .concat(),
            413,
        ),
    ] {
        let r = send(
            addr,
            "PUT",
            "/api/v1/models/one/icon",
            vec![("Content-Type", "image/png".into())],
            bytes,
        )
        .await;
        assert_eq!(r.0, expect, "{what}: {}", json_of(&r));
    }
    assert_eq!(
        send(addr, "GET", "/api/v1/models/one/icon", vec![], vec![])
            .await
            .2,
        jpeg
    );
    let (code, r) = http(addr, "DELETE", "/api/v1/models/one/icon", None).await;
    assert_eq!(
        (
            code,
            r["model"]["has_icon"].as_bool(),
            r["model"]["icon_rev"].as_u64()
        ),
        (200, Some(false), Some(3))
    );
    assert_eq!(
        send(addr, "GET", "/api/v1/models/one/icon", vec![], vec![])
            .await
            .0,
        404
    );
    let r = send(addr, "PUT", "/api/v1/models/two/icon", vec![], png.clone()).await;
    assert_eq!(r.0, 200);

    // --- 設定: 入口は PATCH /settings。モデルごとの項目は選択中のモデルに、全体の項目は全体設定に自動保存される
    http(addr, "POST", "/api/v1/models/one/select", None).await;
    let (code, r) = http(addr, "PATCH", "/api/v1/settings", Some(json!({"pitch_shift": 4, "index_ratio": 0.75, "chunk_sec": 0.12, "protect": 0.33, "threads": 3, "output_gain_db": -12}))).await;
    assert_eq!(code, 200, "{r}");
    assert_eq!(
        r["applied"],
        json!({"pitch_shift": "immediate", "index_ratio": "immediate", "chunk_sec": "rebuild", "protect": "immediate", "threads": "rebuild", "output_gain_db": "immediate"})
    );
    assert_eq!(
        r["settings"]["model"],
        json!({"pitch_shift": 4.0, "index_ratio": 0.75, "chunk_sec": 0.12, "context_sec": 0.4, "speaker_id": 0, "protect": 0.33})
    );
    assert_eq!(
        (
            r["settings"]["global"]["threads"].as_u64(),
            r["settings"]["global"]["output_gain_db"].as_f64()
        ),
        (Some(3), Some(-12.0))
    );
    // GET と同じ 2 階層でも送れる。属する側を間違えると 400。無い名前も 400
    let (code, r) = http(
        addr,
        "PATCH",
        "/api/v1/settings",
        Some(json!({"model": {"context_sec": 0.6}, "global": {"sola_sec": 0.02}})),
    )
    .await;
    assert_eq!(
        (code, &r["applied"]),
        (
            200,
            &json!({"context_sec": "rebuild", "sola_sec": "rebuild"})
        )
    );
    for bad in [
        json!({"model": {"threads": 2}}),
        json!({"pitch": 1}),
        json!({"chunk_ms": 80}),
        json!({"chunk_sec": 0.085}),
        json!({"speaker_id": 109}),
    ] {
        assert_eq!(
            http(addr, "PATCH", "/api/v1/settings", Some(bad.clone()))
                .await
                .0,
            400,
            "{bad}"
        );
    }
    // 別のモデルに切り替えると、モデルごとの設定が入れ替わる (全体の設定はそのまま)
    let (_, r) = http(addr, "POST", "/api/v1/models/two/select", None).await;
    assert_eq!(
        r["settings"]["model"],
        json!({"pitch_shift": 0.0, "index_ratio": 0.0, "chunk_sec": 0.08, "context_sec": 0.4, "speaker_id": 0, "protect": 0.5})
    );
    assert_eq!(r["settings"]["global"]["threads"], 3);
    http(
        addr,
        "PATCH",
        "/api/v1/settings",
        Some(json!({"pitch_shift": -3, "speaker_id": 7})),
    )
    .await;
    // 選択中でないモデルの設定は PATCH /models/:id で編集できる (名前・説明と一緒に)
    let (code, r) = http(
        addr,
        "PATCH",
        "/api/v1/models/one",
        Some(json!({"description": "first", "settings": {"speaker_id": 2}})),
    )
    .await;
    assert_eq!(
        (
            code,
            r["model"]["description"].as_str(),
            &r["model"]["settings"]["speaker_id"],
            &r["model"]["settings"]["pitch_shift"]
        ),
        (200, Some("first"), &json!(2), &json!(4.0)),
        "{r}"
    );
    assert_eq!(
        http(
            addr,
            "PATCH",
            "/api/v1/models/one",
            Some(json!({"settings": {"speaker_id": 500}}))
        )
        .await
        .0,
        400
    );
    assert_eq!(
        http(
            addr,
            "PATCH",
            "/api/v1/models/one",
            Some(json!({"default_pitch": 1}))
        )
        .await
        .0,
        400
    );
    // 経路も保存される
    http(
        addr,
        "PUT",
        "/api/v1/route",
        Some(json!({"output": "speaker", "output_device": "some-speaker"})),
    )
    .await;
    let (_, r) = http(addr, "POST", "/api/v1/models/one/select", None).await;
    assert_eq!(
        r["settings"]["model"],
        json!({"pitch_shift": 4.0, "index_ratio": 0.75, "chunk_sec": 0.12, "context_sec": 0.6, "speaker_id": 2, "protect": 0.33})
    );
    http(addr, "POST", "/api/v1/models/two/select", None).await;
    srv.shutdown().await;

    // --- 再起動: 最後に選択したモデル・その設定・全体設定・経路・index / アイコンが残っている。変換は始まっていない
    // (サーバのタスクが終わってserver-core が閉じるまで少し待つ: 設定の書き込みは終了時に書き切られる)
    let data = data_dir("slot");
    let t0 = std::time::Instant::now();
    while !std::fs::read_to_string(data.join("settings.json"))
        .is_ok_and(|t| t.contains("some-speaker") && t.contains("\"two\""))
    {
        assert!(
            t0.elapsed() < Duration::from_secs(10),
            "settings.json was not written"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    let srv = Server::open(data, &a, cfg()).await;
    let addr = srv.addr;
    let (_, g) = http(addr, "GET", "/api/v1/settings", None).await;
    assert_eq!(g["settings"]["model_id"], "two");
    assert_eq!(
        g["settings"]["model"],
        json!({"pitch_shift": -3.0, "index_ratio": 0.0, "chunk_sec": 0.08, "context_sec": 0.4, "speaker_id": 7, "protect": 0.5})
    );
    assert_eq!(
        (
            g["settings"]["global"]["threads"].as_u64(),
            g["settings"]["global"]["sola_sec"].as_f64(),
            g["settings"]["global"]["output_gain_db"].as_f64()
        ),
        (Some(3), Some(0.02), Some(-12.0))
    );
    let (_, r) = http(addr, "GET", "/api/v1/route", None).await;
    assert_eq!(
        (
            r["route"]["output"].as_str(),
            r["route"]["output_device"].as_str()
        ),
        (Some("speaker"), Some("some-speaker"))
    );
    let (_, st) = http(addr, "GET", "/api/v1/status", None).await;
    assert_eq!(
        (st["state"].as_str(), st["model"].as_str()),
        (Some("stopped"), Some("two"))
    );
    let (_, list) = http(addr, "GET", "/api/v1/models", None).await;
    let one = &list["models"][0];
    assert_eq!(
        (
            one["id"].as_str(),
            one["has_index"].as_bool(),
            one["index_vectors"].as_u64(),
            one["has_icon"].as_bool()
        ),
        (Some("one"), Some(true), Some(2), Some(false))
    );
    assert_eq!(
        one["settings"],
        json!({"pitch_shift": 4.0, "index_ratio": 0.75, "chunk_sec": 0.12, "context_sec": 0.6, "speaker_id": 2, "protect": 0.33})
    );
    assert_eq!(
        (
            list["models"][1]["has_icon"].as_bool(),
            list["selected"].as_str()
        ),
        (Some(true), Some("two"))
    );
    assert_eq!(
        send(addr, "GET", "/api/v1/models/two/icon", vec![], vec![])
            .await
            .2,
        png
    );
    // 復元した設定のまま変換できる (この index は 2 本しか無いので、検索しても 8 近傍がそろわず特徴は変わらない)
    http(
        addr,
        "PUT",
        "/api/v1/route",
        Some(json!({"output": "ws", "output_device": null})),
    )
    .await;
    let (code, r) = http(addr, "POST", "/api/v1/models/one/select", None).await;
    assert_eq!(code, 200, "{r}");
    let (_, r) = http(addr, "POST", "/api/v1/start?wait_ms=60000", None).await;
    assert_eq!(
        (
            r["status"]["state"].as_str(),
            r["status"]["engine"]["chunk_sec"].as_f64()
        ),
        (Some("running"), Some(0.12)),
        "{r}"
    );
    let (mut ws, ready) = ws_audio(
        addr,
        json!({"type": "hello", "sample_rate": 16000, "format": "f32", "out_sample_rate": 40000}),
    )
    .await;
    assert_eq!(ready["chunk_sec"], json!(0.12));
    let bytes: Vec<u8> = tone(1920, 0.05)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    ws.send(Message::Binary(bytes)).await.unwrap();
    let (_, n, input_end, _, _) = next_frame(&mut ws, false).await;
    assert_eq!((n, input_end), (4800, 1920));
    drop(ws);
    srv.shutdown().await;
    let _ = std::fs::remove_dir_all(&files);
}

/// モデルを消したあと、同じ ID になった新しいモデルのアイコンが、ブラウザに残っている前の画像と取り違えられない。
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn icon_of_a_new_model_with_a_reused_id_is_not_taken_for_the_old_one() {
    let Some(a) = assets() else { return };
    let cfg = ServerConfig {
        import_dirs: vec![a.join("models/rvc")],
        ..ServerConfig::default()
    };
    let srv = Server::start("icon-reused-id", &a, cfg).await;
    let addr = srv.addr;
    let icon = |last: u8| [&b"\xFF\xD8\xFF\xE0\x00\x10JFIF"[..], &[last]].concat();
    let url = "/api/v1/models/voice/icon";
    let mut etag = String::new();
    for last in [1, 2] {
        let pth = a.join("models/rvc/test_voice_v2_40k_nof0.pth");
        let body = json!({"path": pth, "name": "voice"});
        let (code, r) = http(addr, "POST", "/api/v1/models", Some(body)).await;
        assert_eq!((code, r["model"]["id"].as_str()), (201, Some("voice")));
        let r = send(addr, "PUT", url, vec![], icon(last)).await;
        assert_eq!(r.0, 200, "{}", json_of(&r));
        // 1 回目は確認なし、2 回目は消したモデルの ETag で確認する
        let r = send(addr, "GET", url, vec![("If-None-Match", etag)], vec![]).await;
        assert_eq!((r.0, r.2), (200, icon(last)));
        etag = r.1.into_iter().find(|(k, _)| k == "etag").unwrap().1;
        let (code, _) = http(addr, "DELETE", "/api/v1/models/voice", None).await;
        assert_eq!(code, 200);
        // 取り込み時刻は秒単位
        tokio::time::sleep(Duration::from_millis(1100)).await;
    }
    srv.shutdown().await;
}

async fn convert_two(ws: &mut Ws, bytes: &[u8]) -> Vec<f32> {
    ws.send(Message::Binary(bytes.to_vec())).await.unwrap();
    let mut out = Vec::new();
    for _ in 0..2 {
        out.extend(next_frame(ws, false).await.4);
    }
    out
}

/// index を REST で登録して変換に使う: アップロード (本物の IVF Flat、約 30 MB) → 動作中のエンジンへの反映 →
/// index_ratio / protect の即時変更 → status で読み込み時間・メモリ・検索時間が見える → 削除で index なしに戻る。
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn index_is_used_for_conversion() {
    let Some(a) = assets() else { return };
    let _serial = ENGINE_TESTS.lock().await;
    let Ok(index) = std::fs::read(a.join("index/test_10k.index")) else {
        return;
    }; // 任意のファイル (faiss IVF Flat、768 次元)。無ければこのテストはスキップ
    let srv = Server::start(
        "index",
        &a,
        ServerConfig {
            import_dirs: vec![a.join("models/rvc")],
            ..ServerConfig::default()
        },
    )
    .await;
    let addr = srv.addr;
    let (code, r) = http(
        addr,
        "POST",
        "/api/v1/models",
        Some(json!({"path": a.join("models/rvc/test_voice_v2_40k.pth"), "name": "m"})),
    )
    .await;
    assert_eq!(code, 201, "{r}");
    http(
        addr,
        "PATCH",
        "/api/v1/settings",
        Some(json!({"threads": 2, "index_ratio": 0.75, "protect": 0.33})),
    )
    .await;
    http(addr, "POST", "/api/v1/models/m/select", None).await;
    let (_, r) = http(
        addr,
        "PATCH",
        "/api/v1/settings",
        Some(json!({"index_ratio": 0.75, "protect": 0.33})),
    )
    .await;
    assert_eq!(
        r["applied"],
        json!({"index_ratio": "immediate", "protect": "immediate"}),
        "{r}"
    );
    let (_, r) = http(addr, "POST", "/api/v1/start?wait_ms=60000", None).await;
    assert_eq!(
        (
            r["status"]["state"].as_str(),
            r["status"]["engine"]["index"].is_null()
        ),
        (Some("running"), true),
        "{r}"
    );

    let (mut ws, _) = ws_audio(
        addr,
        json!({"type": "hello", "sample_rate": 16000, "format": "f32", "out_sample_rate": 40000}),
    )
    .await;
    let bytes: Vec<u8> = tone(1280 * 2, 0.05)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let plain = convert_two(&mut ws, &bytes).await;
    assert_eq!(
        http(addr, "GET", "/api/v1/status", None).await.1["perf"]["index_ms_last"],
        json!(0.0)
    );

    // 動作中にアップロード → エンジンが index つきで作り直される
    let r = send(
        addr,
        "PUT",
        "/api/v1/models/m/index?wait_ms=60000",
        vec![("Content-Type", "application/octet-stream".to_string())],
        index.clone(),
    )
    .await;
    let m = json_of(&r);
    assert_eq!(
        (
            r.0,
            m["model"]["has_index"].as_bool(),
            m["model"]["index_vectors"].as_u64(),
            m["model"]["index_lists"].as_u64()
        ),
        (200, Some(true), Some(10_000), Some(256)),
        "{m}"
    );
    assert_eq!(
        (
            m["model"]["index_bytes"].as_u64(),
            m["model"]["index_rev"].as_u64()
        ),
        (Some(index.len() as u64), Some(1))
    );
    let mut st = Value::Null;
    for _ in 0..600 {
        st = http(addr, "GET", "/api/v1/status", None).await.1.clone();
        if st["state"] == "running" && !st["engine"]["index"].is_null() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let ix = &st["engine"]["index"];
    assert_eq!(
        (
            ix["vectors"].as_u64(),
            ix["lists"].as_u64(),
            ix["queries_per_block"].as_u64()
        ),
        (Some(10_000), Some(256), Some(6)),
        "{st}"
    );
    assert_eq!(ix["memory_bytes"], m["model"]["index_memory_bytes"]);
    assert!(ix["load_ms"].as_f64().unwrap() > 0.0);
    let mixed = convert_two(&mut ws, &bytes).await;
    assert!(mixed.len() == plain.len() && mixed != plain && mixed.iter().all(|v| v.is_finite()));
    assert!(
        http(addr, "GET", "/api/v1/status", None).await.1["perf"]["index_ms_last"]
            .as_f64()
            .unwrap()
            > 0.0
    );

    // CPU では 0 への変更も即時 (index は持ったまま、検索しない)
    let (_, r) = http(
        addr,
        "PATCH",
        "/api/v1/settings?wait_ms=5000",
        Some(json!({"index_ratio": 0})),
    )
    .await;
    assert_eq!(
        (&r["applied"], r["rebuild"].as_bool()),
        (&json!({"index_ratio": "immediate"}), Some(false)),
        "{r}"
    );
    convert_two(&mut ws, &bytes).await;
    let st = http(addr, "GET", "/api/v1/status", None).await.1.clone();
    assert_eq!(
        (
            st["perf"]["index_ms_last"].as_f64(),
            st["engine"]["index"].is_null()
        ),
        (Some(0.0), false)
    );

    // 削除 → index なしのエンジンに戻る
    let (code, r) = http(addr, "DELETE", "/api/v1/models/m/index", None).await;
    assert_eq!(
        (code, r["model"]["has_index"].as_bool()),
        (200, Some(false))
    );
    for _ in 0..600 {
        let st = http(addr, "GET", "/api/v1/status", None).await.1.clone();
        if st["state"] == "running" && st["engine"]["index"].is_null() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(http(addr, "GET", "/api/v1/status", None).await.1["engine"]["index"].is_null());
    drop(ws);
    srv.shutdown().await;
}

/// データの初期化 (`POST /reset`)、使用量 (`GET /storage`)、ログ (`GET /logs`, `/logs/download`)。
/// ログの置き場もデータディレクトリも cargo の一時ディレクトリ (利用者のデータディレクトリには触らない)。
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reset_storage_and_logs() {
    let Some(a) = assets() else { return };
    let token = "tok-secret-0001";
    let data = data_dir("reset");
    let _ = std::fs::remove_dir_all(&data);
    vcclient_server::start_logging(
        "vcclient-server-test",
        server_core::logging::LogOptions {
            dir: Some(data.join("logs")),
            stderr: false,
            data_dir: Some(data.clone()),
            ..Default::default()
        },
        &[
            "--token".to_string(),
            token.to_string(),
            "--port".to_string(),
            "0".to_string(),
        ],
        Some(token),
    )
    .unwrap();
    let srv = Server::open(
        data.clone(),
        &a,
        ServerConfig {
            token: Some(token.into()),
            ..ServerConfig::default()
        },
    )
    .await;
    let addr = srv.addr;
    let call = |method: &'static str, path: &'static str, body: Option<Value>| async move {
        let r = send(
            addr,
            method,
            path,
            vec![
                ("Authorization", format!("Bearer {token}")),
                ("Content-Type", "application/json".to_string()),
            ],
            body.map(|b| b.to_string().into_bytes()).unwrap_or_default(),
        )
        .await;
        (r.0, json_of(&r), r)
    };
    // 見知らぬもの (ほかのソフトのフォルダ) と、自分の形式のファイルを置く
    std::fs::create_dir_all(data.join("third-party-wheels/beatrice")).unwrap();
    std::fs::write(data.join("third-party-wheels/beatrice/a.whl"), b"wheel").unwrap();
    std::fs::create_dir_all(data.join("tls")).unwrap();
    std::fs::write(data.join("tls/cert.pem"), b"cert").unwrap();
    std::fs::write(data.join("tls/key.pem"), b"key").unwrap();

    // 使用量
    let (code, s, _) = call("GET", "/api/v1/storage", None).await;
    assert_eq!(code, 200, "{s}");
    let targets = s["storage"]["targets"].as_array().unwrap();
    assert_eq!(targets.len(), 8);
    let tls = targets.iter().find(|t| t["target"] == "tls").unwrap();
    assert_eq!(
        (tls["files"].as_u64(), tls["bytes"].as_u64()),
        (Some(2), Some(7))
    );
    assert_eq!(s["storage"]["other"], json!(["third-party-wheels"]));

    // 確認の文字列が無い / 違う、対象が誤り → 400 (何も消えない)
    for body in [
        json!({"targets": ["tls"]}),
        json!({"targets": ["tls"], "confirm": "yes"}),
        json!({"targets": ["everything"], "confirm": "reset"}),
        json!({"targets": [], "confirm": "reset"}),
        json!({"targets": 3, "confirm": "reset"}),
    ] {
        let (code, r, _) = call("POST", "/api/v1/reset", Some(body.clone())).await;
        assert_eq!(
            (code, r["error"]["code"].as_str()),
            (400, Some("invalid_argument")),
            "{body} {r}"
        );
    }
    assert!(data.join("tls/cert.pem").is_file());

    // 区分を選んで初期化
    let (code, r, _) = call(
        "POST",
        "/api/v1/reset",
        Some(json!({"targets": ["tls", "settings"], "confirm": "reset"})),
    )
    .await;
    assert_eq!(code, 200, "{r}");
    let done = r["reset"]["done"].as_array().unwrap();
    assert_eq!(done.len(), 2);
    assert_eq!(r["reset"]["freed_bytes"], 7, "{r}");
    assert_eq!(r["reset"]["failed"], json!([]));
    assert_eq!(r["status"]["data_epoch"], 1);
    assert!(r["storage"]["targets"].is_array() && r["settings"]["global"].is_object());
    assert!(!data.join("tls/cert.pem").exists());

    // 認証の失敗と Origin の拒否は warn で残る (トークンそのものは残らない)
    let bad = send(
        addr,
        "POST",
        "/api/v1/stop?token=wrong-token-value",
        vec![],
        vec![],
    )
    .await;
    assert_eq!(bad.0, 401);
    let bad = send(
        addr,
        "GET",
        "/api/v1/status?token=tok-secret-0001",
        vec![("Origin", "http://evil.example".to_string())],
        vec![],
    )
    .await;
    assert_eq!(bad.0, 403);

    // すべて (ログを含む): 見知らぬフォルダは残る
    let (code, r, _) = call(
        "POST",
        "/api/v1/reset",
        Some(json!({"targets": "all", "confirm": "reset"})),
    )
    .await;
    assert_eq!(code, 200, "{r}");
    assert_eq!(r["reset"]["done"].as_array().unwrap().len(), 8);
    assert_eq!(r["status"]["data_epoch"], 2);
    assert!(data.join("third-party-wheels/beatrice/a.whl").is_file());

    // ログ: 変更系の要求は 1 行ずつ、参照系は無い。レベルで絞れる
    server_core::logging::flush(Duration::from_secs(2));
    let (code, l, _) = call("GET", "/api/v1/logs?lines=500", None).await;
    assert_eq!(code, 200);
    let lines: Vec<String> = l["lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x["text"].as_str().unwrap().to_string())
        .collect();
    let all = lines.join("\n");
    assert!(all.contains("start vcclient-server-test version="), "{all}");
    assert!(all.contains("args --token *** --port 0"), "{all}");
    assert!(all.contains("http POST /api/v1/reset status=200"), "{all}");
    assert!(all.contains("http POST /api/v1/reset status=400"), "{all}");
    assert!(all.contains("from=127.0.0.1"), "{all}");
    assert!(
        all.contains("reset data reset requested targets=settings,tls"),
        "{all}"
    );
    assert!(
        all.contains("reset done target=tls files=2 bytes=7"),
        "{all}"
    );
    assert!(!all.contains("/api/v1/storage"), "GET is not logged: {all}");
    assert!(
        !all.contains(token) && !all.contains("wrong-token-value"),
        "{all}"
    );
    assert_eq!(l["file"], "vcclient-server.log");
    assert!(l["dir"].as_str().unwrap().ends_with("logs"));
    let (_, w, _) = call("GET", "/api/v1/logs?level=warn", None).await;
    let warns: Vec<&str> = w["lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x["text"].as_str().unwrap())
        .collect();
    assert!(
        warns
            .iter()
            .any(|t| t.contains("rejected (missing or wrong token) method=POST path=/api/v1/stop")),
        "{warns:?}"
    );
    assert!(
        warns
            .iter()
            .any(|t| t.contains("rejected (origin not allowed)") && t.contains("evil.example")),
        "{warns:?}"
    );
    assert!(
        warns
            .iter()
            .all(|t| t.contains(" WARN ") || t.contains(" ERROR "))
    );
    // 続きだけ取る
    let last = l["last_seq"].as_u64().unwrap();
    let (_, more, _) = call("GET", "/api/v1/logs", None).await;
    assert!(more["last_seq"].as_u64().unwrap() >= last);
    let (code, _, _) = call("GET", "/api/v1/logs?level=loud", None).await;
    assert_eq!(code, 400);

    // ダウンロード: 環境の要約 + ファイルの中身 (初期化でログを消したあとの分)
    let (code, _, raw) = call("GET", "/api/v1/logs/download", None).await;
    assert_eq!(code, 200);
    let text = String::from_utf8_lossy(&raw.2).into_owned();
    assert!(text.starts_with("# vcclient-server: "), "{text}");
    assert!(
        text.contains("\n# backends: ") && text.contains("\n# cpu: "),
        "{text}"
    );
    assert!(text.contains("# ---- vcclient-server.log\n"), "{text}");
    assert!(text.contains("reset done target=logs"), "{text}");
    assert!(
        !text.contains("reset done target=tls files=2"),
        "the old log was removed: {text}"
    );
    assert!(!text.contains(token));
    assert!(
        raw.1
            .iter()
            .any(|(k, v)| k == "content-disposition" && v.contains("vcclient-server-log.txt")),
        "{:?}",
        raw.1
    );
    srv.shutdown().await;
    let _ = std::fs::remove_dir_all(&data);
}

/// ポートの選び方: 既定のポートが使われていたら次の空きポートへ進み、`--port` で指定したポートは探さずにエラーにする。
/// (本物の既定のポート 18888 には触らず、OS が選んだ番号を起点にして同じ処理を確かめる)
#[tokio::test]
async fn port_selection_moves_on_only_from_the_default_port() {
    let host = std::net::IpAddr::from([127, 0, 0, 1]);
    // 起点: OS に選ばせて、そのまま占有しておく
    let taken = loop {
        let l = tokio::net::TcpListener::bind((host, 0)).await.unwrap();
        if l.local_addr().unwrap().port() < 65000 {
            break l;
        }
    };
    let first = taken.local_addr().unwrap().port();
    // 起点が使用中なら、その先の空いている最初のポート
    let next = vcclient_server::bind_from(host, first, vcclient_server::PORT_TRIES)
        .await
        .unwrap();
    let port = next.local_addr().unwrap().port();
    assert!(
        port > first && port < first + vcclient_server::PORT_TRIES,
        "{first} -> {port}"
    );
    // 試す範囲がすべて使用中ならエラー (範囲を言う)
    let e = vcclient_server::bind_from(host, first, 1)
        .await
        .unwrap_err();
    assert!(
        e.contains(&first.to_string()) && e.contains("--port"),
        "{e}"
    );
    // 指定したポートは、使われていても探さない
    let e = vcclient_server::bind_port(host, Some(first), false)
        .await
        .unwrap_err();
    assert!(e.contains(&format!("--port {first}")), "{e}");
    // 0 と「ウィンドウつき」は OS が選ぶ空きポート
    for l in [
        vcclient_server::bind_port(host, Some(0), false)
            .await
            .unwrap(),
        vcclient_server::bind_port(host, None, true).await.unwrap(),
    ] {
        let p = l.local_addr().unwrap().port();
        assert!(p != 0 && p != first);
    }
    assert_eq!(vcclient_server::DEFAULT_PORT, 18888);
}
