//! REST + WebSocket の層。server-core ([`server_core::ServerCore`]) を呼ぶだけで、音声処理は持たない。
//! API の一覧は docs/api.md。
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{
        DefaultBodyLimit, Path, Query, Request, State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use server_core::{
    ModelPatch, OutBlock, Route, ServerCore, ServerCoreError, log_info, log_warn,
    logging::{self, Level, LogOptions},
};
use std::{
    future::Future,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

pub mod tls;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    /// 追加で許可する Origin (自分自身と Tauri の Origin は常に許可)。
    pub allowed_origins: Vec<String>,
    /// 指定すると全リクエストに要求する。
    pub token: Option<String>,
    /// .pth のアップロード上限。
    pub max_upload_bytes: usize,
    /// サーバ側のパス指定で取り込める場所 (.pth と index)。
    pub import_dirs: Vec<PathBuf>,
    /// index のアップロード上限 (数百 MB になりうるので .pth とは別)。
    pub max_index_bytes: u64,
    /// アイコン画像の上限。
    pub max_icon_bytes: usize,
    /// HTTPS で待ち受けるときの証明書と秘密鍵 (PEM)。None なら平文の HTTP。
    pub tls: Option<(Vec<u8>, Vec<u8>)>,
    /// この計算機のホスト名 (LAN で待ち受けるとき、`http(s)://<ホスト名>:<port>` からの要求を自分自身として受けるため)。
    pub hostnames: Vec<String>,
    /// GUI (ビルド済みのフロントエンド) の置き場。指定すると `/api/v1` と `/ws` 以外の GET にここのファイルを返す。
    pub web_dir: Option<PathBuf>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            allowed_origins: Vec::new(),
            token: None,
            max_upload_bytes: 512 << 20,
            import_dirs: Vec::new(),
            max_index_bytes: 2048 << 20,
            max_icon_bytes: 2 << 20,
            web_dir: None,
            tls: None,
            hostnames: Vec::new(),
        }
    }
}

#[derive(Clone)]
struct App {
    server_core: Arc<ServerCore>,
    cfg: Arc<ServerConfig>,
    addr: SocketAddr,
    /// 音声用 WebSocket は同時に 1 つ。
    audio_busy: Arc<AtomicBool>,
    event_clients: Arc<AtomicUsize>,
}

// ------------------------------------------------------------------------------------------------- エラー

/// 応答は常に `{"error": {"code": "...", "message": "..."}}`。
struct ApiError(StatusCode, &'static str, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.0,
            Json(json!({"error": {"code": self.1, "message": self.2}})),
        )
            .into_response()
    }
}

impl From<ServerCoreError> for ApiError {
    fn from(e: ServerCoreError) -> ApiError {
        let status = match e.code {
            "invalid_argument" => StatusCode::BAD_REQUEST,
            "not_found" => StatusCode::NOT_FOUND,
            "conflict" => StatusCode::CONFLICT,
            "unsupported" => StatusCode::UNPROCESSABLE_ENTITY,
            "forbidden" => StatusCode::FORBIDDEN,
            "too_large" => StatusCode::PAYLOAD_TOO_LARGE,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        ApiError(status, e.code, e.message)
    }
}

type Api = Result<Json<Value>, ApiError>;

fn bad(message: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, "invalid_argument", message.into())
}

/// server-core の (ブロックし得る) 処理を tokio の外で実行する。
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, ServerCoreError> + Send + 'static,
) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| {
            ApiError(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal",
                format!("task failed: {e}"),
            )
        })?
        .map_err(ApiError::from)
}

fn too_large(limit: u64) -> ApiError {
    ApiError(
        StatusCode::PAYLOAD_TOO_LARGE,
        "too_large",
        format!("the body is larger than the limit of {limit} bytes"),
    )
}

/// 受け取りの途中のファイル。最後まで受け取れなければ消す (送り手が切断すると、処理は途中で drop される)。
struct PartialUpload<'a>(Option<&'a std::path::Path>);
impl Drop for PartialUpload<'_> {
    fn drop(&mut self) {
        if let Some(path) = self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// 本文を少しずつ受けて一時ファイルへ書く (大きなファイルをメモリに載せない)。上限を超えたら 413 で、ファイルは残さない。
async fn receive_to_file(
    headers: &HeaderMap,
    body: Body,
    path: &std::path::Path,
    limit: u64,
) -> Result<u64, ApiError> {
    use tokio::io::AsyncWriteExt;
    let declared = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    if declared.is_some_and(|n| n > limit) {
        return Err(too_large(limit));
    }
    let io = |e: std::io::Error| {
        ApiError(
            StatusCode::INTERNAL_SERVER_ERROR,
            "io",
            format!("write upload: {e}"),
        )
    };
    // file より先に作る (drop は逆順なので、ファイルを閉じてから消える)
    let mut partial = PartialUpload(Some(path));
    let mut file = tokio::fs::File::create(path).await.map_err(io)?;
    let result = async {
        let mut stream = body.into_data_stream();
        let mut total = 0u64;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| bad(format!("upload interrupted: {e}")))?;
            total += chunk.len() as u64;
            if total > limit {
                return Err(too_large(limit));
            }
            file.write_all(&chunk).await.map_err(io)?;
        }
        file.flush().await.map_err(io)?;
        if total == 0 {
            return Err(bad("empty body"));
        }
        Ok(total)
    }
    .await;
    drop(file);
    if result.is_ok() {
        partial.0 = None;
    }
    result
}

/// 小さな本文 (アイコン) をメモリに受ける。
async fn receive_bytes(headers: &HeaderMap, body: Body, limit: usize) -> Result<Vec<u8>, ApiError> {
    let declared = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    if declared.is_some_and(|n| n > limit as u64) {
        return Err(too_large(limit as u64));
    }
    let mut out = Vec::new();
    let mut stream = body.into_data_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| bad(format!("upload interrupted: {e}")))?;
        if out.len() + chunk.len() > limit {
            return Err(too_large(limit as u64));
        }
        out.extend_from_slice(&chunk);
    }
    if out.is_empty() {
        return Err(bad("empty body"));
    }
    Ok(out)
}

/// サーバ側のパスが、取り込みを許可した場所 (--import-dir) の下にあることを確かめて、解決済みのパスを返す。
/// シンボリックリンクと `..` を解決してから比べる。
fn allowed_import_path(dirs: &[PathBuf], path: &str) -> Result<PathBuf, ServerCoreError> {
    if dirs.is_empty() {
        return Err(ServerCoreError::new(
            "forbidden",
            "import by server-side path is disabled (start the server with --import-dir, or upload the file)",
        ));
    }
    let path = PathBuf::from(path)
        .canonicalize()
        .map_err(|_| ServerCoreError::not_found("file not found"))?;
    if !dirs
        .iter()
        .filter_map(|d| d.canonicalize().ok())
        .any(|d| path.starts_with(&d))
    {
        return Err(ServerCoreError::new(
            "forbidden",
            "the path is outside the allowed import directories",
        ));
    }
    Ok(path)
}

fn parse_json<T: serde::de::DeserializeOwned>(body: &Bytes) -> Result<T, ApiError> {
    serde_json::from_slice(body).map_err(|e| bad(format!("invalid JSON body: {e}")))
}

// ------------------------------------------------------------------------------------------------- 接続の検査

/// LAN で待ち受けているとき (`--allow-lan`)、このサーバ自身が配信した画面からの要求かどうか。
/// Origin が `http(s)://<Host ヘッダと同じ host:port>` で、その host が **IP アドレスそのもの**か、**この計算機のホスト名**
/// (`<名前>` / `<名前>.local`) のときだけ true。
/// 任意のドメイン名は受けない: DNS リバインディング (攻撃者のドメインをこの計算機の IP に解決させる) では、Origin と Host が
/// 攻撃者のドメインで一致してしまうため。IP アドレスとこの計算機の名前は、攻撃者のページの Origin にはなりえない。
fn own_lan_origin(origin: &str, host_header: &str, hostnames: &[String]) -> bool {
    let Some(rest) = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
    else {
        return false;
    };
    if rest.is_empty() || !rest.eq_ignore_ascii_case(host_header) {
        return false;
    }
    let host = host_only(rest);
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    bare.parse::<std::net::IpAddr>().is_ok()
        || hostnames.iter().any(|h| {
            host.eq_ignore_ascii_case(h) || host.eq_ignore_ascii_case(&format!("{h}.local"))
        })
}

fn host_only(value: &str) -> &str {
    // "host:port" / "[::1]:port" からホスト部分
    if let Some(rest) = value.strip_prefix('[') {
        return rest.split(']').next().unwrap_or("");
    }
    value.rsplit_once(':').map_or(value, |(h, p)| {
        if p.bytes().all(|b| b.is_ascii_digit()) {
            h
        } else {
            value
        }
    })
}

/// クエリの値の `%XX` を戻す (画面は encodeURIComponent で送る)。`+` はそのまま: encodeURIComponent は空白を %20 にし、
/// トークンを手で書いた URL の `+` を空白に変えないため。
fn percent_decode(value: &str) -> Vec<u8> {
    let hex = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && let (Some(h), Some(l)) = (
                bytes.get(i + 1).copied().and_then(hex),
                bytes.get(i + 2).copied().and_then(hex),
            )
        {
            out.push(h << 4 | l);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    out
}

fn same_token(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

/// 全リクエスト共通:
/// - Host: ループバックで待ち受けているときは localhost / 127.0.0.1 / ::1 だけ (DNS リバインディング対策)。
/// - Origin: ブラウザが付ける。付いていれば許可リストにあるものだけ (別サイトのページからの操作を防ぐ)。
/// - トークン: 設定されていれば必須。
async fn guard(State(app): State<App>, request: Request, next: Next) -> Response {
    // ログ用: メソッド、パス (クエリは書かない: ?token= が入りうる)、接続元のアドレス
    let method = request.method().clone();
    let path = request.uri().path().to_string();
    let from = request
        .extensions()
        .get::<axum::extract::ConnectInfo<SocketAddr>>()
        .map(|c| c.0.ip().to_string())
        .unwrap_or_else(|| "-".into());
    let started = std::time::Instant::now();
    let headers = request.headers();
    let text = |name: header::HeaderName| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    };
    // 要求先の host:port。HTTP/2 (HTTPS のときブラウザが使う) には Host ヘッダが無く、:authority (URI の authority) に入る
    let host_value = match text(header::HOST) {
        "" => request
            .uri()
            .authority()
            .map(|a| a.as_str().to_string())
            .unwrap_or_default(),
        h => h.to_string(),
    };
    if app.addr.ip().is_loopback() {
        let host = host_only(&host_value).to_ascii_lowercase();
        if !matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1") {
            log_warn!(
                "http",
                "rejected (unexpected Host header) method={method} path={path} host={host:?} from={from}"
            );
            return ApiError(
                StatusCode::FORBIDDEN,
                "forbidden",
                "unexpected Host header".into(),
            )
            .into_response();
        }
    }
    let origin = text(header::ORIGIN).to_string();
    let origin = origin.as_str();
    let api_path =
        request.uri().path().starts_with("/api/") || request.uri().path().starts_with("/ws/");
    if !origin.is_empty() {
        let port = app.addr.port();
        let own = [
            format!("http://127.0.0.1:{port}"),
            format!("http://localhost:{port}"),
            format!("http://[::1]:{port}"),
            format!("https://127.0.0.1:{port}"),
            format!("https://localhost:{port}"),
            format!("https://[::1]:{port}"),
        ];
        let tauri = [
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ];
        let ok = own.iter().any(|o| o == origin)
            || (!app.addr.ip().is_loopback()
                && own_lan_origin(origin, &host_value, &app.cfg.hostnames))
            || tauri.contains(&origin)
            || app.cfg.allowed_origins.iter().any(|o| o == origin);
        if !ok {
            log_warn!(
                "http",
                "rejected (origin not allowed) method={method} path={path} origin={origin:?} from={from}"
            );
            return ApiError(
                StatusCode::FORBIDDEN,
                "forbidden",
                format!("origin '{origin}' is not allowed"),
            )
            .into_response();
        }
        // 別オリジンの画面 (Tauri の WebView、--allow-origin で許可した開発サーバ) からの事前確認 (CORS preflight)。
        // 許可リストに載っているオリジンにだけ答える。トークンは本番の要求で確かめる (事前確認にはヘッダが付かない)。
        if request.method() == axum::http::Method::OPTIONS
            && headers.contains_key(header::ACCESS_CONTROL_REQUEST_METHOD)
        {
            return (
                StatusCode::NO_CONTENT,
                [
                    (header::ACCESS_CONTROL_ALLOW_ORIGIN, origin.to_string()),
                    (
                        header::ACCESS_CONTROL_ALLOW_METHODS,
                        "GET, POST, PUT, PATCH, DELETE".into(),
                    ),
                    (
                        header::ACCESS_CONTROL_ALLOW_HEADERS,
                        "authorization, content-type".into(),
                    ),
                    (header::ACCESS_CONTROL_MAX_AGE, "600".into()),
                    (header::VARY, "Origin".into()),
                ],
            )
                .into_response();
        }
    }
    // トークンは API と WebSocket にだけ要求する (--web-dir の画面のファイルは誰でも読める。画面は ?token= を API に付ける)
    if let Some(token) = app.cfg.token.as_ref().filter(|_| api_path) {
        let bearer = text(header::AUTHORIZATION)
            .strip_prefix("Bearer ")
            .unwrap_or("");
        let query = request
            .uri()
            .query()
            .unwrap_or("")
            .split('&')
            .find_map(|kv| kv.strip_prefix("token="))
            .map(percent_decode)
            .unwrap_or_default();
        if !same_token(bearer.as_bytes(), token.as_bytes()) && !same_token(&query, token.as_bytes())
        {
            log_warn!(
                "http",
                "rejected (missing or wrong token) method={method} path={path} from={from}"
            );
            return ApiError(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "missing or wrong token".into(),
            )
            .into_response();
        }
    }
    let origin = origin.to_string();
    let mut response = next.run(request).await;
    // 変更系の要求と WebSocket の接続を 1 行ずつ。参照系 (GET) は書かない
    let websocket = path.starts_with("/ws/");
    // 設定の変更 (スライダーを動かすと続けて届く) は debug。変わった内容は、保存のときに "settings changed …" として 1 行に出る
    let quiet = method == axum::http::Method::PATCH
        && path == "/api/v1/settings"
        && response.status().is_success();
    if quiet {
        server_core::log_debug!(
            "http",
            "{method} {path} status={} ms={:.1} from={from}",
            response.status().as_u16(),
            started.elapsed().as_secs_f64() * 1000.0
        );
    } else if (api_path && !matches!(method.as_str(), "GET" | "HEAD" | "OPTIONS")) || websocket {
        log_info!(
            "http",
            "{method} {path} status={} ms={:.1} from={from}",
            response.status().as_u16(),
            started.elapsed().as_secs_f64() * 1000.0
        );
    }
    if !origin.is_empty() {
        // 許可したオリジンには、応答を読むことを許す
        if let Ok(value) = origin.parse() {
            response
                .headers_mut()
                .insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, value);
            response
                .headers_mut()
                .insert(header::VARY, header::HeaderValue::from_static("Origin"));
        }
    }
    response
}

// ------------------------------------------------------------------------------------------------- REST

#[derive(Deserialize, Default)]
struct WaitQuery {
    /// 反映 (エンジンの構築など) が終わるまで最大この時間待ってから応答する。0 / 省略: 待たない。
    wait_ms: Option<u64>,
}

/// 変更系の応答: 現在の状態と、待った場合に反映が終わったかどうか。
async fn settled_response(app: &App, wait: &WaitQuery, mut extra: Value) -> Api {
    let ms = wait.wait_ms.unwrap_or(0).min(300_000);
    let server_core = app.server_core.clone();
    let settled = if ms == 0 {
        Value::Null
    } else {
        Value::Bool(
            blocking(move || Ok(server_core.wait_settled(Duration::from_millis(ms)))).await?,
        )
    };
    extra["settled"] = settled;
    extra["status"] = serde_json::to_value(app.server_core.status()).unwrap();
    Ok(Json(extra))
}

/// 既定のポート。使われていたら、この数だけ先まで順に試す。
pub const DEFAULT_PORT: u16 = 18888;
pub const PORT_TRIES: u16 = 20;

/// `first` から順に `tries` 個のポートを試し、空いている最初のポートで待ち受ける。
/// 使用中 (AddrInUse) のときだけ次へ進む。ほかの失敗 (権限、アドレスが無いなど) はその場でエラー。
pub async fn bind_from(
    host: std::net::IpAddr,
    first: u16,
    tries: u16,
) -> Result<tokio::net::TcpListener, String> {
    let last = first.saturating_add(tries.saturating_sub(1));
    for port in first..=last {
        match tokio::net::TcpListener::bind(SocketAddr::new(host, port)).await {
            Ok(listener) => return Ok(listener),
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {}
            Err(e) => return Err(format!("{host}:{port} で待ち受けできません: {e}")),
        }
    }
    Err(format!(
        "ポート {first}〜{last} はすべて使われています (--port で指定してください)"
    ))
}

/// 待ち受けるポートを取る。
/// - `port` の指定あり (`--port`): そのポートだけ (使われていたらエラー)。0 は OS が選ぶ空きポート
/// - `any_free` (ウィンドウつき): OS が選ぶ空きポート (場所はウィンドウに直接渡すので、番号は決まっていなくてよい)
/// - それ以外 (サーバだけ): [`DEFAULT_PORT`] から順に、空いている最初のポート
pub async fn bind_port(
    host: std::net::IpAddr,
    port: Option<u16>,
    any_free: bool,
) -> Result<tokio::net::TcpListener, String> {
    match port {
        Some(port) => tokio::net::TcpListener::bind(SocketAddr::new(host, port))
            .await
            .map_err(|e| format!("{host}:{port} で待ち受けできません (--port {port}): {e}")),
        None if any_free => tokio::net::TcpListener::bind(SocketAddr::new(host, 0))
            .await
            .map_err(|e| format!("{host} で待ち受けできません: {e}")),
        None => bind_from(host, DEFAULT_PORT, PORT_TRIES).await,
    }
}

/// この配布物に入っているバックエンドか (入っていないものは、画面の選択肢に出さない)。
/// 入っていない = このビルドに含まれない (ほかの OS 用)、または TensorRT / ROCm のプラグイン (librvcn_trt.so / librvcn_rocm.so) が同梱されていない。
/// 同梱されているが動かない (ドライバが無いなど) ものは「入っている」として、理由つきで見せる。
fn backend_packaged(name: &str, available: bool, reason: &str) -> bool {
    // macOS では CPU を選択肢に出さない (Metal が必ず使え、CPU だけでは実時間の変換に間に合わない)。API からは指定できる
    if cfg!(target_os = "macos") && name == "cpu" {
        return false;
    }
    if available {
        return true;
    }
    if reason.contains("not part of this build") {
        return false;
    }
    let plugin = match name {
        "tensorrt" => "librvcn_trt.so",
        "rocm" => "librvcn_rocm.so",
        _ => "",
    };
    if !plugin.is_empty() {
        let dirs = [
            std::env::var_os("RVCN_BACKEND_DIR").map(std::path::PathBuf::from),
            std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.to_path_buf())),
        ];
        return dirs.into_iter().flatten().any(|d| d.join(plugin).is_file());
    }
    true
}

async fn info(State(app): State<App>) -> Api {
    let backends: Vec<Value> = server_core::backends()
        .into_iter()
        .map(|b| {
            let packaged = backend_packaged(b.backend.name(), b.available, &b.reason);
            json!({"name": b.backend.name(), "available": b.available, "packaged": packaged, "reason": b.reason})
        })
        .collect();
    let o = app.server_core.options();
    let cache = app.server_core.cache_info();
    let available: Vec<String> = server_core::backends()
        .into_iter()
        .filter(|b| b.available)
        .map(|b| b.backend.name().to_string())
        .collect();
    Ok(Json(json!({
        "name": "vcclient-server",
        "version": env!("CARGO_PKG_VERSION"),
        "api": "v1",
        "os": server_core::os::os_name(),
        // 共用モデルの置き場と取得元 (外部への通信はこの取得だけ。--no-auto-download で止められる)
        "shared_model_files": shared_json(&app),
        "gpu_cache": {"bytes": cache.total_bytes, "max_bytes": cache.max_bytes, "entries": cache.entries.len()},
        "arch": std::env::consts::ARCH,
        "backends": backends,
        // 設定の初期値は macOS が "metal"、ほかは "cpu" (どの計算機でも動く)。recommended_backend は、この計算機で使えるものの中から勧める値
        "default_backend": server_core::GlobalSettings::default().backend,
        "recommended_backend": server_core::os::recommended_backend(&available),
        "priority": {"process": app.server_core.status().process_priority, "process_mode": o.process_priority.name(), "conversion_thread": app.server_core.thread_priority_applied()},
        "device_rate": o.device_rate,
        "shared_models": {"hubert": o.hubert.is_file(), "rmvpe": o.rmvpe.is_file(), "astraf0": o.astraf0_path().is_file()},
        // 軽量化モード 2 (lite_mode = "lite2") を選べるか。因果的 HuBERT は選んだときに自動で取得するので、
        // 選べないのは、場所を明示した (--causal-hubert) のにファイルが無いときだけ
        "lite2": o.lite2_status(),
        "max_upload_bytes": app.cfg.max_upload_bytes,
        "max_index_bytes": app.cfg.max_index_bytes,
        "max_icon_bytes": app.cfg.max_icon_bytes,
        "path_import": !app.cfg.import_dirs.is_empty(),
        // 機能の有無。index / protect が false の間、index_ratio と protect は保存されるだけで効果を持たない
        "capabilities": {
            "index": server_core::CAPABILITY_INDEX,
            "protect": server_core::CAPABILITY_PROTECT,
            "icon": true,
            // 音声デバイスを排他モードで開けるか (Windows だけ)。false なら route の input_exclusive / output_exclusive は無視される
            "exclusive_mode": server_core::CAPABILITY_EXCLUSIVE_MODE,
        },
        "defaults": {"model": server_core::ModelSettings::default(), "global": server_core::GlobalSettings::default()},
    })))
}

/// 共用モデル (HuBERT / AstraF0 / RMVPE): 状態、置き場、取得元。
fn shared_json(app: &App) -> Value {
    let sm = app.server_core.shared_models();
    json!({
        "status": sm.status(),
        "auto_download": sm.auto_download(),
        "paths": sm.paths(),
        "sources": sm.sources(),
        "repository": server_core::shared::SOURCE_REPOSITORY,
        "revision": server_core::shared::SOURCE_REVISION,
        "license": server_core::shared::SOURCE_LICENSE,
    })
}

async fn shared_get(State(app): State<App>) -> Api {
    Ok(Json(json!({"shared_models": shared_json(&app)})))
}

/// 不足している共用モデルの取得を (もう一度) 試す。すぐ返る (進み具合は status.shared_models)。
async fn shared_download(State(app): State<App>) -> Api {
    app.server_core.shared_models().request_download();
    Ok(Json(json!({"shared_models": shared_json(&app)})))
}

/// サンプルモデルの一覧と状態 (取得元、大きさ、利用規約の URL、クレジット、進み具合)。
fn samples_json(app: &App) -> Result<Value, ServerCoreError> {
    let list: Vec<Value> = app
        .server_core
        .samples()?
        .into_iter()
        .map(|(spec, progress, model)| {
            json!({
                "id": spec.id,
                "name": spec.name,
                "credit": spec.credit,
                "terms_url": spec.terms_url,
                "sample_rate": spec.sample_rate,
                "has_f0": spec.has_f0,
                "has_index": spec.index.is_some(),
                "icon_url": spec.icon.as_ref().map(|f| f.url.clone()),
                "bytes": spec.total_bytes(),
                "files": spec.files().iter().map(|(kind, f)| json!({"kind": kind, "url": f.url, "bytes": f.bytes, "sha256": f.sha256})).collect::<Vec<_>>(),
                "state": progress.state,
                "progress": progress,
                // 登録済みなら、そのモデルの ID
                "model_id": model,
            })
        })
        .collect();
    Ok(json!({"samples": list, "repository": server_core::samples::REPOSITORY}))
}

/// GPU 用ライブラリ (Linux の TensorRT バックエンドが頼る NVIDIA のライブラリ) の状態と、取得するものの一覧。
/// 対象外の OS では `gpu_runtime` が null。
fn gpu_runtime_json(app: &App) -> Value {
    let core = &app.server_core;
    match core.gpu_runtime_status() {
        Some(status) => json!({
            "gpu_runtime": status,
            "packages": core.gpu_runtime_packages(),
            "path": core.gpu_runtime_dir().display().to_string(),
        }),
        None => json!({"gpu_runtime": null, "packages": [], "path": null}),
    }
}

async fn gpu_runtime_get(State(app): State<App>) -> Api {
    Ok(Json(blocking(move || Ok(gpu_runtime_json(&app))).await?))
}

/// GPU 用ライブラリの取得を始める (すぐ返る。進み具合は `status.gpu_runtime`)。取得するのは、利用者がこれを呼んだときだけ。
async fn gpu_runtime_download(State(app): State<App>) -> Api {
    Ok(Json(
        blocking(move || {
            app.server_core.gpu_runtime_download()?;
            Ok(gpu_runtime_json(&app))
        })
        .await?,
    ))
}

/// 取得を中止する (途中のファイルは残り、次回は続きから)。失敗の表示を消すのにも使う。
async fn gpu_runtime_cancel(State(app): State<App>) -> Api {
    Ok(Json(
        blocking(move || {
            app.server_core.gpu_runtime_cancel();
            Ok(gpu_runtime_json(&app))
        })
        .await?,
    ))
}

async fn samples_get(State(app): State<App>) -> Api {
    let app2 = app.clone();
    Ok(Json(blocking(move || samples_json(&app2)).await?))
}

/// サンプルの取得を始める (すぐ返る。進み具合は `status.samples`)。取得するのは、利用者がこれを呼んだときだけ。
async fn sample_download(State(app): State<App>, Path(id): Path<String>) -> Api {
    let app2 = app.clone();
    Ok(Json(
        blocking(move || {
            app2.server_core.sample_download(&id)?;
            samples_json(&app2)
        })
        .await?,
    ))
}

/// 取得を中止する (途中のファイルは残り、次の取得は続きから)。失敗の表示を消すのにも使う。
async fn sample_cancel(State(app): State<App>, Path(id): Path<String>) -> Api {
    let app2 = app.clone();
    Ok(Json(
        blocking(move || {
            app2.server_core.sample_cancel(&id);
            samples_json(&app2)
        })
        .await?,
    ))
}

/// データディレクトリの、区分ごとの使用量と置き場 (データの初期化の画面用)。
async fn storage_get(State(app): State<App>) -> Api {
    let server_core = app.server_core.clone();
    let info = blocking(move || Ok(server_core.storage())).await?;
    Ok(Json(json!({"storage": info})))
}

#[derive(Deserialize)]
struct ResetBody {
    /// 区分の名前の並び、または "all"。
    targets: Value,
    /// 誤操作の防止: 固定の文字列 "reset"。
    #[serde(default)]
    confirm: String,
}

/// データの初期化。変換が動いていれば止めてから消す。応答: 消したもの、残したもの、消せなかったもの。
async fn reset_post(State(app): State<App>, body: Bytes) -> Api {
    let body: ResetBody = serde_json::from_slice(&body).map_err(|e| {
        bad(format!(
            "the body must be {{\"targets\": [...], \"confirm\": \"reset\"}}: {e}"
        ))
    })?;
    if body.confirm != "reset" {
        return Err(bad(
            "\"confirm\": \"reset\" is required (this removes data and cannot be undone)",
        ));
    }
    let names: Vec<String> = match &body.targets {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| bad("targets must be strings"))
            })
            .collect::<Result<_, _>>()?,
        _ => return Err(bad("targets must be a list of names or \"all\"")),
    };
    let targets = server_core::reset::parse_targets(&names).map_err(bad)?;
    let server_core = app.server_core.clone();
    let (report, storage) = blocking(move || {
        let report = server_core.reset(&targets)?;
        Ok((report, server_core.storage()))
    })
    .await?;
    Ok(Json(json!({
        "reset": report,
        "storage": storage,
        "settings": app.server_core.settings(),
        "status": app.server_core.status(),
    })))
}

#[derive(Deserialize, Default)]
struct LogsQuery {
    /// 返す行数 (既定 200、最大 2000)。
    lines: Option<usize>,
    /// これより詳しい行を除く: error / warn / info / debug (既定 debug = すべて)。
    level: Option<String>,
    /// この通し番号より新しい行だけ (続きを取るとき)。
    after: Option<u64>,
}

/// 直近のログ (メモリに持っている分)。
async fn logs_get(State(_app): State<App>, Query(q): Query<LogsQuery>) -> Api {
    let level = match q.level.as_deref() {
        None | Some("") => Level::Debug,
        Some(name) => {
            Level::from_name(name).ok_or_else(|| bad("level must be error, warn, info or debug"))?
        }
    };
    let lines = logging::recent(
        q.lines.unwrap_or(200).clamp(1, 2000),
        level,
        q.after.unwrap_or(0),
    );
    let opts = logging::options();
    Ok(Json(json!({
        "lines": lines,
        "last_seq": lines.last().map(|l| l.seq).or(q.after).unwrap_or(0),
        "level": opts.as_ref().map(|o| o.level),
        // ログの置き場 (ファイルに書いていなければ null)
        "dir": opts.as_ref().and_then(|o| o.dir.as_ref()).map(|d| d.display().to_string()),
        "file": logging::FILE_NAME,
        "max_bytes": opts.as_ref().map(|o| o.max_bytes),
        "generations": opts.as_ref().map(|o| o.generations),
    })))
}

/// 環境の要約 (不具合の報告用。ログのダウンロードの先頭に付ける)。
fn environment_summary(app: &App) -> String {
    let st = app.server_core.status();
    let backends: Vec<String> = server_core::backends()
        .into_iter()
        .map(|b| {
            if b.available {
                b.backend.name().to_string()
            } else {
                format!("{} (unavailable: {})", b.backend.name(), b.reason)
            }
        })
        .collect();
    let g = app.server_core.settings().global;
    let mut out = String::new();
    let mut line = |k: &str, v: String| out.push_str(&format!("# {k}: {v}\n"));
    line("vcclient-server", env!("CARGO_PKG_VERSION").to_string());
    line(
        "os",
        format!("{} {}", server_core::os::os_name(), std::env::consts::ARCH),
    );
    line("cpu", server_core::os::cpu_summary());
    line(
        "gpu",
        server_core::os::gpu_summary().unwrap_or_else(|| "(not detected)".into()),
    );
    line("backends", backends.join("; "));
    line(
        "settings",
        format!(
            "backend={} precision={} threads={}",
            g.backend, g.precision, g.threads
        ),
    );
    line(
        "engine",
        st.engine
            .as_ref()
            .map(|e| format!("{} | {}", e.backend, e.description))
            .unwrap_or_else(|| "(not built)".into()),
    );
    line("state", format!("{:?}", st.state).to_lowercase());
    line(
        "generated",
        logging::timestamp(std::time::SystemTime::now()),
    );
    out
}

/// ログのファイル (古い世代 → 現行) をつなげた 1 つのテキスト。先頭に環境の要約を付ける。
/// ファイルに書いていないとき (`--no-log-file`) は、メモリにある直近の行を返す。
async fn logs_download(State(app): State<App>) -> Result<Response, ApiError> {
    let header = environment_summary(&app);
    let body = tokio::task::spawn_blocking(move || {
        logging::flush(Duration::from_secs(1));
        let mut out = header.into_bytes();
        let files = logging::files();
        if files.is_empty() {
            for l in logging::recent(2000, Level::Debug, 0) {
                out.extend_from_slice(l.text.as_bytes());
                out.push(b'\n');
            }
        }
        for f in files {
            out.extend_from_slice(
                format!(
                    "# ---- {}\n",
                    f.file_name().unwrap_or_default().to_string_lossy()
                )
                .as_bytes(),
            );
            if let Ok(bytes) = std::fs::read(&f) {
                out.extend_from_slice(&bytes);
            }
        }
        out
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()))?;
    Ok((
        [
            (header::CONTENT_TYPE, "text/plain; charset=utf-8"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"vcclient-server-log.txt\"",
            ),
        ],
        body,
    )
        .into_response())
}

/// ログを始めて、起動時の情報 (版、OS、CPU、GPU、バックエンド、引数、データディレクトリ) を書く。
/// `vcclient-server` とデスクトップアプリ (Tauri) の両方が、起動のいちばん最初に呼ぶ。
/// `args` はコマンドライン (トークンなどの値は伏せる)。ファイルを開けなかったときは理由を返す (標準エラーには書ける)。
pub fn start_logging(
    app: &str,
    opts: LogOptions,
    args: &[String],
    token: Option<&str>,
) -> Result<(), String> {
    let data_dir = opts.data_dir.clone();
    let dir = opts.dir.clone();
    let result = logging::init(opts);
    logging::install_panic_hook();
    if let Some(t) = token {
        logging::add_secret(t);
    }
    // 値を伏せる引数
    let mut shown = Vec::new();
    let mut hide = false;
    for a in args {
        if std::mem::take(&mut hide) {
            shown.push("***".to_string());
        } else {
            hide = matches!(a.as_str(), "--token" | "--tls-key");
            shown.push(a.clone());
        }
    }
    log_info!(
        "start",
        "{app} version={} os={} arch={} pid={}",
        env!("CARGO_PKG_VERSION"),
        server_core::os::os_name(),
        std::env::consts::ARCH,
        std::process::id()
    );
    log_info!(
        "start",
        "cpu={:?} gpu={:?}",
        server_core::os::cpu_summary(),
        server_core::os::gpu_summary().unwrap_or_else(|| "(not detected)".into())
    );
    for b in server_core::backends() {
        if b.available {
            log_info!("start", "backend {} available", b.backend.name());
        } else {
            log_info!(
                "start",
                "backend {} unavailable reason={:?}",
                b.backend.name(),
                b.reason
            );
        }
    }
    log_info!("start", "args {}", shown.join(" "));
    log_info!(
        "start",
        "data_dir={:?} log_dir={:?}",
        data_dir
            .map(|d| d.display().to_string())
            .unwrap_or_default(),
        dir.map(|d| d.display().to_string())
            .unwrap_or_else(|| "(no log file)".into())
    );
    result
}

/// GPU バックエンドのキャッシュ (TensorRT のプランなど) の使用量と一覧。
async fn cache_get(State(app): State<App>) -> Api {
    let server_core = app.server_core.clone();
    let info = blocking(move || Ok(server_core.cache_info())).await?;
    Ok(Json(json!({"cache": info})))
}

/// 使用中でないキャッシュをすべて消す。
async fn cache_delete(State(app): State<App>) -> Api {
    let server_core = app.server_core.clone();
    let (removed, info) = blocking(move || {
        let removed = server_core.cache_clear();
        Ok((removed, server_core.cache_info()))
    })
    .await?;
    Ok(Json(json!({"removed": removed, "cache": info})))
}

async fn models_list(State(app): State<App>) -> Api {
    let server_core = app.server_core.clone();
    let list = blocking(move || server_core.models_ordered()).await?;
    Ok(Json(
        json!({"models": list, "selected": app.server_core.status().model}),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MoveBody {
    /// このモデルの直前へ動かす。null: 末尾へ。
    before: Option<String>,
}

/// 並べ替え: モデルを 1 つ動かす。応答は、動かしたあとの一覧 (`GET /models` と同じ形)。
async fn model_move(State(app): State<App>, Path(id): Path<String>, body: Bytes) -> Api {
    let body: MoveBody = serde_json::from_slice(&body).map_err(|e| {
        bad(format!(
            "the body must be {{\"before\": \"<id>\" | null}}: {e}"
        ))
    })?;
    let server_core = app.server_core.clone();
    let list = blocking(move || server_core.move_model(&id, body.before.as_deref())).await?;
    Ok(Json(
        json!({"models": list, "selected": app.server_core.status().model}),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportByPath {
    path: String,
    name: Option<String>,
}

/// サーバ側のファイルを取り込む。許可された場所 (--import-dir) の下にあるものだけ。
async fn models_import_path(
    State(app): State<App>,
    body: Bytes,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let req: ImportByPath = parse_json(&body)?;
    let server_core = app.server_core.clone();
    let dirs = app.cfg.import_dirs.clone();
    let meta = blocking(move || {
        let path = allowed_import_path(&dirs, &req.path)?;
        let name = req.name.unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string()
        });
        server_core.models().import_file(&path, &name)
    })
    .await?;
    Ok((StatusCode::CREATED, Json(json!({"model": meta}))))
}

#[derive(Deserialize)]
struct UploadQuery {
    name: Option<String>,
    /// 特徴抽出モデルの種類を利用者が指定する (省略時はファイルの記載に従う)。
    embedder: Option<String>,
    /// 利用者が選んだデコーダの種類 (重みと合わなければ 400)。
    vocoder: Option<String>,
}

/// .pth の中身を本文 (application/octet-stream) でそのまま送る。
async fn models_upload(
    State(app): State<App>,
    Query(q): Query<UploadQuery>,
    headers: HeaderMap,
    body: Body,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let name = q
        .name
        .filter(|n| !n.trim().is_empty())
        .ok_or_else(|| bad("query parameter 'name' is required"))?;
    let embedder = match q.embedder.as_deref().filter(|e| !e.is_empty()) {
        Some(e) => Some(
            server_core::rvcn::Embedder::from_name(e)
                .ok_or_else(|| bad("query parameter 'embedder' is not a known feature model"))?,
        ),
        None => None,
    };
    let temp = app.server_core.models().temp_path();
    receive_to_file(&headers, body, &temp, app.cfg.max_upload_bytes as u64).await?;
    let server_core = app.server_core.clone();
    let meta = blocking(move || {
        server_core
            .models()
            .import_temp_as(&temp, &name, embedder, q.vocoder.as_deref())
    })
    .await?;
    Ok((StatusCode::CREATED, Json(json!({"model": meta}))))
}

/// index (.index の中身を本文で)。既にあれば差し替える。形式と次元が合わなければ 400 で、元の状態のまま。
async fn model_index_put(
    State(app): State<App>,
    Path(id): Path<String>,
    headers: HeaderMap,
    body: Body,
) -> Api {
    app.server_core.models().get(&id)?; // 大きな本文を受ける前に、モデルがあることを確かめる
    let temp = app.server_core.models().temp_path();
    receive_to_file(&headers, body, &temp, app.cfg.max_index_bytes).await?;
    let server_core = app.server_core.clone();
    let meta = blocking(move || server_core.set_index_temp(&id, &temp)).await?;
    Ok(Json(json!({"model": meta})))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PathOnly {
    path: String,
}

/// index をサーバ側のパスから取り込む (.pth と同じく --import-dir の下だけ)。
async fn model_index_import(State(app): State<App>, Path(id): Path<String>, body: Bytes) -> Api {
    let req: PathOnly = parse_json(&body)?;
    let server_core = app.server_core.clone();
    let dirs = app.cfg.import_dirs.clone();
    let meta = blocking(move || {
        server_core.models().get(&id)?;
        let path = allowed_import_path(&dirs, &req.path)?;
        server_core.set_index_file(&id, &path)
    })
    .await?;
    Ok(Json(json!({"model": meta})))
}

async fn model_index_delete(State(app): State<App>, Path(id): Path<String>) -> Api {
    let server_core = app.server_core.clone();
    Ok(Json(
        json!({"model": blocking(move || server_core.remove_index(&id)).await?}),
    ))
}

/// アイコン (画像の中身を本文で)。PNG / JPEG / WebP だけ (先頭バイトで判定)。
async fn model_icon_put(
    State(app): State<App>,
    Path(id): Path<String>,
    headers: HeaderMap,
    body: Body,
) -> Api {
    app.server_core.models().get(&id)?;
    let bytes = receive_bytes(&headers, body, app.cfg.max_icon_bytes).await?;
    let server_core = app.server_core.clone();
    Ok(Json(
        json!({"model": blocking(move || server_core.models().set_icon(&id, &bytes)).await?}),
    ))
}

/// 画像をそのまま返す (`<img src>` 用)。種類は保存時に先頭バイトで決めたもので、ブラウザに推測させない。
async fn model_icon_get(
    State(app): State<App>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let server_core = app.server_core.clone();
    let (created, (kind, bytes, rev)) = blocking(move || {
        let models = server_core.models();
        Ok((models.get(&id)?.created_unix, models.icon(&id)?))
    })
    .await?;
    // 取り込み時刻も入れる: 消したモデルと同じ ID の新しいモデルは、icon_rev も同じ値から始まる
    let etag = format!("\"icon-{created}-{rev}\"");
    let common = [
        (header::ETAG, etag.clone()),
        // 毎回確認させる (差し替えがすぐ見えるように)。変わっていなければ 304 で済む
        (header::CACHE_CONTROL, "private, no-cache".to_string()),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_string()),
    ];
    if headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.split(',').any(|t| t.trim() == etag))
    {
        return Ok((StatusCode::NOT_MODIFIED, common).into_response());
    }
    Ok((
        common,
        [
            (header::CONTENT_TYPE, kind),
            (
                header::CONTENT_SECURITY_POLICY,
                "default-src 'none'".to_string(),
            ),
        ],
        bytes,
    )
        .into_response())
}

async fn model_icon_delete(State(app): State<App>, Path(id): Path<String>) -> Api {
    let server_core = app.server_core.clone();
    Ok(Json(
        json!({"model": blocking(move || server_core.models().remove_icon(&id)).await?}),
    ))
}

async fn model_get(State(app): State<App>, Path(id): Path<String>) -> Api {
    Ok(Json(json!({"model": app.server_core.models().get(&id)?})))
}

async fn model_patch(State(app): State<App>, Path(id): Path<String>, body: Bytes) -> Api {
    let patch: ModelPatch = parse_json(&body)?;
    let server_core = app.server_core.clone();
    Ok(Json(
        json!({"model": blocking(move || server_core.patch_model(&id, &patch)).await?}),
    ))
}

async fn model_delete(State(app): State<App>, Path(id): Path<String>) -> Api {
    let server_core = app.server_core.clone();
    blocking(move || server_core.delete_model(&id)).await?;
    Ok(Json(
        json!({"deleted": true, "status": app.server_core.status()}),
    ))
}

async fn model_select(
    State(app): State<App>,
    Path(id): Path<String>,
    Query(wait): Query<WaitQuery>,
) -> Api {
    let server_core = app.server_core.clone();
    let chosen = id.clone();
    blocking(move || server_core.select_model(&chosen)).await?;
    settled_response(
        &app,
        &wait,
        json!({"selected": id, "settings": app.server_core.settings()}),
    )
    .await
}

async fn settings_get(State(app): State<App>) -> Api {
    Ok(Json(json!({"settings": app.server_core.settings()})))
}

async fn settings_patch(State(app): State<App>, Query(wait): Query<WaitQuery>, body: Bytes) -> Api {
    let patch: Value = parse_json(&body)?;
    let server_core = app.server_core.clone();
    let (settings, changed) = blocking(move || server_core.patch_settings(&patch)).await?;
    // 変わった項目ごとに、即時 (immediate) か作り直し (rebuild) かを返す
    let applied: serde_json::Map<String, Value> = changed
        .iter()
        .map(|(k, e)| (k.clone(), serde_json::to_value(e).unwrap()))
        .collect();
    let rebuild = changed
        .iter()
        .any(|(_, e)| *e == server_core::Effect::Rebuild);
    settled_response(
        &app,
        &wait,
        json!({"settings": settings, "applied": applied, "rebuild": rebuild}),
    )
    .await
}

async fn route_get(State(app): State<App>) -> Api {
    Ok(Json(json!({"route": app.server_core.route()})))
}

async fn route_put(State(app): State<App>, Query(wait): Query<WaitQuery>, body: Bytes) -> Api {
    // 部分更新: 省略した項目は今の値のまま
    let patch: Value = parse_json(&body)?;
    let mut merged = serde_json::to_value(app.server_core.route()).unwrap();
    let obj = patch
        .as_object()
        .ok_or_else(|| bad("route must be a JSON object"))?;
    for (k, v) in obj {
        merged[k] = v.clone();
    }
    let route: Route =
        serde_json::from_value(merged).map_err(|e| bad(format!("invalid route: {e}")))?;
    // 経路の検査で、音声デバイスの構成を外部コマンドやファイルから読むことがある
    let (server_core, next) = (app.server_core.clone(), route.clone());
    blocking(move || server_core.set_route(next)).await?;
    settled_response(&app, &wait, json!({"route": route})).await
}

async fn devices(State(app): State<App>) -> Api {
    let server_core = app.server_core.clone();
    let list = blocking(move || server_core.devices()).await?;
    Ok(Json(
        json!({"sample_rate": app.server_core.options().device_rate, "devices": list}),
    ))
}

async fn start(State(app): State<App>, Query(wait): Query<WaitQuery>) -> Api {
    app.server_core.start()?;
    settled_response(&app, &wait, json!({})).await
}

async fn stop(State(app): State<App>, Query(wait): Query<WaitQuery>) -> Api {
    app.server_core.stop()?;
    settled_response(&app, &wait, json!({})).await
}

async fn status(State(app): State<App>) -> Api {
    Ok(Json(
        serde_json::to_value(app.server_core.status()).unwrap(),
    ))
}

fn not_found() -> ApiError {
    ApiError(
        StatusCode::NOT_FOUND,
        "not_found",
        "no such endpoint".into(),
    )
}

fn content_type(path: &std::path::Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "wasm" => "application/wasm",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// API でも WebSocket でもないパス: `--web-dir` があればその中のファイル (GUI) を返す。無ければ 404。
/// - `..` や `\`、パーセント符号を含むパスは受けない。解決後の実体が web_dir の外 (リンク) なら返さない。
/// - 拡張子の無いパスでファイルが無いときは `index.html` を返す (画面側のルーティング用)。
async fn fallback(State(app): State<App>, req: Request) -> Response {
    let path = req.uri().path();
    let Some(dir) = app.cfg.web_dir.as_ref() else {
        return not_found().into_response();
    };
    let is_read =
        req.method() == axum::http::Method::GET || req.method() == axum::http::Method::HEAD;
    if !is_read
        || path.starts_with("/api/")
        || path.starts_with("/ws/")
        || path.contains("..")
        || path.contains('\\')
        || path.contains('%')
    {
        return not_found().into_response();
    }
    let rel = path.trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };
    let (dir, rel) = (dir.clone(), rel.to_string());
    let found = tokio::task::spawn_blocking(move || {
        let root = dir.canonicalize().ok()?;
        let mut file = root.join(&rel);
        if !file.is_file() && std::path::Path::new(&rel).extension().is_none() {
            file = root.join("index.html");
        }
        let file = file.canonicalize().ok()?;
        if !file.starts_with(&root) || !file.is_file() {
            return None;
        }
        let bytes = std::fs::read(&file).ok()?;
        Some((content_type(&file), bytes))
    })
    .await
    .ok()
    .flatten();
    match found {
        Some((kind, bytes)) => {
            // index.html は毎回確かめ直す。名前にハッシュの入った assets/ 以下は長く持ってよい
            let cache = if path.starts_with("/assets/") {
                "public, max-age=31536000, immutable"
            } else {
                "no-cache"
            };
            (
                [
                    (header::CONTENT_TYPE, kind),
                    (header::CACHE_CONTROL, cache),
                    (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
                ],
                bytes,
            )
                .into_response()
        }
        None => not_found().into_response(),
    }
}

// ------------------------------------------------------------------------------------------------- WebSocket: 音声

#[derive(Deserialize)]
struct Hello {
    #[serde(rename = "type")]
    kind: String,
    sample_rate: u32,
    /// "f32" (既定) / "i16"。リトルエンディアン、モノラル。
    format: Option<String>,
    channels: Option<u32>,
    out_sample_rate: Option<u32>,
    out_format: Option<String>,
}

#[derive(Clone, Copy, PartialEq)]
enum Pcm {
    F32,
    I16,
}

fn pcm_format(name: Option<&str>) -> Option<Pcm> {
    match name {
        None | Some("f32") => Some(Pcm::F32),
        Some("i16") => Some(Pcm::I16),
        _ => None,
    }
}

/// 出力フレーム: 24 バイトのヘッダ (すべてリトルエンディアン) + PCM。
///   u32 seq | u32 n_samples | u64 input_end | u64 dropped
fn encode_block(b: &OutBlock, format: Pcm) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + b.samples.len() * 4);
    out.extend_from_slice(&b.seq.to_le_bytes());
    out.extend_from_slice(&(b.samples.len() as u32).to_le_bytes());
    out.extend_from_slice(&b.input_end.to_le_bytes());
    out.extend_from_slice(&b.dropped.to_le_bytes());
    match format {
        Pcm::F32 => b
            .samples
            .iter()
            .for_each(|v| out.extend_from_slice(&v.to_le_bytes())),
        Pcm::I16 => b.samples.iter().for_each(|v| {
            out.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
        }),
    }
    out
}

fn decode_pcm(bytes: &[u8], format: Pcm, out: &mut Vec<f32>) -> bool {
    out.clear();
    match format {
        Pcm::F32 if bytes.len() % 4 == 0 => {
            out.extend(bytes.chunks_exact(4).map(|c| {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if v.is_finite() {
                    v.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            }));
            true
        }
        Pcm::I16 if bytes.len() % 2 == 0 => {
            out.extend(
                bytes
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0),
            );
            true
        }
        _ => false,
    }
}

/// 状態通知の接続数。接続が成立しなかったとき (upgrade の失敗) も、途中で打ち切られたときも、必ず数を戻す。
struct EventSlot(Arc<AtomicUsize>);
impl EventSlot {
    const MAX: usize = 16;
    fn take(count: &Arc<AtomicUsize>) -> Option<EventSlot> {
        // 先に作っておけば、上限を超えていたときも drop で戻る
        let slot = EventSlot(count.clone());
        (count.fetch_add(1, Ordering::AcqRel) < Self::MAX).then_some(slot)
    }
}
impl Drop for EventSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct BusyGuard(Arc<AtomicBool>);
impl Drop for BusyGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

async fn ws_audio(State(app): State<App>, ws: WebSocketUpgrade) -> Response {
    // 同時 1 接続。2 つ目は HTTP の段階で断る (WebSocket にはしない)
    if app
        .audio_busy
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return ApiError(
            StatusCode::CONFLICT,
            "conflict",
            "an audio client is already connected (only one is allowed)".into(),
        )
        .into_response();
    }
    let guard = BusyGuard(app.audio_busy.clone());
    ws.max_message_size(4 << 20)
        .max_frame_size(4 << 20)
        .on_upgrade(move |socket| audio_session(socket, app, guard))
}

async fn ws_fail(socket: &mut WebSocket, code: &str, message: &str) {
    let _ = socket
        .send(Message::Text(
            json!({"type": "error", "code": code, "message": message}).to_string(),
        ))
        .await;
    let _ = socket.send(Message::Close(None)).await;
}

async fn audio_session(mut socket: WebSocket, app: App, _guard: BusyGuard) {
    // 1. hello (JSON テキスト) を待つ
    let hello = match tokio::time::timeout(Duration::from_secs(10), socket.recv()).await {
        Ok(Some(Ok(Message::Text(t)))) => {
            serde_json::from_str::<Hello>(&t).map_err(|e| e.to_string())
        }
        Ok(_) => Err("the first message must be a JSON text message".to_string()),
        Err(_) => Err("no hello within 10 s".to_string()),
    };
    let hello = match hello {
        Ok(h) if h.kind == "hello" && h.channels.unwrap_or(1) == 1 => h,
        Ok(_) => {
            return ws_fail(
                &mut socket,
                "invalid_argument",
                "expected {\"type\":\"hello\", ...} with mono audio (channels = 1)",
            )
            .await;
        }
        Err(e) => {
            return ws_fail(&mut socket, "invalid_argument", &format!("bad hello: {e}")).await;
        }
    };
    let (Some(in_fmt), Some(out_fmt)) = (
        pcm_format(hello.format.as_deref()),
        pcm_format(hello.out_format.as_deref().or(hello.format.as_deref())),
    ) else {
        return ws_fail(
            &mut socket,
            "invalid_argument",
            "format must be \"f32\" or \"i16\"",
        )
        .await;
    };
    let out_rate = hello.out_sample_rate.unwrap_or(hello.sample_rate);
    // 2. server-core のポートにつなぐ。出力は上限つきのキュー経由 (受け手が読まなければ切る)
    let (tx, mut rx) = tokio::sync::mpsc::channel::<OutBlock>(256);
    let port = app.server_core.port();
    let id = match port.attach(
        hello.sample_rate,
        out_rate,
        Box::new(move |block| tx.try_send(block).is_ok()),
    ) {
        Ok(id) => id,
        Err(e) => return ws_fail(&mut socket, e.code, &e.message).await,
    };
    let st = app.server_core.status();
    let ready = json!({
        "type": "ready",
        "session": id,
        "sample_rate": hello.sample_rate,
        "format": if in_fmt == Pcm::F32 { "f32" } else { "i16" },
        "out_sample_rate": out_rate,
        "out_format": if out_fmt == Pcm::F32 { "f32" } else { "i16" },
        "chunk_sec": st.engine.as_ref().map(|e| e.chunk_sec).or_else(|| app.server_core.settings().model.map(|m| m.chunk_ms() as f64 / 1000.0)),
        "state": st.state,
        "route": st.route,
        "frame_header": "u32 seq, u32 n_samples, u64 input_end, u64 dropped (little endian, 24 bytes), then PCM",
    });
    if socket.send(Message::Text(ready.to_string())).await.is_ok() {
        let mut samples = Vec::new();
        loop {
            tokio::select! {
                incoming = socket.recv() => match incoming {
                    Some(Ok(Message::Binary(bytes))) => {
                        if !decode_pcm(&bytes, in_fmt, &mut samples) {
                            ws_fail(&mut socket, "invalid_argument", "binary message length is not a whole number of samples").await;
                            break;
                        }
                        if !port.push(id, &samples) {
                            ws_fail(&mut socket, "conflict", "the stream was closed by the server (output queue overflow)").await;
                            break;
                        }
                    }
                    Some(Ok(Message::Text(t))) => {
                        // {"type":"ping", ...} にはそのまま pong を返す (経路の往復時間の測定用)
                        if let Ok(mut v) = serde_json::from_str::<Value>(&t) {
                            if v["type"] == "ping" {
                                v["type"] = json!("pong");
                                if socket.send(Message::Text(v.to_string())).await.is_err() {
                                    break;
                                }
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) => {
                        // 閉じる合図にはこちらも閉じる合図を返してから終わる (相手側で「切断された」扱いにならないように)
                        // (返事の Close は受信時に用意されている。次の recv がそれを送り出して None を返す)
                        port.detach(id);
                        let _ = tokio::time::timeout(Duration::from_secs(1), async { while let Some(Ok(_)) = socket.recv().await {} }).await;
                        return;
                    }
                    Some(Err(_)) | None => break,
                    Some(Ok(_)) => {}
                },
                block = rx.recv() => match block {
                    Some(b) => {
                        if socket.send(Message::Binary(encode_block(&b, out_fmt))).await.is_err() {
                            break;
                        }
                    }
                    None => {
                        ws_fail(&mut socket, "conflict", "the stream was closed by the server").await;
                        break;
                    }
                },
            }
        }
    }
    port.detach(id);
}

// ------------------------------------------------------------------------------------------------- WebSocket: 状態通知

async fn ws_events(State(app): State<App>, ws: WebSocketUpgrade) -> Response {
    let Some(slot) = EventSlot::take(&app.event_clients) else {
        return ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "conflict",
            "too many event clients".into(),
        )
        .into_response();
    };
    ws.on_upgrade(move |socket| async move {
        let _slot = slot;
        events_session(socket, &app).await;
    })
}

/// 状態が変わったら (最短 100 ms 間隔)、変わらなくても 1 秒ごとに、`{"type":"status", ...}` を送る。
async fn events_session(mut socket: WebSocket, app: &App) {
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    // 受け手が遅くて送信で止まったあとに、遅れた分をまとめて送らない
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut last: Option<(u64, Option<server_core::PortStatus>, u64)> = None;
    let mut quiet = 0u32;
    loop {
        tokio::select! {
            _ = tick.tick() => {
                let key = app.server_core.status_key();
                quiet += 1;
                if last.as_ref() != Some(&key) || quiet >= 10 {
                    quiet = 0;
                    last = Some(key);
                    // 状態を作るときにファイルやライブラリを調べることがあるので、tokio のスレッドでは行わない
                    let core = app.server_core.clone();
                    let Ok(st) = tokio::task::spawn_blocking(move || core.status()).await else {
                        return;
                    };
                    let mut v = serde_json::to_value(&st).unwrap();
                    v["type"] = json!("status");
                    if socket.send(Message::Text(v.to_string())).await.is_err() {
                        return;
                    }
                }
            }
            incoming = socket.recv() => match incoming {
                Some(Ok(Message::Close(_))) | Some(Err(_)) | None => return,
                _ => {}
            },
        }
    }
}

// ------------------------------------------------------------------------------------------------- 組み立て

pub fn router(server_core: Arc<ServerCore>, cfg: ServerConfig, addr: SocketAddr) -> Router {
    let app = App {
        server_core,
        cfg: Arc::new(cfg),
        addr,
        audio_busy: Arc::new(AtomicBool::new(false)),
        event_clients: Arc::new(AtomicUsize::new(0)),
    };
    let api = Router::new()
        .route("/info", get(info))
        .route("/models", get(models_list).post(models_import_path))
        // アップロード 3 種は本文を自分で数えながら受ける (上限は ServerConfig。超過は 413 を統一形式で返す)
        .route("/models/upload", post(models_upload))
        .route(
            "/models/:id",
            get(model_get).patch(model_patch).delete(model_delete),
        )
        .route(
            "/models/:id/index",
            post(model_index_import)
                .put(model_index_put)
                .delete(model_index_delete),
        )
        .route(
            "/models/:id/icon",
            get(model_icon_get)
                .put(model_icon_put)
                .delete(model_icon_delete),
        )
        .route("/models/:id/select", post(model_select))
        .route("/models/:id/move", post(model_move))
        .route("/settings", get(settings_get).patch(settings_patch))
        .route("/route", get(route_get).put(route_put))
        .route("/audio/devices", get(devices))
        .route("/cache", get(cache_get).delete(cache_delete))
        .route("/samples", get(samples_get))
        .route("/samples/:id/download", post(sample_download))
        .route("/samples/:id/cancel", post(sample_cancel))
        .route("/storage", get(storage_get))
        .route("/reset", post(reset_post))
        .route("/logs", get(logs_get))
        .route("/logs/download", get(logs_download))
        .route("/gpu-runtime", get(gpu_runtime_get))
        .route("/gpu-runtime/download", post(gpu_runtime_download))
        .route("/gpu-runtime/cancel", post(gpu_runtime_cancel))
        .route("/shared-models", get(shared_get))
        .route("/shared-models/download", post(shared_download))
        .route("/start", post(start))
        .route("/stop", post(stop))
        .route("/status", get(status));
    Router::new()
        .nest("/api/v1", api)
        .route("/ws/audio", get(ws_audio))
        .route("/ws/events", get(ws_events))
        .fallback(fallback)
        // 既定の本文上限 (アップロード以外): 1 MiB
        .layer(DefaultBodyLimit::max(1 << 20))
        .layer(middleware::from_fn_with_state(app.clone(), guard))
        .with_state(app)
}

/// `shutdown` が完了するまで待ち受ける。
pub async fn serve(
    listener: tokio::net::TcpListener,
    server_core: Arc<ServerCore>,
    cfg: ServerConfig,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let addr = listener.local_addr()?;
    let tls = cfg.tls.clone();
    let app = router(server_core, cfg, addr);
    let stop = async move {
        #[cfg(unix)]
        {
            let mut term =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                    .expect("SIGTERM handler");
            tokio::select! {
                _ = shutdown => {}
                _ = term.recv() => {}
            }
        }
        #[cfg(not(unix))]
        shutdown.await;
    };
    // 停止の合図の後、開いたままの接続 (WebSocket) を最大 2 秒だけ待って終わる
    let (tx, mut rx) = tokio::sync::watch::channel(false);
    let graceful = async move {
        stop.await;
        let _ = tx.send(true);
    };
    let deadline = async move {
        while !*rx.borrow() {
            if rx.changed().await.is_err() {
                std::future::pending::<()>().await;
            }
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    };
    if let Some((cert, key)) = tls {
        // HTTPS / WSS: rustls (暗号は ring)。TCP_NODELAY も同じく有効にする
        // (ring は「耐量子の方式が無い」として非推奨の印が付いているが、aws-lc-rs は mingw のクロスビルドで cmake / nasm が要るので使わない)
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let config = axum_server::tls_rustls::RustlsConfig::from_pem(cert, key).await?;
        let handle = axum_server::Handle::new();
        let stopper = handle.clone();
        tokio::spawn(async move {
            graceful.await;
            stopper.graceful_shutdown(Some(Duration::from_secs(2)));
        });
        let acceptor = axum_server::tls_rustls::RustlsAcceptor::new(config)
            .acceptor(axum_server::accept::NoDelayAcceptor::new());
        return axum_server::from_tcp(listener.into_std()?)
            .acceptor(acceptor)
            .handle(handle)
            .serve(app.into_make_service_with_connect_info::<SocketAddr>())
            .await;
    }
    tokio::select! {
        // TCP_NODELAY: 音声の小さなフレームを Nagle で待たせない (遅延 ACK と重なると送信が大きく遅れる)
        r = axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).tcp_nodelay(true).with_graceful_shutdown(graceful) => r,
        _ = deadline => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::{EventSlot, own_lan_origin, percent_decode};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn query_tokens_are_percent_decoded() {
        assert_eq!(percent_decode("a%2Bb%2Fc%3D"), b"a+b/c=");
        assert_eq!(percent_decode("a+b"), b"a+b");
        // 壊れた並びはそのまま
        assert_eq!(percent_decode("100%"), b"100%");
        assert_eq!(percent_decode("%zz%4"), b"%zz%4");
        assert_eq!(percent_decode("%E3%81%82"), "あ".as_bytes());
    }

    #[test]
    fn event_slots_are_returned_when_dropped() {
        let count = Arc::new(AtomicUsize::new(0));
        let slots: Vec<_> = (0..EventSlot::MAX)
            .map(|_| EventSlot::take(&count).unwrap())
            .collect();
        assert!(EventSlot::take(&count).is_none());
        assert_eq!(count.load(Ordering::Relaxed), EventSlot::MAX);
        drop(slots);
        assert_eq!(count.load(Ordering::Relaxed), 0);
        assert!(EventSlot::take(&count).is_some());
    }

    #[test]
    fn lan_origin_is_accepted_only_for_ip_addresses_and_the_own_hostname() {
        let names = vec!["mypc".to_string()];
        // このサーバ自身が配信した画面: Origin = スキーム + Host ヘッダ、host は IP アドレスかこの PC の名前
        assert!(own_lan_origin(
            "http://192.168.0.3:18888",
            "192.168.0.3:18888",
            &names
        ));
        assert!(own_lan_origin(
            "https://192.168.0.3:18888",
            "192.168.0.3:18888",
            &names
        ));
        assert!(own_lan_origin(
            "https://[fe80::1]:18888",
            "[fe80::1]:18888",
            &names
        ));
        assert!(own_lan_origin("http://mypc:18888", "mypc:18888", &names));
        assert!(own_lan_origin(
            "https://MyPC.local:18888",
            "mypc.local:18888",
            &names
        ));
        // Origin と Host が違う (別のサイトのページからの要求)
        assert!(!own_lan_origin(
            "http://192.168.0.9:18888",
            "192.168.0.3:18888",
            &names
        ));
        assert!(!own_lan_origin(
            "http://192.168.0.3:8080",
            "192.168.0.3:18888",
            &names
        ));
        // DNS リバインディング: 攻撃者のドメインでは Origin と Host が一致するが、IP でもこの PC の名前でもないので受けない
        assert!(!own_lan_origin(
            "http://evil.example:18888",
            "evil.example:18888",
            &names
        ));
        assert!(!own_lan_origin(
            "http://192.168.0.3.evil.example:18888",
            "192.168.0.3.evil.example:18888",
            &names
        ));
        assert!(!own_lan_origin("null", "192.168.0.3:18888", &names));
        assert!(!own_lan_origin(
            "ftp://192.168.0.3:18888",
            "192.168.0.3:18888",
            &names
        ));
    }
}
