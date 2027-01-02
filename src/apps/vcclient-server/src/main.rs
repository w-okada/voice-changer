//! vcclient-server: server-core + REST / WebSocket サーバ (GUI なし)。
use server_core::{ProcessPriority, ServerCore, ServerCoreOptions, ThreadPriority};
use std::{path::PathBuf, sync::Arc};
use vcclient_server::{ServerConfig, serve};

#[cfg(target_os = "macos")]
mod macos_app;

const USAGE: &str = "\
vcclient-server: ボイスチェンジャーのサーバ (server-core + REST / WebSocket)

使い方: vcclient-server [オプション]
  --data-dir DIR        モデルと状態の置き場。既定: Linux $XDG_DATA_HOME/vcclient (無ければ ~/.local/share/vcclient)、
                        Windows %APPDATA%\\vcclient、macOS ~/Library/Application Support/vcclient
  --hubert PATH         hubert_base.pt。既定: <data-dir>/shared/hubert_base.pt (無ければ自動で取得する)
  --astraf0 PATH        astraf0.pt (音高の推定)。既定: <data-dir>/shared/astraf0.pt (設定で選ばれていれば自動で取得する)
  --rmvpe PATH          rmvpe.pt (音高の推定)。既定: <data-dir>/shared/rmvpe.pt (同上)
                        --hubert / --astraf0 / --rmvpe で場所を明示したファイルは、取得も照合もしない
  --causal-hubert PATH  因果的 HuBERT のファイル (軽量化モード 2 が使う)。既定: <data-dir>/shared/causal_hubert/ の下
                        (軽量化モード 2 を選んだときに自動で取得する)。場所を明示したファイルは、取得も照合もしない
  --no-auto-download    共用モデル (HuBERT / AstraF0 など) が無くても自動で取得しない (外部への通信をしない)
  --shared-models-url URL  取得元の差し替え (ミラーや社内配布用)。URL/hubert_base.pt、URL/astraf0.pt、URL/rmvpe.pt を取りに行く
                        (特徴抽出モデルは URL/embedders/、因果的 HuBERT は URL/causal_hubert/ の下)
                        (HTTPS のみ。差し替えても SHA-256 は照合する)
  --sample-models-url URL  サンプルモデルの取得元の差し替え (同じ流儀。URL/<配布元でのパス> を取りに行く。SHA-256 は照合する)
  --gpu-runtime-url URL  (Linux) GPU 用ライブラリ (NVIDIA の wheel) の取得元の差し替え。URL/<wheel のファイル名> を取りに行く
                        (HTTPS のみ。SHA-256 は照合する)。取得は、利用者が画面か API で指示したときだけ行う
  --cache-dir DIR       GPU バックエンドのコンパイル結果の置き場。既定: <data-dir>/cache
  --backend-dir DIR     実行時に読み込むバックエンド (librvcn_trt.so) の場所。既定: 実行ファイルと同じ場所
  --listen ADDR         待ち受けアドレス。既定 127.0.0.1
  --port N              省くと 18888。使われていたら、空いているポートを 18889 から順に 20 個まで探す (実際の場所は起動時に表示)。
                        指定したときは、そのポートだけを使う (使われていたらエラー)。0 で OS が選ぶ空きポート
  --gui                 サーバを立てたあとにウィンドウ (vcclient-app。既定はこの実行ファイルと同じフォルダ) を子プロセスとして開く。
                        ウィンドウを閉じるとサーバも終わり、サーバが終わるとウィンドウも閉じる。このときは --port を省くと
                        空きポート、--token を省くとその場で作ったトークンになる
  --gui-app PATH        --gui で開くウィンドウのプログラムの場所
  --allow-lan           ループバック以外のアドレスで待ち受けることを許可する (--listen と併用)。このサーバ自身が配信した画面
                        (http(s)://<この PC の IP アドレスかホスト名>:<port>) からの要求は、--allow-origin なしで受ける
  --https               HTTPS / WSS で待ち受ける。証明書の指定が無ければ自己署名の証明書を作って <data-dir>/tls に置く
                        (ブラウザは最初に警告を出す)。LAN の別の PC のブラウザでマイクを使うには HTTPS が必要
  --tls-cert PATH       HTTPS の証明書 (PEM)。--tls-key と組で指定する (指定すると --https も有効)
  --tls-key PATH        HTTPS の秘密鍵 (PEM)
  --allow-origin URL    ブラウザからの接続を許可する Origin (複数指定可)。既定は自分自身と Tauri の Origin
  --token TEXT          指定すると全リクエストに `Authorization: Bearer TEXT` (WebSocket は ?token=TEXT も可) を要求する
  --max-upload-mb N     モデルのアップロード上限。既定 512
  --max-index-mb N      index のアップロード上限。既定 2048
  --max-icon-kb N       アイコン画像の上限。既定 2048
  --import-dir DIR      サーバ側のパス指定でモデル / index を取り込める場所 (複数指定可)。未指定ならパス指定の取り込みは不可
  --web-dir DIR         GUI (ビルド済みのフロントエンド。src/apps/gui/dist) の場所。指定するとブラウザで http://<待ち受け先>/ を開ける。
                        既定: 実行ファイルと同じフォルダの web (配布物。macOS の .app では Contents/Resources/web)。無ければ配信しない
  --all-audio-devices   (Linux) デバイスの一覧に、機器ごとの「共有 / 直接」に加えて ALSA の PCM をすべて出す
  --device-rate HZ      音声デバイスを開くレート。既定 48000 (Linux のみ。Windows / macOS はデバイスの現在のレートで開く)
  --thread-priority P   変換スレッドの優先度: normal | audio。既定 audio
                        (audio = Windows: MMCSS \"Pro Audio\" に登録、macOS: QoS USER_INTERACTIVE、Linux: 何もしない)
  --log-level L         ログの詳しさ: error | warn | info | debug。既定 info
  --log-dir DIR         ログのファイルの置き場。既定: <data-dir>/logs (vcclient-server.log。大きさで世代交代する)
  --no-log-file         ログをファイルに書かない (標準エラーと GET /api/v1/logs だけ)
  --log-max-mb N        ログの 1 ファイルの上限。既定 5
  --log-files N         残す古い世代の数。既定 3
  --reset TARGETS       サーバを起動せずに、データを初期化して終わる (画面を開けないほど壊れたとき用)。TARGETS はカンマ区切り:
                        settings,model_settings,models,cache,shared_models,gpu_runtime,tls,logs または all。消す前に確認を求める
                        (--yes で省略)。そのデータディレクトリを使っているサーバを先に止めること
  --yes                 --reset の確認を省く
  --process-priority P  プロセスの優先度 (Windows のみ。ほかの OS では無視): auto | normal | high。既定 auto
                        (auto = CPU バックエンドで変換している間だけ HIGH_PRIORITY_CLASS、それ以外は NORMAL)
";

/// 推測されにくいトークン (このプロセスの間だけ有効)。標準ライブラリのハッシュの種 (プロセスごとに乱数) から作る。
fn random_token() -> String {
    use std::hash::{BuildHasher, Hasher};
    (0..4)
        .map(|i| {
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_u64(i);
            format!("{:016x}", h.finish())
        })
        .collect()
}

/// ウィンドウ (vcclient-app) の場所: `--gui-app`、無ければこの実行ファイルと同じフォルダ。
fn gui_app(given: Option<PathBuf>) -> Result<PathBuf, String> {
    let path = match given {
        Some(path) => path,
        None => std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|d| d.to_path_buf()))
            .ok_or("この実行ファイルのフォルダが分かりません")?
            .join(format!("vcclient-app{}", std::env::consts::EXE_SUFFIX)),
    };
    if !path.is_file() {
        return Err(format!("--gui: {} がありません", path.display()));
    }
    Ok(path)
}

/// macOS の .app の中の実行ファイルか (引数なしで起動された = アイコンをダブルクリックされたときは、ウィンドウつきで動く)。
fn in_app_bundle() -> bool {
    cfg!(target_os = "macos")
        && std::env::current_exe()
            .is_ok_and(|exe| exe.to_string_lossy().contains(".app/Contents/MacOS/"))
}

/// 配布物に入っている画面 (GUI の dist): 実行ファイルと同じフォルダの `web`、macOS の .app では `Contents/Resources/web`。
fn bundled_web_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    [dir.join("web"), dir.join("../Resources/web")]
        .into_iter()
        .find(|d| d.join("index.html").is_file())
}

/// `--reset`: サーバを起動せずに初期化する。消すものを表示して確認 (`--yes` で省略) してから消す。
fn reset_and_exit(
    targets: &str,
    yes: bool,
    data_dir: &std::path::Path,
    cache_dir: Option<PathBuf>,
    log_dir: Option<PathBuf>,
    hubert_explicit: bool,
    rmvpe_explicit: bool,
    astraf0_explicit: bool,
) -> ! {
    use server_core::reset;
    let names: Vec<&str> = targets
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let targets = reset::parse_targets(&names).unwrap_or_else(|e| {
        eprintln!("--reset: {e}");
        std::process::exit(2)
    });
    if !data_dir.is_dir() {
        eprintln!("データディレクトリがありません: {}", data_dir.display());
        std::process::exit(1);
    }
    let layout = reset::Layout {
        data_dir: data_dir.to_path_buf(),
        cache_dir,
        log_dir,
        hubert_explicit,
        rmvpe_explicit,
        astraf0_explicit,
    };
    let usage = reset::usage(&layout);
    println!("データディレクトリ: {}", usage.data_dir);
    println!("初期化するもの:");
    for t in usage.targets.iter().filter(|t| targets.contains(&t.target)) {
        println!(
            "  {:<15} {} 件, {} ファイル, {:.1} MB  ({}){}",
            t.target.name(),
            t.items,
            t.files,
            t.bytes as f64 / 1048576.0,
            t.path,
            t.note
                .as_ref()
                .map(|n| format!("  注意: {n}"))
                .unwrap_or_default()
        );
    }
    if !usage.other.is_empty() {
        println!(
            "触らないもの (このプログラムのものではない名前): {}",
            usage.other.join(", ")
        );
    }
    println!(
        "このデータディレクトリを使っているサーバが動いていれば、先に止めてください。元には戻せません。"
    );
    if !yes {
        print!("初期化しますか? 実行するには reset と入力: ");
        let _ = std::io::Write::flush(&mut std::io::stdout());
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
        if line.trim() != "reset" {
            println!("中止しました (何も消していません)。");
            std::process::exit(1);
        }
    }
    let report = reset::reset(&layout, &targets);
    for t in &report.done {
        println!(
            "  {:<15} {} 件, {} ファイル, {:.1} MB を初期化",
            t.target.name(),
            t.items,
            t.files,
            t.bytes as f64 / 1048576.0
        );
    }
    println!("解放: {:.1} MB", report.freed_bytes as f64 / 1048576.0);
    for k in &report.kept {
        println!("  残した: {} ({})", k.path, k.reason);
    }
    for f in &report.failed {
        println!("  消せなかった: {} ({})", f.path, f.reason);
    }
    std::process::exit(if report.failed.is_empty() { 0 } else { 1 })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut data_dir: Option<PathBuf> = None;
    let (mut hubert, mut rmvpe, mut cache_dir, mut backend_dir) =
        (None, None, None, None::<PathBuf>);
    let mut astraf0: Option<PathBuf> = None;
    let mut causal_hubert: Option<PathBuf> = None;
    let mut listen = "127.0.0.1".to_string();
    let mut port: Option<u16> = None;
    let (mut gui, mut gui_app_path) = (false, None::<PathBuf>);
    let mut allow_lan = false;
    let mut cfg = ServerConfig::default();
    let mut device_rate = 48_000u32;
    let mut thread_priority = ThreadPriority::Audio;
    let mut process_priority = ProcessPriority::Auto;
    let mut auto_download = true;
    let mut https = false;
    let (mut tls_cert, mut tls_key) = (None::<PathBuf>, None::<PathBuf>);
    let mut all_audio_devices = false;
    let mut shared_url: Option<String> = None;
    let mut sample_url: Option<String> = None;
    let mut gpu_runtime_url: Option<String> = None;
    let mut log = server_core::logging::LogOptions::default();
    let (mut log_dir, mut log_file) = (None::<PathBuf>, true);
    let (mut reset, mut yes) = (None::<String>, false);
    let fail = |m: String| -> ! {
        eprintln!("{m}\n\n{USAGE}");
        std::process::exit(2)
    };
    while let Some(a) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .unwrap_or_else(|| fail(format!("{name} には値が必要です")))
        };
        match a.as_str() {
            "--help" | "-h" => {
                print!("{USAGE}");
                return;
            }
            "--data-dir" => data_dir = Some(value("--data-dir").into()),
            "--hubert" => hubert = Some(PathBuf::from(value("--hubert"))),
            "--rmvpe" => rmvpe = Some(PathBuf::from(value("--rmvpe"))),
            "--astraf0" => astraf0 = Some(value("--astraf0").into()),
            "--causal-hubert" => causal_hubert = Some(value("--causal-hubert").into()),
            "--cache-dir" => cache_dir = Some(PathBuf::from(value("--cache-dir"))),
            "--backend-dir" => backend_dir = Some(value("--backend-dir").into()),
            "--listen" => listen = value("--listen"),
            "--port" => {
                port = Some(
                    value("--port")
                        .parse()
                        .unwrap_or_else(|_| fail("--port は 0〜65535".into())),
                )
            }
            "--gui" => gui = true,
            "--gui-app" => gui_app_path = Some(value("--gui-app").into()),
            "--allow-lan" => allow_lan = true,
            "--allow-origin" => cfg.allowed_origins.push(value("--allow-origin")),
            "--token" => cfg.token = Some(value("--token")),
            "--max-upload-mb" => {
                cfg.max_upload_bytes = value("--max-upload-mb")
                    .parse::<usize>()
                    .unwrap_or_else(|_| fail("--max-upload-mb は整数".into()))
                    << 20
            }
            "--max-index-mb" => {
                cfg.max_index_bytes = value("--max-index-mb")
                    .parse::<u64>()
                    .unwrap_or_else(|_| fail("--max-index-mb は整数".into()))
                    << 20
            }
            "--max-icon-kb" => {
                cfg.max_icon_bytes = value("--max-icon-kb")
                    .parse::<usize>()
                    .unwrap_or_else(|_| fail("--max-icon-kb は整数".into()))
                    << 10
            }
            "--import-dir" => cfg.import_dirs.push(value("--import-dir").into()),
            "--web-dir" => cfg.web_dir = Some(value("--web-dir").into()),
            "--no-auto-download" => auto_download = false,
            "--https" => https = true,
            "--tls-cert" => tls_cert = Some(value("--tls-cert").into()),
            "--tls-key" => tls_key = Some(value("--tls-key").into()),
            "--all-audio-devices" => all_audio_devices = true,
            "--shared-models-url" => shared_url = Some(value("--shared-models-url")),
            "--sample-models-url" => sample_url = Some(value("--sample-models-url")),
            "--gpu-runtime-url" => gpu_runtime_url = Some(value("--gpu-runtime-url")),
            "--log-level" => {
                log.level = server_core::logging::Level::from_name(&value("--log-level"))
                    .unwrap_or_else(|| fail("--log-level は error / warn / info / debug".into()))
            }
            "--log-dir" => log_dir = Some(value("--log-dir").into()),
            "--no-log-file" => log_file = false,
            "--log-max-mb" => {
                log.max_bytes = value("--log-max-mb")
                    .parse::<u64>()
                    .ok()
                    .filter(|n| (1..=1024).contains(n))
                    .unwrap_or_else(|| fail("--log-max-mb は 1〜1024".into()))
                    << 20
            }
            "--log-files" => {
                log.generations = value("--log-files")
                    .parse::<u32>()
                    .ok()
                    .filter(|n| *n <= 20)
                    .unwrap_or_else(|| fail("--log-files は 0〜20".into()))
            }
            "--reset" => reset = Some(value("--reset")),
            "--yes" => yes = true,
            "--device-rate" => {
                device_rate = value("--device-rate")
                    .parse()
                    .unwrap_or_else(|_| fail("--device-rate は整数".into()))
            }
            "--thread-priority" => {
                thread_priority = ThreadPriority::from_name(&value("--thread-priority"))
                    .unwrap_or_else(|| fail("--thread-priority は normal か audio".into()))
            }
            "--process-priority" => {
                process_priority = ProcessPriority::from_name(&value("--process-priority"))
                    .unwrap_or_else(|| fail("--process-priority は auto / normal / high".into()))
            }
            other => fail(format!("不明なオプション: {other}")),
        }
    }
    // macOS の .app の中の実行ファイルとして、引数なしで起動された (アイコンをダブルクリックした) ときはウィンドウつき
    if std::env::args().len() == 1 && in_app_bundle() {
        gui = true;
    }
    let ip: std::net::IpAddr = listen.parse().unwrap_or_else(|_| {
        fail(format!(
            "--listen の値が IP アドレスではありません: {listen}"
        ))
    });
    if !ip.is_loopback() && !allow_lan {
        fail(format!(
            "{ip} はループバックではありません。LAN に公開するには --allow-lan を付けてください (--token の併用を勧めます)"
        ));
    }
    let data_dir = data_dir.unwrap_or_else(|| {
        server_core::os::default_data_dir().unwrap_or_else(|| {
            fail("--data-dir を指定してください (既定の場所が分かりません)".into())
        })
    });
    if let Some(targets) = reset {
        reset_and_exit(
            &targets,
            yes,
            &data_dir,
            cache_dir,
            log_dir,
            hubert.is_some(),
            rmvpe.is_some(),
            astraf0.is_some(),
        );
    }
    // ウィンドウつきのときは、同じ PC のほかのプログラムから勝手に操作されないように、トークンを必ず付ける
    if gui && cfg.token.as_deref().is_none_or(str::is_empty) {
        cfg.token = Some(random_token());
    }
    let gui_app = gui.then(|| gui_app(gui_app_path).unwrap_or_else(|e| fail(e)));
    if cfg.web_dir.is_none() {
        cfg.web_dir = bundled_web_dir();
    }
    // 先にポートを取る (取れなければ、データの置き場を作ったり取得を始めたりする前に終わる)
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime");
    let listener = runtime
        .block_on(vcclient_server::bind_port(ip, port, gui))
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1)
        });
    let addr = listener.local_addr().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    let moved = port.is_none() && !gui && addr.port() != vcclient_server::DEFAULT_PORT;
    if moved {
        eprintln!(
            "vcclient-server: ポート {} は使われているので、{} を使います",
            vcclient_server::DEFAULT_PORT,
            addr.port()
        );
    }
    // ログ: ほかの何よりも先に始める (起動の失敗も残す)
    log.dir = log_file.then(|| log_dir.clone().unwrap_or_else(|| data_dir.join("logs")));
    log.data_dir = Some(data_dir.clone());
    let all_args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) =
        vcclient_server::start_logging("vcclient-server", log, &all_args, cfg.token.as_deref())
    {
        eprintln!("注意: {e}");
    }
    if let Some(dir) = backend_dir {
        // SAFETY: まだスレッドを作っていない (main の先頭、tokio の起動前)。
        unsafe { std::env::set_var("RVCN_BACKEND_DIR", dir) };
    }
    // HTTPS: 証明書の指定か、自己署名 (名前 = localhost、この PC のアドレスとホスト名、待ち受けアドレス、--allow-origin のホスト)
    cfg.hostnames = vcclient_server::tls::hostname().into_iter().collect();
    let mut self_signed = false;
    if tls_cert.is_some() != tls_key.is_some() {
        fail("--tls-cert と --tls-key は組で指定してください".into());
    }
    if let (Some(c), Some(k)) = (&tls_cert, &tls_key) {
        let read = |p: &PathBuf| {
            std::fs::read(p).unwrap_or_else(|e| fail(format!("{} を読めません: {e}", p.display())))
        };
        cfg.tls = Some((read(c), read(k)));
    } else if https {
        let mut names = vec!["localhost".to_string(), "127.0.0.1".into(), "::1".into()];
        if !ip.is_unspecified() {
            names.push(ip.to_string());
        }
        names.extend(
            vcclient_server::tls::lan_addresses()
                .iter()
                .map(|a| a.to_string()),
        );
        for h in &cfg.hostnames {
            names.push(h.clone());
            names.push(format!("{h}.local"));
        }
        for o in &cfg.allowed_origins {
            // "https://host:port" の host
            let rest = o.split_once("://").map(|x| x.1).unwrap_or(o);
            let host = rest.rsplit_once(':').map(|x| x.0).unwrap_or(rest);
            names.push(
                host.trim_start_matches('[')
                    .trim_end_matches(']')
                    .to_string(),
            );
        }
        cfg.tls = Some(
            vcclient_server::tls::self_signed(&data_dir.join("tls"), &names)
                .unwrap_or_else(|e| fail(format!("自己署名の証明書を作れません: {e}"))),
        );
        self_signed = true;
    }
    let scheme = if cfg.tls.is_some() { "https" } else { "http" };
    let shared = server_core::SharedOptions {
        auto_download,
        hubert_explicit: hubert.is_some(),
        rmvpe_explicit: rmvpe.is_some(),
        base_url: shared_url,
        sample_base_url: sample_url,
        gpu_runtime_base_url: gpu_runtime_url,
        ..Default::default()
    };
    let server_core = ServerCore::new(ServerCoreOptions {
        hubert: hubert.unwrap_or_else(|| data_dir.join("shared/hubert_base.pt")),
        rmvpe: rmvpe.unwrap_or_else(|| data_dir.join("shared/rmvpe.pt")),
        astraf0,
        causal_hubert,
        cache_dir,
        device_rate,
        device_period_ms: 10,
        thread_priority,
        process_priority,
        shared,
        all_audio_devices,
        data_dir,
    })
    .unwrap_or_else(|e| {
        server_core::log_error!("start", "cannot start error={:?}", e.to_string());
        server_core::logging::flush(std::time::Duration::from_secs(2));
        eprintln!("起動できません: {e}");
        std::process::exit(1)
    });
    #[cfg(target_os = "macos")]
    let with_gui = gui_app.is_some();
    // quit: システムから終了を求められた (macOS の .app だけが使う。ほかでは送る側を最後まで持っておくだけ)
    let (quit_tx, mut quit_rx) = tokio::sync::watch::channel(false);
    let run = async move {
        server_core::log_info!(
            "start",
            "listening on {scheme}://{addr} token_required={} lan={} default_port_in_use={moved} window={}",
            cfg.token.is_some(),
            !ip.is_loopback(),
            gui_app.is_some()
        );
        println!(
            "vcclient-server: {scheme}://{addr}  (REST /api/v1, WebSocket /ws/audio /ws/events){}",
            if cfg.token.is_some() {
                "  [token 必須]"
            } else {
                ""
            }
        );
        if !ip.is_loopback() {
            // LAN から開くときの URL (このサーバ自身が配信した画面からの要求は、--allow-origin なしで受ける)
            let mut urls: Vec<String> = vcclient_server::tls::lan_addresses()
                .iter()
                .map(|a| match a {
                    std::net::IpAddr::V6(v6) => format!("{scheme}://[{v6}]:{}/", addr.port()),
                    v4 => format!("{scheme}://{v4}:{}/", addr.port()),
                })
                .collect();
            urls.extend(
                cfg.hostnames
                    .iter()
                    .map(|h| format!("{scheme}://{h}.local:{}/", addr.port())),
            );
            println!("  LAN から開く URL: {}", urls.join("  "));
            if cfg.tls.is_none() {
                println!(
                    "  注意: HTTP のままでは、別の PC のブラウザのマイク / スピーカーは使えません (ブラウザの制限)。--https を付けてください"
                );
            }
        }
        if self_signed {
            println!(
                "  HTTPS は自己署名の証明書です。ブラウザが警告を出したら「詳細設定」→「アクセスする」を選んでください (初回だけ)"
            );
        }
        // ウィンドウ: サーバの場所とトークンは環境変数で渡す。標準入力のパイプは何も書かずに持っておき、
        // このプロセスが (異常終了も含めて) 終わると閉じるので、ウィンドウの側はそれを見て終わる。
        let mut window = match &gui_app {
            Some(app) => {
                let mut command = tokio::process::Command::new(app);
                command
                    .env("VCCLIENT_SERVER_URL", format!("{scheme}://{addr}"))
                    .env("VCCLIENT_SERVER_TOKEN", cfg.token.as_deref().unwrap_or(""))
                    .env("VCCLIENT_SERVER_PIPE", "1")
                    .stdin(std::process::Stdio::piped())
                    .kill_on_drop(true);
                let child = command
                    .spawn()
                    .map_err(|e| format!("--gui: {} を起動できません: {e}", app.display()))?;
                server_core::log_info!(
                    "start",
                    "window started app={:?}",
                    app.display().to_string()
                );
                println!(
                    "vcclient-server: ウィンドウを開きました ({})",
                    app.display()
                );
                Some(child)
            }
            None => None,
        };
        // closed: ウィンドウが閉じた → サーバを終える。ended: サーバが終わった → ウィンドウを閉じる。
        let (closed_tx, closed_rx) = tokio::sync::oneshot::channel::<()>();
        let (ended_tx, ended_rx) = tokio::sync::oneshot::channel::<()>();
        // パイプは、このプロセスが終わるまで持っておく (wait は標準入力を閉じてしまうので、先に取り出す)
        let _pipe = window.as_mut().and_then(|child| child.stdin.take());
        let watcher = window.map(|mut child| {
            tokio::spawn(async move {
                tokio::select! {
                    status = child.wait() => {
                        server_core::log_info!("start", "the window was closed status={status:?}");
                        let _ = closed_tx.send(());
                    }
                    _ = ended_rx => {
                        let _ = child.kill().await;
                    }
                }
            })
        });
        let with_window = watcher.is_some();
        let served = serve(listener, Arc::new(server_core), cfg, async move {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                Ok(_) = quit_rx.changed() => {}
                // (ウィンドウなしのときは、送る側が残らないのですぐに Err で返る。そのときは待ち続ける)
                closed = closed_rx => if closed.is_err() || !with_window {
                    let _ = tokio::signal::ctrl_c().await;
                }
            }
        })
        .await
        .map_err(|e| e.to_string());
        let _ = ended_tx.send(());
        if let Some(watcher) = watcher {
            let _ = watcher.await;
        }
        served
    };
    let serve_to_end = move || {
        let result: Result<(), String> = runtime.block_on(run);
        match &result {
            Ok(()) => server_core::log_info!("start", "shutting down"),
            Err(e) => server_core::log_error!("start", "server stopped with an error error={e:?}"),
        }
        server_core::logging::flush(std::time::Duration::from_secs(2));
        if let Err(e) = result {
            eprintln!("{e}");
            return 1;
        }
        0
    };
    #[cfg(target_os = "macos")]
    if with_gui && in_app_bundle() {
        macos_app::run(serve_to_end, move || {
            let _ = quit_tx.send(true);
        });
    }
    let code = serve_to_end();
    drop(quit_tx);
    if code != 0 {
        std::process::exit(code);
    }
}
