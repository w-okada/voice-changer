//! VCClient のウィンドウ (Tauri)。`vcclient-server --gui` が子プロセスとして開く。
//! 単体で起動されたとき (アイコンをダブルクリックしたとき) は、隣にある `vcclient-server` を `--gui` 付きで
//! 立ち上げて自分は終わる (Windows ではコンソールの窓を出さない)。そのサーバが、あらためてこのプログラムを開く。
//! 画面 (src/apps/gui の dist) を表示するだけで、サーバもエンジンも持たない。サーバの場所とトークンは環境変数で
//! 受け取り、操作はすべて REST / WebSocket を通る (ブラウザから `vcclient-server --web-dir` を開いたときと同じ画面・同じ経路)。
//! Tauri の invoke で渡すのは「サーバの場所とトークン」と「外部リンクを既定のブラウザで開く」だけ。
//!
//! - `VCCLIENT_SERVER_URL` (例: http://127.0.0.1:18888)、`VCCLIENT_SERVER_TOKEN` (空: トークンなし)
//! - `VCCLIENT_SERVER_PIPE=1`: 標準入力がサーバとつながったパイプ。サーバが終わると閉じるので、それを見てウィンドウも終わる。
//!
//! ウィンドウを閉じるとこのプロセスが終わり、サーバはそれを見て終わる。
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{io::Read, sync::OnceLock};

#[derive(Clone, serde::Serialize)]
struct Endpoint {
    url: String,
    token: Option<String>,
}

/// 画面に、サーバの場所とトークンを渡す。
#[tauri::command]
fn server_endpoint(state: tauri::State<'_, Endpoint>) -> Endpoint {
    state.inner().clone()
}

/// 外部リンク (ヘッダの GitHub / 支援する、利用規約、ライセンスの URL) を、OS の既定のブラウザで開く。
/// ウィンドウの中では開かない (画面が置き換わってしまうため)。http / https の URL だけを受ける。
#[tauri::command]
fn open_external(url: String) -> Result<(), String> {
    let ok = (url.starts_with("https://") || url.starts_with("http://"))
        && url.len() <= 2048
        && !url
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '"');
    if !ok {
        return Err("only http(s) URLs can be opened".into());
    }
    let mut command;
    #[cfg(target_os = "macos")]
    {
        command = std::process::Command::new("open");
        command.arg(&url);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // rundll32 url.dll,FileProtocolHandler <URL>: シェル (cmd) を通さずに既定のブラウザへ渡す
        command = std::process::Command::new("rundll32.exe");
        command.arg("url.dll,FileProtocolHandler").arg(&url);
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        command = std::process::Command::new("xdg-open");
        command.arg(&url);
    }
    command
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map(|mut child| {
            // 終了を引き取る (Unix でゾンビを残さない)
            std::thread::spawn(move || {
                let _ = child.wait();
            });
        })
        .map_err(|e| format!("the browser could not be started: {e}"))
}

/// 単体で起動されたとき: 隣の `vcclient-server` をウィンドウつきで立ち上げる (引数はそのまま渡す)。
/// 立ち上がったら Ok (呼び出し側はそのまま終わる)。できなければ、利用者に見せる理由を返す。
fn start_server() -> Result<(), String> {
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let server = me
        .parent()
        .ok_or("the folder of this application is unknown")?
        .join(format!("vcclient-server{}", std::env::consts::EXE_SUFFIX));
    if !server.is_file() {
        return Err(format!(
            "{} was not found.\nKeep this application in the same folder as vcclient-server.",
            server.display()
        ));
    }
    let mut command = std::process::Command::new(&server);
    command
        .arg("--gui")
        .arg("--gui-app")
        .arg(&me)
        .args(std::env::args_os().skip(1))
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: コンソールの窓を作らない
    }
    let mut child = command
        .spawn()
        .map_err(|e| format!("{} could not be started: {e}", server.display()))?;
    // すぐに失敗して終わった (データの置き場が開けないなど) なら知らせる。動き続けていれば任せて終わる
    let until = std::time::Instant::now() + std::time::Duration::from_millis(1500);
    while std::time::Instant::now() < until {
        match child.try_wait() {
            Ok(Some(status)) if !status.success() => {
                return Err(format!(
                    "vcclient-server stopped right after starting ({status}).\nRun it from a terminal to see the reason:\n{} --gui",
                    server.display()
                ));
            }
            Ok(Some(_)) => return Ok(()),
            _ => std::thread::sleep(std::time::Duration::from_millis(50)),
        }
    }
    Ok(())
}

/// 開いたウィンドウ (サーバが終わったときに閉じるため)。
static WINDOW: OnceLock<tauri::AppHandle> = OnceLock::new();

fn main() {
    let env = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let endpoint = env("VCCLIENT_SERVER_URL").map(|url| Endpoint {
        url: url.trim_end_matches('/').to_string(),
        token: env("VCCLIENT_SERVER_TOKEN"),
    });
    // 単体で起動された: サーバを立ち上げて終わる。できなかったときだけ、下で理由を出す
    let problem = match &endpoint {
        Some(_) => None,
        None => match start_server() {
            Ok(()) => return,
            Err(message) => Some(message),
        },
    };
    if env("VCCLIENT_SERVER_PIPE").is_some() {
        // サーバが終わると標準入力が閉じる (読み込みが 0 か失敗で返る)。それを見て、このプロセスも終わる。
        // ウィンドウを作る前から見ておく (ウィンドウを作る途中で止まっていても、取り残されないように)
        std::thread::spawn(|| {
            let mut buffer = [0u8; 64];
            let mut stdin = std::io::stdin();
            while matches!(stdin.read(&mut buffer), Ok(n) if n > 0) {}
            if let Some(handle) = WINDOW.get() {
                // 通常はこれで終わる。イベントループが応じないときのために、少し待って打ち切る
                handle.exit(0);
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
            std::process::exit(0);
        });
    }

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(endpoint.clone().unwrap_or(Endpoint {
            url: String::new(),
            token: None,
        }))
        .invoke_handler(tauri::generate_handler![server_endpoint, open_external])
        .setup(move |app| {
            // macOS の .app は Dock に出ない設定 (LSUIElement) で配る (サーバのプロセスが Dock に出ないように)。
            // ウィンドウのプロセスだけ、ふつうのアプリとして Dock に出す
            #[cfg(target_os = "macos")]
            app.set_activation_policy(tauri::ActivationPolicy::Regular);
            let handle = app.handle().clone();
            if endpoint.is_none() {
                // サーバを立ち上げられなかった: 理由を伝えて終わる
                use tauri_plugin_dialog::{DialogExt, MessageDialogKind};
                app.dialog()
                    .message(problem.clone().unwrap_or_default())
                    .kind(MessageDialogKind::Error)
                    .title("Realtime Voice Changer Client")
                    .show(move |_| handle.exit(1));
            } else {
                let _ = WINDOW.set(handle);
            }
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("the window could not be created");
}
