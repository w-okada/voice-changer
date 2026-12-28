//! vcclient-server の動作確認ツール (Linux / Windows / macOS 共通。シェルや curl / jq に頼らない)。
//! サーバを子プロセスとして 127.0.0.1 の指定ポートで起動し、REST で操作して結果を標準出力に書き、最後に必ず止める。
//!
//!   server_check <mode> --server <vcclient-server の実行ファイル> --data-dir DIR --hubert PATH [--astraf0 PATH] [--rmvpe PATH] [オプション]
//!
//! mode:
//!   info      `GET /info` の要約 (OS、バックエンド、優先度) と音声デバイスの一覧
//!   e2e       WebSocket の往復: バックエンド × モデルごとに ws_client で音声を流し、往復遅延と処理時間、超過数を出す
//!             必要: --models-dir DIR (test_voice_v2_<名前>.pth がある場所)、--wav FILE (48 kHz モノラル)、--ws-client PATH
//!   index     index の登録 → index_ratio の変更 → 削除 (--index FILE、--models の先頭のモデルを使う)
//!   device    マイク → スピーカーで動かして status を記録する (実際に音が出る。--gain-db で音量、既定 -30 dB)
//!             必要: --models-dir DIR。任意: --input NAME / --output NAME (省略時は既定のデバイス)、--out-status FILE
//!   open      音声デバイスを開けるかだけを確かめる (3 秒。出力ゲインは下限の -60 dB = 実質無音)。
//!             --no-mic を付けるとマイクを開かない (入力は ws のまま、出力デバイスだけ開く)
//!
//!   priority  プロセスの優先度 (`--process-priority auto`) が状態に追随するかを見る: 停止中 → --backends の各バックエンドで開始 →
//!             素通し → 素通し解除 → 停止、のそれぞれで status.process_priority (Windows は GetPriorityClass の値) を出す
//!
//!   sleep     スリープの抑止が状態に追随するかを見る: 停止中 → 開始 → prevent_sleep false → true → 素通し → 停止。
//!             各段階で status.sleep_inhibited を出す。--probe "コマンド" (sh -c で実行。Linux / macOS) を付けると、
//!             各段階でその出力のうち --probe-grep の語を含む行も出す (例: --probe "systemd-inhibit --list")。
//!             --hold S で、動作中のまま S 秒待つ
//!   cache     GPU キャッシュの掃除を見る: --backends の先頭のバックエンドで --models を順に選んで開始し、そのつど
//!             GET /cache の要約と所要時間を出す。--cache-max-gb で上限を先に設定する。最後に先頭のモデルを削除し、
//!             DELETE /cache で残りを消す
//!
//!   shared    共用モデル (HuBERT / AstraF0) の自動取得を見る: --hubert / --astraf0 を付けずに起動し、status.shared_models が
//!             落ち着くまで進み具合を出す。**実際の配布元から約 360 MB を取得する** (取得先は <data-dir>/data/shared)
//!
//! 共通のオプション:
//!   --port N (既定 28781)  --backends "cpu:default,directml:default" (backend:precision)  --models "40k,48k_nof0"
//!   --seconds S (既定 20)  --threads N (既定 4)  --pin "0,2,4,6" (既定: 固定なし)  --server-arg ARG (サーバへそのまま渡す。複数可)
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    net::TcpStream,
    path::PathBuf,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

fn arg(name: &str) -> Option<String> {
    let mut it = std::env::args().skip(2);
    while let Some(a) = it.next() {
        if a == name {
            return it.next();
        }
    }
    None
}

fn args_all(name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut it = std::env::args().skip(2);
    while let Some(a) = it.next() {
        if a == name {
            out.extend(it.next());
        }
    }
    out
}

struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    /// 1 リクエスト 1 接続の最小の HTTP クライアント。戻り値は (ステータス, 本文の JSON)。
    fn call(&self, method: &str, path: &str, body: Option<&Value>) -> (u16, Value) {
        let text = body.map(|b| b.to_string()).unwrap_or_default();
        let mut s = match TcpStream::connect(("127.0.0.1", self.port)) {
            Ok(s) => s,
            Err(e) => {
                return (
                    0,
                    json!({"error": {"code": "connect", "message": e.to_string()}}),
                );
            }
        };
        let _ = s.set_read_timeout(Some(Duration::from_secs(300)));
        let req = format!(
            "{method} /api/v1/{path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{text}",
            self.port,
            text.len()
        );
        if s.write_all(req.as_bytes()).is_err() {
            return (0, Value::Null);
        }
        let mut raw = Vec::new();
        let _ = s.read_to_end(&mut raw);
        let raw = String::from_utf8_lossy(&raw).into_owned();
        let status = raw
            .split_whitespace()
            .nth(1)
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        let body = raw.split_once("\r\n\r\n").map(|x| x.1).unwrap_or("");
        (status, serde_json::from_str(body).unwrap_or(Value::Null))
    }
    fn get(&self, path: &str) -> Value {
        self.call("GET", path, None).1
    }
    fn post(&self, path: &str, body: Option<Value>) -> Value {
        self.call("POST", path, body.as_ref()).1
    }
    fn status(&self) -> Value {
        self.get("status")
    }
    fn wait_running(&self, secs: u64) {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(secs) {
            if self.status()["state"] == "running" {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

fn r2(v: &Value) -> f64 {
    (v.as_f64().unwrap_or(0.0) * 100.0).round() / 100.0
}

fn perf_line(st: &Value) -> Value {
    let p = &st["perf"];
    json!({
        "blocks": p["blocks"], "proc_ms_p50": r2(&p["proc_ms_p50"]), "proc_ms_p99": r2(&p["proc_ms_p99"]),
        "proc_ms_max": r2(&p["proc_ms_max"]), "index_ms_last": r2(&p["index_ms_last"]),
        "resample_ms_last": r2(&p["resample_ms_last"]), "deadline_misses": p["deadline_misses"],
        "input_dropped_ms": p["input_dropped_ms"],
        "process_priority": st["process_priority"], "process_priority_warning": st["process_priority_warning"],
        "sleep_inhibited": st["sleep_inhibited"], "sleep_inhibit_warning": st["sleep_inhibit_warning"],
        "device_in_overruns": p["device_in_overruns"], "device_out_underruns": p["device_out_underruns"],
        "monitor_device": st["monitor_device"], "monitor_warning": st["monitor_warning"],
        "monitor_underruns": p["monitor_underruns"], "monitor_overruns": p["monitor_overruns"], "monitor_ms_last": p["monitor_ms_last"],
    })
}

fn engine_line(st: &Value) -> Value {
    let e = &st["engine"];
    json!({
        "state": st["state"], "error": st["last_error"], "build_ms": e["build_ms"].as_f64().map(|v| v.floor()),
        "in_sample_rate": e["in_sample_rate"], "out_sample_rate": e["out_sample_rate"], "latency_sec": e["latency_sec"],
        "description": e["description"], "index": e["index"],
    })
}

/// ws_client を動かして、その出力 (ready / wrote の行を除く) を表示する。
fn run_client(client: &str, port: u16, wav: &str, seconds: u64, extra: &[&str]) {
    let out = Command::new(client)
        .args(["--url", &format!("ws://127.0.0.1:{port}"), "--wav", wav])
        .args(["--seconds", &seconds.to_string()])
        .args(extra)
        .output();
    match out {
        Ok(o) => {
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            for line in text.lines() {
                if !line.starts_with("ready") && !line.starts_with("wrote") {
                    println!("{}", line.chars().take(400).collect::<String>());
                }
            }
        }
        Err(e) => println!("ws_client: {e}"),
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    if !matches!(
        mode.as_str(),
        "info" | "e2e" | "index" | "device" | "open" | "priority" | "sleep" | "cache" | "shared"
    ) {
        eprintln!(
            "usage: server_check info|e2e|index|device|open --server PATH --data-dir DIR --hubert PATH ... (see the top of examples/server_check.rs)"
        );
        std::process::exit(2);
    }
    let need = |name: &str| {
        arg(name).unwrap_or_else(|| {
            eprintln!("{name} is required");
            std::process::exit(2)
        })
    };
    let port: u16 = arg("--port").and_then(|v| v.parse().ok()).unwrap_or(28781);
    let seconds: u64 = arg("--seconds").and_then(|v| v.parse().ok()).unwrap_or(20);
    let threads: u32 = arg("--threads").and_then(|v| v.parse().ok()).unwrap_or(4);
    let pin: Vec<u32> = arg("--pin")
        .map(|v| v.split(',').filter_map(|c| c.trim().parse().ok()).collect())
        .unwrap_or_default();
    let backends: Vec<(String, String)> = arg("--backends")
        .unwrap_or_else(|| "cpu:default".into())
        .split(',')
        .map(|bp| {
            let (b, p) = bp.split_once(':').unwrap_or((bp, "default"));
            (b.to_string(), p.to_string())
        })
        .collect();
    let models: Vec<String> = arg("--models")
        .unwrap_or_else(|| "40k,32k,48k,40k_nof0,32k_nof0,48k_nof0".into())
        .split(',')
        .map(str::to_string)
        .collect();
    let data_dir = PathBuf::from(need("--data-dir"));
    let models_dir = arg("--models-dir");
    let index = arg("--index");
    if TcpStream::connect(("127.0.0.1", port)).is_ok() {
        eprintln!("port {port} is in use");
        std::process::exit(1);
    }
    let _ = std::fs::create_dir_all(&data_dir);
    let log = std::fs::File::create(data_dir.join("server_check_server.log")).expect("server log");
    let mut cmd = Command::new(need("--server"));
    cmd.arg("--data-dir")
        .arg(data_dir.join("data"))
        .args(["--port", &port.to_string()]);
    // --hubert を省くと、サーバはデータディレクトリの下を使い、無ければ自動で取得する (shared モードで確かめる)
    if let Some(h) = arg("--hubert") {
        cmd.args(["--hubert", &h]);
    }
    if let Some(a) = arg("--astraf0") {
        cmd.args(["--astraf0", &a]);
    }
    if let Some(r) = arg("--rmvpe") {
        cmd.args(["--rmvpe", &r]);
    }
    if let Some(d) = &models_dir {
        cmd.args(["--import-dir", d]);
    }
    if let Some(i) = &index {
        let dir = PathBuf::from(i);
        cmd.arg("--import-dir").arg(dir.parent().unwrap_or(&dir));
    }
    cmd.args(args_all("--server-arg"));
    let child = cmd
        .stdin(Stdio::null())
        .stdout(log.try_clone().expect("log"))
        .stderr(log)
        .spawn()
        .unwrap_or_else(|e| {
            eprintln!("cannot start the server: {e}");
            std::process::exit(1)
        });
    let sv = Server { child, port };
    let t0 = Instant::now();
    while sv.call("GET", "status", None).0 != 200 {
        if t0.elapsed() > Duration::from_secs(20) {
            eprintln!(
                "the server did not start (see server_check_server.log in the data directory)"
            );
            std::process::exit(1);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let info = sv.get("info");
    let avail: Vec<String> = info["backends"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|b| {
                    format!(
                        "{}={}",
                        b["name"].as_str().unwrap_or("?"),
                        if b["available"] == true { "yes" } else { "no" }
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    println!(
        "## server {} | os {} {} | backends {} | default {} recommended {} | priority {} | pid {} port {port}",
        info["version"].as_str().unwrap_or("?"),
        info["os"].as_str().unwrap_or("?"),
        info["arch"].as_str().unwrap_or("?"),
        avail.join(" "),
        info["default_backend"],
        info["recommended_backend"],
        info["priority"],
        sv.child.id()
    );
    let import = |names: &[String]| {
        let Some(dir) = &models_dir else {
            eprintln!("--models-dir is required");
            std::process::exit(2)
        };
        for m in names {
            // 前回の実行で残っているものは消して、ID を名前どおりにする
            sv.call("DELETE", &format!("models/{}", m.replace('_', "-")), None);
            let path = PathBuf::from(dir).join(format!("test_voice_v2_{m}.pth"));
            let r = sv.post("models", Some(json!({"path": path, "name": m})));
            let x = &r["model"];
            println!(
                "{}",
                json!({"id": x["id"], "sample_rate": x["sample_rate"], "has_f0": x["has_f0"], "error": r["error"]})
            );
        }
    };
    let id_of = |m: &str| m.replace('_', "-");
    match mode.as_str() {
        "info" => {
            let d = sv.get("audio/devices");
            println!("## audio devices (preferred rate {})", d["sample_rate"]);
            for e in d["devices"].as_array().into_iter().flatten() {
                println!("{e}");
            }
            if d["devices"].as_array().is_none_or(|a| a.is_empty()) {
                println!("(no device, or the list failed: {})", d["error"]);
            }
        }
        "e2e" => {
            let (wav, client) = (need("--wav"), need("--ws-client"));
            println!(
                "## client: 48 kHz i16, 20 ms chunks, real time, {seconds} s per run | threads {threads} pin {pin:?}"
            );
            import(&models);
            sv.call(
                "PUT",
                "route",
                // --monitor NAME: 変換後の音声をモニタ出力 (別のデバイス) にも流す
                Some(&json!({"input": "ws", "output": "ws", "monitor_device": arg("--monitor")})),
            );
            for (b, prec) in &backends {
                let r = sv.call(
                    "PATCH",
                    "settings",
                    Some(&json!({"backend": b, "precision": prec, "threads": threads, "cpu_affinity": pin})),
                );
                if !r.1["error"].is_null() {
                    println!("### backend {b}: {}", r.1["error"]);
                    continue;
                }
                for m in &models {
                    sv.post(&format!("models/{}/select", id_of(m)), None);
                    let r = sv.post("start?wait_ms=300000", None);
                    println!("### backend={b} precision={prec} model={m}");
                    println!("{}", engine_line(&r["status"]));
                    run_client(&client, port, &wav, seconds, &[]);
                    println!("{}", json!({"perf": perf_line(&sv.status())}));
                }
                println!("### backend={b} precision={prec} model switch while running");
                for m in [models.first(), models.last(), models.first()]
                    .into_iter()
                    .flatten()
                {
                    let t = Instant::now();
                    let r = sv.post(&format!("models/{}/select?wait_ms=300000", id_of(m)), None);
                    println!(
                        "{}",
                        json!({"model": m, "state": r["status"]["state"], "build_ms": r["status"]["engine"]["build_ms"].as_f64().map(|v| v.floor()), "request_ms": t.elapsed().as_millis() as u64})
                    );
                }
            }
            sv.call(
                "PATCH",
                "settings?wait_ms=300000",
                Some(&json!({"backend": "cpu", "precision": "default"})),
            );
            println!("### backlog (backend=cpu): the client sends 6 s at 4x real time");
            run_client(&client, port, &wav, 6, &["--speed", "4"]);
            sv.post("stop?wait_ms=10000", None);
        }
        "priority" => {
            let m = models[0].clone();
            import(std::slice::from_ref(&m));
            sv.call(
                "PUT",
                "route",
                Some(&json!({"input": "ws", "output": "ws"})),
            );
            sv.post(&format!("models/{}/select", id_of(&m)), None);
            let show = |label: &str| {
                let st = sv.status();
                println!(
                    "{label}: {}",
                    json!({"state": st["state"], "backend": st["engine"]["backend"], "process_priority": st["process_priority"], "warning": st["process_priority_warning"], "mode": sv.get("info")["priority"]["process_mode"]})
                );
            };
            show("stopped (model selected)");
            for (b, prec) in &backends {
                sv.call(
                    "PATCH",
                    "settings?wait_ms=300000",
                    Some(&json!({"backend": b, "precision": prec, "threads": threads, "cpu_affinity": pin})),
                );
                sv.post("start?wait_ms=300000", None);
                show(&format!("running, backend {b}"));
                sv.call(
                    "PATCH",
                    "settings?wait_ms=10000",
                    Some(&json!({"passthrough": true})),
                );
                std::thread::sleep(Duration::from_millis(300));
                show(&format!("running, backend {b}, passthrough on"));
                sv.call(
                    "PATCH",
                    "settings?wait_ms=10000",
                    Some(&json!({"passthrough": false})),
                );
                std::thread::sleep(Duration::from_millis(300));
                show(&format!("running, backend {b}, passthrough off"));
            }
            sv.post("stop?wait_ms=10000", None);
            std::thread::sleep(Duration::from_millis(300));
            show("stopped");
        }
        "shared" => {
            let files = sv.get("shared-models")["shared_models"].clone();
            println!(
                "source: {} revision {} license {} | auto_download {}",
                files["repository"], files["revision"], files["license"], files["auto_download"]
            );
            let t = Instant::now();
            let mut last = String::new();
            loop {
                let sm = sv.status()["shared_models"].clone();
                let line = format!(
                    "hubert {} {} / {} | astraf0 {} {} / {}",
                    sm["hubert"]["state"],
                    sm["hubert"]["bytes"],
                    sm["hubert"]["total"],
                    sm["astraf0"]["state"],
                    sm["astraf0"]["bytes"],
                    sm["astraf0"]["total"]
                );
                let state = |n: &str| sm[n]["state"].as_str().unwrap_or("").to_string();
                let busy = |n: &str| matches!(state(n).as_str(), "downloading" | "verifying");
                let settled = !busy("hubert")
                    && !busy("astraf0")
                    && state("hubert") != "missing"
                    && state("astraf0") != "missing";
                if settled || t.elapsed().as_secs() % 5 == 0 && line != last {
                    println!("{:6.1} s  {line}", t.elapsed().as_secs_f64());
                    last = line;
                }
                if settled {
                    println!(
                        "errors: {} / {}",
                        sm["hubert"]["error"], sm["astraf0"]["error"]
                    );
                    break;
                }
                if t.elapsed() > Duration::from_secs(1500) {
                    println!("timeout");
                    break;
                }
                std::thread::sleep(Duration::from_millis(500));
            }
            for p in files["paths"].as_array().into_iter().flatten() {
                let path = p.as_str().unwrap_or("");
                println!(
                    "{path}: {} bytes",
                    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
                );
            }
            // 取得できていれば、開始は「共用モデル」が理由では断られない (ここではモデル未選択)
            println!("POST /start -> {}", sv.post("start", None)["error"]);
        }
        "sleep" => {
            let m = models[0].clone();
            import(std::slice::from_ref(&m));
            sv.call(
                "PUT",
                "route",
                Some(&json!({"input": "ws", "output": "ws"})),
            );
            sv.post(&format!("models/{}/select", id_of(&m)), None);
            let (b, prec) = backends[0].clone();
            sv.call(
                "PATCH",
                "settings?wait_ms=300000",
                Some(&json!({"backend": b, "precision": prec, "threads": threads, "cpu_affinity": pin})),
            );
            let (probe, word) = (arg("--probe"), arg("--probe-grep").unwrap_or_default());
            let show = |label: &str| {
                std::thread::sleep(Duration::from_millis(500));
                let st = sv.status();
                println!(
                    "{label}: {}",
                    json!({"state": st["state"], "sleep_inhibited": st["sleep_inhibited"], "warning": st["sleep_inhibit_warning"]})
                );
                if let Some(cmd) = &probe {
                    let out = Command::new("sh").args(["-c", cmd]).output();
                    let text = out
                        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                        .unwrap_or_default();
                    let hits: Vec<&str> = text.lines().filter(|l| l.contains(&word)).collect();
                    println!("    probe: {} matching line(s)", hits.len());
                    for l in hits {
                        println!("      {}", l.trim());
                    }
                }
            };
            show("stopped");
            sv.post("start?wait_ms=300000", None);
            show("running");
            sv.call(
                "PATCH",
                "settings?wait_ms=10000",
                Some(&json!({"prevent_sleep": false})),
            );
            show("running, prevent_sleep false");
            sv.call(
                "PATCH",
                "settings?wait_ms=10000",
                Some(&json!({"prevent_sleep": true})),
            );
            show("running, prevent_sleep true");
            sv.call(
                "PATCH",
                "settings?wait_ms=10000",
                Some(&json!({"passthrough": true})),
            );
            show("running, passthrough");
            sv.call(
                "PATCH",
                "settings?wait_ms=10000",
                Some(&json!({"passthrough": false})),
            );
            let hold: u64 = arg("--hold").and_then(|v| v.parse().ok()).unwrap_or(0);
            if hold > 0 {
                std::thread::sleep(Duration::from_secs(hold));
                show(&format!("running, after {hold} s"));
            }
            sv.post("stop?wait_ms=10000", None);
            show("stopped");
        }
        "cache" => {
            import(&models);
            sv.call(
                "PUT",
                "route",
                Some(&json!({"input": "ws", "output": "ws"})),
            );
            let (b, prec) = backends[0].clone();
            let mut settings =
                json!({"backend": b, "precision": prec, "threads": threads, "cpu_affinity": pin});
            if let Some(gb) = arg("--cache-max-gb").and_then(|v| v.parse::<f64>().ok()) {
                settings["gpu_cache_max_gb"] = json!(gb);
            }
            let r = sv.call("PATCH", "settings", Some(&settings)).1;
            if !r["error"].is_null() {
                println!("settings: {}", r["error"]);
            }
            let cache = || {
                let c = sv.get("cache")["cache"].clone();
                let list: Vec<String> = c["entries"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|e| {
                        format!(
                            "{}{} {:.0} MiB {}",
                            if e["in_use"] == true { "*" } else { "" },
                            e["name"].as_str().unwrap_or("?"),
                            e["bytes"].as_f64().unwrap_or(0.0) / 1048576.0,
                            e["models"]
                        )
                    })
                    .collect();
                format!(
                    "total {:.0} MiB / max {:.0} MiB, in use {:.0} MiB | {}",
                    c["total_bytes"].as_f64().unwrap_or(0.0) / 1048576.0,
                    c["max_bytes"].as_f64().unwrap_or(0.0) / 1048576.0,
                    c["in_use_bytes"].as_f64().unwrap_or(0.0) / 1048576.0,
                    list.join(", ")
                )
            };
            println!("start: {}", cache());
            for m in &models {
                let t = Instant::now();
                sv.post(&format!("models/{}/select?wait_ms=300000", id_of(m)), None);
                let r = sv.post("start?wait_ms=300000", None);
                let st = &r["status"];
                println!(
                    "### {m}: {} ms, {} | {}",
                    t.elapsed().as_millis(),
                    json!({"state": st["state"], "error": st["last_error"], "build_ms": st["engine"]["build_ms"].as_f64().map(|v| v.floor()), "description": st["engine"]["description"]}),
                    cache()
                );
            }
            if let Some(wav) = arg("--wav") {
                run_client(&need("--ws-client"), port, &wav, 3, &[]);
            }
            let first = id_of(&models[0]);
            let r = sv.call("DELETE", &format!("models/{first}"), None);
            println!("delete model {first} ({}): {}", r.0, cache());
            let r = sv.call("DELETE", "cache", None).1;
            println!(
                "DELETE /cache while running: removed {} | {}",
                r["removed"]["entries"],
                cache()
            );
            sv.post("stop?wait_ms=10000", None);
            println!("info.gpu_cache: {}", sv.get("info")["gpu_cache"]);
        }
        "index" => {
            let (wav, client, index) = (need("--wav"), need("--ws-client"), need("--index"));
            let m = models[0].clone();
            import(std::slice::from_ref(&m));
            let id = id_of(&m);
            sv.call(
                "PUT",
                "route",
                Some(&json!({"input": "ws", "output": "ws"})),
            );
            sv.post(&format!("models/{id}/select"), None);
            let run = |label: &str| {
                println!("# {label}");
                println!("{}", engine_line(&sv.status()));
                run_client(&client, port, &wav, seconds, &[]);
                println!("{}", json!({"perf": perf_line(&sv.status())}));
            };
            let patch = |body: Value| {
                let t = Instant::now();
                let r = sv.call("PATCH", "settings?wait_ms=300000", Some(&body)).1;
                println!(
                    "PATCH {body} -> {} in {} ms",
                    json!({"applied": r["applied"], "rebuild": r["rebuild"], "settled": r["settled"], "state": r["status"]["state"], "error": r["error"]}),
                    t.elapsed().as_millis()
                );
            };
            for (b, prec) in &backends {
                let r = sv.call(
                    "PATCH",
                    "settings",
                    Some(&json!({"backend": b, "precision": prec, "threads": threads, "cpu_affinity": pin, "index_ratio": 0, "protect": 0.5})),
                );
                if !r.1["error"].is_null() {
                    println!("### backend {b}: {}", r.1["error"]);
                    continue;
                }
                println!("### backend={b} precision={prec} model={m}");
                sv.post("start?wait_ms=300000", None);
                run("no index");
                let t = Instant::now();
                let r = sv.post(&format!("models/{id}/index"), Some(json!({"path": index})));
                let x = &r["model"];
                println!(
                    "{} | index import request: {} ms",
                    json!({"has_index": x["has_index"], "index_vectors": x["index_vectors"], "index_lists": x["index_lists"], "index_bytes": x["index_bytes"], "error": r["error"]}),
                    t.elapsed().as_millis()
                );
                sv.wait_running(120);
                run("index registered, index_ratio 0");
                patch(json!({"index_ratio": 0.75, "protect": 0.33}));
                run("index_ratio 0.75, protect 0.33");
                patch(json!({"index_ratio": 0.3}));
                patch(json!({"index_ratio": 0}));
                run("index_ratio back to 0");
                let r = sv.call("DELETE", &format!("models/{id}/index"), None).1;
                println!("{}", json!({"has_index": r["model"]["has_index"]}));
                sv.wait_running(120);
                sv.post("stop?wait_ms=10000", None);
            }
        }
        _ => {
            // device / open
            let open_only = mode == "open";
            let m = models[0].clone();
            import(std::slice::from_ref(&m));
            let (b, prec) = backends[0].clone();
            let gain: f64 = if open_only {
                -60.0
            } else {
                arg("--gain-db")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(-30.0)
            };
            let r = sv.call(
                "PATCH",
                "settings",
                Some(&json!({"backend": b, "precision": prec, "threads": threads, "cpu_affinity": pin, "output_gain_db": gain})),
            );
            if !r.1["error"].is_null() {
                // 音量を設定できなかったら始めない (既定の音量のまま鳴らさない)
                println!("settings: {} -> not started", r.1["error"]);
                return;
            }
            sv.post(&format!("models/{}/select", id_of(&m)), None);
            let no_mic = std::env::args().any(|a| a == "--no-mic");
            let route = json!({"input": if no_mic { "ws" } else { "mic" }, "output": "speaker", "input_device": arg("--input"), "output_device": arg("--output")});
            sv.call("PUT", "route", Some(&route));
            let r = sv.post("start?wait_ms=300000", None);
            let st = &r["status"];
            println!(
                "### {} -> speaker | backend={b} model={m} output gain {gain} dB | {}",
                if no_mic { "ws (no client)" } else { "mic" },
                json!({"state": st["state"], "error": st["last_error"], "input_device": st["input_device"], "output_device": st["output_device"]})
            );
            println!("{}", engine_line(st));
            let total = if open_only { 3 } else { seconds };
            let mut last = sv.status();
            let t = Instant::now();
            while t.elapsed() < Duration::from_secs(total) && last["state"] == "running" {
                std::thread::sleep(Duration::from_secs(
                    if open_only { 3 } else { 5 }.min(total),
                ));
                last = sv.status();
                println!(
                    "{}",
                    json!({"t": t.elapsed().as_secs(), "state": last["state"], "error": last["last_error"], "in_db": last["input_level_db"], "out_db": last["output_level_db"], "perf": perf_line(&last)})
                );
            }
            if let Some(path) = arg("--out-status") {
                let _ = std::fs::write(
                    &path,
                    serde_json::to_string_pretty(&last).unwrap_or_default(),
                );
                println!("status saved to {path}");
            }
            println!(
                "{}",
                json!({"state": sv.post("stop?wait_ms=10000", None)["status"]["state"]})
            );
        }
    }
    println!("## done");
}
