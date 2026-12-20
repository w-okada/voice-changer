//! ログの結合テスト (ロガーはプロセスに 1 つなので、1 つのテスト関数にまとめる)。置き場は cargo の一時ディレクトリ。
use server_core::logging::{self, Level, LogOptions};
use server_core::{log_debug, log_error, log_info, log_warn};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

#[test]
fn file_queue_secrets_panic_and_reopen() {
    let data = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("server_core-logging-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let dir = data.join("logs");
    // init の前は何も書かない (落ちもしない)
    log_info!("test", "before init");
    assert!(logging::recent(10, Level::Debug, 0).is_empty());
    logging::init(LogOptions {
        dir: Some(dir.clone()),
        level: Level::Info,
        stderr: false,
        max_bytes: 256 << 10,
        generations: 2,
        data_dir: Some(data.clone()),
    })
    .unwrap();
    logging::install_panic_hook();
    logging::add_secret("tok-0123456789abcdef");
    let file = dir.join(logging::FILE_NAME);
    let read = || {
        logging::flush(Duration::from_secs(5));
        std::fs::read_to_string(&file).unwrap()
    };

    // 形: 時刻 レベル 対象 メッセージ。debug は info の設定では書かれない
    log_info!("test", "hello value={}", 42);
    log_debug!("test", "not written");
    log_warn!("test", "two\nlines");
    let text = read();
    let first = text.lines().next().unwrap();
    let parts: Vec<&str> = first.splitn(4, ' ').collect();
    assert_eq!(parts[0].len(), 24, "{first}");
    assert!(parts[0].ends_with('Z') && parts[0].as_bytes()[10] == b'T');
    assert_eq!(first.split_whitespace().nth(1), Some("INFO"));
    assert!(first.ends_with("test hello value=42"), "{first}");
    assert!(!text.contains("not written"));
    assert!(text.contains("WARN  test two\\nlines"), "{text}");
    assert_eq!(text.lines().count(), 2);

    // 秘密と場所: トークンは ***、データディレクトリは <data>、ホームは ~
    let home = std::env::var("HOME").unwrap_or_default();
    log_info!(
        "test",
        "args --token tok-0123456789abcdef url=/ws/audio?token=tok-0123456789abcdef model={} home={}/x.pth",
        data.join("models/a/model.pth").display(),
        home
    );
    let text = read();
    let line = text.lines().last().unwrap();
    assert!(!line.contains("tok-0123456789abcdef"), "{line}");
    assert!(
        line.contains("--token *** url=/ws/audio?token=***"),
        "{line}"
    );
    assert!(
        line.contains(&format!(
            "model=<data>{0}models{0}a{0}model.pth",
            std::path::MAIN_SEPARATOR
        )),
        "{line}"
    );
    if home.len() > 1 && !data.starts_with(&home) {
        assert!(line.contains("home=~/x.pth"), "{line}");
    }
    if home.len() > 1 {
        assert!(!line.contains(&home), "{line}");
    }

    // 直近の行: レベルの絞り込み、続きの取得、行数
    let all = logging::recent(100, Level::Debug, 0);
    assert_eq!(all.len(), 3);
    assert_eq!(logging::recent(100, Level::Warn, 0).len(), 1);
    assert_eq!(logging::recent(100, Level::Debug, all[1].seq).len(), 1);
    assert_eq!(logging::recent(2, Level::Debug, 0)[0].seq, all[1].seq);
    assert!(all.windows(2).all(|w| w[0].seq < w[1].seq));

    // キューあふれ: 書き込みスレッドが止まっている間に、キューの長さより多く書く。呼び出し側は待たず、あふれた分は
    // 捨てられて、件数が 1 行で残る
    logging::test_stall(Duration::from_millis(400));
    std::thread::sleep(Duration::from_millis(50)); // 書き込みスレッドが止まるのを待つ
    let t0 = Instant::now();
    for i in 0..3000 {
        log_info!("flood", "line {i}");
    }
    let took = t0.elapsed();
    assert!(
        took < Duration::from_millis(200),
        "writing must not wait for the writer: {took:?}"
    );
    let text = read();
    let kept = text.lines().filter(|l| l.contains(" flood line ")).count();
    let dropped: u64 = text
        .lines()
        .filter_map(|l| {
            l.split_once("log dropped ")
                .and_then(|x| x.1.split_whitespace().next())
                .and_then(|n| n.parse::<u64>().ok())
        })
        .sum();
    assert!(dropped > 0 && kept < 3000, "kept {kept}, dropped {dropped}");
    assert_eq!(
        kept as u64 + dropped,
        3000,
        "every line is either written or counted"
    );
    assert!(text.contains("WARN  log dropped"));

    // 世代交代: 256 KiB を超える前に .log.1 へ。古い世代は 2 つまで
    for i in 0..9000 {
        log_info!("rotate", "{i:04} {}", "x".repeat(60));
        if i % 500 == 0 {
            logging::flush(Duration::from_secs(5)); // キューをあふれさせない
        }
    }
    logging::flush(Duration::from_secs(5));
    let files = logging::files();
    let names: Vec<String> = files
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names,
        vec![
            "vcclient-server.log.2",
            "vcclient-server.log.1",
            "vcclient-server.log"
        ]
    );
    for f in &files {
        assert!(std::fs::metadata(f).unwrap().len() <= 256 << 10);
    }
    assert!(!dir.join("vcclient-server.log.3").exists());

    // パニック: ログに書かれてから、元の処理に渡る
    let r = std::thread::Builder::new()
        .name("worker-x".into())
        .spawn(|| panic!("boom {}", 7))
        .unwrap()
        .join();
    assert!(r.is_err());
    let text = read();
    let line = text.lines().rev().find(|l| l.contains(" panic ")).unwrap();
    assert!(line.contains("ERROR panic thread=worker-x"), "{line}");
    assert!(line.contains("message=\"boom 7\""), "{line}");
    assert!(line.contains("logging.rs:"), "{line}");

    // ファイルを消されたあと (ログの初期化): 開き直して、新しいファイルに書き続ける
    for f in logging::files() {
        std::fs::remove_file(f).unwrap();
    }
    logging::reopen();
    log_error!("test", "after reopen");
    let text = read();
    assert_eq!(text.lines().count(), 1, "{text}");
    assert!(text.contains("ERROR test after reopen"));
    assert_eq!(logging::files().len(), 1);
    let _ = std::fs::remove_dir_all(&data);
}
