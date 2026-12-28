//! 共用モデル (HuBERT / RMVPE) の自動取得。取得元は、テストの中で 127.0.0.1 に立てる小さな HTTP サーバ
//! (実際の配布元にはアクセスしない)。ファイルは小さなダミーで、その大きさと SHA-256 を注入する。
use server_core::{
    ServerCore, ServerCoreOptions, SharedOptions, SharedSpec, SharedState, SharedStatus,
    shared::SharedModels,
};
use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};

mod origin;
use origin::{Origin, dummy, serve, sha};

struct Setup {
    origin: Arc<Origin>,
    addr: SocketAddr,
    dir: PathBuf,
    hubert: Vec<u8>,
    rmvpe: Vec<u8>,
    astraf0: Vec<u8>,
}

fn setup(name: &str) -> Setup {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("shared-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (hubert, rmvpe) = (dummy(1, 300_000), dummy(2, 200_000));
    let astraf0 = dummy(3, 50_000);
    let origin = Arc::new(Origin::default());
    *origin.files.lock().unwrap() = vec![
        ("/m/hubert_base.pt".into(), hubert.clone()),
        ("/m/rmvpe.pt".into(), rmvpe.clone()),
        ("/m/astraf0.pt".into(), astraf0.clone()),
    ];
    let addr = serve(origin.clone());
    Setup {
        origin,
        addr,
        dir,
        hubert,
        rmvpe,
        astraf0,
    }
}

impl Setup {
    fn specs(&self) -> Vec<SharedSpec> {
        let spec = |name, file: &'static str, body: &[u8]| SharedSpec {
            name,
            file,
            url: format!("http://{}/m/{file}", self.addr),
            bytes: body.len() as u64,
            sha256: sha(body),
            license: "test",
        };
        vec![
            spec("hubert", "hubert_base.pt", &self.hubert),
            spec("rmvpe", "rmvpe.pt", &self.rmvpe),
            spec("astraf0", "astraf0.pt", &self.astraf0),
        ]
    }
    fn options(&self) -> SharedOptions {
        SharedOptions {
            auto_download: true,
            test_specs: Some(self.specs()),
            test_allow_http: true,
            test_fast_retry: true,
            ..Default::default()
        }
    }
    fn models(&self, opts: SharedOptions) -> SharedModels {
        let m = SharedModels::new(
            self.dir.join("shared/hubert_base.pt"),
            self.dir.join("shared/rmvpe.pt"),
            self.dir.join("shared/astraf0.pt"),
            opts,
            Box::new(|_: &SharedStatus| {}),
        );
        m.want_f0("rmvpe"); // RMVPE が選ばれている場合
        m
    }
}

impl Drop for Setup {
    fn drop(&mut self) {
        self.origin.stop.store(true, Ordering::Release);
        let _ = std::net::TcpStream::connect(self.addr);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// 取得スレッドが作業を終えるまで待つ。
fn settle(m: &SharedModels) -> SharedStatus {
    let t0 = Instant::now();
    while !m.is_idle() {
        assert!(
            t0.elapsed() < Duration::from_secs(20),
            "timeout: {:?}",
            m.status()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    m.status()
}

#[test]
fn downloads_verifies_and_reuses() {
    let t = setup("ok");
    let m = t.models(t.options());
    let s = settle(&m);
    assert_eq!(
        (s.hubert.state, s.rmvpe.state),
        (SharedState::Ready, SharedState::Ready),
        "{s:?}"
    );
    assert_eq!(
        std::fs::read(t.dir.join("shared/hubert_base.pt")).unwrap(),
        t.hubert
    );
    assert_eq!(
        std::fs::read(t.dir.join("shared/rmvpe.pt")).unwrap(),
        t.rmvpe
    );
    // 一時ファイルとロックは残らない。User-Agent は汎用の名前 + 版だけ
    let names: Vec<String> = std::fs::read_dir(t.dir.join("shared"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert!(
        !names
            .iter()
            .any(|n| n.ends_with(".part") || n.ends_with(".lock")),
        "{names:?}"
    );
    let requests = t.origin.requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 2, "{requests:?}");
    assert!(
        requests
            .iter()
            .all(|r| r.to_ascii_lowercase().contains("ua=user-agent: vcclient/")),
        "{requests:?}"
    );
    drop(m);
    // 2 回目の起動: 照合済みの印があるので、取りに行かずにすぐ ready
    let m = t.models(t.options());
    assert_eq!(m.status().hubert.state, SharedState::Ready);
    assert_eq!(t.origin.requests.lock().unwrap().len(), 2);
    drop(m);
    // 中身が変わっていたら (印を消して大きさだけ同じ別物を置く) 取り直す
    std::fs::remove_file(t.dir.join("shared/rmvpe.pt.sha256")).unwrap();
    std::fs::write(t.dir.join("shared/rmvpe.pt"), dummy(9, t.rmvpe.len())).unwrap();
    let m = t.models(t.options());
    let s = settle(&m);
    assert_eq!(s.rmvpe.state, SharedState::Ready, "{s:?}");
    assert_eq!(
        std::fs::read(t.dir.join("shared/rmvpe.pt")).unwrap(),
        t.rmvpe
    );
}

#[test]
fn resumes_after_the_connection_is_cut() {
    let t = setup("resume");
    // 最初の 2 回の応答を 70,000 バイトで切る
    t.origin.cut_after.store(70_000, Ordering::Release);
    t.origin.cuts_left.store(2, Ordering::Release);
    let m = t.models(t.options());
    let s = settle(&m);
    assert_eq!(
        (s.hubert.state, s.rmvpe.state),
        (SharedState::Ready, SharedState::Ready),
        "{s:?}"
    );
    assert_eq!(
        std::fs::read(t.dir.join("shared/hubert_base.pt")).unwrap(),
        t.hubert
    );
    // 続きから取っている (Range: 70000、140000)
    let requests = t.origin.requests.lock().unwrap().clone();
    assert!(
        requests[0].contains("range=None")
            && requests[1].contains("range=Some(70000)")
            && requests[2].contains("range=Some(140000)"),
        "{requests:?}"
    );
}

#[test]
fn wrong_content_is_discarded_and_missing_files_are_reported() {
    let t = setup("bad");
    // HuBERT: 大きさは同じで中身が違う → 照合で破棄。RMVPE: 取得元に無い (404)
    *t.origin.files.lock().unwrap() = vec![("/m/hubert_base.pt".into(), dummy(7, t.hubert.len()))];
    let m = t.models(t.options());
    let s = settle(&m);
    assert_eq!(
        (s.hubert.state, s.rmvpe.state),
        (SharedState::Error, SharedState::Error),
        "{s:?}"
    );
    assert!(
        s.hubert.error.as_deref().unwrap().contains("SHA-256"),
        "{s:?}"
    );
    assert!(s.rmvpe.error.as_deref().unwrap().contains("404"), "{s:?}");
    assert!(
        !t.dir.join("shared/hubert_base.pt").exists()
            && !t.dir.join("shared/hubert_base.pt.part").exists()
    );
    // 取得元が直ったら、再試行で取れる
    *t.origin.files.lock().unwrap() = vec![
        ("/m/hubert_base.pt".into(), t.hubert.clone()),
        ("/m/rmvpe.pt".into(), t.rmvpe.clone()),
    ];
    m.request_download();
    let s = settle(&m);
    assert_eq!(
        (s.hubert.state, s.rmvpe.state),
        (SharedState::Ready, SharedState::Ready),
        "{s:?}"
    );
}

#[test]
fn disk_space_redirects_and_manual_mode() {
    let t = setup("misc");
    // 空き容量不足 (注入): 取得を始めない
    let m = t.models(SharedOptions {
        test_free_bytes: Some(1 << 20),
        ..t.options()
    });
    let s = settle(&m);
    assert!(
        s.hubert
            .error
            .as_deref()
            .unwrap()
            .contains("free disk space"),
        "{s:?}"
    );
    assert_eq!(t.origin.requests.lock().unwrap().len(), 0);
    drop(m);
    // HTTPS でない行き先へのリダイレクトは受けない (テストでは http を許しているので、別のスキームで確かめる)
    let mut specs = t.specs();
    specs[0].url = format!(
        "http://{}/redirect?to=ftp://example.invalid/hubert_base.pt",
        t.addr
    );
    specs[1].url = format!("http://{}/redirect?to=http://{}/m/rmvpe.pt", t.addr, t.addr);
    let m = t.models(SharedOptions {
        test_specs: Some(specs),
        ..t.options()
    });
    let s = settle(&m);
    assert!(
        s.hubert.error.as_deref().unwrap().contains("non-HTTPS"),
        "{s:?}"
    );
    assert_eq!(s.rmvpe.state, SharedState::Ready, "{s:?}"); // 許された行き先へのリダイレクトはたどる
    drop(m);
    // 通常の設定 (テスト用の許可なし) では http の取得元を受けない
    let m = t.models(SharedOptions {
        test_allow_http: false,
        ..t.options()
    });
    let s = settle(&m);
    assert!(
        s.hubert.error.as_deref().unwrap().contains("non-HTTPS"),
        "{s:?}"
    );
    drop(m);
    // 自動取得なし: 取りに行かず missing のまま。明示して頼めば取る。取得元の差し替え (base_url) も効く
    std::fs::remove_dir_all(t.dir.join("shared")).unwrap();
    let before = t.origin.requests.lock().unwrap().len();
    let mut opts = SharedOptions {
        auto_download: false,
        base_url: Some(format!("http://{}/m/", t.addr)),
        ..t.options()
    };
    for s in opts.test_specs.as_mut().unwrap() {
        s.url = "http://127.0.0.1:1/unused".into();
    }
    let m = t.models(opts);
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(m.status().hubert.state, SharedState::Missing);
    assert_eq!(t.origin.requests.lock().unwrap().len(), before);
    m.request_download();
    let s = settle(&m);
    assert_eq!(
        (s.hubert.state, s.rmvpe.state),
        (SharedState::Ready, SharedState::Ready),
        "{s:?}"
    );
    // 手で置いたファイル (印なし) は、自動取得なしでも照合して使う
    drop(m);
    std::fs::remove_file(t.dir.join("shared/hubert_base.pt.sha256")).unwrap();
    let m = t.models(SharedOptions {
        auto_download: false,
        ..t.options()
    });
    let s = settle(&m);
    assert_eq!(s.hubert.state, SharedState::Ready, "{s:?}");
}

#[test]
fn start_is_refused_until_the_shared_models_are_ready() {
    let t = setup("gate");
    t.origin.slow_ms.store(15, Ordering::Release); // 取得に 1 秒強かける
    let core = ServerCore::new(ServerCoreOptions {
        data_dir: t.dir.join("data"),
        hubert: t.dir.join("data/shared/hubert_base.pt"),
        rmvpe: t.dir.join("data/shared/rmvpe.pt"),
        astraf0: None,
        causal_hubert: None,
        cache_dir: None,
        device_rate: 48_000,
        device_period_ms: 10,
        thread_priority: Default::default(),
        process_priority: Default::default(),
        shared: t.options(),
        all_audio_devices: false,
    })
    .unwrap();
    // 取得中: 開始は conflict で断られ、status に進み具合が出る
    let t0 = Instant::now();
    loop {
        let s = core.status().shared_models;
        if s.hubert.state == SharedState::Downloading && s.hubert.bytes > 0 {
            assert_eq!(s.hubert.total, t.hubert.len() as u64);
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(10), "{s:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
    let e = core.start().unwrap_err();
    assert_eq!(e.code, "conflict");
    assert!(
        e.message.contains("still being downloaded"),
        "{}",
        e.message
    );
    // 完了後: 共用モデルが理由では断られない (ここではモデル未選択なので、その理由で断られる)
    t.origin.slow_ms.store(0, Ordering::Release);
    let t0 = Instant::now();
    while core.status().shared_models.astraf0.state != SharedState::Ready {
        assert!(
            t0.elapsed() < Duration::from_secs(20),
            "{:?}",
            core.status().shared_models
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let e = core.start().unwrap_err();
    assert!(e.message.contains("no model is selected"), "{}", e.message);
    assert_eq!(
        std::fs::read(t.dir.join("data/shared/hubert_base.pt")).unwrap(),
        t.hubert
    );
}

/// ContentVec 以外の特徴抽出モデル: 頼まれるまで取得しない。頼まれたら取得して照合し、次の起動では取りに行かない。
#[test]
fn embedders_are_fetched_only_when_a_model_needs_them() {
    let t = setup("embedder");
    let body = dummy(5, 150_000);
    t.origin
        .files
        .lock()
        .unwrap()
        .push(("/m/embedders/japanese-hubert-base.bin".into(), body.clone()));
    let options = |auto: bool| SharedOptions {
        auto_download: auto,
        embedder_dir: Some(t.dir.join("shared/embedders")),
        test_embedder_specs: Some(vec![SharedSpec {
            name: "japanese-hubert-base",
            file: "embedders/japanese-hubert-base.bin",
            url: format!("http://{}/m/embedders/japanese-hubert-base.bin", t.addr),
            bytes: body.len() as u64,
            sha256: sha(&body),
            license: "test",
        }]),
        ..t.options()
    };
    let path = t.dir.join("shared/embedders/japanese-hubert-base.bin");
    let state = |m: &SharedModels| m.status().embedder("japanese-hubert-base").unwrap().state;

    let m = t.models(options(true));
    let s = settle(&m);
    assert_eq!(s.hubert.state, SharedState::Ready, "{s:?}");
    // 起動しただけでは取りに行かない
    assert_eq!(state(&m), SharedState::Missing);
    assert_eq!(t.origin.requests.lock().unwrap().len(), 2);
    assert!(!path.exists());
    // 知らない名前は断る
    assert!(!m.want_embedder("custom"));
    assert_eq!(m.embedder_path("japanese-hubert-base"), Some(path.clone()));
    // 頼むと取得して照合する
    assert!(m.want_embedder("japanese-hubert-base"));
    settle(&m);
    assert_eq!(state(&m), SharedState::Ready);
    assert_eq!(std::fs::read(&path).unwrap(), body);
    assert_eq!(t.origin.requests.lock().unwrap().len(), 3);
    // HuBERT / RMVPE の「途中か」には数えない (ContentVec のモデルの開始を止めない)
    assert!(!m.status().busy());
    drop(m);

    // 次の起動: 照合済みの印があるので、頼まれなくても ready。取りに行かない
    let m = t.models(options(true));
    assert_eq!(state(&m), SharedState::Ready);
    assert!(m.want_embedder("japanese-hubert-base"));
    settle(&m);
    assert_eq!(t.origin.requests.lock().unwrap().len(), 3);
    drop(m);

    // 自動取得が無効: 頼んでも取得しない。利用者が明示して取得を求めると取得する
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_file(
        t.dir
            .join("shared/embedders/japanese-hubert-base.bin.sha256"),
    )
    .unwrap();
    let m = t.models(options(false));
    assert!(m.want_embedder("japanese-hubert-base"));
    settle(&m);
    assert_eq!(state(&m), SharedState::Missing);
    assert_eq!(t.origin.requests.lock().unwrap().len(), 3);
    m.request_download();
    settle(&m);
    assert_eq!(state(&m), SharedState::Ready);
    assert_eq!(std::fs::read(&path).unwrap(), body);
}

/// 因果的 HuBERT: 軽量化モード 2 が選ばれるまで取得しない。選ばれたら取得して照合する。場所を明示した
/// ファイルは取得も照合もしない。中身が違えば捨てて、理由を出す。
#[test]
fn causal_hubert_is_fetched_only_when_lite_mode_2_is_selected() {
    let t = setup("causal");
    let a = dummy(6, 120_000);
    let origin_path = "/m/causal_hubert/contentvec_causal_2a.pt";
    let spec = SharedSpec {
        name: "lite2",
        file: "causal_hubert/contentvec_causal_2a.pt",
        url: format!("http://{}{origin_path}", t.addr),
        bytes: a.len() as u64,
        sha256: sha(&a),
        license: "test",
    };
    let dir = t.dir.join("shared/causal_hubert");
    let options = |spec: &SharedSpec| SharedOptions {
        causal_hubert_dir: Some(dir.clone()),
        test_causal_hubert_specs: Some(vec![spec.clone()]),
        ..t.options()
    };
    let state = |m: &SharedModels| m.status().causal_hubert("lite2").unwrap().state;
    let requests = || t.origin.requests.lock().unwrap().len();
    let path = dir.join("contentvec_causal_2a.pt");

    // 取得元に無い: 理由を出す
    let m = t.models(options(&spec));
    let s = settle(&m);
    assert_eq!(s.hubert.state, SharedState::Ready, "{s:?}");
    // 起動しただけでは取りに行かない
    assert_eq!(state(&m), SharedState::Missing);
    assert_eq!(requests(), 2);
    assert!(!m.want_causal_hubert("lite1"));
    assert_eq!(m.causal_hubert_path("lite2"), Some(path.clone()));
    assert!(m.want_causal_hubert("lite2"));
    let s = settle(&m);
    assert_eq!(
        s.causal_hubert("lite2").unwrap().state,
        SharedState::Error,
        "{s:?}"
    );
    drop(m);

    // 中身が違う (SHA-256 が合わない): 捨てて、理由を出す
    t.origin
        .files
        .lock()
        .unwrap()
        .push((origin_path.into(), a.clone()));
    let wrong = SharedSpec {
        sha256: sha(b"something else"),
        ..spec.clone()
    };
    let m = t.models(options(&wrong));
    assert!(m.want_causal_hubert("lite2"));
    let s = settle(&m);
    let f = s.causal_hubert("lite2").unwrap();
    assert_eq!(f.state, SharedState::Error, "{f:?}");
    assert!(f.error.as_deref().unwrap().contains("SHA-256"), "{f:?}");
    assert!(!path.exists());
    drop(m);

    // 選ばれたら取得して照合する
    let m = t.models(options(&spec));
    settle(&m);
    assert_eq!(state(&m), SharedState::Missing);
    let before = requests();
    assert!(m.want_causal_hubert("lite2"));
    settle(&m);
    assert_eq!(state(&m), SharedState::Ready);
    assert_eq!(std::fs::read(&path).unwrap(), a);
    assert_eq!(requests(), before + 1);
    assert!(!m.status().busy());
    drop(m);

    // 次の起動: 照合済みの印があるので、頼まれなくても ready。取りに行かない
    let m = t.models(options(&spec));
    assert_eq!(state(&m), SharedState::Ready);
    settle(&m);
    assert_eq!(requests(), before + 1);
    drop(m);

    // 場所を明示したファイルは、取得も照合もしない (あれば ready、無ければ missing)
    let own = t.dir.join("own.pt");
    std::fs::write(&own, b"not the published file").unwrap();
    for (explicit, want) in [
        (own.clone(), SharedState::Ready),
        (t.dir.join("none.pt"), SharedState::Missing),
    ] {
        let m = t.models(SharedOptions {
            causal_hubert_explicit: Some(explicit.clone()),
            ..options(&spec)
        });
        assert!(m.want_causal_hubert("lite2"));
        settle(&m);
        assert_eq!(state(&m), want);
        assert_eq!(m.causal_hubert_path("lite2"), Some(explicit));
        assert_eq!(requests(), before + 1);
    }
}

/// サーバ: 軽量化モード 2 を選ぶと、因果的 HuBERT の取得が始まる。GPU バックエンドでは取得しない。
#[test]
fn selecting_lite_mode_2_starts_the_download() {
    let t = setup("causal-core");
    let a = dummy(8, 100_000);
    t.origin
        .files
        .lock()
        .unwrap()
        .push(("/m/causal_hubert/contentvec_causal_2a.pt".into(), a.clone()));
    let core = ServerCore::new(ServerCoreOptions {
        data_dir: t.dir.join("data"),
        hubert: t.dir.join("data/shared/hubert_base.pt"),
        rmvpe: t.dir.join("data/shared/rmvpe.pt"),
        astraf0: None,
        causal_hubert: None,
        cache_dir: None,
        device_rate: 48_000,
        device_period_ms: 10,
        thread_priority: Default::default(),
        process_priority: Default::default(),
        shared: SharedOptions {
            test_causal_hubert_specs: Some(vec![SharedSpec {
                name: "lite2",
                file: "causal_hubert/contentvec_causal_2a.pt",
                url: format!("http://{}/m/causal_hubert/contentvec_causal_2a.pt", t.addr),
                bytes: a.len() as u64,
                sha256: sha(&a),
                license: "test",
            }]),
            ..t.options()
        },
        all_audio_devices: false,
    })
    .unwrap();
    let state = || {
        core.status()
            .shared_models
            .causal_hubert("lite2")
            .unwrap()
            .state
    };
    let wait = |want: SharedState| {
        let t0 = Instant::now();
        while state() != want || !core.shared_models().is_idle() {
            assert!(
                t0.elapsed() < Duration::from_secs(20),
                "{:?}",
                core.status().shared_models
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    wait(SharedState::Missing);
    let path = t
        .dir
        .join("data/shared/causal_hubert/contentvec_causal_2a.pt");
    // 軽量化モード 1 では取得しない
    core.patch_settings(&serde_json::json!({"backend": "cpu", "lite_mode": "lite1"}))
        .unwrap();
    wait(SharedState::Missing);
    assert!(!path.exists());
    // 軽量化モード 2 を選ぶと取得する
    core.patch_settings(&serde_json::json!({"lite_mode": "lite2"}))
        .unwrap();
    wait(SharedState::Ready);
    assert_eq!(std::fs::read(&path).unwrap(), a);
    assert_eq!(core.settings().global.lite_mode, "lite2");
}

/// サーバ: 音高の推定のファイルは、選ばれているほうだけを取得する (既定は AstraF0)。もう一方は選んだときに取得する。
#[test]
fn only_the_selected_f0_estimator_is_downloaded() {
    let t = setup("f0");
    let core = ServerCore::new(ServerCoreOptions {
        data_dir: t.dir.join("data"),
        hubert: t.dir.join("data/shared/hubert_base.pt"),
        rmvpe: t.dir.join("data/shared/rmvpe.pt"),
        astraf0: None,
        causal_hubert: None,
        cache_dir: None,
        device_rate: 48_000,
        device_period_ms: 10,
        thread_priority: Default::default(),
        process_priority: Default::default(),
        shared: t.options(),
        all_audio_devices: false,
    })
    .unwrap();
    assert_eq!(core.settings().global.f0_estimator, "astraf0");
    let s = settle(core.shared_models());
    assert_eq!(
        (s.hubert.state, s.astraf0.state, s.rmvpe.state),
        (SharedState::Ready, SharedState::Ready, SharedState::Missing),
        "{s:?}"
    );
    assert_eq!(
        std::fs::read(t.dir.join("data/shared/astraf0.pt")).unwrap(),
        t.astraf0
    );
    assert!(!t.dir.join("data/shared/rmvpe.pt").exists());
    let bad = serde_json::json!({"f0_estimator": "crepe"});
    assert_eq!(
        core.patch_settings(&bad).unwrap_err().code,
        "invalid_argument"
    );
    core.patch_settings(&serde_json::json!({"f0_estimator": "rmvpe"}))
        .unwrap();
    let s = settle(core.shared_models());
    assert_eq!(s.rmvpe.state, SharedState::Ready, "{s:?}");
}
