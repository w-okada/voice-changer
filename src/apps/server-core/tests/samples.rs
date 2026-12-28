//! サンプルモデルの取得と登録。取得元は、テストの中で 127.0.0.1 に立てる小さな HTTP サーバ (実際の配布元にはアクセスしない)。
//! 「サンプル」の中身は、テスト用の小さなモデル (環境変数 RVCN_TEST_ASSETS が指すフォルダ) で、その大きさと SHA-256 を定義として注入する。
mod origin;
use origin::{Origin, serve, sha};
use server_core::{
    SampleSpec, SampleState, ServerCore, ServerCoreOptions, SharedOptions, samples::SampleFile,
};
use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};

fn assets() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("RVCN_TEST_ASSETS")?);
    dir.join("downloads/hf/hubert_base.pt")
        .is_file()
        .then_some(dir)
}

struct Files {
    model: Vec<u8>,
    index: Vec<u8>,
    icon: Vec<u8>,
}

fn spec(addr: SocketAddr, f: &Files, id: &str, with_index: bool) -> SampleSpec {
    let file = |path: &str, body: &[u8]| SampleFile {
        path: path.to_string(),
        url: format!("http://{addr}/{path}"),
        bytes: body.len() as u64,
        sha256: sha(body),
    };
    SampleSpec {
        id: id.to_string(),
        name: format!("Sample {id}"),
        credit: "Test Voice".into(),
        terms_url: format!("http://{addr}/terms.txt"),
        sample_rate: 40000,
        has_f0: false,
        model: file("model.pth", &f.model),
        index: with_index.then(|| file("model.index", &f.index)),
        icon: Some(file("icon.png", &f.icon)),
    }
}

fn open(data: &PathBuf, assets: &PathBuf, specs: Vec<SampleSpec>) -> ServerCore {
    ServerCore::new(ServerCoreOptions {
        data_dir: data.clone(),
        hubert: assets.join("downloads/hf/hubert_base.pt"),
        rmvpe: assets.join("downloads/hf/rmvpe.pt"),
        astraf0: Some(assets.join("downloads/hf/astraf0.pt")),
        causal_hubert: None,
        cache_dir: None,
        device_rate: 48_000,
        device_period_ms: 10,
        thread_priority: Default::default(),
        process_priority: Default::default(),
        shared: SharedOptions {
            // 自動取得が無効でも、サンプルの取得は利用者の明示の操作なので動く
            auto_download: false,
            hubert_explicit: true,
            rmvpe_explicit: true,
            test_sample_specs: Some(specs),
            test_allow_http: true,
            test_fast_retry: true,
            ..Default::default()
        },
        all_audio_devices: false,
    })
    .unwrap()
}

fn state(core: &ServerCore, id: &str) -> (SampleState, u64, Option<String>) {
    let s = core.samples().unwrap();
    let p = &s.iter().find(|x| x.0.id == id).unwrap().1;
    (p.state, p.bytes, p.error.clone())
}

fn wait(core: &ServerCore, id: &str, want: SampleState) {
    let t0 = Instant::now();
    while state(core, id).0 != want {
        assert!(
            t0.elapsed() < Duration::from_secs(30),
            "{id} did not become {want:?}: {:?}",
            state(core, id)
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn samples_are_downloaded_verified_and_registered() {
    let Some(a) = assets() else { return };
    let f = Files {
        model: std::fs::read(a.join("models/rvc/test_voice_v2_40k_nof0.pth")).unwrap(),
        index: std::fs::read(a.join("index/test_10k.index")).unwrap(),
        icon: [b"\x89PNG\r\n\x1a\n".as_slice(), &[7u8; 300]].concat(),
    };
    let origin = Arc::new(Origin::default());
    *origin.files.lock().unwrap() = vec![
        ("/model.pth".into(), f.model.clone()),
        ("/model.index".into(), f.index.clone()),
        ("/icon.png".into(), f.icon.clone()),
    ];
    let addr = serve(origin.clone());
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("server_core-samples-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let good = spec(addr, &f, "voice", true);
    let mut bad = spec(addr, &f, "broken", false);
    bad.model.sha256 = sha(b"something else");
    let slow = spec(addr, &f, "slow", false);
    let core = open(&d, &a, vec![good.clone(), bad, slow]);

    // 初めは未取得。取得は自動では始まらない
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(state(&core, "voice").0, SampleState::Available);
    assert!(origin.requests.lock().unwrap().is_empty());
    assert_eq!(core.sample_download("nope").unwrap_err().code, "not_found");

    // --- 取得 → 照合 → 登録 (途中で 1 回切れても、続きから取る)
    origin.cut_after.store(1 << 20, Ordering::Release);
    origin.cuts_left.store(1, Ordering::Release);
    core.sample_download("voice").unwrap();
    wait(&core, "voice", SampleState::Installed);
    let models = core.models_ordered().unwrap();
    assert_eq!(models.len(), 1);
    let m = &models[0];
    assert_eq!(m.name, "Sample voice");
    assert_eq!(m.sample.as_deref(), Some("voice"));
    assert_eq!(m.credit.as_deref(), Some("Test Voice"));
    assert_eq!(m.terms_url.as_deref(), Some(good.terms_url.as_str()));
    assert!(m.has_index && m.has_icon && !m.has_f0);
    assert_eq!(m.file_bytes, f.model.len() as u64);
    assert!(
        origin
            .requests
            .lock()
            .unwrap()
            .iter()
            .any(|r| r.starts_with("/model.pth range=Some(1048576)")),
        "resumed with a Range request: {:?}",
        origin.requests.lock().unwrap()
    );
    // 取得用の一時ファイルは残らない。status には何も残らない
    assert!(!d.join("tmp/sample-voice").exists());
    assert!(core.status().samples.is_empty());
    // 登録済みのものは、もう一度は取得しない
    assert_eq!(core.sample_download("voice").unwrap_err().code, "conflict");
    // モデルを消すと、また未取得に戻る
    let id = m.id.clone();

    // --- SHA-256 が合わない: 捨てて、登録しない
    core.sample_download("broken").unwrap();
    wait(&core, "broken", SampleState::Error);
    let (_, _, error) = state(&core, "broken");
    assert!(error.unwrap().contains("SHA-256"), "error names the cause");
    assert_eq!(core.models_ordered().unwrap().len(), 1);
    assert!(!d.join("tmp/sample-broken/model").exists());
    assert!(!d.join("tmp/sample-broken/model.part").exists());
    assert_eq!(core.status().samples.len(), 1);
    // 失敗の表示を消す
    core.sample_cancel("broken");
    assert_eq!(state(&core, "broken").0, SampleState::Available);

    // --- 中止 → 途中のファイルが残る → もう一度で続きから
    origin.slow_ms.store(3, Ordering::Release);
    origin.requests.lock().unwrap().clear();
    core.sample_download("slow").unwrap();
    let t0 = Instant::now();
    while !matches!(state(&core, "slow"), (SampleState::Downloading, b, _) if b > 100_000) {
        assert!(t0.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(10));
    }
    // 進み具合は status にも出る
    let st = core.status();
    assert_eq!(st.samples.len(), 1);
    assert_eq!(
        (st.samples[0].id.as_str(), st.samples[0].file),
        ("slow", Some("model"))
    );
    assert!(st.samples[0].total > st.samples[0].bytes);
    core.sample_cancel("slow");
    wait(&core, "slow", SampleState::Available);
    let part = std::fs::metadata(d.join("tmp/sample-slow/model.part"))
        .unwrap()
        .len();
    assert!(part > 100_000 && part < f.model.len() as u64, "{part}");
    assert_eq!(core.models_ordered().unwrap().len(), 1);
    origin.slow_ms.store(0, Ordering::Release);
    origin.requests.lock().unwrap().clear();
    core.sample_download("slow").unwrap();
    wait(&core, "slow", SampleState::Installed);
    assert!(
        origin.requests.lock().unwrap()[0].starts_with(&format!("/model.pth range=Some({part})")),
        "{:?}",
        origin.requests.lock().unwrap()
    );
    assert_eq!(core.models_ordered().unwrap().len(), 2);

    core.delete_model(&id).unwrap();
    assert_eq!(state(&core, "voice").0, SampleState::Available);
    origin.stop.store(true, Ordering::Release);
    drop(core);
    let _ = std::fs::remove_dir_all(&d);
}

/// 配布元の定義: 9 つ、リビジョン固定の HTTPS、SHA-256 つき。取得元を差し替えても照合の値は同じ。
#[test]
fn built_in_samples_are_pinned() {
    let specs = server_core::samples::specs(None);
    assert_eq!(
        specs.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
        [
            "tsukuyomi",
            "amitaro",
            "kikoto_kurage",
            "kikoto_mahiro",
            "tokina_shigure",
            "jvnv_f1",
            "jvnv_f2",
            "jvnv_m1",
            "jvnv_m2"
        ]
    );
    for s in &specs {
        for (_, f) in s.files() {
            assert!(f.url.starts_with(
                "https://huggingface.co/wok000/vcclient_model/resolve/c46962577db8cf3fba2b3fc3526af98eb6611840/"
            ));
            assert_eq!(f.sha256.len(), 64);
            assert!(f.bytes > 0);
        }
        assert!(s.terms_url.ends_with("/terms_of_use.txt") && s.terms_url.starts_with("https://"));
        assert!(s.model.path.ends_with(".pth"));
    }
    assert!(specs[0].index.is_none() && specs[1].index.is_some());
    let mirror = server_core::samples::specs(Some("https://mirror.example/x/"));
    assert_eq!(
        mirror[1].model.url,
        "https://mirror.example/x/v2.1/sample/amitaro/amitaro_73e_2628s_best_epoch.pth"
    );
    assert_eq!(mirror[1].model.sha256, specs[1].model.sha256);
}
