//! データの初期化の結合テスト (動いているサーバコアに対して)。モデルは環境変数 RVCN_TEST_ASSETS が指すフォルダから。
//! データディレクトリは cargo の一時ディレクトリ (target/tmp) の下に作る (利用者のデータディレクトリには触らない)。
use serde_json::json;
use server_core::{
    InputKind, OutputKind, ResetTarget as T, Route, ServerCore, ServerCoreOptions, SharedState,
    State, reset::parse_targets,
};
use std::{collections::BTreeSet, path::PathBuf, time::Duration};

fn assets() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("RVCN_TEST_ASSETS")?);
    dir.join("downloads/hf/hubert_base.pt")
        .is_file()
        .then_some(dir)
}

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("server_core-reset-{name}-{}", std::process::id()))
}

fn open(data: &PathBuf, assets: &PathBuf) -> ServerCore {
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
        shared: server_core::SharedOptions {
            hubert_explicit: true,
            rmvpe_explicit: true,
            ..Default::default()
        },
        all_audio_devices: false,
    })
    .unwrap()
}

fn put(path: PathBuf, bytes: usize) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, vec![1u8; bytes]).unwrap();
}

fn run(core: &ServerCore) {
    core.start().unwrap();
    assert!(core.wait_settled(Duration::from_secs(60)));
    let st = core.status();
    assert_eq!(st.state, State::Running, "{:?}", st.last_error);
    // 構築が終わったら、見込みの表示は消える
    assert!(st.build.is_none());
}

#[test]
fn reset_while_running_keeps_foreign_files() {
    let Some(a) = assets() else { return };
    let d = data("running");
    let _ = std::fs::remove_dir_all(&d);
    let core = open(&d, &a);
    let m1 = core
        .models()
        .import_file(&a.join("models/rvc/test_voice_v2_40k_nof0.pth"), "m1")
        .unwrap();
    let m2 = core
        .models()
        .import_file(&a.join("models/rvc/test_voice_v2_32k.pth"), "m2")
        .unwrap();
    core.set_route(Route {
        input: InputKind::Ws,
        output: OutputKind::Ws,
        input_device: None,
        output_device: None,
        monitor_device: None,
        ..Route::default()
    })
    .unwrap();
    core.select_model(&m1.id).unwrap();
    core.patch_settings(&json!({"threads": 2, "pitch_shift": 3, "output_gain_db": -6}))
        .unwrap();
    // ほかのソフトや利用者のもの
    let foreign = [
        "third-party-wheels/beatrice/a.whl",
        "notes.txt",
        "models/not-mine/readme.txt",
        "models/stray.bin",
        "shared/other.pt",
        "cache/other.bin",
        "tls/my.pem",
        "logs/other.log",
    ];
    for f in foreign {
        put(d.join(f), 10);
    }
    // 自分の形式のファイル (キャッシュ、証明書、ログ、tmp の残骸)
    put(d.join("cache/single-0123456789abcdef.plan"), 500);
    put(d.join("tls/cert.pem"), 20);
    put(d.join("tls/key.pem"), 20);
    put(d.join("logs/vcclient-server.log.1"), 30);
    put(d.join("tmp/upload-9-9"), 40);
    let check_foreign = || {
        for f in foreign {
            assert!(d.join(f).is_file(), "{f} must survive");
        }
        // --hubert / --rmvpe で明示した外部のファイル
        assert!(a.join("downloads/hf/hubert_base.pt").is_file());
        assert!(a.join("downloads/hf/rmvpe.pt").is_file());
    };

    // 使用量: 置き場と件数
    let u = core.storage();
    let of = |u: &server_core::StorageInfo, t: T| {
        u.targets.iter().find(|x| x.target == t).unwrap().clone()
    };
    assert_eq!(of(&u, T::Models).items, 2);
    assert_eq!(of(&u, T::ModelSettings).items, 1);
    assert_eq!((of(&u, T::Cache).items, of(&u, T::Cache).bytes), (1, 500));
    assert!(of(&u, T::SharedModels).note.is_some());
    assert_eq!(u.other, vec!["notes.txt", "third-party-wheels"]);
    assert_eq!(u.tmp_bytes, 40);

    // 対象なしは誤り
    assert_eq!(
        core.reset(&BTreeSet::new()).unwrap_err().code,
        "invalid_argument"
    );

    // --- 動作中に「モデルごとの設定」だけ: 止まる。モデルと選択は残り、設定は既定値
    run(&core);
    let r = core.reset(&BTreeSet::from([T::ModelSettings])).unwrap();
    assert!(r.failed.is_empty(), "{:?}", r.failed);
    assert_eq!((r.done[0].target, r.done[0].items), (T::ModelSettings, 1));
    assert_eq!(r.freed_bytes, 40); // tmp の残骸
    let st = core.status();
    assert_eq!((st.state, st.data_epoch), (State::Stopped, 1));
    assert!(st.engine.is_none(), "the engine is released");
    let s = core.settings();
    assert_eq!(s.model_id.as_deref(), Some(m1.id.as_str()));
    assert_eq!(s.model.as_ref().unwrap().pitch_shift, 0.0);
    assert_eq!((s.global.threads, s.global.output_gain_db), (2, -6.0));
    assert_eq!(core.models().get(&m1.id).unwrap().settings.pitch_shift, 0.0);
    assert_eq!(core.models().list().unwrap().len(), 2);
    check_foreign();

    // --- 動作中に「モデル」と「GPU キャッシュ」: 止まり、モデルは無くなり、選択が外れる。全体設定は残る
    run(&core);
    let r = core.reset(&BTreeSet::from([T::Models, T::Cache])).unwrap();
    assert!(r.failed.is_empty(), "{:?}", r.failed);
    let models = r.done.iter().find(|t| t.target == T::Models).unwrap();
    assert_eq!(models.items, 2);
    assert!(models.bytes > 1 << 20);
    assert_eq!(
        r.done.iter().find(|t| t.target == T::Cache).unwrap().bytes,
        500
    );
    assert!(r.kept.iter().any(|k| k.path.ends_with("not-mine")));
    let st = core.status();
    assert_eq!(
        (st.state, st.model.clone(), st.data_epoch),
        (State::Stopped, None, 2)
    );
    assert!(core.models().list().unwrap().is_empty());
    assert!(!d.join("models").join(&m1.id).exists());
    assert!(!d.join("models").join(&m2.id).exists());
    assert!(d.join("models").is_dir());
    assert_eq!(core.start().unwrap_err().code, "conflict"); // モデル未選択
    assert_eq!(core.settings().global.threads, 2);
    check_foreign();
    // 設定ファイルには、選択が外れたことが書かれている (再起動しても同じ)
    drop(core);
    let core = open(&d, &a);
    let s = core.settings();
    assert_eq!(
        (
            s.model_id.clone(),
            s.global.threads,
            s.global.output_gain_db
        ),
        (None, 2, -6.0)
    );
    assert_eq!(core.route().input, InputKind::Ws);

    // --- 「設定」: 全体設定と経路が既定に戻り、settings.json は消える (あとから書き戻されない)
    let r = core.reset(&BTreeSet::from([T::Settings])).unwrap();
    // settings.json と、エンジンの構築時間の実績 (build_times.json)
    assert_eq!(r.done[0].files, 2);
    assert!(!d.join("build_times.json").exists());
    let s = core.settings();
    assert_eq!(s.global, server_core::GlobalSettings::default());
    assert_eq!(core.route(), Route::default());
    std::thread::sleep(Duration::from_millis(700));
    assert!(!d.join("settings.json").exists());
    // そのあとの変更は、ふつうに保存される
    core.patch_settings(&json!({"threads": 3})).unwrap();
    core.flush();
    assert!(d.join("settings.json").is_file());

    // --- 「すべて」: 自分のものは無くなり、見知らぬものは残る
    let m = core
        .models()
        .import_file(&a.join("models/rvc/test_voice_v2_40k_nof0.pth"), "again")
        .unwrap();
    core.select_model(&m.id).unwrap();
    run(&core);
    let r = core.reset(&parse_targets(&["all"]).unwrap()).unwrap();
    assert!(r.failed.is_empty(), "{:?}", r.failed);
    assert_eq!(r.done.len(), 8);
    check_foreign();
    for gone in [
        "settings.json",
        "tls/cert.pem",
        "tls/key.pem",
        "logs/vcclient-server.log.1",
    ] {
        assert!(!d.join(gone).exists(), "{gone}");
    }
    assert!(core.models().list().unwrap().is_empty());
    let u = core.storage();
    assert!(
        u.targets.iter().all(|t| t.files == 0 && t.items == 0),
        "{u:?}"
    );
    assert_eq!(core.status().state, State::Stopped);
    drop(core);
    let _ = std::fs::remove_dir_all(&d);
}

/// 共用モデルを消しても、その場では取り直さない (自動取得が有効でも)。場所を明示したものは対象外。
#[test]
fn shared_models_are_removed_without_a_new_download() {
    let d = data("shared");
    let _ = std::fs::remove_dir_all(&d);
    // 既定の場所に、照合済みの小さなファイルを置く (定義はテスト用に差し替え)
    let spec = |file: &'static str, body: &[u8]| {
        use sha2::Digest;
        server_core::SharedSpec {
            name: file,
            file,
            // どこにもつながらない取得元 (取りに行けば、状態が downloading / error に変わる)
            url: format!("http://127.0.0.1:9/{file}"),
            bytes: body.len() as u64,
            sha256: sha2::Sha256::digest(body)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect(),
            license: "test",
        }
    };
    let specs = vec![
        spec("hubert_base.pt", b"hubert"),
        spec("rmvpe.pt", b"rmvpe!"),
        spec("astraf0.pt", b"astra!"),
    ];
    std::fs::create_dir_all(d.join("shared")).unwrap();
    for (s, body) in specs
        .iter()
        .zip([&b"hubert"[..], &b"rmvpe!"[..], &b"astra!"[..]])
    {
        std::fs::write(d.join("shared").join(&s.file), body).unwrap();
        std::fs::write(
            d.join("shared").join(format!("{}.sha256", s.file)),
            format!("{} {}\n", s.sha256, s.bytes),
        )
        .unwrap();
    }
    std::fs::write(d.join("shared/other.pt"), b"x").unwrap();
    let core = ServerCore::new(ServerCoreOptions {
        data_dir: d.clone(),
        hubert: d.join("shared/hubert_base.pt"),
        rmvpe: d.join("shared/rmvpe.pt"),
        astraf0: None,
        causal_hubert: None,
        cache_dir: None,
        device_rate: 48_000,
        device_period_ms: 10,
        thread_priority: Default::default(),
        process_priority: Default::default(),
        shared: server_core::SharedOptions {
            auto_download: true,
            test_specs: Some(specs),
            test_allow_http: true,
            test_fast_retry: true,
            ..Default::default()
        },
        all_audio_devices: false,
    })
    .unwrap();
    let sm = core.status().shared_models;
    assert_eq!(
        (sm.hubert.state, sm.rmvpe.state),
        (SharedState::Ready, SharedState::Ready)
    );
    let r = core.reset(&BTreeSet::from([T::SharedModels])).unwrap();
    assert!(r.failed.is_empty(), "{:?}", r.failed);
    assert_eq!(
        (r.done[0].items, r.done[0].files, r.done[0].bytes > 12),
        (3, 6, true)
    );
    assert!(!d.join("shared/hubert_base.pt").exists());
    assert!(!d.join("shared/rmvpe.pt.sha256").exists());
    assert!(!d.join("shared/astraf0.pt").exists());
    assert!(d.join("shared/other.pt").is_file());
    // 取得は始まらない: しばらく待っても missing のまま
    std::thread::sleep(Duration::from_millis(600));
    let sm = core.status().shared_models;
    assert_eq!(
        (sm.hubert.state, sm.rmvpe.state),
        (SharedState::Missing, SharedState::Missing),
        "{sm:?}"
    );
    assert!(core.shared_models().is_idle());
    assert_eq!(core.start().unwrap_err().code, "conflict");
    drop(core);
    let _ = std::fs::remove_dir_all(&d);
}
