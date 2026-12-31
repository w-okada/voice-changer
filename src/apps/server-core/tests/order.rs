//! モデルの並び順 (server-core)。モデルは環境変数 RVCN_TEST_ASSETS が指すフォルダから。データディレクトリは cargo の一時ディレクトリ。
use server_core::{ResetTarget, ServerCore, ServerCoreOptions};
use std::{collections::BTreeSet, path::PathBuf};

fn assets() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("RVCN_TEST_ASSETS")?);
    dir.join("downloads/hf/hubert_base.pt")
        .is_file()
        .then_some(dir)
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

fn ids(core: &ServerCore) -> Vec<String> {
    core.models_ordered()
        .unwrap()
        .into_iter()
        .map(|m| m.id)
        .collect()
}

#[test]
fn models_can_be_reordered_and_the_order_is_kept() {
    let Some(a) = assets() else { return };
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("server_core-order-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let core = open(&d, &a);
    let pth = a.join("models/rvc/test_voice_v2_40k_nof0.pth");
    for name in ["a", "b", "c"] {
        core.models().import_file(&pth, name).unwrap();
        // 取り込み時刻 (秒) が同じでも ID 順になるので、待たなくてよい
    }
    assert_eq!(ids(&core), ["a", "b", "c"]);
    let rev = core.status().models_rev;

    // c を a の前へ、a を末尾へ
    let list = core.move_model("c", Some("a")).unwrap();
    assert_eq!(
        list.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
        ["c", "a", "b"]
    );
    core.move_model("a", None).unwrap();
    assert_eq!(ids(&core), ["c", "b", "a"]);
    assert!(core.status().models_rev >= rev + 2);
    // 自分自身の前 = 何もしない。知らない ID は not_found (順序は変わらない)
    core.move_model("b", Some("b")).unwrap();
    assert_eq!(core.move_model("zzz", None).unwrap_err().code, "not_found");
    assert_eq!(
        core.move_model("b", Some("zzz")).unwrap_err().code,
        "not_found"
    );
    assert_eq!(ids(&core), ["c", "b", "a"]);

    // 新しいモデルは末尾。消すと詰まる。取り込みと削除でも版が進む
    let rev = core.status().models_rev;
    core.models().import_file(&pth, "d").unwrap();
    assert_eq!(ids(&core), ["c", "b", "a", "d"]);
    core.delete_model("b").unwrap();
    assert_eq!(ids(&core), ["c", "a", "d"]);
    assert!(core.status().models_rev >= rev + 2);
    core.move_model("d", Some("c")).unwrap();

    // 消したモデルと同じ ID になっても、新しいモデルは末尾 (消したモデルの場所を引き継がない)
    core.delete_model("d").unwrap();
    core.models().import_file(&pth, "d").unwrap();
    assert_eq!(ids(&core), ["c", "a", "d"]);
    core.move_model("d", Some("c")).unwrap();

    // 再起動しても同じ順
    drop(core);
    let core = open(&d, &a);
    assert_eq!(ids(&core), ["d", "c", "a"]);

    // 初期化の「設定」で、取り込み順に戻る (モデルは残る)
    core.reset(&BTreeSet::from([ResetTarget::Settings]))
        .unwrap();
    assert_eq!(ids(&core), ["a", "c", "d"]);

    // 初期化の「モデル」でも、消したモデルの場所は残らない
    core.move_model("d", Some("a")).unwrap();
    core.reset(&BTreeSet::from([ResetTarget::Models])).unwrap();
    for name in ["a", "d"] {
        core.models().import_file(&pth, name).unwrap();
    }
    assert_eq!(ids(&core), ["a", "d"]);
    drop(core);
    let _ = std::fs::remove_dir_all(&d);
}
