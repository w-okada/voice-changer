//! server-core の結合テスト (ネットワークなし、音声デバイスなし)。モデルは環境変数 RVCN_TEST_ASSETS が指すフォルダから。
//! データディレクトリは cargo の一時ディレクトリ (target/tmp) の下に作る。
use serde_json::json;
use server_core::{
    Effect, InputKind, OutBlock, OutputKind, Route, ServerCore, ServerCoreOptions, State,
};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

mod origin;
use origin::{Origin, serve, sha};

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

fn server_core(name: &str, assets: &PathBuf) -> ServerCore {
    let data = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("server_core-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    ServerCore::new(ServerCoreOptions {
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
    .unwrap()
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

fn tone(n: usize, f: f32) -> Vec<f32> {
    (0..n)
        .map(|i| 0.25 * (i as f32 * f).sin() * (0.6 + 0.4 * (i as f32 * 0.0011).sin()))
        .collect()
}

type Collected = Arc<Mutex<Vec<OutBlock>>>;
fn collector() -> (Collected, server_core::port::OutSink) {
    let got: Collected = Arc::new(Mutex::new(Vec::new()));
    let g = got.clone();
    (
        got,
        Box::new(move |b| {
            g.lock().unwrap().push(b);
            true
        }),
    )
}

fn wait_blocks(got: &Collected, n: usize, secs: u64) {
    let t = Instant::now();
    while got.lock().unwrap().len() < n {
        assert!(
            t.elapsed() < Duration::from_secs(secs),
            "timeout: {} of {n} blocks",
            got.lock().unwrap().len()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn model_store_and_settings() {
    let Some(a) = assets() else { return };
    let server_core = server_core("store", &a);
    let m = server_core.models();
    assert!(m.list().unwrap().is_empty());
    let meta = m
        .import_file(&a.join("models/rvc/test_voice_v2_48k.pth"), "Test 48k / F0")
        .unwrap();
    assert_eq!(
        (
            meta.id.as_str(),
            meta.sample_rate,
            meta.has_f0,
            meta.n_speakers
        ),
        ("test-48k-f0", 48000, true, 109)
    );
    let bytes = std::fs::read(a.join("models/rvc/test_voice_v2_32k_nof0.pth")).unwrap();
    let meta2 = m.import_bytes(&bytes, "Test 48k / F0").unwrap(); // 同じ名前 → 別 id
    assert_eq!(
        (meta2.id.as_str(), meta2.sample_rate, meta2.has_f0),
        ("test-48k-f0-2", 32000, false)
    );
    // 対応していないファイルは取り込まれず、何も残らない
    assert_eq!(
        m.import_file(&a.join("downloads/hf/rmvpe.pt"), "bad")
            .unwrap_err()
            .code,
        "invalid_argument"
    );
    assert_eq!(
        m.import_bytes(b"not a model", "bad").unwrap_err().code,
        "invalid_argument"
    );
    assert_eq!(m.list().unwrap().len(), 2);
    // id の検証 (パスとして解釈され得るものは拒否)
    for bad in ["../x", "a/b", "", ".", "a b", "..", "a\\b"] {
        assert_eq!(m.get(bad).unwrap_err().code, "invalid_argument", "{bad:?}");
        assert_eq!(
            m.delete(bad).unwrap_err().code,
            "invalid_argument",
            "{bad:?}"
        );
    }
    assert_eq!(m.get("nope").unwrap_err().code, "not_found");
    // モデルの編集: 名前と、(選択中でない) モデルの設定
    let patch =
        |v: serde_json::Value| serde_json::from_value::<server_core::ModelPatch>(v).unwrap();
    let up = server_core
        .patch_model(
            &meta.id,
            &patch(json!({"name": "renamed", "settings": {"pitch_shift": 3.0, "speaker_id": 5}})),
        )
        .unwrap();
    assert_eq!(
        (
            up.name.as_str(),
            up.settings.pitch_shift,
            up.settings.speaker_id
        ),
        ("renamed", 3.0, 5)
    );
    assert_eq!(
        server_core
            .patch_model(
                &meta.id,
                &patch(json!({"name": "x", "settings": {"speaker_id": 999}}))
            )
            .unwrap_err()
            .code,
        "invalid_argument"
    );
    assert_eq!(m.get(&meta.id).unwrap().name, "renamed"); // 設定が通らなければ名前も変えない
    assert!(
        serde_json::from_value::<server_core::ModelPatch>(json!({"default_pitch": 1})).is_err()
    ); // 知らない項目は誤り

    // 設定: モデル未選択の間、モデルごとの項目は変えられない (保存先が無い)。全体の項目は変えられる
    assert_eq!(server_core.settings().model, None);
    assert_eq!(
        server_core
            .patch_settings(&json!({"pitch_shift": 2.0}))
            .unwrap_err()
            .code,
        "conflict"
    );
    assert_eq!(
        server_core
            .patch_settings(&json!({"threads": 2, "chunk_sec": 0.04}))
            .unwrap_err()
            .code,
        "conflict"
    );
    assert_eq!(server_core.settings().global.threads, 4); // 失敗した更新は何も変えない
    let (s, changed) = server_core
        .patch_settings(&json!({"threads": 2, "sola_sec": 0.0}))
        .unwrap();
    assert_eq!((s.global.threads, s.global.sola_ms()), (2, 0));
    assert!(changed.iter().all(|(_, e)| *e == Effect::Rebuild) && changed.len() == 2);
    // 軽量化モード: 既定は original。決まった名前だけを受け付け、変えるとエンジンを作り直す
    assert_eq!(s.global.lite_mode, "original");
    assert!(
        server_core
            .patch_settings(&json!({"lite_mode": "lite9"}))
            .is_err()
    );
    let (s, changed) = server_core
        .patch_settings(&json!({"lite_mode": "lite1"}))
        .unwrap();
    assert_eq!(s.global.lite_mode, "lite1");
    assert_eq!(changed, vec![("lite_mode".to_string(), Effect::Rebuild)]);
    // 軽量化モード 2 は、因果的 HuBERT のファイルがまだ無くても選べる (自動取得が無効なので、ここでは取得しない)
    let (s, _) = server_core
        .patch_settings(&json!({"lite_mode": "lite2"}))
        .unwrap();
    assert_eq!(s.global.lite_mode, "lite2");
    let sm = server_core.status().shared_models;
    assert_eq!(
        sm.causal_hubert("lite2").unwrap().state,
        server_core::SharedState::Missing
    );
    server_core
        .patch_settings(&json!({"lite_mode": "lite1"}))
        .unwrap();
    // ノイズ対策: 既定は無効。どの項目も即時に反映され、範囲外は受け付けない
    assert!(s.global.noise_control && !s.global.noise_filter && !s.global.noise_gate);
    assert!(!s.global.level_match);
    assert_eq!(s.global.noise_config(), rvcn::NoiseConfig::default());
    let (s, changed) = server_core
        .patch_settings(&json!({"noise_filter": true, "noise_gate": true, "noise_gate_db": -45.0}))
        .unwrap();
    assert!(changed.iter().all(|(_, e)| *e == Effect::Immediate) && changed.len() == 3);
    assert_eq!(
        s.global.noise_config(),
        rvcn::NoiseConfig {
            highpass_hz: Some(100.0),
            lowpass_hz: None,
            gate_db: Some(-45.0),
            level_match_rate: None,
        }
    );
    let (s, _) = server_core
        .patch_settings(&json!({"lowpass_hz": 4000.0, "noise_gate": false, "level_match": true, "level_match_rate": 0.25}))
        .unwrap();
    assert_eq!(
        s.global.noise_config(),
        rvcn::NoiseConfig {
            highpass_hz: Some(100.0),
            lowpass_hz: Some(4000.0),
            gate_db: None,
            level_match_rate: Some(0.25),
        }
    );
    for bad in [
        json!({"highpass_hz": 5.0}),
        json!({"lowpass_hz": 9000.0}),
        json!({"noise_gate_db": 1.0}),
        json!({"level_match_rate": 1.5}),
    ] {
        assert!(server_core.patch_settings(&bad).is_err(), "{bad}");
    }
    let (s, _) = server_core
        .patch_settings(&json!({"noise_control": false}))
        .unwrap();
    assert_eq!(s.global.noise_config(), rvcn::NoiseConfig::default());
    // 選択すると、そのモデルに保存されている設定が読み込まれる
    server_core.select_model(&meta.id).unwrap();
    let s = server_core.settings();
    assert_eq!(
        (
            s.model_id.as_deref(),
            s.model
                .as_ref()
                .map(|m| (m.pitch_shift, m.speaker_id, m.chunk_ms()))
        ),
        (Some(meta.id.as_str()), Some((3.0, 5, 80)))
    );
    // 即時 / 作り直しの区別、未知の項目、範囲外、0.01 刻みでない秒
    let (s, changed) = server_core.patch_settings(&json!({"pitch_shift": 2.0, "chunk_sec": 0.04, "index_ratio": 0.5, "protect": 0.33, "max_backlog_sec": 0.2})).unwrap();
    let ms = s.model.clone().unwrap();
    assert_eq!(
        (
            ms.pitch_shift,
            ms.chunk_ms(),
            ms.index_ratio,
            s.global.effective_crossfade_ms(ms.chunk_ms()),
            s.global.max_backlog_ms()
        ),
        (2.0, 40, 0.5, 40, 200)
    );
    let effect = |k: &str| changed.iter().find(|(n, _)| n == k).map(|(_, e)| *e);
    assert_eq!(
        (
            effect("pitch_shift"),
            effect("chunk_sec"),
            effect("index_ratio"),
            effect("protect"),
            effect("max_backlog_sec")
        ),
        (
            Some(Effect::Immediate),
            Some(Effect::Rebuild),
            Some(Effect::Immediate),
            Some(Effect::Immediate),
            Some(Effect::Immediate)
        )
    );
    for bad in [
        json!({"nope": 1}),
        json!({"chunk_sec": 0.045}),
        json!({"chunk_ms": 40}),
        json!({"speaker_id": 109}),
        json!({"protect": 0.6}),
        json!({"index_ratio": 1.5}),
    ] {
        assert_eq!(
            server_core.patch_settings(&bad).unwrap_err().code,
            "invalid_argument",
            "{bad}"
        );
    }
    assert_eq!(
        server_core
            .patch_settings(&json!({"backend": UNAVAILABLE_BACKEND}))
            .unwrap_err()
            .code,
        "unsupported"
    );
    assert_eq!(server_core.settings().model.unwrap().chunk_ms(), 40);
    // 自動保存: モデルごとの項目は選択中のモデルに書かれる (間引きがあるので flush で待つ)
    server_core.flush();
    let saved = m.get(&meta.id).unwrap().settings;
    assert_eq!(
        (
            saved.pitch_shift,
            saved.chunk_ms(),
            saved.index_ratio,
            saved.protect,
            saved.speaker_id
        ),
        (2.0, 40, 0.5, 0.33, 5)
    );
    // 別のモデルを選ぶと設定が入れ替わり、戻すと元の値に戻る
    server_core.select_model(&meta2.id).unwrap();
    assert_eq!(
        server_core.settings().model,
        Some(server_core::ModelSettings::default())
    );
    server_core
        .patch_settings(&json!({"model": {"context_sec": 1.0}, "global": {"output_gain_db": -6}}))
        .unwrap();
    server_core.select_model(&meta.id).unwrap();
    assert_eq!(
        server_core
            .settings()
            .model
            .map(|m| (m.pitch_shift, m.chunk_ms(), m.context_ms())),
        Some((2.0, 40, 400))
    );
    assert_eq!(m.get(&meta2.id).unwrap().settings.context_ms(), 1000);
    assert_eq!(server_core.settings().global.output_gain_db, -6.0); // 全体の項目はモデルを替えても同じ
    // 選択中のモデルを PATCH /models 側から編集しても同じ結果になる
    let up = server_core
        .patch_model(&meta.id, &patch(json!({"settings": {"pitch_shift": -1.0}})))
        .unwrap();
    assert_eq!(
        (
            up.settings.pitch_shift,
            server_core.settings().model.unwrap().pitch_shift
        ),
        (-1.0, -1.0)
    );

    // index: 形式 (faiss IVF Flat) と次元 (768) を先頭で検査する。合わなければ何も変わらない
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("server_core-store-files-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let index_file = |name: &str, bytes: Vec<u8>| {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    };
    let up = m
        .set_index_file(
            &meta.id,
            &index_file("ok.index", fake_index(b"IwFl", 768, 3, 3)),
        )
        .unwrap();
    assert_eq!(
        (up.has_index, up.index_vectors, up.index_bytes),
        (true, 3, fake_index(b"IwFl", 768, 3, 3).len() as u64)
    );
    assert!(m.index_path(&meta.id).unwrap().is_some());
    for (name, bytes) in [
        ("dim.index", fake_index(b"IwFl", 256, 3, 3)),
        ("type.index", fake_index(b"IxF2", 768, 3, 3)),
        ("short.index", fake_index(b"IwFl", 768, 1000, 3)),
        ("neg.index", fake_index(b"IwFl", 768, -1, 3)),
        ("tiny.index", b"IwFl".to_vec()),
    ] {
        let e = m
            .set_index_file(&meta.id, &index_file(name, bytes))
            .unwrap_err();
        assert_eq!(e.code, "invalid_argument", "{name}: {}", e.message);
    }
    assert_eq!(m.get(&meta.id).unwrap().index_vectors, 3); // 失敗した差し替えは元の index を残す
    let up = m
        .set_index_file(
            &meta.id,
            &index_file("ok2.index", fake_index(b"IwFl", 768, 5, 5)),
        )
        .unwrap(); // 差し替え
    assert_eq!(up.index_vectors, 5);
    assert_eq!(
        m.remove_index(&meta.id).map(|x| x.has_index).unwrap(),
        false
    );
    assert_eq!(m.remove_index(&meta.id).unwrap_err().code, "not_found");
    assert!(m.index_path(&meta.id).unwrap().is_none());
    // アイコン: PNG / JPEG / WebP だけ (先頭バイトで判定)。差し替えと削除のたびに icon_rev が変わる
    let png = [
        &[0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A][..],
        &[0u8; 20],
    ]
    .concat();
    let webp = [&b"RIFF"[..], &[4, 0, 0, 0], b"WEBP", &[0u8; 8]].concat();
    let a1 = m.set_icon(&meta.id, &png).unwrap();
    assert_eq!(
        (a1.has_icon, a1.icon_type.as_deref(), a1.icon_rev),
        (true, Some("image/png"), 1)
    );
    let a2 = m.set_icon(&meta.id, &webp).unwrap();
    assert_eq!(
        (a2.icon_type.as_deref(), a2.icon_rev),
        (Some("image/webp"), 2)
    );
    assert_eq!(
        m.icon(&meta.id).unwrap(),
        ("image/webp".to_string(), webp.clone(), 2)
    );
    for bad in [
        &b"<svg xmlns='http://www.w3.org/2000/svg'/>"[..],
        b"GIF89a....",
        b"<html>",
        b"",
    ] {
        assert_eq!(
            m.set_icon(&meta.id, bad).unwrap_err().code,
            "invalid_argument"
        );
    }
    assert_eq!(m.icon(&meta.id).unwrap().2, 2);
    assert_eq!(
        m.remove_icon(&meta.id)
            .map(|x| (x.has_icon, x.icon_rev))
            .unwrap(),
        (false, 3)
    );
    assert_eq!(m.icon(&meta.id).unwrap_err().code, "not_found");
    let _ = std::fs::remove_dir_all(&dir);

    // 選択中のモデルを消すと選択が外れる
    server_core.delete_model(&meta.id).unwrap();
    assert_eq!(server_core.status().model, None);
    assert_eq!(server_core.settings().model, None);
    assert_eq!(server_core.start().unwrap_err().code, "conflict");
    assert_eq!(m.list().unwrap().len(), 1);
}

/// 因果的 HuBERT の場所を明示したとき、軽量化モード 2 を選べるのは、そのファイルがあるときだけ。保存されている設定が
/// 軽量化モード 2 でも、明示した場所にファイルが無ければ軽量化モード 1 になる。場所を明示していなければ、いつでも選べる
/// (選んだときに自動で取得する)。
#[test]
fn lite_mode_2_needs_the_causal_hubert_file() {
    let (mode, flag) = ("lite2", "--causal-hubert");
    let data = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("server_core-{mode}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    std::fs::create_dir_all(&data).unwrap();
    let status = |o: &ServerCoreOptions| o.lite2_status();
    let open = |causal_hubert: Option<PathBuf>| {
        ServerCore::new(ServerCoreOptions {
            data_dir: data.join("data"),
            hubert: data.join("none/hubert_base.pt"),
            rmvpe: data.join("none/rmvpe.pt"),
            astraf0: Some(data.join("none/astraf0.pt")),
            causal_hubert,
            cache_dir: None,
            device_rate: 48_000,
            device_period_ms: 10,
            thread_priority: Default::default(),
            process_priority: Default::default(),
            shared: server_core::SharedOptions {
                auto_download: false,
                hubert_explicit: true,
                rmvpe_explicit: true,
                ..Default::default()
            },
            all_audio_devices: false,
        })
        .unwrap()
    };
    // エンジンは作らないので、中身は何でもよい
    let file = data.join("causal_hubert.pt");
    {
        let server_core = open(None);
        // 場所を明示していない: 選べる。自動取得が無効なので、取得はしない
        let st = status(server_core.options());
        assert_eq!((st.available, st.reason, st.message), (true, None, None));
        let (s, _) = server_core
            .patch_settings(&json!({"lite_mode": mode}))
            .unwrap();
        assert_eq!(s.global.lite_mode, mode);
        let sm = server_core.status().shared_models;
        assert_eq!(
            sm.causal_hubert(mode).unwrap().state,
            server_core::SharedState::Missing
        );
        server_core
            .patch_settings(&json!({"lite_mode": "original"}))
            .unwrap();
    }
    {
        // 場所は渡されたが、ファイルが無い
        let server_core = open(Some(file.clone()));
        let st = status(server_core.options());
        assert_eq!((st.available, st.reason), (false, Some("file_not_found")));
        assert!(st.message.unwrap().contains(flag));
        let e = server_core
            .patch_settings(&json!({"lite_mode": mode}))
            .unwrap_err();
        assert_eq!(e.code, "unsupported");
        assert!(e.message.contains(flag), "{}", e.message);
        assert_eq!(server_core.settings().global.lite_mode, "original");
        // ファイルを置けば、起動し直さなくても選べる
        std::fs::write(&file, b"x").unwrap();
        let st = status(server_core.options());
        assert_eq!((st.available, st.reason, st.message), (true, None, None));
        let (s, changed) = server_core
            .patch_settings(&json!({"lite_mode": mode}))
            .unwrap();
        assert_eq!(s.global.lite_mode, mode);
        assert_eq!(changed, vec![("lite_mode".to_string(), Effect::Rebuild)]);
    }
    // ファイルがあれば、そのモードのまま復元される。選んだあとは、ほかの項目も変えられる
    {
        let server_core = open(Some(file.clone()));
        assert_eq!(server_core.settings().global.lite_mode, mode);
        server_core.patch_settings(&json!({"threads": 3})).unwrap();
    }
    // 場所を明示しないで起動したら、そのモードのまま (ファイルは、取得できるまで無い)
    {
        let server_core = open(None);
        let g = server_core.settings().global;
        assert_eq!((g.lite_mode.as_str(), g.threads), (mode, 3));
    }
    // 明示した場所にファイルが無ければ、軽量化モード 1 にする (ほかの設定はそのまま)
    {
        let server_core = open(Some(data.join("missing.pt")));
        let g = server_core.settings().global;
        assert_eq!((g.lite_mode.as_str(), g.threads), ("lite1", 3));
    }
    let _ = std::fs::remove_dir_all(&data);
}

/// 軽量化モード 2 で実際に変換する (RVCN_TEST_CAUSAL_HUBERT があるときだけ): 因果的 HuBERT で動く。
#[test]
fn lite_mode_2_runs_on_the_causal_hubert() {
    let Some(a) = assets() else { return };
    let Some(causal) = std::env::var_os("RVCN_TEST_CAUSAL_HUBERT").map(PathBuf::from) else {
        return;
    };
    let mode = "lite2";
    let data = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("server_core-{mode}-run-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let server_core = ServerCore::new(ServerCoreOptions {
        data_dir: data,
        hubert: a.join("downloads/hf/hubert_base.pt"),
        rmvpe: a.join("downloads/hf/rmvpe.pt"),
        astraf0: Some(a.join("downloads/hf/astraf0.pt")),
        causal_hubert: Some(causal),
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
    let m = server_core
        .models()
        .import_file(&a.join("models/rvc/test_voice_v2_40k.pth"), "m")
        .unwrap();
    server_core
        .patch_settings(&json!({"backend": "cpu", "threads": 2, "lite_mode": "lite1"}))
        .unwrap();
    server_core
        .set_route(Route {
            input: InputKind::Ws,
            output: OutputKind::Ws,
            input_device: None,
            output_device: None,
            monitor_device: None,
            ..Route::default()
        })
        .unwrap();
    server_core.select_model(&m.id).unwrap();
    server_core.start().unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    let st = server_core.status();
    assert_eq!(st.state, State::Running, "{:?}", st.last_error);
    let lite1 = st.engine.unwrap();
    assert!(!lite1.causal_hubert);
    // 軽量化モード 2 に変えるとエンジンを作り直す。遅延は軽量化モード 1 と同じ
    server_core
        .patch_settings(&json!({"lite_mode": mode}))
        .unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    let st = server_core.status();
    assert_eq!(st.state, State::Running, "{:?}", st.last_error);
    let eng = st.engine.unwrap();
    assert!(eng.causal_hubert);
    assert_eq!(eng.latency_sec, lite1.latency_sec);
    let port = server_core.port();
    let (got, sink) = collector();
    let id = port.attach(16_000, 40_000, sink).unwrap();
    for chunk in tone(1280 * 4, 0.05).chunks(1280) {
        assert!(port.push(id, chunk));
    }
    wait_blocks(&got, 4, 30);
    let blocks = got.lock().unwrap();
    assert!(
        blocks
            .iter()
            .all(|b| !b.samples.is_empty() && b.samples.iter().all(|v| v.is_finite()))
    );
}

/// 因果的 HuBERT がまだ無い間は軽量化モード 1 と同じ動作で変換し、取得が終わると因果的 HuBERT に切り替わる
/// (RVCN_TEST_CAUSAL_HUBERT があるときだけ。取得元はテストの中のサーバ)。
#[test]
fn lite_mode_2_switches_over_when_the_causal_hubert_arrives() {
    let Some(a) = assets() else { return };
    let (mode, file) = ("lite2", "causal_hubert/contentvec_causal_2a.pt");
    let Some(causal) = std::env::var_os("RVCN_TEST_CAUSAL_HUBERT").map(PathBuf::from) else {
        return;
    };
    let body = std::fs::read(&causal).unwrap();
    let origin = Arc::new(Origin::default());
    *origin.files.lock().unwrap() = vec![(format!("/m/{file}"), body.clone())];
    let addr = serve(origin.clone());
    let data = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("server_core-{mode}-fetch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let server_core = ServerCore::new(ServerCoreOptions {
        data_dir: data.clone(),
        hubert: a.join("downloads/hf/hubert_base.pt"),
        rmvpe: a.join("downloads/hf/rmvpe.pt"),
        astraf0: Some(a.join("downloads/hf/astraf0.pt")),
        causal_hubert: None,
        cache_dir: None,
        device_rate: 48_000,
        device_period_ms: 10,
        thread_priority: Default::default(),
        process_priority: Default::default(),
        shared: server_core::SharedOptions {
            // 自動取得は無効: 選んだだけでは取得せず、明示して求めたときに取得する
            auto_download: false,
            hubert_explicit: true,
            rmvpe_explicit: true,
            test_allow_http: true,
            test_causal_hubert_specs: Some(vec![server_core::SharedSpec {
                name: mode,
                file,
                url: format!("http://{addr}/m/{file}"),
                bytes: body.len() as u64,
                sha256: sha(&body),
                license: "test",
            }]),
            ..Default::default()
        },
        all_audio_devices: false,
    })
    .unwrap();
    let m = server_core
        .models()
        .import_file(&a.join("models/rvc/test_voice_v2_40k.pth"), "m")
        .unwrap();
    server_core
        .patch_settings(&json!({"backend": "cpu", "threads": 2, "lite_mode": mode}))
        .unwrap();
    server_core
        .set_route(Route {
            input: InputKind::Ws,
            output: OutputKind::Ws,
            input_device: None,
            output_device: None,
            monitor_device: None,
            ..Route::default()
        })
        .unwrap();
    server_core.select_model(&m.id).unwrap();
    // ファイルが無い: 開始は断られず、軽量化モード 1 と同じ動作で動く
    server_core.start().unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    let st = server_core.status();
    assert_eq!(st.state, State::Running, "{:?}", st.last_error);
    assert!(!st.engine.unwrap().causal_hubert);
    assert_eq!(server_core.settings().global.lite_mode, mode);
    // 取得が終わると、因果的 HuBERT で作り直される
    server_core.shared_models().request_download();
    let t0 = Instant::now();
    loop {
        let st = server_core.status();
        if st.state == State::Running && st.engine.as_ref().is_some_and(|e| e.causal_hubert) {
            break;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(120),
            "{:?} {:?}",
            st.shared_models.causal_huberts,
            st.last_error
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    let port = server_core.port();
    let (got, sink) = collector();
    let id = port.attach(16_000, 40_000, sink).unwrap();
    for chunk in tone(1280 * 4, 0.05).chunks(1280) {
        assert!(port.push(id, chunk));
    }
    wait_blocks(&got, 4, 30);
    assert!(
        got.lock()
            .unwrap()
            .iter()
            .all(|b| !b.samples.is_empty() && b.samples.iter().all(|v| v.is_finite()))
    );
    drop(server_core);
    origin
        .stop
        .store(true, std::sync::atomic::Ordering::Release);
    let _ = std::net::TcpStream::connect(addr);
    let _ = std::fs::remove_dir_all(&data);
}

/// 再起動後に、最後に選択したモデル (とその設定)・全体設定・経路が復元される。変換は自動では始まらない。
#[test]
fn state_is_restored_after_restart() {
    let Some(a) = assets() else { return };
    let data = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("server_core-restart-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let open = || {
        ServerCore::new(ServerCoreOptions {
            data_dir: data.clone(),
            hubert: a.join("downloads/hf/hubert_base.pt"),
            rmvpe: a.join("downloads/hf/rmvpe.pt"),
            astraf0: Some(a.join("downloads/hf/astraf0.pt")),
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
    };
    let (id1, id2);
    {
        let server_core = open();
        id1 = server_core
            .models()
            .import_file(&a.join("models/rvc/test_voice_v2_40k_nof0.pth"), "one")
            .unwrap()
            .id;
        id2 = server_core
            .models()
            .import_file(&a.join("models/rvc/test_voice_v2_32k.pth"), "two")
            .unwrap()
            .id;
        server_core.select_model(&id1).unwrap();
        server_core.patch_settings(&json!({"pitch_shift": 7.0, "chunk_sec": 0.12, "threads": 3, "crossfade_sec": 0.03, "passthrough": true})).unwrap();
        server_core.select_model(&id2).unwrap();
        // 続けて何度も変える (スライダー操作)。書き込みは間引かれ、最後の値が残る
        for p in 0..50 {
            server_core
                .patch_settings(
                    &json!({"pitch_shift": p as f64 / 10.0, "input_gain_db": -(p as f64) / 10.0}),
                )
                .unwrap();
        }
        server_core
            .set_route(Route {
                input: InputKind::Mic,
                output: OutputKind::Ws,
                input_device: Some("some-mic".into()),
                output_device: None,
                monitor_device: None,
                ..Route::default()
            })
            .unwrap();
        server_core.start().unwrap();
        // 明示的な flush なしで閉じる (終了時に書き切る)
    }
    // 設定ファイルは最後まで書かれた JSON で、一時ファイルは残っていない
    let text = std::fs::read_to_string(data.join("settings.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        (
            v["selected_model"].as_str(),
            v["global"]["threads"].as_u64(),
            v["global"]["crossfade_sec"].as_f64()
        ),
        (Some(id2.as_str()), Some(3), Some(0.03))
    );
    let leftovers: Vec<_> = std::fs::read_dir(&data)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
    {
        let server_core = open();
        let s = server_core.settings();
        assert_eq!(s.model_id.as_deref(), Some(id2.as_str()));
        let m = s.model.unwrap();
        assert_eq!(
            (m.pitch_shift, m.chunk_ms(), s.global.input_gain_db),
            (4.9, 80, -4.9)
        );
        assert_eq!(
            (
                s.global.threads,
                s.global.effective_crossfade_ms(80),
                s.global.passthrough
            ),
            (3, 30, true)
        );
        let r = server_core.route();
        assert_eq!(
            (r.input, r.output, r.input_device.as_deref()),
            (InputKind::Mic, OutputKind::Ws, Some("some-mic"))
        );
        assert_eq!(server_core.status().state, State::Stopped); // 開始状態は復元しない
        // もう一方のモデルの設定も残っている
        server_core.select_model(&id1).unwrap();
        assert_eq!(
            server_core
                .settings()
                .model
                .map(|m| (m.pitch_shift, m.chunk_ms())),
            Some((7.0, 120))
        );
        // 選択中のモデルを消して閉じる → 次回は未選択で始まる
        server_core.delete_model(&id1).unwrap();
    }
    {
        let server_core = open();
        assert_eq!(
            (
                server_core.settings().model_id,
                server_core.models().list().unwrap().len()
            ),
            (None, 1)
        );
    }
    // 壊れた設定ファイルでも起動する (既定値に戻る)
    std::fs::write(data.join("settings.json"), b"{ not json").unwrap();
    {
        let server_core = open();
        assert_eq!(
            server_core.settings().global,
            server_core::GlobalSettings::default()
        );
    }
    let _ = std::fs::remove_dir_all(&data);
}

#[test]
fn port_stream_matches_offline_conversion_and_switches_models() {
    let Some(a) = assets() else { return };
    let server_core = server_core("stream", &a);
    let m1 = server_core
        .models()
        .import_file(&a.join("models/rvc/test_voice_v2_40k_nof0.pth"), "m1")
        .unwrap();
    let m2 = server_core
        .models()
        .import_file(&a.join("models/rvc/test_voice_v2_32k.pth"), "m2")
        .unwrap();
    server_core.patch_settings(&json!({"threads": 2})).unwrap();
    server_core
        .set_route(Route {
            input: InputKind::Ws,
            output: OutputKind::Ws,
            input_device: None,
            output_device: None,
            monitor_device: None,
            ..Route::default()
        })
        .unwrap();
    server_core.select_model(&m1.id).unwrap();
    server_core.start().unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    let st = server_core.status();
    assert_eq!(st.state, State::Running, "{:?}", st.last_error);
    let eng = st.engine.unwrap();
    assert_eq!((eng.sample_rate, eng.has_f0), (40000, false));
    assert!((eng.latency_sec - 0.06).abs() < 1e-9 && eng.resample_delay_sec == 0.0);
    assert!(eng.build_ms > 0.0);

    // (iii) 16 kHz で入れてモデルのレートで受け取る (周波数変換なし) → 同じエンジンに同じブロック列を渡した結果とビット一致
    let port = server_core.port();
    let (got, sink) = collector();
    let id = port.attach(16_000, 40_000, sink).unwrap();
    // (v) 2 つ目の接続は断られる
    assert_eq!(
        port.attach(16_000, 40_000, Box::new(|_| true))
            .unwrap_err()
            .code,
        "conflict"
    );
    let input = tone(1280 * 6, 0.05);
    // 塊の大きさは自由 (ここでは 500 サンプルずつ)。変換より速く積み過ぎないように 1 ブロック分ずつ待つ
    let mut sent = 0;
    for chunk in input.chunks(500) {
        assert!(port.push(id, chunk));
        sent += chunk.len();
        wait_blocks(&got, sent / 1280, 30);
    }
    wait_blocks(&got, 6, 30);
    let mut reference = rvcn::Engine::new(&rvcn::Config {
        synth: server_core.models().model_path(&m1.id).unwrap(),
        hubert: a.join("downloads/hf/hubert_base.pt"),
        rmvpe: Some(a.join("downloads/hf/astraf0.pt")),
        threads: 2,
        ..rvcn::Config::default()
    })
    .unwrap();
    {
        let blocks = got.lock().unwrap();
        for (i, b) in blocks.iter().enumerate() {
            assert_eq!(
                (b.seq as usize, b.input_end as usize, b.dropped),
                (i, (i + 1) * 1280, 0)
            );
            let expect = reference.process(&input[i * 1280..(i + 1) * 1280]).unwrap();
            assert_eq!(b.samples, expect, "block {i}");
        }
    }
    let perf = server_core.status().perf;
    assert_eq!(perf.blocks, 6);
    assert!(perf.proc_ms_p50 > 0.0 && perf.proc_ms_max >= perf.proc_ms_p50);

    // (iv) 動作中にモデルを切り替える (40k F0 なし → 32k F0 あり)。接続は保ったまま、出力はそのまま続く
    got.lock().unwrap().clear();
    server_core.select_model(&m2.id).unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    let st = server_core.status();
    assert_eq!(st.state, State::Running, "{:?}", st.last_error);
    assert_eq!(
        st.engine.as_ref().map(|e| (e.sample_rate, e.has_f0)),
        Some((32000, true))
    );
    assert!(port.push(id, &input[..1280 * 2]));
    wait_blocks(&got, 2, 30);
    // 出力レートは接続時の 40 kHz のまま (モデルの 32 kHz から変換される): 80 ms = 3200 サンプル
    assert!(
        got.lock()
            .unwrap()
            .iter()
            .all(|b| b.samples.len() == 3200 && b.samples.iter().all(|v| v.is_finite()))
    );

    // 即時反映: ピッチ。作り直し: チャンク長
    let (_, ch) = server_core
        .patch_settings(&json!({"pitch_shift": 4.0}))
        .unwrap();
    assert_eq!(ch, vec![("pitch_shift".to_string(), Effect::Immediate)]);
    assert!(server_core.wait_settled(Duration::from_secs(10)));
    let build_before = server_core.status().engine.unwrap().build_ms;
    let (_, ch) = server_core
        .patch_settings(&json!({"chunk_sec": 0.04}))
        .unwrap();
    assert_eq!(ch, vec![("chunk_sec".to_string(), Effect::Rebuild)]);
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    let e = server_core.status().engine.unwrap();
    assert!(e.chunk_sec == 0.04 && e.build_ms != build_before);

    // 素通し
    server_core
        .patch_settings(&json!({"passthrough": true}))
        .unwrap();
    server_core.wait_settled(Duration::from_secs(10));
    got.lock().unwrap().clear();
    assert!(port.push(id, &input[..640 * 3]));
    wait_blocks(&got, 3, 10);
    server_core
        .patch_settings(&json!({"passthrough": false}))
        .unwrap();

    // ノイズゲート: 無音の入力は、しばらくすると変換されなくなり、無音が出る。無効に戻すと、また変換される
    server_core
        .patch_settings(&json!({"noise_gate": true, "noise_gate_db": -50.0}))
        .unwrap();
    server_core.wait_settled(Duration::from_secs(10));
    got.lock().unwrap().clear();
    let silence = vec![0.0f32; 640 * 10];
    assert!(port.push(id, &silence));
    wait_blocks(&got, 10, 30);
    let noise = server_core.status().noise;
    assert!(noise.gate_closed && noise.gated_blocks >= 1, "{noise:?}");
    assert!(noise.level_db <= -100.0);
    assert!(
        got.lock()
            .unwrap()
            .last()
            .unwrap()
            .samples
            .iter()
            .all(|v| *v == 0.0)
    );
    server_core
        .patch_settings(&json!({"noise_control": false}))
        .unwrap();
    server_core.wait_settled(Duration::from_secs(10));
    got.lock().unwrap().clear();
    assert!(port.push(id, &silence[..640 * 2]));
    wait_blocks(&got, 2, 30);
    assert!(!server_core.status().noise.gate_closed);
    server_core
        .patch_settings(&json!({"noise_control": true, "noise_gate": false}))
        .unwrap();

    // 停止すると変換されない。接続が切れた後の push は false
    server_core.stop().unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(10)));
    assert_eq!(server_core.status().state, State::Stopped);
    port.detach(id);
    assert!(!port.push(id, &input[..100]));
    assert!(server_core.status().ws.is_none());
    // 無いデバイスへの切り替えはエラー状態になり、止まる (プロセスは落ちない)
    server_core
        .set_route(Route {
            input: InputKind::Mic,
            output: OutputKind::Ws,
            input_device: Some("no-such-device-xyz".into()),
            output_device: None,
            monitor_device: None,
            ..Route::default()
        })
        .unwrap();
    server_core.start().unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    let st = server_core.status();
    assert_eq!(st.state, State::Error);
    assert!(st.last_error.unwrap().contains("audio route"));
}

/// モデルを消すと ID が空き、次に取り込んだモデルが同じ ID になりうる。消したモデルのエンジンを使い回さない。
#[test]
fn engine_of_a_deleted_model_is_not_reused_for_a_new_model_with_the_same_id() {
    let Some(a) = assets() else { return };
    let server_core = server_core("reused-id", &a);
    let import = |rate: &str, name: &str| {
        let pth = a.join(format!("models/rvc/test_voice_v2_{rate}_nof0.pth"));
        server_core.models().import_file(&pth, name).unwrap().id
    };
    let run = |id: &str| {
        server_core.select_model(id).unwrap();
        server_core.start().unwrap();
        assert!(server_core.wait_settled(Duration::from_secs(60)));
        let st = server_core.status();
        assert_eq!(st.state, State::Running, "{:?}", st.last_error);
        server_core.stop().unwrap();
        st.engine.unwrap().sample_rate
    };
    let old = import("40k", "声");
    let other = import("40k", "other");
    assert_eq!(run(&old), 40_000);
    server_core.select_model(&other).unwrap();
    server_core.delete_model(&old).unwrap();
    // 取り込み時刻は秒単位
    std::thread::sleep(Duration::from_millis(1100));
    let new = import("48k", "別の声");
    assert_eq!(new, old);
    assert_eq!(run(&new), 48_000);
}

/// 周波数変換はエンジン (コア API) の中: 48 kHz / 44.1 kHz のクライアントの出力は、同じレートを指定した別のエンジンに
/// 同じ入力を渡した結果とビット一致する。レートが違うクライアントに替わってもモデルは作り直さない。
#[test]
fn port_stream_resamples_inside_the_engine() {
    let Some(a) = assets() else { return };
    let server_core = server_core("rates", &a);
    let m = server_core
        .models()
        .import_file(&a.join("models/rvc/test_voice_v2_40k_nof0.pth"), "m")
        .unwrap();
    server_core.patch_settings(&json!({"threads": 2})).unwrap();
    server_core.select_model(&m.id).unwrap();
    server_core.start().unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    let build_ms = server_core.status().engine.unwrap().build_ms;
    let port = server_core.port();
    for (in_rate, out_rate) in [(48_000u32, 48_000u32), (44_100, 32_000)] {
        let (got, sink) = collector();
        let id = port.attach(in_rate, out_rate, sink).unwrap();
        let n = in_rate as usize * 8 / 100;
        let input = tone(n * 4, 0.02);
        for (i, block) in input.chunks(n).enumerate() {
            assert!(port.push(id, block));
            wait_blocks(&got, i + 1, 30);
        }
        let eng = server_core.status().engine.unwrap();
        assert_eq!(
            (eng.sample_rate, eng.in_sample_rate, eng.out_sample_rate),
            (40000, in_rate, out_rate)
        );
        assert!(
            eng.resample_delay_sec > 0.0
                && (eng.latency_sec - 0.06 - eng.resample_delay_sec).abs() < 1e-9
        );
        assert_eq!(
            eng.build_ms, build_ms,
            "the model must not be rebuilt for a rate change"
        );
        assert!(server_core.status().perf.resample_ms_last > 0.0);
        // 乱数列まで揃えるため、比較相手も「作成 → レート設定」の順にはせず、最初からそのレートで作る。
        // server-core 側のエンジンは作成後にレートを設定しているが、変換前なので乱数は進んでいない。ただし 2 巡目は
        // 1 巡目の変換で乱数が進んでいるので、ビット一致の照合は 1 巡目だけ行う。
        let out: Vec<f32> = got
            .lock()
            .unwrap()
            .iter()
            .flat_map(|b| b.samples.clone())
            .collect();
        assert_eq!(out.len(), out_rate as usize * 8 / 100 * 4);
        assert!(out.iter().all(|v| v.is_finite()) && out.iter().any(|v| v.abs() > 1e-4));
        if in_rate == 48_000 {
            let mut e = rvcn::Engine::new(&rvcn::Config {
                synth: server_core.models().model_path(&m.id).unwrap(),
                hubert: a.join("downloads/hf/hubert_base.pt"),
                rmvpe: None,
                threads: 2,
                in_sample_rate: Some(in_rate),
                out_sample_rate: Some(out_rate),
                ..rvcn::Config::default()
            })
            .unwrap();
            // 分け方によらないので、まとめて渡してよい
            let expect = e.process(&input).unwrap();
            assert!(
                out == expect,
                "48 kHz client: output differs from the engine given the same rates"
            );
        }
        port.detach(id);
    }
}

/// index: 動作中の登録・差し替え・削除がエンジンに反映され、index_ratio / protect は次のブロックから効く。
/// 出力は、同じ index と設定で作った別のエンジンに同じブロック列を渡した結果とビット一致する。
#[test]
fn index_is_applied_to_the_running_engine() {
    let Some(a) = assets() else { return };
    let index = a.join("index/test_10k.index");
    if !index.is_file() {
        return; // テスト用の index が無ければ飛ばす
    }
    let server_core = server_core("index", &a);
    let m = server_core
        .models()
        .import_file(&a.join("models/rvc/test_voice_v2_40k.pth"), "m")
        .unwrap();
    server_core.patch_settings(&json!({"threads": 2})).unwrap();
    server_core.select_model(&m.id).unwrap();
    server_core.start().unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    assert_eq!(server_core.status().engine.unwrap().index, None);
    let port = server_core.port();
    let (got, sink) = collector();
    let id = port.attach(16_000, 40_000, sink).unwrap();
    let input = tone(1280 * 4, 0.05);
    let run = |server_core: &ServerCore| {
        // 設定の反映を待ってから 4 ブロック流す。別に作ったエンジンと比べるので、乱数列まで揃うようにエンジンを作り直させる
        // (reset は履歴を消すだけで乱数は巻き戻さない)。文脈長を変えて戻すと作り直しになる
        for context in [0.41, 0.40] {
            server_core
                .patch_settings(&json!({"context_sec": context}))
                .unwrap();
            assert!(server_core.wait_settled(Duration::from_secs(60)));
        }
        got.lock().unwrap().clear();
        for (i, block) in input.chunks(1280).enumerate() {
            assert!(port.push(id, block));
            wait_blocks(&got, i + 1, 30);
        }
        let out: Vec<f32> = got
            .lock()
            .unwrap()
            .iter()
            .flat_map(|b| b.samples.clone())
            .collect();
        out
    };
    let reference = |index: Option<PathBuf>, ratio: f32, protect: f32| {
        let mut e = rvcn::Engine::new(&rvcn::Config {
            synth: server_core.models().model_path(&m.id).unwrap(),
            hubert: a.join("downloads/hf/hubert_base.pt"),
            rmvpe: Some(a.join("downloads/hf/astraf0.pt")),
            threads: 2,
            index,
            index_ratio: ratio,
            protect,
            ..rvcn::Config::default()
        })
        .unwrap();
        let mut out = Vec::new();
        for block in input.chunks(1280) {
            out.extend_from_slice(e.process(block).unwrap());
        }
        out
    };
    let plain = reference(None, 0.0, 0.5);
    assert!(run(&server_core) == plain);

    // index_ratio だけ上げても、index が無ければ何も変わらない
    let (_, ch) = server_core
        .patch_settings(&json!({"index_ratio": 0.75, "protect": 0.33}))
        .unwrap();
    assert_eq!(
        ch,
        vec![
            ("index_ratio".to_string(), Effect::Immediate),
            ("protect".to_string(), Effect::Immediate)
        ]
    );
    assert!(run(&server_core) == plain);

    // 動作中に index を登録 → エンジンが作り直され、index を持つ
    let build_before = server_core.status().engine.unwrap().build_ms;
    let meta = server_core.set_index_file(&m.id, &index).unwrap();
    assert_eq!(
        (
            meta.has_index,
            meta.index_vectors,
            meta.index_lists,
            meta.index_rev
        ),
        (true, 10_000, 256, 1)
    );
    assert!(meta.index_memory_bytes > 10_000 * 768 * 4);
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    let st = server_core.status();
    assert_eq!(st.state, State::Running, "{:?}", st.last_error);
    let eng = st.engine.unwrap();
    let ix = eng.index.clone().expect("the engine holds the index");
    assert_eq!(
        (ix.vectors, ix.lists, ix.memory_bytes, ix.queries_per_block),
        (10_000, 256, meta.index_memory_bytes, 6)
    );
    assert!(ix.load_ms > 0.0 && eng.build_ms != build_before);
    let stored = server_core.models().index_path(&m.id).unwrap().unwrap();
    let mixed = run(&server_core);
    assert!(mixed != plain);
    assert!(mixed == reference(Some(stored.clone()), 0.75, 0.33));
    assert!(server_core.status().perf.index_ms_last > 0.0);

    // 即時反映: エンジンは作り直さない
    let build = server_core.status().engine.unwrap().build_ms;
    let (_, ch) = server_core
        .patch_settings(&json!({"index_ratio": 0.3, "protect": 0.5}))
        .unwrap();
    assert_eq!(
        ch,
        vec![
            ("index_ratio".to_string(), Effect::Immediate),
            ("protect".to_string(), Effect::Immediate)
        ]
    );
    assert!(server_core.wait_settled(Duration::from_secs(10)));
    assert_eq!(server_core.status().engine.unwrap().build_ms, build);
    assert!(run(&server_core) == reference(Some(stored.clone()), 0.3, 0.5));
    // CPU では index_ratio 0 も即時 (index を持ったまま検索を省く)。出力は index なしとビット一致
    let build = server_core.status().engine.unwrap().build_ms;
    let (_, ch) = server_core
        .patch_settings(&json!({"index_ratio": 0.0}))
        .unwrap();
    assert_eq!(ch, vec![("index_ratio".to_string(), Effect::Immediate)]);
    assert!(server_core.wait_settled(Duration::from_secs(10)));
    assert_eq!(server_core.status().engine.unwrap().build_ms, build);
    assert!(server_core.status().engine.unwrap().index.is_some());
    assert!(run(&server_core) == plain);
    assert_eq!(server_core.status().perf.index_ms_last, 0.0);

    // index を消す → index なしのエンジンに作り直される
    server_core
        .patch_settings(&json!({"index_ratio": 1.0}))
        .unwrap();
    let meta = server_core.remove_index(&m.id).unwrap();
    assert_eq!((meta.has_index, meta.index_rev), (false, 2));
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    assert_eq!(server_core.status().engine.unwrap().index, None);
    assert!(run(&server_core) == plain);
    // 選択していないモデルの index を変えても、動作中のエンジンはそのまま
    let other = server_core
        .models()
        .import_file(&a.join("models/rvc/test_voice_v2_32k.pth"), "other")
        .unwrap();
    let build = server_core.status().engine.unwrap().build_ms;
    server_core.set_index_file(&other.id, &index).unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    assert_eq!(server_core.status().engine.unwrap().build_ms, build);
    // index を持つモデルを選んで始めると、最初から index つきで作られる (保存された設定で)
    server_core
        .patch_model(
            &other.id,
            &serde_json::from_value(json!({"settings": {"index_ratio": 0.5}})).unwrap(),
        )
        .unwrap();
    server_core.select_model(&other.id).unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    let eng = server_core.status().engine.unwrap();
    assert_eq!(
        (eng.sample_rate, eng.index.map(|i| i.vectors)),
        (32000, Some(10_000))
    );
}

#[test]
fn backlog_is_dropped() {
    let Some(a) = assets() else { return };
    let server_core = server_core("backlog", &a);
    let m = server_core
        .models()
        .import_file(&a.join("models/rvc/test_voice_v2_32k_nof0.pth"), "m")
        .unwrap();
    server_core
        .patch_settings(&json!({"threads": 2, "max_backlog_sec": 0.2}))
        .unwrap();
    server_core.select_model(&m.id).unwrap();
    server_core.start().unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    let port = server_core.port();
    let (got, sink) = collector();
    // 48 kHz 入力 / 48 kHz 出力 (どちらもリサンプルあり)
    let id = port.attach(48_000, 48_000, sink).unwrap();
    // (vi) 3 秒分を一度に積む → 滞留 200 ms を超えた分は捨てられ、最新の 1 ブロックだけが変換される
    assert!(port.push(id, &tone(48_000 * 3, 0.02)));
    wait_blocks(&got, 1, 30);
    std::thread::sleep(Duration::from_millis(500));
    let blocks = got.lock().unwrap().clone();
    assert_eq!(blocks.len(), 1, "only the newest block is converted");
    assert_eq!(blocks[0].input_end, 48_000 * 3);
    assert_eq!(blocks[0].dropped, 48_000 * 3 - 3840);
    assert_eq!(blocks[0].samples.len(), 3840);
    let st = server_core.status();
    assert!(
        (st.perf.input_dropped_ms - 2920.0).abs() < 1.0,
        "{}",
        st.perf.input_dropped_ms
    );
    assert_eq!(st.ws.as_ref().map(|w| w.blocks_sent), Some(1));
    // その後は普通に流れる
    assert!(port.push(id, &tone(3840 * 2, 0.02)));
    wait_blocks(&got, 3, 30);
    assert_eq!(got.lock().unwrap()[2].dropped, 48_000 * 3 - 3840);
}

/// モニタ出力: 主の出力 (ここではストリームポート) とは別のデバイスにも変換後の音声を流す。
/// 音の出ない ALSA の `null` デバイスを使う (Linux のみ)。モニタが開けなくても変換は止まらない。
#[cfg(target_os = "linux")]
#[test]
fn monitor_output_is_independent_of_the_main_output() {
    let Some(a) = assets() else { return };
    let server_core = server_core("monitor", &a);
    let m = server_core
        .models()
        .import_file(&a.join("models/rvc/test_voice_v2_40k_nof0.pth"), "m")
        .unwrap();
    server_core.patch_settings(&json!({"threads": 2})).unwrap();
    server_core.select_model(&m.id).unwrap();
    let route = |monitor: Option<&str>| Route {
        input: InputKind::Ws,
        output: OutputKind::Ws,
        input_device: None,
        output_device: None,
        monitor_device: monitor.map(str::to_string),
        ..Route::default()
    };
    // 主の出力と同じデバイスは指定できない
    let e = server_core
        .set_route(Route {
            output: OutputKind::Speaker,
            output_device: Some("null".into()),
            ..route(Some("null"))
        })
        .unwrap_err();
    assert_eq!(e.code, "invalid_argument");
    server_core.set_route(route(Some("null"))).unwrap();
    // 停止中はモニタを開かない
    assert!(server_core.wait_settled(Duration::from_secs(10)));
    assert_eq!(server_core.status().monitor_device, None);
    server_core.start().unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(60)));
    let st = server_core.status();
    assert!(
        st.monitor_device.as_deref().unwrap().starts_with("null"),
        "{st:?}"
    );
    assert_eq!(st.monitor_warning, None);
    let build_ms = st.engine.unwrap().build_ms;
    // 変換を流す: 主の出力 (ポート) にブロックが届き、モニタ側は数え間違いなく動く
    let port = server_core.port();
    let (got, sink) = collector();
    let id = port.attach(48_000, 48_000, sink).unwrap();
    let block = tone(3840, 0.02);
    let mut sent = 0;
    let mut feed = |n: usize| {
        for _ in 0..n {
            assert!(port.push(id, &block));
            sent += 1;
            wait_blocks(&got, sent, 30);
            std::thread::sleep(Duration::from_millis(40));
        }
    };
    feed(6);
    assert_eq!(server_core.status().state, State::Running);
    // モニタのゲインは即時反映 (エンジンは作り直さない)
    let r = server_core
        .patch_settings(&json!({"monitor_gain_db": -12.0}))
        .unwrap();
    assert_eq!(
        r.1,
        vec![("monitor_gain_db".to_string(), Effect::Immediate)]
    );
    // 動作中に、開けないデバイスへ切り替える: 警告が出て、変換と主の出力は続く
    server_core
        .set_route(route(Some("no-such-device-for-test")))
        .unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(10)));
    let st = server_core.status();
    assert_eq!(
        (st.state, st.monitor_device.clone()),
        (State::Running, None),
        "{st:?}"
    );
    assert!(
        st.monitor_warning
            .as_deref()
            .unwrap()
            .starts_with("monitor: "),
        "{st:?}"
    );
    feed(3);
    // モニタなしに戻すと警告も消える。もう一度 null にすると開き直す。主の経路とエンジンはそのまま
    server_core.set_route(route(None)).unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(10)));
    assert_eq!(server_core.status().monitor_warning, None);
    server_core.set_route(route(Some("null"))).unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(10)));
    feed(3);
    let st = server_core.status();
    assert!(
        st.monitor_device.is_some() && st.state == State::Running,
        "{st:?}"
    );
    assert_eq!(
        st.engine.unwrap().build_ms,
        build_ms,
        "the engine must not be rebuilt"
    );
    assert_eq!(got.lock().unwrap().len(), 12);
    server_core.stop().unwrap();
    assert!(server_core.wait_settled(Duration::from_secs(10)));
    assert_eq!(server_core.status().monitor_device, None);
    // 経路は保存される (再起動後に復元)
    assert_eq!(server_core.route().monitor_device.as_deref(), Some("null"));
}
