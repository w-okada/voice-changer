//! GPU 用ライブラリ (NVIDIA の wheel) の取得と取り出し。取得元は、テストの中で 127.0.0.1 に立てる小さな HTTP サーバで、
//! wheel の代わりに、テストの中で作った小さな zip を使う (実際の配布元にはアクセスしない)。
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod origin;
use origin::{Origin, dummy, serve, sha};
use server_core::{
    GpuRuntimeState, ResetTarget, ServerCore, ServerCoreOptions, SharedOptions,
    gpu_runtime::Package,
};
use std::{
    collections::BTreeSet,
    io::Write,
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};

/// 名前と中身の組から zip (wheel の代わり) を作る。
fn wheel(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, body) in files {
        zip.start_file(*name, options).unwrap();
        zip.write_all(body).unwrap();
    }
    zip.finish().unwrap().into_inner()
}

fn package(addr: SocketAddr, id: &str, body: &[u8], lib: &str) -> Package {
    Package {
        id: id.to_string(),
        name: format!("Fake {id}"),
        version: "1.2.3".into(),
        wheel: format!("{id}.whl"),
        bytes: body.len() as u64,
        sha256: sha(body),
        url: format!("http://{addr}/{id}.whl"),
        page: format!("http://{addr}/{id}"),
        license: "Test".into(),
        license_url: format!("http://{addr}/{id}/license"),
        files: vec![
            (format!("pkg/lib/{lib}"), lib.to_string()),
            (
                "pkg.dist-info/LICENSE.txt".into(),
                format!("LICENSE-{id}.txt"),
            ),
        ],
    }
}

fn open(data: &PathBuf, packages: Vec<Package>) -> ServerCore {
    ServerCore::new(ServerCoreOptions {
        data_dir: data.clone(),
        hubert: data.join("none/hubert_base.pt"),
        rmvpe: data.join("none/rmvpe.pt"),
        astraf0: Some(data.join("none/astraf0.pt")),
        causal_hubert: None,
        cache_dir: None,
        device_rate: 48_000,
        device_period_ms: 10,
        thread_priority: Default::default(),
        process_priority: Default::default(),
        shared: SharedOptions {
            auto_download: false,
            hubert_explicit: true,
            rmvpe_explicit: true,
            test_gpu_packages: Some(packages),
            test_allow_http: true,
            test_fast_retry: true,
            ..Default::default()
        },
        all_audio_devices: false,
    })
    .unwrap()
}

fn wait(core: &ServerCore, want: GpuRuntimeState) {
    let t0 = Instant::now();
    while core.gpu_runtime_status().unwrap().state != want {
        assert!(
            t0.elapsed() < Duration::from_secs(30),
            "did not become {want:?}: {:?}",
            core.gpu_runtime_status()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn gpu_runtime_is_downloaded_verified_and_unpacked_only_on_request() {
    let lib_a = dummy(1, 300_000);
    let lib_b = dummy(2, 200_000);
    let a = wheel(&[
        ("pkg/lib/libfake_a.so.1", &lib_a),
        ("pkg/include/unused.h", b"not unpacked"),
        ("pkg.dist-info/LICENSE.txt", b"license a"),
    ]);
    let b = wheel(&[
        ("pkg/lib/libfake_b.so.2", &lib_b),
        ("pkg.dist-info/LICENSE.txt", b"license b"),
    ]);
    let origin = Arc::new(Origin::default());
    *origin.files.lock().unwrap() =
        vec![("/a.whl".into(), a.clone()), ("/b.whl".into(), b.clone())];
    let addr = serve(origin.clone());
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("server_core-gpu-runtime-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let packages = vec![
        package(addr, "a", &a, "libfake_a.so.1"),
        package(addr, "b", &b, "libfake_b.so.2"),
    ];
    let total = (a.len() + b.len()) as u64;
    let dir = d.join("runtime/tensorrt");

    // 1. 自動では何も取得しない
    let core = open(&d, packages.clone());
    std::thread::sleep(Duration::from_millis(200));
    let s = core.gpu_runtime_status().unwrap();
    assert_eq!(
        (s.state, s.total, s.installed_bytes),
        (GpuRuntimeState::Missing, total, 0)
    );
    assert!(origin.requests.lock().unwrap().is_empty());
    assert!(core.status().gpu_runtime.is_some());

    // 2. 取得の途中で中止: 状態は未取得に戻り、途中のファイルは残る
    origin.slow_ms.store(5, Ordering::Release);
    core.gpu_runtime_download().unwrap();
    let t0 = Instant::now();
    while core.gpu_runtime_status().unwrap().bytes == 0 {
        assert!(t0.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        core.gpu_runtime_status().unwrap().state,
        GpuRuntimeState::Downloading
    );
    core.gpu_runtime_cancel();
    wait(&core, GpuRuntimeState::Missing);
    let part = d.join("tmp/gpu-runtime/a.whl.part");
    let kept = std::fs::metadata(&part).unwrap().len();
    assert!(kept > 0 && kept < a.len() as u64, "{kept}");
    assert!(!dir.join("installed").exists());

    // 3. もう一度: 続きから (Range) 取得し、途中で切れても再開する。取り出したライブラリは wheel の中身と同じ。
    //    テスト用の中身は本物のライブラリではないので、最後の「プロセスへの読み込み」は失敗として報告される
    origin.slow_ms.store(0, Ordering::Release);
    origin.cut_after.store(50_000, Ordering::Release);
    origin.cuts_left.store(2, Ordering::Release);
    origin.requests.lock().unwrap().clear();
    core.gpu_runtime_download().unwrap();
    wait(&core, GpuRuntimeState::Error);
    let s = core.gpu_runtime_status().unwrap();
    assert!(
        s.error.as_deref().unwrap().contains("cannot be loaded"),
        "{s:?}"
    );
    let requests = origin.requests.lock().unwrap().clone();
    assert!(
        requests[0].starts_with(&format!("/a.whl range=Some({kept})")),
        "{requests:?}"
    );
    assert!(
        requests.iter().filter(|r| r.contains("range=Some")).count() >= 3,
        "{requests:?}"
    );
    assert_eq!(std::fs::read(dir.join("libfake_a.so.1")).unwrap(), lib_a);
    assert_eq!(std::fs::read(dir.join("libfake_b.so.2")).unwrap(), lib_b);
    assert_eq!(
        std::fs::read(dir.join("LICENSE-a.txt")).unwrap(),
        b"license a"
    );
    assert_eq!(
        std::fs::read_to_string(dir.join("installed"))
            .unwrap()
            .trim(),
        "Fake a 1.2.3, Fake b 1.2.3"
    );
    assert!(!dir.join("unused.h").exists());
    // wheel は取り出したあとに消す
    assert!(!d.join("tmp/gpu-runtime").exists());
    // 失敗の表示を消すと「取得済み」(ファイルは置いてある) になり、もう一度の取得は conflict
    core.gpu_runtime_cancel();
    let s = core.gpu_runtime_status().unwrap();
    assert_eq!(s.state, GpuRuntimeState::Installed);
    assert_eq!(s.installed_bytes, (lib_a.len() + lib_b.len() + 18) as u64);
    assert_eq!(s.version.as_deref(), Some("Fake a 1.2.3, Fake b 1.2.3"));
    assert_eq!(core.gpu_runtime_download().unwrap_err().code, "conflict");

    // 4. 使用量と初期化の区分
    let usage = core.storage();
    let t = usage
        .targets
        .iter()
        .find(|t| t.target == ResetTarget::GpuRuntime)
        .unwrap();
    assert_eq!((t.items, t.files), (2, 5), "{t:?}");
    let report = core
        .reset(&BTreeSet::from([ResetTarget::GpuRuntime]))
        .unwrap();
    assert!(report.failed.is_empty(), "{report:?}");
    assert!(!dir.join("libfake_a.so.1").exists() && !dir.join("installed").exists());
    assert_eq!(
        core.gpu_runtime_status().unwrap().state,
        GpuRuntimeState::Missing
    );
    drop(core);

    // 5. SHA-256 が合わない wheel は捨てて、何も取り出さない
    let mut bad = packages.clone();
    bad[1].sha256 = sha(b"something else");
    let core = open(&d, bad);
    core.gpu_runtime_download().unwrap();
    wait(&core, GpuRuntimeState::Error);
    let s = core.gpu_runtime_status().unwrap();
    assert!(s.error.as_deref().unwrap().contains("SHA-256"), "{s:?}");
    assert!(!dir.join("installed").exists() && !dir.join("libfake_b.so.2").exists());
    assert!(!d.join("tmp/gpu-runtime/b.whl").exists());
    origin.stop.store(true, Ordering::Release);
    let _ = std::fs::remove_dir_all(&d);
}
