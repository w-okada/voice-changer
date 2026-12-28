//! エンジンを実際に動かすテスト。モデルは環境変数 RVCN_TEST_ASSETS が指すフォルダから読む (その下に
//! `models/rvc/test_voice_v2_*.pth`、`downloads/hf/hubert_base.pt`、`downloads/hf/rmvpe.pt` を置く。
//! `index/test_10k.index` は任意)。無ければスキップする (CI など、モデルが無い環境のため)。
//! 軽量化モード 2 を実際に動かすテストは、環境変数 RVCN_TEST_CAUSAL_HUBERT (因果的 HuBERT のファイル) があるときだけ実行する。
use rvcn::{Backend, Config, Engine, Error, LiteMode, NoiseConfig};
use std::path::PathBuf;

fn assets() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("RVCN_TEST_ASSETS")?);
    dir.join("downloads/hf/hubert_base.pt")
        .is_file()
        .then_some(dir)
}

fn config(assets: &PathBuf, model: &str) -> Config {
    Config {
        synth: assets.join(format!("models/rvc/{model}.pth")),
        hubert: assets.join("downloads/hf/hubert_base.pt"),
        rmvpe: Some(assets.join("downloads/hf/rmvpe.pt")),
        threads: 2,
        seed: Some(7),
        ..Config::default()
    }
}

fn tone(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.2 * (i as f32 * 0.05).sin() * (1.0 + (i as f32 * 0.0007).sin()))
        .collect()
}

#[test]
fn backends_and_probe() {
    assert_eq!(rvcn::abi_version(), 7);
    let list = rvcn::backends();
    assert_eq!(list.len(), 5);
    assert!(list[0].available && list[0].backend == Backend::Cpu);
    for b in &list {
        assert!(b.available || !b.reason.is_empty(), "{b:?}");
    }
    let Some(a) = assets() else { return };
    let info = rvcn::probe_model(&a.join("models/rvc/test_voice_v2_48k_nof0.pth")).unwrap();
    assert_eq!(
        (info.sample_rate, info.has_f0, info.n_speakers),
        (48000, false, 109)
    );
    assert!(matches!(
        rvcn::probe_model(&a.join("downloads/hf/rmvpe.pt")),
        Err(Error::Load(_))
    ));
    assert!(matches!(
        rvcn::probe_model(&a.join("no-such-file.pth")),
        Err(Error::Load(_))
    ));
}

#[test]
fn stream_is_deterministic_and_resets() {
    let Some(a) = assets() else { return };
    let cfg = config(&a, "test_voice_v2_32k_nof0");
    let mut e = Engine::new(&cfg).unwrap();
    let info = e.info().clone();
    assert_eq!(
        (
            info.model_sample_rate,
            info.in_sample_rate,
            info.out_sample_rate,
            info.has_f0
        ),
        (32000, 16000, 32000, false)
    );
    assert_eq!(
        (info.chunk_in_samples, info.chunk_out_samples),
        (1280, 2560)
    );
    assert_eq!(
        (
            info.chunk_sec,
            info.context_sec,
            info.crossfade_sec,
            info.sola_sec
        ),
        (0.08, 0.4, 0.05, 0.01)
    );
    assert!(
        (info.latency_sec - 0.06).abs() < 1e-12
            && info.resample_delay_in_sec == 0.0
            && info.resample_delay_out_sec == 0.0
    );
    let input = tone(info.chunk_in_samples * 4);
    let mut first = Vec::new();
    for chunk in input.chunks(info.chunk_in_samples) {
        assert_eq!(e.output_bound(chunk.len()), info.chunk_out_samples);
        let out = e.process(chunk).unwrap();
        assert_eq!(out.len(), info.chunk_out_samples);
        first.extend_from_slice(out);
    }
    assert!(first.iter().all(|v| v.is_finite()) && first.iter().any(|v| v.abs() > 1e-4));
    assert_eq!(e.times().calls, 4);
    let p = e.position();
    assert_eq!(
        (
            p.input_samples,
            p.output_samples,
            p.chunks,
            p.input_end,
            p.buffered_input,
            p.pending_output
        ),
        (5120, 10240, 4, 5120, 0, 0)
    );
    // 同じ種の別エンジンは同じ出力
    let mut e2 = Engine::new(&cfg).unwrap();
    let mut second = Vec::new();
    let mut buf = vec![0.0; info.chunk_out_samples];
    for chunk in input.chunks(info.chunk_in_samples) {
        assert_eq!(e2.process_into(chunk, &mut buf).unwrap(), buf.len());
        second.extend_from_slice(&buf);
    }
    assert_eq!(first, second);
    // 範囲外
    assert!(matches!(e.set_pitch_shift(100.0), Err(Error::Argument(_))));
    assert!(matches!(e.set_speaker_id(100_000), Err(Error::Argument(_))));
    e.set_speaker_id(3).unwrap();
    // 途中までの入力は保持され、reset で消える
    assert!(e.process(&input[..10]).unwrap().is_empty());
    assert_eq!(e.position().buffered_input, 10);
    e.reset().unwrap();
    assert_eq!(e.position(), rvcn::Position::default());
    // 別スレッドへ移して使える (Send)
    std::thread::spawn(move || {
        let chunk = tone(e.info().chunk_in_samples);
        e.process(&chunk).unwrap();
    })
    .join()
    .unwrap();
}

/// 任意長の入力: 分け方を変えても出力は同じ。出力バッファが小さければ持ち越される。flush で残りが出る。
#[test]
fn any_input_length_gives_the_same_output() {
    let Some(a) = assets() else { return };
    let cfg = config(&a, "test_voice_v2_32k_nof0");
    let n = 1280usize;
    let input = tone(n * 5 + 700);
    let whole = {
        let mut e = Engine::new(&cfg).unwrap();
        let out = e.process(&input).unwrap().to_vec();
        assert_eq!(out.len(), 5 * 2560);
        let p = e.position();
        assert_eq!(
            (p.chunks, p.input_end, p.buffered_input, p.pending_output),
            (5, 6400, 700, 0)
        );
        out
    };
    for step in [1usize, 7, 331, 1279, 1280, 1281, 4000] {
        let mut e = Engine::new(&cfg).unwrap();
        let mut out = Vec::new();
        for piece in input.chunks(step) {
            out.extend_from_slice(e.process(piece).unwrap());
        }
        assert!(out == whole, "step {step}");
    }
    // 小さい出力バッファ: 入りきらない分は次の呼び出しへ。入力なしの呼び出しで取り出せる。
    let mut e = Engine::new(&cfg).unwrap();
    let mut out = Vec::new();
    let mut buf = [0f32; 1000];
    for piece in input.chunks(2000) {
        let k = e.process_into(piece, &mut buf).unwrap();
        out.extend_from_slice(&buf[..k]);
    }
    let pending = e.position().pending_output as usize;
    assert!(pending > 0 && e.output_bound(0) == pending);
    // 途中まで渡した時点の input_end は、最後に渡したサンプルを生んだチャンクのもの
    let p = e.position();
    assert_eq!(p.input_end, (p.output_samples.div_ceil(2560)) * 1280);
    loop {
        let k = e.process_into(&[], &mut buf).unwrap();
        if k == 0 {
            break;
        }
        out.extend_from_slice(&buf[..k]);
    }
    assert!(out == whole);
    // flush: 端数のチャンクと、遅延で残っていた分が出る。2 回目は何も出ない。
    let tail = e.flush().unwrap().to_vec();
    let p = e.position();
    assert_eq!(p.buffered_input, 0);
    // 入力 7100 サンプル = 14200 出力サンプル + 遅延 0.06 秒 (1920) 以上が出ている
    assert!(
        p.output_samples as usize >= 14200 + 1920 && tail.len() % 2560 == 0 && !tail.is_empty()
    );
    assert!(e.flush().unwrap().is_empty());
}

/// 周波数変換: 入出力のレートを指定すると、その比でサンプル数が決まり、遅延が info に出る。分け方によらない。
#[test]
fn sample_rate_conversion() {
    let Some(a) = assets() else { return };
    let mut cfg = config(&a, "test_voice_v2_32k_nof0");
    cfg.in_sample_rate = Some(48000);
    cfg.out_sample_rate = Some(48000);
    let mut e = Engine::new(&cfg).unwrap();
    let info = e.info().clone();
    assert_eq!(
        (
            info.in_sample_rate,
            info.out_sample_rate,
            info.model_sample_rate
        ),
        (48000, 48000, 32000)
    );
    assert_eq!(
        (info.chunk_in_samples, info.chunk_out_samples),
        (3840, 3840)
    );
    assert!(info.resample_delay_in_sec > 0.0 && info.resample_delay_out_sec > 0.0);
    assert!(
        (info.latency_sec - (0.06 + info.resample_delay_in_sec + info.resample_delay_out_sec))
            .abs()
            < 1e-12
    );
    let input: Vec<f32> = (0..3840 * 4)
        .map(|i| 0.2 * (i as f32 * 0.017).sin())
        .collect();
    let mut by_chunk = Vec::new();
    for chunk in input.chunks(3840) {
        let out = e.process(chunk).unwrap();
        assert_eq!(out.len(), 3840);
        by_chunk.extend_from_slice(out);
    }
    assert!(e.resample_ms() > 0.0 && e.resample_ms() < e.times().total_ms);
    // 4 チャンク目 (16 kHz 側で 5120 サンプル) が完成するのは、48 kHz の入力が 3 × 5119 + 1 個届いた時点
    assert_eq!(e.position().input_end, 3 * 5119 + 1);
    let mut e2 = Engine::new(&cfg).unwrap();
    let mut by_441 = Vec::new();
    for piece in input.chunks(441) {
        by_441.extend_from_slice(e2.process(piece).unwrap());
    }
    assert!(by_chunk == by_441);
    // レートの変更 (モデルは作り直さない): 44.1 kHz 入力、出力はモデルのレート
    e.set_sample_rates(Some(44100), None).unwrap();
    let info = e.info().clone();
    assert_eq!(
        (
            info.in_sample_rate,
            info.out_sample_rate,
            info.chunk_in_samples,
            info.chunk_out_samples
        ),
        (44100, 32000, 3528, 2560)
    );
    assert_eq!(e.position(), rvcn::Position::default());
    assert_eq!(e.process(&input[..3528]).unwrap().len(), 2560);
    assert!(matches!(
        e.set_sample_rates(Some(100), None),
        Err(Error::Argument(_))
    ));
    cfg.in_sample_rate = Some(500_000);
    assert!(matches!(Engine::new(&cfg), Err(Error::Argument(_))));
}

#[test]
fn errors() {
    let Some(a) = assets() else { return };
    let mut cfg = config(&a, "test_voice_v2_40k");
    cfg.rmvpe = None;
    assert!(matches!(Engine::new(&cfg), Err(Error::Load(m)) if m.contains("RMVPE")));
    let mut cfg = config(&a, "test_voice_v2_40k");
    cfg.chunk_sec = 0.085;
    assert!(matches!(Engine::new(&cfg), Err(Error::Argument(_))));
    let mut cfg = config(&a, "test_voice_v2_40k");
    cfg.backend = if cfg!(target_os = "macos") {
        Backend::DirectMl
    } else {
        Backend::Metal
    };
    assert!(matches!(Engine::new(&cfg), Err(Error::Unsupported(_))));
}

/// index: 混合率 0 は index なしとビット一致、混合率を上げると出力が変わり、動作中の切り替えは次のチャンクから効く。
#[test]
fn index_search() {
    let Some(a) = assets() else { return };
    let index = a.join("index/test_10k.index");
    if !index.is_file() {
        return; // 任意のファイル (faiss IVF Flat、768 次元)。無ければスキップ
    }
    let probe = rvcn::probe_index(&index).unwrap();
    assert_eq!((probe.vectors, probe.lists, probe.nprobe), (10_000, 256, 1));
    assert!(
        matches!(rvcn::probe_index(&a.join("downloads/hf/rmvpe.pt")), Err(Error::Load(m)) if m.contains("index"))
    );
    let run = |cfg: &Config, switch: Option<(usize, f32, f32)>| {
        let mut e = Engine::new(cfg).unwrap();
        let n = e.info().chunk_in_samples;
        let input = tone(n * 6);
        let mut out = Vec::new();
        let mut searched = Vec::new();
        for (i, chunk) in input.chunks(n).enumerate() {
            if let Some((at, ratio, protect)) = switch {
                if i == at {
                    e.set_index(ratio, protect).unwrap();
                }
            }
            out.extend_from_slice(e.process(chunk).unwrap());
            searched.push(e.index_ms() > 0.0);
        }
        (out, searched, e.info().clone())
    };
    let plain = config(&a, "test_voice_v2_40k");
    let (base, searched, info) = run(&plain, None);
    assert!(!info.index_loaded && searched.iter().all(|s| !s));
    let mut cfg = plain.clone();
    cfg.index = Some(index);
    let (zero, searched, info) = run(&cfg, None);
    assert!(
        info.index_loaded
            && info.index_vectors == 10_000
            && info.index_lists == 256
            && info.index_queries == 6
    );
    assert_eq!(info.index_bytes, probe.memory_bytes);
    assert!(searched.iter().all(|s| !s));
    assert_eq!(base, zero);
    cfg.index_ratio = 0.75;
    cfg.protect = 0.33;
    let (mixed, searched, _) = run(&cfg, None);
    assert!(searched.iter().all(|s| *s));
    assert!(mixed.iter().all(|v| v.is_finite()) && mixed != base);
    // 3 チャンク目から有効にする: それまでは index なしと同じ
    cfg.index_ratio = 0.0;
    let (late, searched, info) = run(&cfg, Some((3, 0.75, 0.33)));
    assert_eq!(searched, [false, false, false, true, true, true]);
    let n = info.chunk_out_samples;
    assert_eq!(late[..3 * n], base[..3 * n]);
    assert_ne!(late[3 * n..], base[3 * n..]);
    // 範囲外
    let mut e = Engine::new(&cfg).unwrap();
    assert!(matches!(e.set_index(1.5, 0.5), Err(Error::Argument(_))));
    assert!(matches!(e.set_index(0.5, 0.6), Err(Error::Argument(_))));
    cfg.index = Some(a.join("downloads/hf/rmvpe.pt"));
    assert!(matches!(Engine::new(&cfg), Err(Error::Load(_))));
}

/// 軽量化モード 1: 遅延と出力の長さはオリジナルと同じで、クロスフェードだけが 10 ms になる。
/// `crossfade_sec` が 0.01 のときはオリジナルとビット一致する。
#[test]
fn lite_mode_1_keeps_the_delay() {
    let Some(a) = assets() else { return };
    let mut cfg = config(&a, "test_voice_v2_32k_nof0");
    let input = tone(1280 * 5);
    let mut original = Engine::new(&cfg).unwrap();
    assert_eq!(original.info().lite_mode, LiteMode::Original);
    assert_eq!(original.info().join_crossfade_sec, 0.05);
    let reference = original.process(&input).unwrap().to_vec();
    cfg.lite_mode = LiteMode::Lite1;
    let mut e = Engine::new(&cfg).unwrap();
    let info = e.info().clone();
    assert_eq!(info.lite_mode, LiteMode::Lite1);
    assert_eq!((info.crossfade_sec, info.join_crossfade_sec), (0.05, 0.01));
    assert_eq!(info.latency_sec, original.info().latency_sec);
    assert_eq!(info.window_samples, original.info().window_samples);
    let out = e.process(&input).unwrap().to_vec();
    assert_eq!(out.len(), reference.len());
    assert!(out.iter().all(|v| v.is_finite()));
    assert_ne!(out, reference);
    // クロスフェード 10 ms: 余白が無いのでオリジナルと同じ計算
    cfg.crossfade_sec = 0.01;
    let lite = Engine::new(&cfg).unwrap().process(&input).unwrap().to_vec();
    cfg.lite_mode = LiteMode::Original;
    let plain = Engine::new(&cfg).unwrap().process(&input).unwrap().to_vec();
    assert_eq!(lite, plain);
}

fn rms_db(x: &[f32]) -> f64 {
    let p = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len().max(1) as f64;
    10.0 * p.max(1e-14).log10()
}

/// ノイズ対策: 無効なら変換結果は変わらない。ゲートは小さい入力のチャンクを変換せず、音量調整は出力を入力の音量に寄せ、
/// フィルタは音量の測定より前に効く。
#[test]
fn noise_control() {
    let Some(a) = assets() else { return };
    let cfg = config(&a, "test_voice_v2_32k_nof0");
    // 小さい音 0.8 秒 → 大きい音 0.8 秒 → 小さい音 0.8 秒 (1 チャンク = 1280 サンプル)
    let n = 1280 * 10;
    let input: Vec<f32> = tone(3 * n)
        .iter()
        .enumerate()
        .map(|(i, v)| {
            if (n..2 * n).contains(&i) {
                *v
            } else {
                v * 0.0005
            }
        })
        .collect();
    let run = |noise: Option<NoiseConfig>| {
        let mut e = Engine::new(&cfg).unwrap();
        if let Some(noise) = noise {
            e.set_noise(&noise).unwrap();
        }
        let out = e.process(&input).unwrap().to_vec();
        (out, e.noise_state(), e.info().clone())
    };
    let (base, st, info) = run(None);
    assert_eq!((st.gate_closed, st.gated_chunks), (false, 0));
    assert!(st.level_db < -60.0, "{st:?}");
    let (off, _, _) = run(Some(NoiseConfig::default()));
    assert_eq!(off, base);
    let per = info.chunk_out_samples;
    let loud = (n / 1280 + 2) * per..(2 * n / 1280) * per;

    // ゲート: 前後の小さい音は変換しない (設定した直後と、大きい音の後は、しばらく開いている)
    let gate = NoiseConfig {
        gate_db: Some(-50.0),
        ..NoiseConfig::default()
    };
    let (gated, st, _) = run(Some(gate));
    assert_eq!(gated.len(), base.len());
    assert!(
        st.gate_closed && (8..20).contains(&st.gated_chunks),
        "{st:?}"
    );
    assert!(gated[5 * per..9 * per].iter().all(|v| *v == 0.0));
    assert!(gated[gated.len() - 3 * per..].iter().all(|v| *v == 0.0));
    assert!(rms_db(&gated[loud.clone()]) > rms_db(&base[loud.clone()]) - 3.0);

    // 音量調整: 0 で入力の音量どおり、1 で変化なし
    let level = |rate| NoiseConfig {
        level_match_rate: Some(rate),
        ..NoiseConfig::default()
    };
    let (same, _, _) = run(Some(level(1.0)));
    assert_eq!(same, base);
    let (matched, st, _) = run(Some(level(0.0)));
    assert!(matched.iter().all(|v| v.is_finite()) && matched != base);
    let want = rms_db(&input[n + 2 * 1280..2 * n - 1280]);
    let got = rms_db(&matched[loud.clone()]);
    assert!(
        (got - want).abs() < 3.0,
        "input {want:.1} dB, output {got:.1} dB"
    );
    // 小さい入力は、小さいまま出る
    let quiet = rms_db(&matched[matched.len() - 4 * per..]);
    assert!(quiet < want - 40.0, "{quiet:.1} dB, {st:?}");

    // フィルタ: 30 Hz の音は、ハイパスを通すとゲートのしきい値に届かない
    let hum: Vec<f32> = (0..2 * n)
        .map(|i| 0.1 * (i as f32 * std::f32::consts::TAU * 30.0 / 16000.0).sin())
        .collect();
    let mut e = Engine::new(&cfg).unwrap();
    e.set_noise(&gate).unwrap();
    e.process(&hum).unwrap();
    let st = e.noise_state();
    assert!(!st.gate_closed && st.level_db > -30.0, "{st:?}");
    let mut e = Engine::new(&cfg).unwrap();
    e.set_noise(&NoiseConfig {
        highpass_hz: Some(200.0),
        ..gate
    })
    .unwrap();
    e.process(&hum).unwrap();
    let st = e.noise_state();
    assert!(st.gate_closed && st.level_db < -50.0, "{st:?}");

    // 範囲外
    for bad in [
        NoiseConfig {
            highpass_hz: Some(5.0),
            ..NoiseConfig::default()
        },
        NoiseConfig {
            lowpass_hz: Some(9000.0),
            ..NoiseConfig::default()
        },
        NoiseConfig {
            gate_db: Some(3.0),
            ..NoiseConfig::default()
        },
        level(1.5),
    ] {
        assert!(matches!(e.set_noise(&bad), Err(Error::Argument(_))));
    }
}

/// 軽量化モード 2: 因果的 HuBERT のファイルが無いと作れない。
#[test]
fn lite_mode_2_needs_the_causal_hubert() {
    let Some(a) = assets() else { return };
    let mut cfg = config(&a, "test_voice_v2_32k_nof0");
    cfg.lite_mode = LiteMode::Lite2;
    assert!(matches!(Engine::new(&cfg), Err(Error::Argument(_))));
    // ほかのモードでは要らない
    cfg.lite_mode = LiteMode::Lite1;
    assert!(!Engine::new(&cfg).unwrap().info().causal_hubert);
}

/// 軽量化モード 2 (RVCN_TEST_CAUSAL_HUBERT があるときだけ実行): 遅延・つなぎ・出力の長さは軽量化モード 1 と同じで、
/// 特徴だけが因果的 HuBERT のものになる (音は変わる)。
#[test]
fn lite_mode_2_uses_the_causal_hubert() {
    let Some(a) = assets() else { return };
    let Some(causal) = std::env::var_os("RVCN_TEST_CAUSAL_HUBERT").map(PathBuf::from) else {
        return;
    };
    let input = tone(1280 * 8);
    for model in ["test_voice_v2_32k_nof0", "test_voice_v2_40k"] {
        let mut cfg = config(&a, model);
        cfg.lite_mode = LiteMode::Lite1;
        let mut lite1 = Engine::new(&cfg).unwrap();
        assert!(!lite1.info().causal_hubert);
        let reference = lite1.process(&input).unwrap().to_vec();
        cfg.lite_mode = LiteMode::Lite2;
        cfg.causal_hubert = Some(causal.clone());
        let mut e = Engine::new(&cfg).unwrap();
        let info = e.info().clone();
        assert_eq!(info.lite_mode, LiteMode::Lite2);
        assert!(info.causal_hubert);
        assert_eq!((info.crossfade_sec, info.join_crossfade_sec), (0.05, 0.01));
        assert_eq!(info.latency_sec, lite1.info().latency_sec);
        // 1 回で渡しても、チャンクごとに渡しても同じ長さ・同じ音 (同じ seed)
        let out = e.process(&input).unwrap().to_vec();
        assert_eq!(out.len(), reference.len());
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|v| v.abs() > 1e-4));
        assert_ne!(out, reference);
        let mut chunked = Engine::new(&cfg).unwrap();
        let mut pieces = Vec::new();
        for block in input.chunks(1280) {
            pieces.extend_from_slice(chunked.process(block).unwrap());
        }
        assert_eq!(pieces, out);
        // reset の後も同じ長さを返す (状態を持つ因果的 HuBERT も最初からやり直す)
        e.reset().unwrap();
        let again = e.process(&input).unwrap();
        assert_eq!(again.len(), out.len());
        assert!(again.iter().all(|v| v.is_finite()));
    }
}

/// GPU バックエンド (環境変数 RVCN_TEST_BACKEND=metal / directml / tensorrt で指定したときだけ実行):
/// コア API の動作 (任意長入力、周波数変換、レート変更) が CPU と同じで、出力が CPU の出力に近いこと。
#[test]
fn gpu_backend_through_the_core_api() {
    let Some(a) = assets() else { return };
    let Some(backend) = std::env::var("RVCN_TEST_BACKEND")
        .ok()
        .and_then(|n| Backend::from_name(&n))
    else {
        return;
    };
    let status = rvcn::backend_status(backend);
    assert!(status.available, "{status:?}");
    let mut cfg = config(&a, "test_voice_v2_40k_nof0");
    cfg.sola_sec = 0.0; // SOLA があると、わずかな数値差でずらし量が変わり波形の比較にならない
    let input = tone(1280 * 6);
    let mut cpu = Engine::new(&cfg).unwrap();
    let reference = cpu.process(&input).unwrap().to_vec();
    cfg.backend = backend;
    cfg.cache_dir = std::env::var_os("RVCN_TEST_CACHE").map(PathBuf::from);
    let mut e = Engine::new(&cfg).unwrap();
    assert_eq!(e.info().backend, backend);
    let mut out = Vec::new();
    for piece in input.chunks(997) {
        out.extend_from_slice(e.process(piece).unwrap());
    }
    assert_eq!(out.len(), reference.len());
    let (mut sig, mut err) = (0f64, 0f64);
    for (r, v) in reference.iter().zip(&out) {
        sig += (*r as f64).powi(2);
        err += (*r as f64 - *v as f64).powi(2);
    }
    let snr = 10.0 * (sig / err.max(1e-30)).log10();
    println!(
        "{} vs cpu: SNR {snr:.1} dB, {}",
        backend.name(),
        e.info().description
    );
    assert!(snr > 20.0, "SNR {snr:.1} dB");
    assert_eq!(e.position().chunks, 6);
    // レートの変更と flush
    e.set_sample_rates(Some(48000), Some(48000)).unwrap();
    assert_eq!(
        (e.info().chunk_in_samples, e.info().chunk_out_samples),
        (3840, 3840)
    );
    let n = e.process(&tone(3840 * 2 + 100)).unwrap().len();
    assert_eq!(n, 3840 * 2);
    assert!(!e.flush().unwrap().is_empty());
    assert_eq!(e.position().buffered_input, 0);
}

/// AstraF0 (`Config::rmvpe` に astraf0.pt を渡す): ファイルの中身で見分けられて動く。
/// RVCN_TEST_BACKEND があれば、GPU バックエンドの出力が CPU の出力に近いことも見る。
#[test]
fn astraf0_on_every_backend() {
    let Some(a) = assets() else { return };
    let astraf0 = a.join("downloads/hf/astraf0.pt");
    if !astraf0.is_file() {
        return;
    }
    let mut cfg = config(&a, "test_voice_v2_40k");
    cfg.rmvpe = Some(astraf0);
    cfg.sola_sec = 0.0;
    let input = tone(1280 * 20); // 1.6 秒: AstraF0 の入力 (直近 1 秒 + 1 チャンク) が埋まるまで
    for f0_mode in [rvcn::F0Mode::Rolling, rvcn::F0Mode::Full] {
        cfg.f0_mode = f0_mode;
        cfg.backend = Backend::Cpu;
        let mut cpu = Engine::new(&cfg).unwrap();
        assert!(cpu.info().description.contains("astraf0"));
        let reference = cpu.process(&input).unwrap().to_vec();
        assert!(reference.iter().any(|v| v.abs() > 0.01));
        let mut same = Engine::new(&cfg).unwrap();
        assert!(same.process(&input).unwrap() == &reference[..]);
        let Some(backend) = std::env::var("RVCN_TEST_BACKEND")
            .ok()
            .and_then(|n| Backend::from_name(&n))
        else {
            continue;
        };
        cfg.backend = backend;
        cfg.cache_dir = std::env::var_os("RVCN_TEST_CACHE").map(PathBuf::from);
        let mut e = Engine::new(&cfg).unwrap();
        assert!(e.info().description.contains("astraf0"));
        let out = e.process(&input).unwrap().to_vec();
        let (mut sig, mut err) = (0f64, 0f64);
        for (r, v) in reference.iter().zip(&out) {
            sig += (*r as f64).powi(2);
            err += (*r as f64 - *v as f64).powi(2);
        }
        let snr = 10.0 * (sig / err.max(1e-30)).log10();
        println!(
            "{} vs cpu: SNR {snr:.1} dB, {}",
            backend.name(),
            e.info().description
        );
        assert!(snr > 20.0, "SNR {snr:.1} dB");
        // reset のあとも動く (雑音の並びは続きからなので、同じ出力にはならない)
        e.reset().unwrap();
        let again = e.process(&input).unwrap();
        assert_eq!(again.len(), out.len());
        assert!(again.iter().all(|v| v.is_finite()));
    }
}

/// GPU バックエンドの軽量化モード 2 (RVCN_TEST_BACKEND があるときだけ実行): 因果的 HuBERT は CPU バックエンドにしか
/// 無いので、軽量化モード 1 で動く。因果的 HuBERT のファイルは要らず、渡しても読まない。出力は軽量化モード 1 と同じ。
#[test]
fn gpu_backend_lite_mode_2() {
    let Some(a) = assets() else { return };
    let Some(backend) = std::env::var("RVCN_TEST_BACKEND")
        .ok()
        .and_then(|n| Backend::from_name(&n))
    else {
        return;
    };
    let input = tone(1280 * 6);
    for model in ["test_voice_v2_40k_nof0", "test_voice_v2_40k"] {
        let mut cfg = config(&a, model);
        cfg.backend = backend;
        cfg.cache_dir = std::env::var_os("RVCN_TEST_CACHE").map(PathBuf::from);
        cfg.lite_mode = LiteMode::Lite1;
        let lite1 = Engine::new(&cfg).unwrap().process(&input).unwrap().to_vec();
        cfg.lite_mode = LiteMode::Lite2;
        // 存在しないファイルを渡しても作れる (読まない)
        for causal in [None, Some(a.join("no_such_causal_hubert.pt"))] {
            cfg.causal_hubert = causal;
            let mut e = Engine::new(&cfg).unwrap();
            assert_eq!(e.info().lite_mode, LiteMode::Lite2);
            assert!(!e.info().causal_hubert);
            assert_eq!(e.info().join_crossfade_sec, 0.01);
            assert_eq!(e.process(&input).unwrap(), &lite1[..]);
        }
    }
}

/// TensorRT (RVCN_TEST_BACKEND=tensorrt のときだけ実行): 生きているストリームと長さが同じなら HuBERT / RMVPE を
/// 使いまわす。使いまわして作ったストリームの出力は、単独で作ったものとビット一致し、元のストリームを捨てても動き、
/// 2 つのストリームを別スレッドから同時に使っても出力は変わらない。
#[test]
fn tensorrt_reuses_hubert_and_rmvpe_between_streams() {
    let Some(a) = assets() else { return };
    if std::env::var("RVCN_TEST_BACKEND").ok().as_deref() != Some("tensorrt") {
        return;
    }
    let cache = std::env::var_os("RVCN_TEST_CACHE").map(PathBuf::from);
    let cfg = |model: &str| {
        let mut c = config(&a, model);
        c.backend = Backend::TensorRt;
        c.cache_dir = cache.clone();
        c.context_sec = 0.33; // 他のテスト (並行して走る) のストリームと段を共有しない長さ
        c
    };
    let input = tone(1280 * 8);
    let reused = |e: &Engine| {
        let d = &e.info().description;
        let at = d
            .find("reused=")
            .expect("description names the reused stages");
        d[at + 7..].split(' ').next().unwrap().to_string()
    };
    // 単独で作ったときの出力
    let alone = {
        let mut e = Engine::new(&cfg("test_voice_v2_32k")).unwrap();
        assert_eq!(reused(&e), "none");
        e.process(&input).unwrap().to_vec()
    };
    let mut first = Engine::new(&cfg("test_voice_v2_40k")).unwrap();
    assert_eq!(reused(&first), "none");
    let first_out = first.process(&input).unwrap().to_vec();
    // 同じ長さの別モデル: 両方を使いまわす
    let mut second = Engine::new(&cfg("test_voice_v2_32k")).unwrap();
    assert_eq!(reused(&second), "hubert+rmvpe");
    // F0 なしのモデルは HuBERT だけ、チャンク長が違えば (rolling では) RMVPE だけ
    assert_eq!(
        reused(&Engine::new(&cfg("test_voice_v2_40k_nof0")).unwrap()),
        "hubert"
    );
    let mut longer = cfg("test_voice_v2_40k");
    longer.chunk_sec = 0.16;
    assert_eq!(reused(&Engine::new(&longer).unwrap()), "rmvpe");
    // 2 つのストリームを同時に使う
    let (out2, again) = std::thread::scope(|s| {
        let h = s.spawn(|| {
            first.reset().unwrap();
            first.process(&input).unwrap().to_vec()
        });
        let out2 = second.process(&input).unwrap().to_vec();
        (out2, h.join().unwrap())
    });
    assert!(out2 == alone, "a stream built on reused stages differs");
    assert_eq!(again.len(), first_out.len());
    // 元のストリームを捨てても、残ったストリームは動く (段は最後の利用者がいなくなるまで残る)
    drop(first);
    second.reset().unwrap();
    assert_eq!(second.process(&input).unwrap().len(), alone.len());
    drop(second);
    // 誰も使っていなければ作り直す
    assert_eq!(
        reused(&Engine::new(&cfg("test_voice_v2_32k")).unwrap()),
        "none"
    );
}

/// TensorRT (RVCN_TEST_BACKEND=tensorrt のときだけ実行): プランのキャッシュはモデルファイルの中身で引く。
/// 同じパスのファイルを別のモデルに置き換えたら、更新時刻を元に戻してあっても古いプランは使わない。
/// 中身が同じなら、パスが違っても同じプランを使う。
#[test]
fn tensorrt_plan_cache_follows_the_file_content() {
    let Some(a) = assets() else { return };
    if std::env::var("RVCN_TEST_BACKEND").ok().as_deref() != Some("tensorrt") {
        return;
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("plan-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("cache")).unwrap();
    let original = |model: &str| a.join(format!("models/rvc/{model}.pth"));
    let slot = dir.join("voice.pth");
    let cfg = |synth: &PathBuf| {
        let mut c = config(&a, "test_voice_v2_40k_nof0");
        c.synth = synth.clone();
        c.backend = Backend::TensorRt;
        c.cache_dir = Some(dir.join("cache"));
        c.context_sec = 0.29; // 他のテストと段を共有しない長さ
        c
    };
    let input = tone(1280 * 6);
    // (モデルのレート, プランの状態, 出力)
    let run = |synth: &PathBuf| {
        let mut e = Engine::new(&cfg(synth)).unwrap();
        let info = e.info().clone();
        let plan = info.description.rsplit("plan=").next().unwrap().to_string();
        (
            info.model_sample_rate,
            plan,
            e.process(&input).unwrap().to_vec(),
        )
    };
    std::fs::copy(original("test_voice_v2_40k_nof0"), &slot).unwrap();
    let (rate, plan, first) = run(&slot);
    assert_eq!((rate, plan.as_str()), (40000, "built"));
    let (_, plan, again) = run(&slot);
    assert_eq!(plan, "cached");
    assert!(again == first);
    // 同じパスを別のモデルに置き換え、更新時刻を元に戻す
    let stamp = std::fs::metadata(&slot).unwrap().modified().unwrap();
    std::fs::copy(original("test_voice_v2_48k_nof0"), &slot).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&slot)
        .unwrap()
        .set_modified(stamp)
        .unwrap();
    let (rate, plan, replaced) = run(&slot);
    assert_eq!(
        (rate, plan.as_str()),
        (48000, "built"),
        "the plan of the replaced file was used"
    );
    // 元のファイルを別のパスから: 中身が同じなので、いま作ったプランを使い、出力も同じ
    let (rate, plan, direct) = run(&original("test_voice_v2_48k_nof0"));
    assert_eq!((rate, plan.as_str()), (48000, "cached"));
    assert!(direct == replaced);
    // 戻すと、最初のプランをまた使う
    std::fs::copy(original("test_voice_v2_40k_nof0"), &slot).unwrap();
    let (rate, plan, back) = run(&slot);
    assert_eq!((rate, plan.as_str()), (40000, "cached"));
    assert!(back == first);
    let _ = std::fs::remove_dir_all(&dir);
}
