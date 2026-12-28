//! 設定。2 つに分かれる:
//! - [`ModelSettings`]: モデルごと。モデルのスロット (meta.json) に保存され、モデルを選ぶと読み込まれる。
//! - [`GlobalSettings`]: 全体。データディレクトリ直下の settings.json に保存される。
//!
//! 利用者に見える時間はすべて秒 (`*_sec`、0.01 刻み)。浮動小数の丸めで形状がずれないよう、内部では 10 ms 単位の整数
//! (センチ秒) で持ち、JSON との境界でだけ秒の小数にする。
//! 小数の項目は f64 で持つ (f32 だと 0.33 が JSON で 0.33000001311302185 と出てしまう)。
//! 項目ごとに、即時に反映できるか、エンジンの作り直しが要るかを区別する ([`Effect`])。
use crate::error::{ServerCoreError, ServerCoreResult};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Map, Value};

/// 秒の小数 (JSON) ⇔ 10 ms 単位の整数 (内部)。0.01 の倍数でない値は拒否する。
mod centi {
    use serde::{Deserialize, Deserializer, Serializer, de::Error};
    pub fn serialize<S: Serializer>(cs: &u32, s: S) -> Result<S::Ok, S::Error> {
        // 8 / 100.0 は 0.08 に最も近い倍精度値なので、JSON には 0.08 と出る
        s.serialize_f64(*cs as f64 / 100.0)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
        let sec = f64::deserialize(d)?;
        let scaled = sec * 100.0;
        let cs = scaled.round();
        if !sec.is_finite() || !(0.0..=1.0e6).contains(&cs) || (scaled - cs).abs() > 1e-6 {
            return Err(D::Error::custom(
                "a time in seconds must be a non-negative multiple of 0.01",
            ));
        }
        Ok(cs as u32)
    }
}

/// モデルごとの設定。
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ModelSettings {
    /// ピッチの移動 (半音)。F0 なしのモデルでは効果なし。 [即時]
    pub pitch_shift: f64,
    /// index 検索の混合率 (0〜1)。0 では検索しない。モデルに index が登録されているときだけ効く。
    /// [即時。ただし GPU バックエンドで 0 とそれ以外をまたぐときは作り直し (0 の間は index なしの最速構成で動かすため)]
    pub index_ratio: f64,
    /// 1 回に変換する長さ (秒)。 [作り直し]
    #[serde(rename = "chunk_sec", with = "centi")]
    pub chunk_cs: u32,
    /// 左の文脈 (秒)。 [作り直し]
    #[serde(rename = "context_sec", with = "centi")]
    pub context_cs: u32,
    /// 話者 ID。CPU は即時、GPU は作り直し。
    pub speaker_id: u32,
    /// 無声部の保護 (0〜0.5。0.5 = 無効)。index 検索が効いていて F0 ありのモデルのときだけ効く:
    /// 無声フレームの特徴を「protect × 検索後 + (1 − protect) × 検索前」にする (0 で検索前に完全に戻す)。 [即時]
    pub protect: f64,
}

impl Default for ModelSettings {
    fn default() -> Self {
        ModelSettings {
            pitch_shift: 0.0,
            index_ratio: 0.0,
            chunk_cs: 8,
            context_cs: 40,
            speaker_id: 0,
            protect: 0.5,
        }
    }
}

impl ModelSettings {
    pub fn chunk_ms(&self) -> u32 {
        self.chunk_cs * 10
    }
    pub fn context_ms(&self) -> u32 {
        self.context_cs * 10
    }

    /// `n_speakers`: モデルの話者数 (分かっていれば)。
    pub fn validate(&self, n_speakers: Option<u32>) -> ServerCoreResult<()> {
        if !(-48.0..=48.0).contains(&self.pitch_shift) {
            return Err(ServerCoreError::invalid(
                "pitch_shift must be within -48..48 semitones",
            ));
        }
        if !(0.0..=1.0).contains(&self.index_ratio) {
            return Err(ServerCoreError::invalid("index_ratio must be within 0..1"));
        }
        if !(0.0..=0.5).contains(&self.protect) {
            return Err(ServerCoreError::invalid("protect must be within 0..0.5"));
        }
        if !(1..=200).contains(&self.chunk_cs) {
            return Err(ServerCoreError::invalid(
                "chunk_sec must be within 0.01..2.00",
            ));
        }
        if self.context_cs > 1000 {
            return Err(ServerCoreError::invalid(
                "context_sec must be within 0..10.00",
            ));
        }
        if let Some(n) = n_speakers {
            if self.speaker_id >= n {
                return Err(ServerCoreError::invalid(format!(
                    "speaker_id must be below {n} for this model"
                )));
            }
        }
        Ok(())
    }

    pub fn effect(key: &str, gpu_speaker_rebuild: bool) -> Effect {
        match key {
            "chunk_sec" | "context_sec" => Effect::Rebuild,
            "speaker_id" if gpu_speaker_rebuild => Effect::Rebuild,
            _ => Effect::Immediate,
        }
    }
}

/// 全体の設定。
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct GlobalSettings {
    /// "cpu" / "tensorrt" / "directml" / "metal" / "rocm" [作り直し]
    pub backend: String,
    /// "default" / "fp32" / "fp16" [作り直し]
    pub precision: String,
    /// "rolling" / "full" [作り直し]
    pub f0_mode: String,
    /// 音高 (F0) の推定: "astraf0" / "rmvpe" [作り直し]
    /// 選んだほうのファイルを自動で取得する。まだ使えない間は、もう一方が使えればそれで動く。
    pub f0_estimator: String,
    /// CPU スレッド数。 [作り直し]
    pub threads: u32,
    /// スレッドを固定する論理 CPU (空なら固定しない)。 [作り直し]
    pub cpu_affinity: Vec<u32>,
    /// GPU の番号 (null: 既定)。 [作り直し]
    pub gpu_device: Option<u32>,
    /// 軽量化モード: "original" / "lite1" / "lite2" [作り直し]
    /// lite1 はクロスフェードを 10 ms にし、crossfade_sec の残りを右側の文脈としてだけ使う (遅延は同じ)。
    /// lite2 は lite1 に加えて、HuBERT を因果的 HuBERT に置き換える (因果的 HuBERT のファイルは、選んだときに自動で取得する。CPU バックエンドだけ。GPU バックエンドでは lite1 と同じ動作)。
    pub lite_mode: String,
    /// クロスフェード (秒。chunk_sec より長ければ chunk_sec に丸める)。lite1 / lite2 では保留する長さ。 [作り直し]
    #[serde(rename = "crossfade_sec", with = "centi")]
    pub crossfade_cs: u32,
    /// SOLA の探索幅 (秒)。 [作り直し]
    #[serde(rename = "sola_sec", with = "centi")]
    pub sola_cs: u32,
    /// 入力 / 出力のゲイン (dB)。 [即時]
    pub input_gain_db: f64,
    pub output_gain_db: f64,
    /// モニタ出力のゲイン (dB)。出力ゲインとは独立 (モニタには出力ゲインを掛けない)。 [即時]
    pub monitor_gain_db: f64,
    /// 入力の滞留がこれを超えたら古い入力を捨てる (秒)。 [即時]
    #[serde(rename = "max_backlog_sec", with = "centi")]
    pub max_backlog_cs: u32,
    /// 変換せず素通し。 [即時]
    pub passthrough: bool,
    /// ノイズ対策の全体の切り替え。false なら下の 3 つ (フィルタ / ノイズゲート / 音量調整) はどれも働かない。
    /// 3 つとも既定は false なので、既定では何も働かない。素通しには効かない。 [即時]
    pub noise_control: bool,
    /// フィルタ: 変換の前の入力に、ハイパス (`highpass_hz`) とローパス (`lowpass_hz`) を掛ける。 [即時]
    pub noise_filter: bool,
    /// ハイパスの遮断周波数 (Hz)。これより低い音 (空調、机の振動、電源のハム音) を落とす。 [即時]
    pub highpass_hz: f64,
    /// ローパスの遮断周波数 (Hz)。8000 ではローパスを掛けない (8 kHz より上は、もともと変換に入らない)。 [即時]
    pub lowpass_hz: f64,
    /// ノイズゲート: 入力の音量が `noise_gate_db` より小さい間は、変換せずに無音を出す (その間は変換の負荷がかからない)。 [即時]
    pub noise_gate: bool,
    /// ノイズゲートのしきい値 (dBFS)。`status.noise.level_db` と比べる。 [即時]
    pub noise_gate_db: f64,
    /// 音量調整: 出力の音量を入力の音量に合わせる (小さい入力は小さく出る)。 [即時]
    pub level_match: bool,
    /// 音量調整で、モデルが出した音量を残す割合 (公式 RVC の rms_mix_rate)。0 で入力の音量どおり、1 で変化なし。 [即時]
    pub level_match_rate: f64,
    /// 変換が動いている間 (開始〜停止)、システムのアイドルスリープを抑止する。 [即時]
    pub prevent_sleep: bool,
    /// GPU バックエンドのキャッシュ (TensorRT のプランなど) の上限 (GB)。超えたら古いものから消す。0 は使用中のものだけ残す。 [即時]
    pub gpu_cache_max_gb: f64,
}

/// バックエンドの初期値。macOS は Metal (Apple シリコンの CPU だけでは実時間の変換に間に合わない)。ほかは、どの計算機でも動く CPU。
fn default_backend() -> &'static str {
    if cfg!(target_os = "macos") && rvcn::backend_status(rvcn::Backend::Metal).available {
        "metal"
    } else {
        "cpu"
    }
}

impl Default for GlobalSettings {
    fn default() -> Self {
        GlobalSettings {
            backend: default_backend().into(),
            precision: "default".into(),
            f0_mode: "rolling".into(),
            f0_estimator: "astraf0".into(),
            threads: 4,
            cpu_affinity: Vec::new(),
            gpu_device: None,
            lite_mode: "original".into(),
            crossfade_cs: 5,
            sola_cs: 1,
            input_gain_db: 0.0,
            output_gain_db: 0.0,
            monitor_gain_db: 0.0,
            max_backlog_cs: 40,
            passthrough: false,
            noise_control: true,
            noise_filter: false,
            highpass_hz: 100.0,
            lowpass_hz: 8000.0,
            noise_gate: false,
            noise_gate_db: -60.0,
            level_match: false,
            level_match_rate: 0.0,
            prevent_sleep: true,
            gpu_cache_max_gb: 4.0,
        }
    }
}

impl GlobalSettings {
    pub fn sola_ms(&self) -> u32 {
        self.sola_cs * 10
    }
    pub fn gpu_cache_max_bytes(&self) -> u64 {
        (self.gpu_cache_max_gb * (1u64 << 30) as f64) as u64
    }
    pub fn max_backlog_ms(&self) -> u32 {
        self.max_backlog_cs * 10
    }
    /// エンジンに渡すノイズ対策の設定 (`noise_control` と、その処理の切り替えの両方が true のものだけ有効)。
    pub fn noise_config(&self) -> rvcn::NoiseConfig {
        let on = |flag: bool| self.noise_control && flag;
        rvcn::NoiseConfig {
            highpass_hz: on(self.noise_filter).then_some(self.highpass_hz as f32),
            lowpass_hz: (on(self.noise_filter) && self.lowpass_hz < 8000.0)
                .then_some(self.lowpass_hz.min(7600.0) as f32),
            gate_db: on(self.noise_gate).then_some(self.noise_gate_db as f32),
            level_match_rate: on(self.level_match).then_some(self.level_match_rate as f32),
        }
    }
    /// クロスフェードはチャンクより長くできない。
    pub fn effective_crossfade_ms(&self, chunk_ms: u32) -> u32 {
        (self.crossfade_cs * 10).min(chunk_ms)
    }

    pub fn validate(&self) -> ServerCoreResult<()> {
        if !(1..=50).contains(&self.crossfade_cs) {
            return Err(ServerCoreError::invalid(
                "crossfade_sec must be within 0.01..0.50",
            ));
        }
        if self.sola_cs > 10 {
            return Err(ServerCoreError::invalid("sola_sec must be within 0..0.10"));
        }
        if !(5..=1000).contains(&self.max_backlog_cs) {
            return Err(ServerCoreError::invalid(
                "max_backlog_sec must be within 0.05..10.00",
            ));
        }
        for (v, what) in [
            (self.input_gain_db, "input_gain_db"),
            (self.output_gain_db, "output_gain_db"),
            (self.monitor_gain_db, "monitor_gain_db"),
        ] {
            if !(-60.0..=24.0).contains(&v) {
                return Err(ServerCoreError::invalid(format!(
                    "{what} must be within -60..24 dB"
                )));
            }
        }
        if !(20.0..=1000.0).contains(&self.highpass_hz) {
            return Err(ServerCoreError::invalid(
                "highpass_hz must be within 20..1000",
            ));
        }
        if !(1000.0..=8000.0).contains(&self.lowpass_hz) {
            return Err(ServerCoreError::invalid(
                "lowpass_hz must be within 1000..8000",
            ));
        }
        if !(-100.0..=0.0).contains(&self.noise_gate_db) {
            return Err(ServerCoreError::invalid(
                "noise_gate_db must be within -100..0",
            ));
        }
        if !(0.0..=1.0).contains(&self.level_match_rate) {
            return Err(ServerCoreError::invalid(
                "level_match_rate must be within 0..1",
            ));
        }
        if !(0.0..=1024.0).contains(&self.gpu_cache_max_gb) {
            return Err(ServerCoreError::invalid(
                "gpu_cache_max_gb must be within 0..1024",
            ));
        }
        if rvcn::Backend::from_name(&self.backend).is_none() {
            return Err(ServerCoreError::invalid(
                "backend must be one of cpu / tensorrt / directml / metal / rocm",
            ));
        }
        if rvcn::Precision::from_name(&self.precision).is_none() {
            return Err(ServerCoreError::invalid(
                "precision must be one of default / fp32 / fp16",
            ));
        }
        if self.f0_mode != "rolling" && self.f0_mode != "full" {
            return Err(ServerCoreError::invalid("f0_mode must be rolling or full"));
        }
        if self.f0_estimator != "astraf0" && self.f0_estimator != "rmvpe" {
            return Err(ServerCoreError::invalid(
                "f0_estimator must be astraf0 or rmvpe",
            ));
        }
        if rvcn::LiteMode::from_name(&self.lite_mode).is_none() {
            return Err(ServerCoreError::invalid(
                "lite_mode must be original, lite1 or lite2",
            ));
        }
        if self.threads < 1 || self.threads > 64 {
            return Err(ServerCoreError::invalid("threads must be within 1..64"));
        }
        if self.cpu_affinity.len() > 256 || self.cpu_affinity.iter().any(|&c| c > 4095) {
            return Err(ServerCoreError::invalid("cpu_affinity is out of range"));
        }
        Ok(())
    }

    pub fn effect(key: &str) -> Effect {
        match key {
            "input_gain_db" | "output_gain_db" | "monitor_gain_db" | "passthrough"
            | "max_backlog_sec" | "prevent_sleep" | "gpu_cache_max_gb" | "noise_control"
            | "noise_filter" | "highpass_hz" | "lowpass_hz" | "noise_gate" | "noise_gate_db"
            | "level_match" | "level_match_rate" => Effect::Immediate,
            _ => Effect::Rebuild,
        }
    }
}

/// 設定の変更がどう反映されるか。
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    /// 次のブロックから有効。
    Immediate,
    /// エンジンを作り直す (動作中なら作り直しの間は無音)。
    Rebuild,
}

/// `GET /settings` の形: どの項目がどちらに属するかが階層で分かる。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SettingsView {
    /// 選択中のモデル (無ければ null)。
    pub model_id: Option<String>,
    /// 選択中のモデルの設定 (モデル未選択なら null)。
    pub model: Option<ModelSettings>,
    pub global: GlobalSettings,
}

/// 設定の項目名 (JSON 上の名前)。
pub fn keys_of<T: Serialize + Default>() -> Vec<String> {
    match serde_json::to_value(T::default()) {
        Ok(Value::Object(m)) => m.keys().cloned().collect(),
        _ => Vec::new(),
    }
}

/// 部分更新を適用した新しい値と、値が変わった項目名を返す。未知の項目・型違いはエラー。
pub fn patched<T: Serialize + DeserializeOwned>(
    current: &T,
    patch: &Map<String, Value>,
) -> ServerCoreResult<(T, Vec<String>)> {
    let before = serde_json::to_value(current)
        .map_err(|e| ServerCoreError::new("internal", e.to_string()))?;
    let mut merged = before.clone();
    for (key, value) in patch {
        if before.get(key).is_none() {
            return Err(ServerCoreError::invalid(format!("unknown setting '{key}'")));
        }
        merged[key] = value.clone();
    }
    let next: T = serde_json::from_value(merged)
        .map_err(|e| ServerCoreError::invalid(format!("invalid settings value: {e}")))?;
    let after =
        serde_json::to_value(&next).map_err(|e| ServerCoreError::new("internal", e.to_string()))?;
    let changed = before
        .as_object()
        .map(|m| {
            m.keys()
                .filter(|k| before[*k] != after[*k])
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    Ok((next, changed))
}

/// `PATCH /settings` の本文を、モデルごとの項目と全体の項目に分ける。
/// 平らな形 (`{"pitch_shift": 2, "threads": 4}`) と、`GET` と同じ 2 階層 (`{"model": {...}, "global": {...}}`) のどちらも受ける。
pub fn split_patch(patch: &Value) -> ServerCoreResult<(Map<String, Value>, Map<String, Value>)> {
    let obj = patch
        .as_object()
        .ok_or_else(|| ServerCoreError::invalid("settings patch must be a JSON object"))?;
    let model_keys = keys_of::<ModelSettings>();
    let global_keys = keys_of::<GlobalSettings>();
    let (mut model, mut global) = (Map::new(), Map::new());
    for (key, value) in obj {
        match key.as_str() {
            "model" | "global" => {
                let inner = value.as_object().ok_or_else(|| {
                    ServerCoreError::invalid(format!("'{key}' must be a JSON object"))
                })?;
                let (keys, into) = if key == "model" {
                    (&model_keys, &mut model)
                } else {
                    (&global_keys, &mut global)
                };
                for (k, v) in inner {
                    if !keys.contains(k) {
                        return Err(ServerCoreError::invalid(format!(
                            "unknown {key} setting '{k}'"
                        )));
                    }
                    into.insert(k.clone(), v.clone());
                }
            }
            k if model_keys.iter().any(|m| m == k) => {
                model.insert(key.clone(), value.clone());
            }
            k if global_keys.iter().any(|g| g == k) => {
                global.insert(key.clone(), value.clone());
            }
            _ => return Err(ServerCoreError::invalid(format!("unknown setting '{key}'"))),
        }
    }
    Ok((model, global))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn seconds_are_kept_as_exact_multiples_of_10_ms() {
        // 0.01 刻みの全値が、JSON を往復しても同じ整数に戻る (0.07 * 100 = 7.000000000000001 のような誤差を吸収する)
        for cs in 1..=200u32 {
            let text = format!("{{\"chunk_sec\": {}}}", cs as f64 / 100.0);
            let s: ModelSettings = serde_json::from_str(&text).unwrap();
            assert_eq!(s.chunk_cs, cs, "{text}");
            let back = serde_json::to_value(&s).unwrap();
            assert_eq!(
                serde_json::from_value::<ModelSettings>(back)
                    .unwrap()
                    .chunk_cs,
                cs
            );
            // 文字列として書いた小数 (GUI が送る形) でも同じ
            let s: ModelSettings =
                serde_json::from_str(&format!("{{\"chunk_sec\": {}.{:02}}}", cs / 100, cs % 100))
                    .unwrap();
            assert_eq!(s.chunk_cs, cs);
        }
        assert_eq!(
            serde_json::to_string(&ModelSettings::default()).unwrap(),
            r#"{"pitch_shift":0.0,"index_ratio":0.0,"chunk_sec":0.08,"context_sec":0.4,"speaker_id":0,"protect":0.5}"#
        );
        for bad in ["0.085", "0.0801", "-0.01", "\"0.08\"", "1e300"] {
            assert!(
                serde_json::from_str::<ModelSettings>(&format!("{{\"chunk_sec\": {bad}}}"))
                    .is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn patches_are_split_and_checked() {
        let (m, g) = split_patch(&json!({"pitch_shift": 2, "threads": 2, "model": {"protect": 0.3}, "global": {"sola_sec": 0}})).unwrap();
        assert_eq!((m.len(), g.len()), (2, 2));
        assert!(split_patch(&json!({"nope": 1})).is_err());
        assert!(split_patch(&json!({"model": {"threads": 2}})).is_err()); // 属する側が違う
        assert!(split_patch(&json!([1])).is_err());
        let (next, changed) = patched(&ModelSettings::default(), &m).unwrap();
        assert_eq!(
            (next.pitch_shift, next.protect, changed),
            (
                2.0,
                0.3,
                vec!["pitch_shift".to_string(), "protect".to_string()]
            )
        );
        // 同じ値は「変わった」に入らない。型違いはエラー
        assert!(
            patched(
                &ModelSettings::default(),
                json!({"chunk_sec": 0.08}).as_object().unwrap()
            )
            .unwrap()
            .1
            .is_empty()
        );
        assert!(
            patched(
                &ModelSettings::default(),
                json!({"speaker_id": "x"}).as_object().unwrap()
            )
            .is_err()
        );
        assert!(next.validate(Some(109)).is_ok());
        assert!(
            ModelSettings {
                speaker_id: 109,
                ..Default::default()
            }
            .validate(Some(109))
            .is_err()
        );
        assert!(
            ModelSettings {
                chunk_cs: 0,
                ..Default::default()
            }
            .validate(None)
            .is_err()
        );
        assert!(
            GlobalSettings {
                max_backlog_cs: 4,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }
}
