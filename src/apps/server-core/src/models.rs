//! モデルの保管庫。データディレクトリの下に、モデルごとのフォルダ (スロット) を持つ:
//!
//! ```text
//! models/<id>/model.pth     本体 (必須)
//!             model.index   index (任意。faiss の IVF Flat、768 次元)
//!             icon          アイコン画像 (任意。PNG / JPEG / WebP。種類は meta.json の icon_type)
//!             meta.json     情報と、このモデルの設定
//! ```
//!
//! サンプルレートと F0 の有無は取り込み時に .pth から読む (自作ローダ。pickle のコードは実行しない)。
//! id は英数字と `-` `_` だけからなる文字列で、パスの部品として使う前に必ず検証する。
//! ファイルの差し替えは「一時ファイルに書く → 検査 → rename」で行い、失敗時は何も残さない。
use crate::{
    error::{ServerCoreError, ServerCoreResult},
    settings::ModelSettings,
};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

/// index が持つべき特徴の次元 (HuBERT base の出力)。
pub const INDEX_DIM: u32 = 768;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ModelMeta {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// .pth から読んだ値。
    pub sample_rate: u32,
    pub has_f0: bool,
    pub n_speakers: u32,
    /// 学習に使われた特徴抽出モデル (.pth の `embedder_model`。記載が無いモデルは "contentvec")。
    /// この項目ができる前に取り込んだモデルは None で、最初に読んだときに .pth から調べて書き込む。
    #[serde(default)]
    pub embedder: Option<String>,
    /// デコーダの種類 (.pth の `vocoder`。"HiFi-GAN" / "RefineGAN"。記載が無いモデルは "HiFi-GAN")。
    /// 古い取り込みでは None で、embedder と同じく最初に読んだときに書き込む。
    #[serde(default)]
    pub vocoder: Option<String>,
    pub file_bytes: u64,
    /// 取り込み時刻 (UNIX 秒)。
    pub created_unix: u64,
    #[serde(default)]
    pub has_index: bool,
    #[serde(default)]
    pub index_bytes: u64,
    /// index に入っているベクトルの数。
    #[serde(default)]
    pub index_vectors: u64,
    /// index のリスト (クラスタ) の数。
    #[serde(default)]
    pub index_lists: u64,
    /// エンジンが index を読み込んだときに使うメモリ (バイト。ほぼファイルの大きさ)。
    #[serde(default)]
    pub index_memory_bytes: u64,
    /// index を登録 / 差し替え / 削除するたびに増える (動作中のエンジンへの反映の判定用)。
    #[serde(default)]
    pub index_rev: u64,
    #[serde(default)]
    pub has_icon: bool,
    /// "image/png" / "image/jpeg" / "image/webp"。
    #[serde(default)]
    pub icon_type: Option<String>,
    /// アイコンを差し替える / 消すたびに増える (GUI のキャッシュ回避用)。
    #[serde(default)]
    pub icon_rev: u64,
    /// このモデルの設定。
    #[serde(default)]
    pub settings: ModelSettings,
    /// サンプルとして取得したモデルなら、サンプルの ID (利用者が取り込んだモデルは null)。
    #[serde(default)]
    pub sample: Option<String>,
    /// 利用規約の URL とクレジット (サンプルのモデル。それ以外は null)。
    #[serde(default)]
    pub terms_url: Option<String>,
    #[serde(default)]
    pub credit: Option<String>,
}

/// 利用者が選んだデコーダの種類を、ファイルの重みから分かる種類と照らす。デコーダは重みそのものなので、
/// 別の種類として扱うことはできない: 合わなければ理由つきで断る。知らない名前も断る。
pub fn check_vocoder(wanted: Option<&str>, actual: rvcn::Vocoder) -> ServerCoreResult<()> {
    match wanted {
        None => Ok(()),
        Some(w) if w == actual.name() => Ok(()),
        Some(w) if w == "HiFi-GAN" || w == "RefineGAN" => Err(ServerCoreError::invalid(format!(
            "the weights of this model are for {} and cannot be used as {w}",
            actual.name()
        ))),
        Some(w) => Err(ServerCoreError::invalid(format!(
            "unknown vocoder '{w}' (HiFi-GAN, RefineGAN)"
        ))),
    }
}

impl ModelMeta {
    /// 特徴抽出モデルの名前 (未調査のものは "contentvec")。
    pub fn embedder_name(&self) -> &str {
        self.embedder.as_deref().unwrap_or("contentvec")
    }
}

pub struct ModelStore {
    root: PathBuf,
    tmp: PathBuf,
    /// meta.json の読み替え (読む → 変える → 書く) を直列にする。
    lock: Mutex<()>,
    /// 一覧が変わるたびに増える (取り込み・編集・削除)。
    rev: std::sync::atomic::AtomicU64,
}

pub fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn slug(name: &str) -> String {
    let mut s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    while s.contains("--") {
        s = s.replace("--", "-");
    }
    let s = s.trim_matches('-');
    let s: String = s.chars().take(40).collect();
    if s.is_empty() { "model".into() } else { s }
}

fn nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

/// 一時ファイルに書いてから rename する (途中で落ちても壊れたファイルが残らない)。
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".tmp-{}-{}", std::process::id(), nanos()));
    let tmp = PathBuf::from(tmp);
    let result = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// 画像の種類を先頭バイトで判定する (拡張子や申告は見ない)。PNG / JPEG / WebP 以外は None (SVG などは不可)。
pub fn sniff_image(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("image/png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// index ファイルを検査する (エンジンと同じ読み取り処理。ベクトル本体は読まない): faiss の IVF Flat、768 次元、L2、
/// リスト表とファイルの大きさが合っていること、空でないこと。戻り値: ベクトル数・リスト数・読み込んだときのメモリ量。
pub fn check_index(path: &Path) -> ServerCoreResult<rvcn::IndexInfo> {
    rvcn::probe_index(path).map_err(|e| match e {
        rvcn::Error::Load(m) => ServerCoreError::invalid(format!("not a usable index file: {m}")),
        other => other.into(),
    })
}

impl ModelStore {
    /// `data_dir/models` を使う (無ければ作る)。一時ファイルは `data_dir/tmp` (起動時に空にする)。
    pub fn open(data_dir: &Path) -> ServerCoreResult<ModelStore> {
        let root = data_dir.join("models");
        fs::create_dir_all(&root).map_err(|e| ServerCoreError::io("create models directory", e))?;
        let root = root
            .canonicalize()
            .map_err(|e| ServerCoreError::io("resolve models directory", e))?;
        let tmp = data_dir.join("tmp");
        fs::create_dir_all(&tmp)
            .map_err(|e| ServerCoreError::io("create temporary directory", e))?;
        let tmp = tmp
            .canonicalize()
            .map_err(|e| ServerCoreError::io("resolve temporary directory", e))?;
        // 前回の残り (中断されたアップロード) を消す。名前はこのプログラムが付けたものだけ
        if let Ok(entries) = fs::read_dir(&tmp) {
            for e in entries.flatten() {
                if e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("upload-"))
                {
                    let _ = fs::remove_file(e.path());
                }
            }
        }
        // 取り込みの途中で落ちたときの作業フォルダ (モデル本体の複製が入っているので大きい) も同じ
        if let Ok(entries) = fs::read_dir(&root) {
            for e in entries.flatten() {
                if e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with(".import-"))
                    && e.file_type().is_ok_and(|t| t.is_dir())
                {
                    let _ = fs::remove_dir_all(e.path());
                }
            }
        }
        let store = ModelStore {
            root,
            tmp,
            lock: Mutex::new(()),
            rev: std::sync::atomic::AtomicU64::new(0),
        };
        store.fill_properties();
        Ok(store)
    }

    /// 特徴抽出モデルとデコーダの種類の項目ができる前に取り込んだモデル: .pth から調べて meta.json に書き込む
    /// (モデルごとに一度だけ。すでに入っている項目は変えない)。知らない特徴抽出モデルは "unknown" と書く
    /// (変換を始めるときに断る)。読めないファイルはそのままにする。
    fn fill_properties(&self) {
        let _guard = self.lock.lock().unwrap();
        for mut meta in self.list().unwrap_or_default() {
            if meta.embedder.is_some() && meta.vocoder.is_some() {
                continue;
            }
            let Ok(file) = self.model_path(&meta.id) else {
                continue;
            };
            let Ok(info) = rvcn::probe_model(&file) else {
                continue;
            };
            let known = meta.embedder.is_some();
            let name = info.embedder.map_or("unknown", |e| e.name());
            meta.embedder.get_or_insert_with(|| name.to_string());
            meta.vocoder
                .get_or_insert_with(|| info.vocoder.name().to_string());
            if self.put(&meta).is_ok() && !known && name != "contentvec" {
                crate::log_info!(
                    "model",
                    "feature model of id={:?} is {name} (read from the model file)",
                    meta.id
                );
            }
        }
    }

    /// 一覧の版 (取り込み・編集・削除のたびに増える)。
    pub fn rev(&self) -> u64 {
        self.rev.load(std::sync::atomic::Ordering::Relaxed)
    }
    fn touch(&self) {
        self.rev.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// meta.json の読み替えを止めておく (データの初期化の間)。
    pub(crate) fn guard(&self) -> std::sync::MutexGuard<'_, ()> {
        self.lock.lock().unwrap()
    }

    /// アップロードを受けるための一時ファイルの場所 (保管庫と同じファイルシステム上。確定は rename)。
    pub fn temp_path(&self) -> PathBuf {
        self.tmp
            .join(format!("upload-{}-{}", std::process::id(), nanos()))
    }

    fn dir(&self, id: &str) -> ServerCoreResult<PathBuf> {
        if !valid_id(id) {
            return Err(ServerCoreError::invalid(
                "model id may contain only letters, digits, '-' and '_' (1..64 characters)",
            ));
        }
        Ok(self.root.join(id))
    }

    pub fn model_path(&self, id: &str) -> ServerCoreResult<PathBuf> {
        let path = self.dir(id)?.join("model.pth");
        if !path.is_file() {
            return Err(ServerCoreError::not_found(format!(
                "model '{id}' does not exist"
            )));
        }
        Ok(path)
    }

    /// index があればその場所。
    pub fn index_path(&self, id: &str) -> ServerCoreResult<Option<PathBuf>> {
        let meta = self.get(id)?;
        let path = self.dir(id)?.join("model.index");
        Ok((meta.has_index && path.is_file()).then_some(path))
    }

    pub fn get(&self, id: &str) -> ServerCoreResult<ModelMeta> {
        let path = self.dir(id)?.join("meta.json");
        let text = fs::read_to_string(&path)
            .map_err(|_| ServerCoreError::not_found(format!("model '{id}' does not exist")))?;
        serde_json::from_str(&text).map_err(|e| {
            ServerCoreError::new("internal", format!("meta.json of '{id}' is broken: {e}"))
        })
    }

    fn put(&self, meta: &ModelMeta) -> ServerCoreResult<()> {
        let path = self.dir(&meta.id)?.join("meta.json");
        write_atomic(&path, &serde_json::to_vec_pretty(meta).unwrap())
            .map_err(|e| ServerCoreError::io("write meta.json", e))
    }

    /// meta.json を読み、変え、書く。
    fn modify(
        &self,
        id: &str,
        f: impl FnOnce(&mut ModelMeta, &Path) -> ServerCoreResult<()>,
    ) -> ServerCoreResult<ModelMeta> {
        let _guard = self.lock.lock().unwrap();
        let mut meta = self.get(id)?;
        let dir = self.dir(id)?;
        f(&mut meta, &dir)?;
        self.put(&meta)?;
        self.touch();
        Ok(meta)
    }

    /// 取り込み時刻順。壊れたフォルダは飛ばす。
    pub fn list(&self) -> ServerCoreResult<Vec<ModelMeta>> {
        let mut out = Vec::new();
        for entry in
            fs::read_dir(&self.root).map_err(|e| ServerCoreError::io("read models directory", e))?
        {
            let Ok(entry) = entry else { continue };
            let name = entry.file_name();
            let Some(id) = name.to_str() else { continue };
            if !valid_id(id) {
                continue;
            }
            if let Ok(meta) = self.get(id) {
                out.push(meta);
            }
        }
        out.sort_by(|a, b| (a.created_unix, &a.id).cmp(&(b.created_unix, &b.id)));
        Ok(out)
    }

    fn new_id(&self, name: &str) -> String {
        let base = slug(name);
        if !self.root.join(&base).exists() {
            return base;
        }
        (2..)
            .map(|n| format!("{base}-{n}"))
            .find(|id| !self.root.join(id).exists())
            .unwrap()
    }

    fn check_name(name: &str) -> ServerCoreResult<&str> {
        let name = name.trim();
        if name.is_empty() || name.chars().count() > 100 {
            return Err(ServerCoreError::invalid(
                "model name must be 1..100 characters",
            ));
        }
        Ok(name)
    }

    /// 一時フォルダに置いてから検査し、問題なければ改名して確定する。失敗時は何も残さない。
    fn finish_import(
        &self,
        name: &str,
        embedder: Option<rvcn::Embedder>,
        vocoder: Option<&str>,
        place: impl FnOnce(&Path) -> ServerCoreResult<()>,
    ) -> ServerCoreResult<ModelMeta> {
        let name = Self::check_name(name)?;
        let tmp = self
            .root
            .join(format!(".import-{}-{}", std::process::id(), nanos()));
        fs::create_dir(&tmp).map_err(|e| ServerCoreError::io("create import directory", e))?;
        let result: ServerCoreResult<ModelMeta> = (|| {
            let file = tmp.join("model.pth");
            place(&file)?;
            let info = rvcn::probe_model(&file).map_err(|e| {
                ServerCoreError::invalid(format!("not a supported RVC v2 model: {}", e.message()))
            })?;
            check_vocoder(vocoder, info.vocoder)?;
            // 利用者が種類を指定していれば、ファイルの記載より優先する (記載の無いファイルや、記載が合っていないファイル用)
            let embedder = embedder.or(info.embedder).ok_or_else(|| {
                ServerCoreError::invalid(format!(
                    "not a supported RVC v2 model: it was trained with a feature model this application does not have (supported: {})",
                    rvcn::Embedder::ALL.map(|e| e.name()).join(", ")
                ))
            })?;
            let bytes = fs::metadata(&file)
                .map_err(|e| ServerCoreError::io("stat model", e))?
                .len();
            let _guard = self.lock.lock().unwrap();
            let id = self.new_id(name);
            let meta = ModelMeta {
                id: id.clone(),
                name: name.to_string(),
                description: String::new(),
                sample_rate: info.sample_rate,
                has_f0: info.has_f0,
                n_speakers: info.n_speakers,
                embedder: Some(embedder.name().to_string()),
                vocoder: Some(info.vocoder.name().to_string()),
                file_bytes: bytes,
                created_unix: SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
                has_index: false,
                index_bytes: 0,
                index_vectors: 0,
                index_lists: 0,
                index_memory_bytes: 0,
                index_rev: 0,
                has_icon: false,
                icon_type: None,
                icon_rev: 0,
                settings: ModelSettings::default(),
                sample: None,
                terms_url: None,
                credit: None,
            };
            fs::write(
                tmp.join("meta.json"),
                serde_json::to_vec_pretty(&meta).unwrap(),
            )
            .map_err(|e| ServerCoreError::io("write meta.json", e))?;
            fs::rename(&tmp, self.root.join(&id))
                .map_err(|e| ServerCoreError::io("finalize import", e))?;
            Ok(meta)
        })();
        self.touch();
        match &result {
            Ok(m) => crate::log_info!(
                "model",
                "imported id={:?} name={:?} sample_rate={} f0={} speakers={} embedder={} vocoder={} bytes={}",
                m.id,
                m.name,
                m.sample_rate,
                m.has_f0,
                m.n_speakers,
                m.embedder_name(),
                m.vocoder.as_deref().unwrap_or("HiFi-GAN"),
                m.file_bytes
            ),
            Err(e) => {
                crate::log_warn!(
                    "model",
                    "import refused code={} message={:?}",
                    e.code,
                    e.message
                );
                let _ = fs::remove_dir_all(&tmp);
            }
        }
        result
    }

    /// サーバ側のファイルを複製して取り込む。呼び出し側 (REST 層) が、読んでよい場所かどうかを先に確認すること。
    pub fn import_file(&self, source: &Path, name: &str) -> ServerCoreResult<ModelMeta> {
        if !source.is_file() {
            return Err(ServerCoreError::not_found(format!(
                "file not found: {}",
                source.display()
            )));
        }
        self.finish_import(name, None, None, |dest| {
            fs::copy(source, dest)
                .map(|_| ())
                .map_err(|e| ServerCoreError::io("copy model", e))
        })
    }

    /// [`temp_path`](Self::temp_path) に受けたアップロードを取り込む (移動)。成否にかかわらず一時ファイルは残らない。
    pub fn import_temp(&self, temp: &Path, name: &str) -> ServerCoreResult<ModelMeta> {
        self.import_temp_as(temp, name, None, None)
    }

    /// 同じく、特徴抽出モデルの種類を利用者が指定して取り込む (`None` ならファイルの記載に従う)。
    /// `vocoder` は利用者が選んだデコーダの種類で、ファイルの重みと合わなければ断る ([`check_vocoder`])。
    pub fn import_temp_as(
        &self,
        temp: &Path,
        name: &str,
        embedder: Option<rvcn::Embedder>,
        vocoder: Option<&str>,
    ) -> ServerCoreResult<ModelMeta> {
        let result = self.finish_import(name, embedder, vocoder, |dest| {
            fs::rename(temp, dest).map_err(|e| ServerCoreError::io("move uploaded model", e))
        });
        let _ = fs::remove_file(temp);
        result
    }

    /// メモリ上の内容を取り込む。
    pub fn import_bytes(&self, bytes: &[u8], name: &str) -> ServerCoreResult<ModelMeta> {
        self.finish_import(name, None, None, |dest| {
            let mut f =
                fs::File::create(dest).map_err(|e| ServerCoreError::io("create model file", e))?;
            f.write_all(bytes)
                .map_err(|e| ServerCoreError::io("write model file", e))
        })
    }

    /// 名前と説明の編集。
    pub fn update_info(
        &self,
        id: &str,
        name: Option<&str>,
        description: Option<&str>,
    ) -> ServerCoreResult<ModelMeta> {
        let name = name.map(Self::check_name).transpose()?;
        if description.is_some_and(|d| d.chars().count() > 2000) {
            return Err(ServerCoreError::invalid(
                "description is too long (max 2000 characters)",
            ));
        }
        self.modify(id, |meta, _| {
            if let Some(n) = name {
                meta.name = n.to_string();
            }
            if let Some(d) = description {
                meta.description = d.to_string();
            }
            Ok(())
        })
    }

    /// 特徴抽出モデルとデコーダの種類を変える (`None` の項目は変えない)。
    /// デコーダは重みで決まるので、ファイルの重みと合わない種類は断る ([`check_vocoder`])。
    pub fn set_properties(
        &self,
        id: &str,
        embedder: Option<rvcn::Embedder>,
        vocoder: Option<&str>,
    ) -> ServerCoreResult<ModelMeta> {
        let actual = match vocoder {
            Some(_) => Some(
                rvcn::probe_model(&self.model_path(id)?)
                    .map_err(|e| ServerCoreError::invalid(e.message().to_string()))?
                    .vocoder,
            ),
            None => None,
        };
        if let Some(actual) = actual {
            check_vocoder(vocoder, actual)?;
        }
        let meta = self.modify(id, |meta, _| {
            if let Some(e) = embedder {
                meta.embedder = Some(e.name().to_string());
            }
            if let Some(v) = actual {
                meta.vocoder = Some(v.name().to_string());
            }
            Ok(())
        })?;
        crate::log_info!(
            "model",
            "properties changed id={:?} embedder={} vocoder={}",
            meta.id,
            meta.embedder_name(),
            meta.vocoder.as_deref().unwrap_or("HiFi-GAN")
        );
        Ok(meta)
    }

    /// このモデルの設定を保存する。
    pub fn set_settings(&self, id: &str, settings: &ModelSettings) -> ServerCoreResult<ModelMeta> {
        self.modify(id, |meta, _| {
            settings.validate(Some(meta.n_speakers))?;
            meta.settings = settings.clone();
            Ok(())
        })
    }

    /// 検査済みの一時ファイルを index として確定する (差し替え可)。
    fn install_index(&self, id: &str, staged: &Path) -> ServerCoreResult<ModelMeta> {
        let result = (|| {
            let info = check_index(staged)?;
            let bytes = fs::metadata(staged)
                .map_err(|e| ServerCoreError::io("stat index", e))?
                .len();
            self.modify(id, |meta, dir| {
                fs::rename(staged, dir.join("model.index"))
                    .map_err(|e| ServerCoreError::io("store index", e))?;
                meta.has_index = true;
                meta.index_bytes = bytes;
                meta.index_vectors = info.vectors;
                meta.index_lists = info.lists;
                meta.index_memory_bytes = info.memory_bytes;
                meta.index_rev += 1;
                Ok(())
            })
        })();
        let _ = fs::remove_file(staged); // 失敗時の後始末 (成功時はもう無い)
        result
    }

    /// [`temp_path`](Self::temp_path) に受けたアップロードを index にする (移動)。合わないファイルなら何も変えない。
    pub fn set_index_temp(&self, id: &str, temp: &Path) -> ServerCoreResult<ModelMeta> {
        if let Err(e) = self.get(id) {
            let _ = fs::remove_file(temp);
            return Err(e);
        }
        self.install_index(id, temp)
    }

    /// サーバ側のファイルを複製して index にする。読んでよい場所かどうかは呼び出し側が先に確認すること。
    pub fn set_index_file(&self, id: &str, source: &Path) -> ServerCoreResult<ModelMeta> {
        self.get(id)?;
        if !source.is_file() {
            return Err(ServerCoreError::not_found(format!(
                "file not found: {}",
                source.display()
            )));
        }
        check_index(source)?; // 大きな複製の前に弾く
        let staged = self.temp_path();
        fs::copy(source, &staged).map_err(|e| {
            let _ = fs::remove_file(&staged);
            ServerCoreError::io("copy index", e)
        })?;
        self.install_index(id, &staged)
    }

    pub fn remove_index(&self, id: &str) -> ServerCoreResult<ModelMeta> {
        self.modify(id, |meta, dir| {
            if !meta.has_index {
                return Err(ServerCoreError::not_found("this model has no index"));
            }
            let _ = fs::remove_file(dir.join("model.index"));
            meta.has_index = false;
            meta.index_bytes = 0;
            meta.index_vectors = 0;
            meta.index_lists = 0;
            meta.index_memory_bytes = 0;
            meta.index_rev += 1;
            Ok(())
        })
    }

    /// アイコンを置く (差し替え可)。PNG / JPEG / WebP だけ。
    /// サンプルとして取得したモデルの出所 (サンプルの ID、利用規約の URL、クレジット) を残す。
    pub fn set_origin(
        &self,
        id: &str,
        sample: &str,
        terms_url: &str,
        credit: &str,
    ) -> ServerCoreResult<ModelMeta> {
        self.modify(id, |meta, _| {
            meta.sample = Some(sample.to_string());
            meta.terms_url = Some(terms_url.to_string());
            meta.credit = Some(credit.to_string());
            Ok(())
        })
    }

    pub fn set_icon(&self, id: &str, bytes: &[u8]) -> ServerCoreResult<ModelMeta> {
        let kind = sniff_image(bytes).ok_or_else(|| {
            ServerCoreError::invalid("the icon must be a PNG, JPEG or WebP image")
        })?;
        self.modify(id, |meta, dir| {
            write_atomic(&dir.join("icon"), bytes)
                .map_err(|e| ServerCoreError::io("write icon", e))?;
            meta.has_icon = true;
            meta.icon_type = Some(kind.to_string());
            meta.icon_rev += 1;
            Ok(())
        })
    }

    /// (Content-Type, 中身, icon_rev)。
    pub fn icon(&self, id: &str) -> ServerCoreResult<(String, Vec<u8>, u64)> {
        let meta = self.get(id)?;
        let none = || ServerCoreError::not_found("this model has no icon");
        let kind = meta.icon_type.filter(|_| meta.has_icon).ok_or_else(none)?;
        let bytes = fs::read(self.dir(id)?.join("icon")).map_err(|_| none())?;
        // 保存後に中身が変わっていないことを確かめてから、その種類として返す
        if sniff_image(&bytes) != Some(kind.as_str()) {
            return Err(none());
        }
        Ok((kind, bytes, meta.icon_rev))
    }

    pub fn remove_icon(&self, id: &str) -> ServerCoreResult<ModelMeta> {
        self.modify(id, |meta, dir| {
            if !meta.has_icon {
                return Err(ServerCoreError::not_found("this model has no icon"));
            }
            let _ = fs::remove_file(dir.join("icon"));
            meta.has_icon = false;
            meta.icon_type = None;
            meta.icon_rev += 1;
            Ok(())
        })
    }

    pub fn delete(&self, id: &str) -> ServerCoreResult<()> {
        let result = self.remove_dir(id);
        // 消し終えてから知らせる (先に知らせると、消える前の一覧を読み直されてしまう)
        self.touch();
        result
    }

    fn remove_dir(&self, id: &str) -> ServerCoreResult<()> {
        let _guard = self.lock.lock().unwrap();
        let dir = self.dir(id)?;
        if !dir.join("meta.json").is_file() {
            return Err(ServerCoreError::not_found(format!(
                "model '{id}' does not exist"
            )));
        }
        // dir は root 直下の検証済みの名前 (シンボリックリンクなら辿らずリンクだけ消す)
        if fs::symlink_metadata(&dir)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
        {
            return fs::remove_file(&dir).map_err(|e| ServerCoreError::io("delete model", e));
        }
        fs::remove_dir_all(&dir).map_err(|e| ServerCoreError::io("delete model", e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leftovers_of_an_interrupted_import_are_removed_at_startup() {
        let d = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp")
            .join(format!("models-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        for name in [".import-1-2", "kept", ".other"] {
            fs::create_dir_all(d.join("models").join(name)).unwrap();
            fs::write(d.join("models").join(name).join("model.pth"), b"x").unwrap();
        }
        ModelStore::open(&d).unwrap();
        assert!(!d.join("models/.import-1-2").exists());
        assert!(d.join("models/kept/model.pth").exists());
        assert!(d.join("models/.other/model.pth").exists());
        fs::remove_dir_all(&d).unwrap();
    }
}
