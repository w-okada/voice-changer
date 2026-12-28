//! データの初期化と、データディレクトリの使用量。
//!
//! 区分 (`Target`) ごとに、**このプログラムが作る決まった名前のものだけ**を対象にする:
//!
//! | 区分            | 対象                                                                                   |
//! |-----------------|----------------------------------------------------------------------------------------|
//! | `settings`      | `settings.json` (全体設定、選択中のモデル、経路とデバイス)                              |
//! | `model_settings`| 各モデルの `meta.json` の `settings` を既定値に書き直す (何も消さない)                  |
//! | `models`        | `models/<id>/` の `model.pth` / `model.index` / `icon` / `meta.json`、空になったフォルダ |
//! | `cache`         | キャッシュ置き場の、命名規則に合うファイル (`cache.rs`) と `cache_index.json`           |
//! | `shared_models` | `shared/` の `hubert_base.pt` / `astraf0.pt` / `rmvpe.pt` と `shared/embedders/` の特徴抽出モデル、`shared/causal_hubert/` の因果的 HuBERT、その `.sha256` / `.part`、`.download.lock` |
//! | `tls`           | `tls/` の `cert.pem` / `key.pem` / `info.txt`                                           |
//! | `logs`          | ログ置き場の `vcclient-server.log` と古い世代 (`.log.1` …)                              |
//!
//! `tmp/` の `upload-*` (中断されたアップロード) は、区分に関係なく毎回消す。
//!
//! 守ること:
//! - データディレクトリを丸ごと消さない。上の表に無い名前のファイルやフォルダ (ほかのソフトが置いたもの、利用者が置いたもの) には
//!   触らない。`remove_dir_all` は使わない: 決まった名前のファイルを 1 つずつ消し、フォルダは空になったときだけ消す
//!   (モデルのフォルダだけ。`models/` `cache/` `shared/` `tls/` `logs/` `tmp/` 自体は残す)。
//! - シンボリックリンクをたどらない。`models/` などがリンクなら、その区分は何もしない (残したものとして報告する)。
//!   決まった名前のファイルがリンクなら、リンクだけを消す (リンク先には触らない)。
//! - モデルのフォルダは、自分の形式 (名前が ID の規則に合い、通常ファイルの `meta.json` がある) のものだけ。それ以外は残して数える。
//! - `--hubert` / `--rmvpe` / `--astraf0` で場所を明示した共用モデルは対象にしない。
//! - 消せなかったもの (ほかのプロセスが開いている、書き込み禁止など) は、止まらずに `failed` に並べる。
//!
//! 使用量 (`usage`) と初期化 (`reset`) は同じ列挙 (`plan`) を使うので、画面に出る件数・サイズと、実際に消えるものは一致する。
use crate::{
    cache,
    models::{ModelMeta, valid_id, write_atomic},
    settings::ModelSettings,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    Settings,
    ModelSettings,
    Models,
    Cache,
    SharedModels,
    /// GPU 用ライブラリ (利用者の指示で取得した NVIDIA のライブラリ。`<data-dir>/runtime/`)。
    GpuRuntime,
    Tls,
    Logs,
}

impl Target {
    pub const ALL: [Target; 8] = [
        Target::Settings,
        Target::ModelSettings,
        Target::Models,
        Target::Cache,
        Target::SharedModels,
        Target::GpuRuntime,
        Target::Tls,
        Target::Logs,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Target::Settings => "settings",
            Target::ModelSettings => "model_settings",
            Target::Models => "models",
            Target::Cache => "cache",
            Target::SharedModels => "shared_models",
            Target::GpuRuntime => "gpu_runtime",
            Target::Tls => "tls",
            Target::Logs => "logs",
        }
    }
    pub fn from_name(name: &str) -> Option<Target> {
        Target::ALL.into_iter().find(|t| t.name() == name)
    }
}

/// 区分の名前の並び (`"all"` = すべて) を集合にする。空や知らない名前は誤り。
pub fn parse_targets<S: AsRef<str>>(names: &[S]) -> Result<BTreeSet<Target>, String> {
    let mut out = BTreeSet::new();
    for n in names {
        let n = n.as_ref().trim();
        if n == "all" {
            out.extend(Target::ALL);
        } else if let Some(t) = Target::from_name(n) {
            out.insert(t);
        } else {
            return Err(format!(
                "unknown reset target '{n}' (settings, model_settings, models, cache, shared_models, gpu_runtime, tls, logs, all)"
            ));
        }
    }
    if out.is_empty() {
        return Err("no reset target is given".into());
    }
    Ok(out)
}

/// どこに何があるか。
#[derive(Clone, Debug)]
pub struct Layout {
    pub data_dir: PathBuf,
    /// `--cache-dir` で指定した置き場 (None: `data_dir/cache`)。
    pub cache_dir: Option<PathBuf>,
    /// `--log-dir` で指定した置き場 (None: `data_dir/logs`)。
    pub log_dir: Option<PathBuf>,
    /// 場所を明示した共用モデル (対象にしない)。
    pub hubert_explicit: bool,
    pub rmvpe_explicit: bool,
    pub astraf0_explicit: bool,
}

impl Layout {
    pub fn new(data_dir: &Path) -> Layout {
        Layout {
            data_dir: data_dir.to_path_buf(),
            cache_dir: None,
            log_dir: None,
            hubert_explicit: false,
            rmvpe_explicit: false,
            astraf0_explicit: false,
        }
    }
}

/// 残したもの / 消せなかったもの。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Note {
    pub path: String,
    pub reason: String,
}

/// 1 区分の使用量 (初期化の前) / 結果 (初期化の後)。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct TargetInfo {
    pub target: Target,
    /// この区分のファイルの置き場。
    pub path: String,
    /// 対象のファイルの数と合計バイト。
    pub files: u64,
    pub bytes: u64,
    /// 数えるもの: モデルの数 (`models`)、既定値でない設定を持つモデルの数 (`model_settings`)、
    /// キャッシュの組の数 (`cache`)、ファイルの数 (それ以外)。
    pub items: u64,
    /// 対象外の理由 (`--hubert` / `--rmvpe` / `--astraf0` を明示している、置き場がシンボリックリンクなど)。対象なら None。
    pub note: Option<String>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct StorageInfo {
    pub data_dir: String,
    pub targets: Vec<TargetInfo>,
    /// `tmp/` に残っている、中断されたアップロードのバイト数。
    pub tmp_bytes: u64,
    /// データディレクトリ直下の、このプログラムのものではない名前 (初期化では触らない)。
    pub other: Vec<String>,
    /// 対象にならない、モデル置き場の中のもの。
    pub kept: Vec<Note>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ResetReport {
    /// 初期化した区分ごとの、消したファイルの数・バイト数・件数。
    pub done: Vec<TargetInfo>,
    pub freed_bytes: u64,
    /// 触らずに残したもの (自分の形式でないフォルダ、モデルのフォルダの中の見知らぬファイル、シンボリックリンクの置き場)。
    pub kept: Vec<Note>,
    /// 消そうとして失敗したもの。
    pub failed: Vec<Note>,
}

/// 1 区分の計画: 消すファイル、(空なら) 消すフォルダ、設定を書き直す meta.json。
#[derive(Default)]
struct Plan {
    dir: PathBuf,
    files: Vec<(PathBuf, u64)>,
    /// ファイルを消したあと、空なら消すフォルダ (モデルのフォルダ)。
    dirs: Vec<PathBuf>,
    /// `settings` を既定値に書き直す meta.json。
    metas: Vec<PathBuf>,
    items: u64,
    note: Option<String>,
    kept: Vec<Note>,
}

fn note(path: &Path, reason: &str) -> Note {
    Note {
        path: path.display().to_string(),
        reason: reason.to_string(),
    }
}

/// 通常のフォルダか (リンクはたどらない)。無ければ Ok(false)。リンクや通常ファイルなら Err。
fn real_dir(path: &Path) -> Result<bool, &'static str> {
    match fs::symlink_metadata(path) {
        Err(_) => Ok(false),
        Ok(m) if m.file_type().is_symlink() => Err("symbolic link (not followed)"),
        Ok(m) if m.is_dir() => Ok(true),
        Ok(_) => Err("not a directory"),
    }
}

/// `dir` の直下の `name` が、通常ファイルかリンクならその大きさ (リンクは 0)。フォルダや、無いものは None。
fn own_file(dir: &Path, name: &str) -> Option<(PathBuf, u64)> {
    let path = dir.join(name);
    let m = fs::symlink_metadata(&path).ok()?;
    if m.is_dir() {
        return None;
    }
    let bytes = if m.file_type().is_symlink() {
        0
    } else {
        m.len()
    };
    Some((path, bytes))
}

/// `dir` の直下の名前 (読めなければ空)。
fn names(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

/// 決まった名前そのもの、またはその書きかけ (`<名前>.tmp-<pid>-<時刻>`: `write_atomic` の一時ファイル)。
fn is_own(name: &str, base: &str) -> bool {
    name == base
        || name
            .strip_prefix(base)
            .and_then(|r| r.strip_prefix(".tmp-"))
            .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit() || b == b'-'))
}

const MODEL_FILES: [&str; 4] = ["model.pth", "model.index", "icon", "meta.json"];
const TLS_FILES: [&str; 3] = ["cert.pem", "key.pem", "info.txt"];

fn plan(layout: &Layout, target: Target) -> Plan {
    let root = &layout.data_dir;
    let mut p = Plan {
        dir: root.clone(),
        ..Plan::default()
    };
    // 置き場のフォルダを確かめる (無ければ空の計画。リンクなら対象外)
    let enter = |p: &mut Plan, dir: PathBuf| -> bool {
        p.dir = dir;
        match real_dir(&p.dir) {
            Ok(found) => found,
            Err(reason) => {
                p.note = Some(reason.to_string());
                p.kept.push(note(&p.dir, reason));
                false
            }
        }
    };
    match target {
        Target::Settings => {
            for n in names(root) {
                // build_times.json: エンジンの構築時間の実績 (見込みの表示用)
                if is_own(&n, "settings.json") || is_own(&n, "build_times.json") {
                    p.files.extend(own_file(root, &n));
                }
            }
            p.items = p.files.len() as u64;
        }
        Target::ModelSettings | Target::Models => {
            if !enter(&mut p, root.join("models")) {
                return p;
            }
            let models = p.dir.clone();
            for id in names(&models) {
                let dir = models.join(&id);
                // 取り込みの途中で落ちた残骸 (`.import-<pid>-<時刻>`) は、モデルと同じ扱いで片付ける
                let staging = id.strip_prefix(".import-").is_some_and(|r| {
                    !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit() || b == b'-')
                });
                let own = match real_dir(&dir) {
                    Ok(true) if staging => true,
                    Ok(true) => {
                        valid_id(&id)
                            && fs::symlink_metadata(dir.join("meta.json"))
                                .is_ok_and(|m| m.file_type().is_file())
                    }
                    _ => false,
                };
                if !own {
                    if target == Target::Models {
                        p.kept
                            .push(note(&dir, "not a model folder of this program"));
                    }
                    continue;
                }
                if target == Target::ModelSettings {
                    if staging {
                        continue;
                    }
                    let meta = dir.join("meta.json");
                    let changed = fs::read_to_string(&meta)
                        .ok()
                        .and_then(|t| serde_json::from_str::<ModelMeta>(&t).ok())
                        .is_some_and(|m| m.settings != ModelSettings::default());
                    if changed {
                        p.items += 1;
                        p.metas.push(meta);
                    }
                    continue;
                }
                for n in names(&dir) {
                    if MODEL_FILES.iter().any(|base| is_own(&n, base)) {
                        match own_file(&dir, &n) {
                            Some(f) => p.files.push(f),
                            None => p.kept.push(note(&dir.join(&n), "unexpected folder")),
                        }
                    } else {
                        p.kept
                            .push(note(&dir.join(&n), "unknown file in a model folder"));
                    }
                }
                if !staging {
                    p.items += 1;
                }
                p.dirs.push(dir);
            }
        }
        Target::Cache => {
            let dir = layout
                .cache_dir
                .clone()
                .unwrap_or_else(|| root.join("cache"));
            if !enter(&mut p, dir) {
                return p;
            }
            let (files, entries) = cache::own_files(&p.dir);
            p.files = files;
            p.items = entries;
        }
        Target::SharedModels => {
            let wanted: Vec<&str> = [
                (!layout.hubert_explicit).then_some("hubert_base.pt"),
                (!layout.rmvpe_explicit).then_some("rmvpe.pt"),
                (!layout.astraf0_explicit).then_some("astraf0.pt"),
            ]
            .into_iter()
            .flatten()
            .collect();
            if wanted.len() < 3 {
                p.note = Some(
                    "the location is given with --hubert / --rmvpe / --astraf0; those files are not touched"
                        .into(),
                );
            }
            if !enter(&mut p, root.join("shared")) {
                return p;
            }
            for base in &wanted {
                if let Some(f) = own_file(&p.dir, base) {
                    p.items += 1;
                    p.files.push(f);
                }
                for suffix in [".sha256", ".part"] {
                    p.files.extend(own_file(&p.dir, &format!("{base}{suffix}")));
                }
            }
            // すべて明示されているときは、取得のロックにも触らない
            if !wanted.is_empty() {
                p.files.extend(own_file(&p.dir, ".download.lock"));
            }
            // ContentVec 以外の特徴抽出モデル (shared/embedders/。場所の明示はできないので、常に対象)。
            // リンクになっているフォルダの中には入らない
            let embedders = p.dir.join("embedders");
            if fs::symlink_metadata(&embedders).is_ok_and(|m| m.is_dir()) {
                for spec in crate::shared::embedder_specs() {
                    let base = format!("{}.bin", spec.name);
                    if let Some(f) = own_file(&embedders, &base) {
                        p.items += 1;
                        p.files.push(f);
                    }
                    for suffix in [".sha256", ".part"] {
                        p.files
                            .extend(own_file(&embedders, &format!("{base}{suffix}")));
                    }
                }
                p.files.extend(own_file(&embedders, ".download.lock"));
            }
            // 因果的 HuBERT (shared/causal_hubert/)。場所を明示したファイルは別の場所にあるので、ここには無い
            let causal = p.dir.join("causal_hubert");
            if fs::symlink_metadata(&causal).is_ok_and(|m| m.is_dir()) {
                for spec in crate::shared::causal_hubert_specs() {
                    let Some(base) = Path::new(spec.file).file_name().and_then(|n| n.to_str())
                    else {
                        continue;
                    };
                    if let Some(f) = own_file(&causal, base) {
                        p.items += 1;
                        p.files.push(f);
                    }
                    for suffix in [".sha256", ".part"] {
                        p.files
                            .extend(own_file(&causal, &format!("{base}{suffix}")));
                    }
                }
                p.files.extend(own_file(&causal, ".download.lock"));
            }
        }
        Target::GpuRuntime => {
            if !enter(&mut p, root.join("runtime").join("tensorrt")) {
                return p;
            }
            // ライブラリ、許諾の文書、取り出しの印、取り出しかけのファイル
            for n in names(&p.dir) {
                let own = n == "installed"
                    || n.starts_with("lib") && n.contains(".so")
                    || n.starts_with("LICENSE-") && n.ends_with(".txt");
                if own {
                    p.files.extend(own_file(&p.dir, &n));
                }
            }
            p.items = p
                .files
                .iter()
                .filter(|f| {
                    let n = f.0.to_string_lossy();
                    n.contains(".so") && !n.ends_with(".part")
                })
                .count() as u64;
            // 取得の途中の wheel (`tmp/gpu-runtime/` の直下。フォルダ自体は残す)
            let staging = root.join("tmp").join("gpu-runtime");
            if real_dir(&staging) == Ok(true) {
                for n in names(&staging) {
                    if n.ends_with(".whl") || n.ends_with(".whl.part") {
                        p.files.extend(own_file(&staging, &n));
                    }
                }
            }
        }
        Target::Tls => {
            if !enter(&mut p, root.join("tls")) {
                return p;
            }
            for n in TLS_FILES {
                p.files.extend(own_file(&p.dir, n));
            }
            p.items = p.files.len() as u64;
        }
        Target::Logs => {
            let dir = layout.log_dir.clone().unwrap_or_else(|| root.join("logs"));
            if !enter(&mut p, dir) {
                return p;
            }
            // 現行 (`vcclient-server.log`) と古い世代 (`.log.<番号>`)
            for n in names(&p.dir) {
                let own = n == crate::logging::FILE_NAME
                    || n.strip_prefix(crate::logging::FILE_NAME)
                        .and_then(|r| r.strip_prefix('.'))
                        .is_some_and(|r| {
                            !r.is_empty() && r.len() <= 2 && r.bytes().all(|b| b.is_ascii_digit())
                        });
                if own {
                    p.files.extend(own_file(&p.dir, &n));
                }
            }
            p.items = p.files.len() as u64;
        }
    }
    p
}

/// `tmp/` の、中断されたアップロード。
fn tmp_files(layout: &Layout) -> Vec<(PathBuf, u64)> {
    let dir = layout.data_dir.join("tmp");
    if real_dir(&dir) != Ok(true) {
        return Vec::new();
    }
    let mut out: Vec<(PathBuf, u64)> = names(&dir)
        .iter()
        .filter(|n| n.starts_with("upload-"))
        .filter_map(|n| own_file(&dir, n))
        .collect();
    // サンプルモデルの取得の途中のファイル (`tmp/sample-<id>/` の直下。フォルダ自体は残す)
    for n in names(&dir).iter().filter(|n| n.starts_with("sample-")) {
        let sub = dir.join(n);
        if real_dir(&sub) == Ok(true) {
            out.extend(names(&sub).iter().filter_map(|f| own_file(&sub, f)));
        }
    }
    out
}

fn info(target: Target, p: &Plan) -> TargetInfo {
    TargetInfo {
        target,
        path: p.dir.display().to_string(),
        files: p.files.len() as u64,
        bytes: p.files.iter().map(|f| f.1).sum(),
        items: p.items,
        note: p.note.clone(),
    }
}

/// データディレクトリ直下の、このプログラムが使う名前。
fn own_top_level(name: &str) -> bool {
    matches!(
        name,
        "models" | "cache" | "shared" | "runtime" | "tls" | "tmp" | "logs"
    ) || is_own(name, "settings.json")
        || is_own(name, "build_times.json")
}

/// 区分ごとの使用量と、置き場。
pub fn usage(layout: &Layout) -> StorageInfo {
    let mut kept = Vec::new();
    let targets = Target::ALL
        .into_iter()
        .map(|t| {
            let p = plan(layout, t);
            kept.extend(p.kept.iter().cloned());
            info(t, &p)
        })
        .collect();
    StorageInfo {
        data_dir: layout.data_dir.display().to_string(),
        targets,
        tmp_bytes: tmp_files(layout).iter().map(|f| f.1).sum(),
        other: names(&layout.data_dir)
            .into_iter()
            .filter(|n| !own_top_level(n))
            .collect(),
        kept,
    }
}

/// 選んだ区分を初期化する。**呼び出し側が、先に変換を止めてエンジンを放しておくこと** (サーバの中からは
/// `ServerCore::reset` を使う。これは、サーバが動いていないとき用の入口でもある)。
pub fn reset(layout: &Layout, targets: &BTreeSet<Target>) -> ResetReport {
    let mut report = ResetReport {
        done: Vec::new(),
        freed_bytes: 0,
        kept: Vec::new(),
        failed: Vec::new(),
    };
    // 消す前に、置き場がデータディレクトリ (キャッシュは指定の置き場) の中に収まっていることを確かめる
    let inside = |file: &Path, base: &Path| -> bool {
        match (file.parent().map(fs::canonicalize), fs::canonicalize(base)) {
            (Some(Ok(parent)), Ok(base)) => parent.starts_with(base),
            _ => false,
        }
    };
    let remove = |files: &[(PathBuf, u64)], base: &Path, failed: &mut Vec<Note>| -> (u64, u64) {
        let (mut count, mut bytes) = (0, 0);
        for (path, size) in files {
            if !inside(path, base) {
                failed.push(note(path, "outside of the data directory (not removed)"));
                continue;
            }
            match fs::remove_file(path) {
                Ok(()) => {
                    count += 1;
                    bytes += size;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => failed.push(note(path, &e.to_string())),
            }
        }
        (count, bytes)
    };
    for &target in targets {
        let p = plan(layout, target);
        let base = if matches!(target, Target::Cache | Target::Logs) {
            p.dir.clone()
        } else {
            layout.data_dir.clone()
        };
        let (files, bytes) = remove(&p.files, &base, &mut report.failed);
        let mut items = p.items;
        for meta in &p.metas {
            let done = inside(meta, &base)
                && fs::read_to_string(meta)
                    .ok()
                    .and_then(|t| serde_json::from_str::<ModelMeta>(&t).ok())
                    .is_some_and(|mut m| {
                        m.settings = ModelSettings::default();
                        write_atomic(meta, &serde_json::to_vec_pretty(&m).unwrap()).is_ok()
                    });
            if !done {
                items -= 1;
                report
                    .failed
                    .push(note(meta, "could not rewrite the settings"));
            }
        }
        for dir in &p.dirs {
            // 空のときだけ消える (見知らぬファイルが残っていれば、フォルダごと残る)
            if inside(&dir.join("x"), &base) {
                let _ = fs::remove_dir(dir);
            }
        }
        report.freed_bytes += bytes;
        report.kept.extend(p.kept.iter().cloned());
        report.done.push(TargetInfo {
            target,
            path: p.dir.display().to_string(),
            files,
            bytes,
            items,
            note: p.note.clone(),
        });
    }
    let (_, bytes) = remove(&tmp_files(layout), &layout.data_dir, &mut report.failed);
    report.freed_bytes += bytes;
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "server-core-reset-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn put(path: &Path, bytes: usize) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, vec![7u8; bytes]).unwrap();
    }

    fn meta(id: &str, pitch: i32) -> String {
        let mut m: serde_json::Value = serde_json::json!({
            "id": id, "name": id, "sample_rate": 40000, "has_f0": true, "n_speakers": 1,
            "file_bytes": 100, "created_unix": 1,
        });
        let mut s = serde_json::to_value(ModelSettings::default()).unwrap();
        s["pitch_shift"] = pitch.into();
        m["settings"] = s;
        m.to_string()
    }

    /// 自分のもの一式 + 見知らぬものを置く。
    fn populate(d: &Path) {
        put(&d.join("settings.json"), 50);
        put(&d.join("settings.json.tmp-12-345"), 5);
        fs::create_dir_all(d.join("models/voice-a")).unwrap();
        fs::write(d.join("models/voice-a/meta.json"), meta("voice-a", 5)).unwrap();
        put(&d.join("models/voice-a/model.pth"), 100);
        put(&d.join("models/voice-a/model.index"), 30);
        put(&d.join("models/voice-a/icon"), 10);
        fs::create_dir_all(d.join("models/voice-b")).unwrap();
        fs::write(d.join("models/voice-b/meta.json"), meta("voice-b", 0)).unwrap();
        put(&d.join("models/voice-b/model.pth"), 100);
        put(&d.join("models/voice-b/notes.txt"), 3); // モデルのフォルダの中の見知らぬファイル
        put(&d.join("models/not-a-model/readme.txt"), 4); // meta.json が無い
        put(&d.join("models/.import-1-2/model.pth"), 9); // 取り込みの残骸
        put(&d.join("models/stray.bin"), 2);
        put(&d.join("cache/single-0123456789abcdef.plan"), 1000);
        put(&d.join("cache/single-0123456789abcdef.rtcache"), 10);
        put(&d.join("cache/cache_index.json"), 2);
        put(&d.join("cache/other.bin"), 6);
        put(&d.join("shared/hubert_base.pt"), 300);
        put(&d.join("shared/hubert_base.pt.sha256"), 70);
        put(&d.join("shared/rmvpe.pt.part"), 40);
        put(&d.join("shared/.download.lock"), 1);
        put(&d.join("shared/mine.pt"), 8);
        put(&d.join("shared/causal_hubert/contentvec_causal_2a.pt"), 90);
        put(
            &d.join("shared/causal_hubert/contentvec_causal_2a.pt.sha256"),
            70,
        );
        put(
            &d.join("shared/causal_hubert/contentvec_causal_2a.pt.part"),
            30,
        );
        put(&d.join("shared/causal_hubert/mine.pt"), 8);
        put(&d.join("tls/cert.pem"), 20);
        put(&d.join("tls/key.pem"), 20);
        put(&d.join("tls/info.txt"), 5);
        put(&d.join("tls/my-ca.pem"), 5);
        put(&d.join("logs/vcclient-server.log"), 60);
        put(&d.join("logs/vcclient-server.log.1"), 70);
        put(&d.join("logs/vcclient-server.log.bak"), 3);
        put(&d.join("logs/other.log"), 3);
        put(&d.join("tmp/upload-1-2"), 11);
        put(&d.join("tmp/keep.txt"), 1);
        // ほかのソフトのもの
        put(&d.join("third-party-wheels/pkg/a.whl"), 123);
        put(&d.join("notes.txt"), 1);
    }

    const FOREIGN: [&str; 12] = [
        "logs/vcclient-server.log.bak",
        "logs/other.log",
        "third-party-wheels/pkg/a.whl",
        "notes.txt",
        "models/not-a-model/readme.txt",
        "models/stray.bin",
        "models/voice-b/notes.txt",
        "cache/other.bin",
        "shared/mine.pt",
        "shared/causal_hubert/mine.pt",
        "tls/my-ca.pem",
        "tmp/keep.txt",
    ];

    #[test]
    fn names_and_targets() {
        assert!(is_own("settings.json", "settings.json"));
        assert!(is_own("meta.json.tmp-12-99", "meta.json"));
        assert!(!is_own("meta.json.bak", "meta.json"));
        assert!(!is_own("meta.json.tmp-", "meta.json"));
        assert!(!is_own("meta.json.tmp-../x", "meta.json"));
        assert_eq!(parse_targets(&["all"]).unwrap().len(), 8);
        assert_eq!(
            parse_targets(&["cache", "tls", "cache"])
                .unwrap()
                .into_iter()
                .collect::<Vec<_>>(),
            vec![Target::Cache, Target::Tls]
        );
        assert!(parse_targets(&["everything"]).is_err());
        assert!(parse_targets::<&str>(&[]).is_err());
        for t in Target::ALL {
            assert_eq!(Target::from_name(t.name()), Some(t));
            assert_eq!(
                serde_json::to_value(t).unwrap(),
                serde_json::json!(t.name())
            );
        }
    }

    #[test]
    fn usage_counts_only_own_files() {
        let d = dir("usage");
        populate(&d);
        let u = usage(&Layout::new(&d));
        let of = |t: Target| u.targets.iter().find(|x| x.target == t).unwrap().clone();
        assert_eq!(
            (of(Target::Settings).files, of(Target::Settings).bytes),
            (2, 55)
        );
        // voice-a の 4 ファイル + voice-b の 2 ファイル + 取り込みの残骸 1。モデルは 2 個
        let m = of(Target::Models);
        assert_eq!((m.files, m.items, m.bytes > 240), (7, 2, true), "{m:?}");
        // 既定値でない設定を持つのは voice-a だけ
        assert_eq!(of(Target::ModelSettings).items, 1);
        let c = of(Target::Cache);
        assert_eq!((c.files, c.bytes, c.items), (3, 1012, 1));
        let s = of(Target::SharedModels);
        assert_eq!((s.files, s.bytes, s.items), (7, 601, 2));
        assert_eq!((of(Target::Tls).files, of(Target::Tls).bytes), (3, 45));
        assert_eq!((of(Target::Logs).files, of(Target::Logs).bytes), (2, 130));
        assert_eq!(u.tmp_bytes, 11);
        assert_eq!(u.other, vec!["notes.txt", "third-party-wheels"]);
        assert!(u.kept.iter().any(|k| k.path.ends_with("not-a-model")));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn each_target_removes_only_its_own_files() {
        for target in Target::ALL {
            let d = dir(target.name());
            populate(&d);
            let before = usage(&Layout::new(&d));
            let r = reset(&Layout::new(&d), &BTreeSet::from([target]));
            assert!(r.failed.is_empty(), "{target:?}: {:?}", r.failed);
            let after = usage(&Layout::new(&d));
            for t in Target::ALL {
                let (b, a) = (
                    before.targets.iter().find(|x| x.target == t).unwrap(),
                    after.targets.iter().find(|x| x.target == t).unwrap(),
                );
                if t == target {
                    if t != Target::ModelSettings {
                        assert_eq!(a.files, 0, "{t:?} is emptied");
                    }
                    assert_eq!(a.items, 0, "{t:?} has nothing left");
                } else if !matches!(
                    (target, t),
                    // モデルを消せば設定も無くなる。設定を書き直せば meta.json の大きさが変わる
                    (Target::Models, Target::ModelSettings)
                        | (Target::ModelSettings, Target::Models)
                ) {
                    assert_eq!(a, b, "{t:?} is untouched by a reset of {target:?}");
                }
            }
            assert_eq!(r.done.len(), 1);
            assert_eq!(r.done[0].files, {
                let b = before.targets.iter().find(|x| x.target == target).unwrap();
                b.files
            });
            for f in FOREIGN {
                assert!(d.join(f).is_file(), "{f} survives a reset of {target:?}");
            }
            // tmp の残骸は毎回消える
            assert!(!d.join("tmp/upload-1-2").exists());
            assert_eq!(after.tmp_bytes, 0);
            let _ = fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn model_settings_are_rewritten_and_models_stay() {
        let d = dir("model-settings");
        populate(&d);
        let r = reset(&Layout::new(&d), &BTreeSet::from([Target::ModelSettings]));
        assert_eq!(
            (r.done[0].items, r.done[0].files, r.freed_bytes),
            (1, 0, 11)
        );
        let m: ModelMeta =
            serde_json::from_str(&fs::read_to_string(d.join("models/voice-a/meta.json")).unwrap())
                .unwrap();
        assert_eq!(m.settings, ModelSettings::default());
        assert_eq!(m.name, "voice-a");
        assert!(d.join("models/voice-a/model.pth").is_file());
        assert!(d.join("models/voice-a/model.index").is_file());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn all_keeps_foreign_files_and_folders() {
        let d = dir("all");
        populate(&d);
        let r = reset(&Layout::new(&d), &parse_targets(&["all"]).unwrap());
        assert!(r.failed.is_empty(), "{:?}", r.failed);
        for f in FOREIGN {
            assert!(d.join(f).is_file(), "{f} survives");
        }
        // モデルのフォルダ: 空になったものは消え、見知らぬファイルが残ったものはフォルダごと残る
        assert!(!d.join("models/voice-a").exists());
        assert!(!d.join("models/.import-1-2").exists());
        assert!(d.join("models/voice-b").is_dir());
        assert!(!d.join("models/voice-b/model.pth").exists());
        assert!(!d.join("settings.json").exists());
        assert!(!d.join("shared/hubert_base.pt").exists());
        assert!(!d.join("shared/.download.lock").exists());
        assert!(!d.join("tls/key.pem").exists());
        assert!(!d.join("cache/cache_index.json").exists());
        // 置き場のフォルダ自体は残す
        for sub in ["models", "cache", "shared", "tls", "logs", "tmp"] {
            assert!(d.join(sub).is_dir());
        }
        assert!(r.kept.iter().any(|k| k.path.ends_with("notes.txt")));
        assert!(r.kept.iter().any(|k| k.path.ends_with("not-a-model")));
        assert!(r.kept.iter().any(|k| k.path.ends_with("stray.bin")));
        assert!(r.freed_bytes > 1900, "{}", r.freed_bytes);
        // 2 回目は何も消さない
        let again = reset(&Layout::new(&d), &parse_targets(&["all"]).unwrap());
        assert_eq!(again.freed_bytes, 0);
        assert!(again.done.iter().all(|t| t.files == 0 && t.items == 0));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn explicit_shared_models_are_not_touched() {
        let d = dir("explicit");
        populate(&d);
        put(&d.join("shared/rmvpe.pt"), 200);
        let mut layout = Layout::new(&d);
        layout.hubert_explicit = true;
        let r = reset(&layout, &BTreeSet::from([Target::SharedModels]));
        assert!(d.join("shared/hubert_base.pt").is_file());
        assert!(d.join("shared/hubert_base.pt.sha256").is_file());
        assert!(!d.join("shared/rmvpe.pt").exists());
        assert!(!d.join("shared/rmvpe.pt.part").exists());
        assert!(r.done[0].note.is_some());
        layout.rmvpe_explicit = true;
        layout.astraf0_explicit = true;
        put(&d.join("shared/rmvpe.pt"), 200);
        put(&d.join("shared/.download.lock"), 1);
        let r = reset(&layout, &BTreeSet::from([Target::SharedModels]));
        assert_eq!(r.done[0].files, 0);
        assert!(d.join("shared/rmvpe.pt").is_file());
        assert!(d.join("shared/.download.lock").is_file());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn external_cache_dir_is_cleaned_by_name_only() {
        let d = dir("cache-data");
        let c = dir("cache-ext");
        populate(&d);
        put(&c.join("synth-00000000000000aa.plan"), 64);
        put(&c.join("unrelated.plan"), 5);
        let mut layout = Layout::new(&d);
        layout.cache_dir = Some(c.clone());
        let r = reset(&layout, &BTreeSet::from([Target::Cache]));
        assert_eq!((r.done[0].files, r.done[0].bytes), (1, 64));
        assert!(c.join("unrelated.plan").is_file());
        // 指定の置き場を使っているときは、データディレクトリの cache/ には触らない
        assert!(d.join("cache/single-0123456789abcdef.plan").is_file());
        let _ = fs::remove_dir_all(&d);
        let _ = fs::remove_dir_all(&c);
    }

    #[cfg(unix)]
    #[test]
    fn symbolic_links_are_not_followed() {
        use std::os::unix::fs::symlink;
        let d = dir("links");
        let outside = dir("links-outside");
        populate(&d);
        // 外にある「モデルらしいフォルダ」と設定ファイル
        fs::create_dir_all(outside.join("voice-x")).unwrap();
        fs::write(outside.join("voice-x/meta.json"), meta("voice-x", 3)).unwrap();
        put(&outside.join("voice-x/model.pth"), 50);
        put(&outside.join("cert.pem"), 9);
        put(&outside.join("real-settings.json"), 9);
        // モデル置き場の中のリンク (フォルダへ)、tls がリンク、モデルのフォルダの中のファイルがリンク、settings.json がリンク
        symlink(outside.join("voice-x"), d.join("models/voice-x")).unwrap();
        fs::remove_dir_all(d.join("tls")).unwrap();
        symlink(&outside, d.join("tls")).unwrap();
        fs::remove_file(d.join("models/voice-a/model.pth")).unwrap();
        symlink(
            outside.join("voice-x/model.pth"),
            d.join("models/voice-a/model.pth"),
        )
        .unwrap();
        fs::remove_file(d.join("settings.json")).unwrap();
        symlink(outside.join("real-settings.json"), d.join("settings.json")).unwrap();
        let u = usage(&Layout::new(&d));
        assert!(
            u.targets
                .iter()
                .find(|t| t.target == Target::Tls)
                .unwrap()
                .note
                .is_some()
        );
        let r = reset(&Layout::new(&d), &parse_targets(&["all"]).unwrap());
        assert!(r.failed.is_empty(), "{:?}", r.failed);
        // リンク先は何も消えていない
        assert!(outside.join("voice-x/meta.json").is_file());
        assert!(outside.join("voice-x/model.pth").is_file());
        assert!(outside.join("cert.pem").is_file());
        assert!(outside.join("real-settings.json").is_file());
        // フォルダへのリンクは残る (たどらない)。ファイルのリンクは、リンクだけが消える
        assert!(fs::symlink_metadata(d.join("models/voice-x")).is_ok());
        assert!(fs::symlink_metadata(d.join("tls")).is_ok());
        assert!(fs::symlink_metadata(d.join("settings.json")).is_err());
        assert!(!d.join("models/voice-a").exists());
        assert!(r.kept.iter().any(|k| k.path.ends_with("voice-x")));
        assert!(r.kept.iter().any(|k| k.path.ends_with("tls")));
        let _ = fs::remove_dir_all(&d);
        let _ = fs::remove_dir_all(&outside);
    }

    /// 消せないファイル (Unix: 書き込めないフォルダの中。Windows: 開いたままのファイル) は、止まらずに failed に並ぶ。
    #[test]
    fn files_that_cannot_be_removed_are_reported() {
        let d = dir("locked");
        populate(&d);
        #[cfg(unix)]
        let restore = {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(d.join("tls"), fs::Permissions::from_mode(0o555)).unwrap();
            // root で動かしている場合は権限が効かないので、確かめない
            let effective = fs::remove_file(d.join("tls/my-ca.pem")).is_err();
            if !effective {
                put(&d.join("tls/my-ca.pem"), 5);
            }
            effective
        };
        #[cfg(windows)]
        let _open = {
            use std::os::windows::fs::OpenOptionsExt;
            // 共有なしで開く (削除を許さない)
            fs::OpenOptions::new()
                .read(true)
                .share_mode(0)
                .open(d.join("tls/cert.pem"))
                .unwrap()
        };
        #[cfg(windows)]
        let restore = true;
        let r = reset(
            &Layout::new(&d),
            &parse_targets(&["tls", "settings"]).unwrap(),
        );
        if restore {
            assert!(!r.failed.is_empty());
            assert!(r.failed.iter().all(|f| f.path.contains("tls")));
            assert!(d.join("tls/cert.pem").is_file());
        }
        // ほかの区分は続けて処理される
        assert!(!d.join("settings.json").exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(d.join("tls"), fs::Permissions::from_mode(0o755)).unwrap();
        }
        #[cfg(windows)]
        drop(_open);
        let _ = fs::remove_dir_all(&d);
    }

    /// 区切り文字: 置き場は `Path::join` で作る (Windows では `\`)。報告のパスは OS の表記のまま。
    #[test]
    fn paths_use_the_native_separator() {
        let d = dir("sep");
        populate(&d);
        let u = usage(&Layout::new(&d));
        let models = u
            .targets
            .iter()
            .find(|t| t.target == Target::Models)
            .unwrap();
        assert_eq!(PathBuf::from(&models.path), d.join("models"));
        assert!(models.path.contains(std::path::MAIN_SEPARATOR));
        let _ = fs::remove_dir_all(&d);
    }
}
