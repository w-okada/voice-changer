//! GPU バックエンドのコンパイル結果 (キャッシュ) の掃除。
//!
//! いまファイルのキャッシュを持つのは TensorRT だけ (DirectML は持たない。Metal は OS が管理するシェーダキャッシュだけで、触らない)。
//! TensorRT のエンジンは、キャッシュディレクトリの直下に `<グラフ名>-<16 桁の 16 進>.plan` (コンパイル済みのプラン) と
//! `<同じ名前>.rtcache` (実行時にコンパイルしたカーネル) を置く。16 進の部分は、モデルファイルの中身の指紋・長さ・精度・話者・
//! TensorRT の版などのハッシュ (`f0` だけはグラフの構造と定数のハッシュ)。グラフ名は `hubert` / `rmvpe` (声のモデルによらない。長さごとに 1 つで、モデル間で共通)、`f0` / `synth` (声のモデルごと)。
//! `single` と `rmvpe+f0` は、いまのエンジンは作らないが、古い版が残したファイルとして掃除の対象にする。
//!
//! 掃除の規則:
//! - 対象は**キャッシュディレクトリの直下にある、上の命名規則に合う通常ファイルだけ** (シンボリックリンクはたどらない。
//!   サブディレクトリや、名前の合わないファイルには触らない)。
//! - 「最後に使った時刻」はファイルの更新時刻 (mtime)。エンジンは、プランを読み込むたびに mtime を今にする (atime には頼らない)。
//! - 上限を超えたら、使用中でないものを古い順に消す。プランと rtcache は同じ名前の組で一緒に消す。
//! - どのモデルが使ったかは、同じディレクトリの `cache_index.json` に記録する (モデル削除のときに、そのモデルだけが使っていた
//!   ものを消すため)。この索引は手がかりで、失われても掃除は動く。
//! - ほかのプロセスが同じディレクトリを使っていても壊れない: 書き込みは一時ファイル + rename、消されたプランは次に必要に
//!   なったときに作り直される (読み込みに失敗したプランも、エンジンが消して作り直す)。
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

const INDEX_FILE: &str = "cache_index.json";
/// 書きかけの一時ファイル (`….tmp…`) は、これより古ければ残骸として消す。
const STALE_TMP: Duration = Duration::from_secs(3600);

/// キャッシュの 1 構成 (プラン + rtcache の組)。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CacheEntry {
    /// 組の名前 (`single-0123456789abcdef`)。
    pub name: String,
    pub backend: &'static str,
    pub bytes: u64,
    /// 最後に使った時刻 (UNIX 秒)。
    pub last_used: u64,
    pub in_use: bool,
    /// 使ったことのあるモデル (索引に記録があるものだけ)。
    pub models: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct BackendUsage {
    pub bytes: u64,
    pub entries: usize,
}

/// `GET /cache` の内容。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CacheInfo {
    pub dir: PathBuf,
    /// 上限 (バイト)。
    pub max_bytes: u64,
    pub total_bytes: u64,
    pub in_use_bytes: u64,
    pub backends: BTreeMap<&'static str, BackendUsage>,
    pub entries: Vec<CacheEntry>,
}

/// 掃除の結果。
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Removed {
    pub entries: Vec<String>,
    pub bytes: u64,
}

#[derive(Default, Serialize, Deserialize)]
struct Index {
    /// 組の名前 → 使ったモデルの ID。
    models: BTreeMap<String, BTreeSet<String>>,
}

/// 命名規則に合うファイル名を (組の名前, 一時ファイルか) に分ける。合わなければ None。
fn parse_name(file: &str) -> Option<(&str, bool)> {
    let (stem, rest) = file.split_once('.')?;
    let (graph, hex) = stem.rsplit_once('-')?;
    if !matches!(
        graph,
        "single" | "hubert" | "rmvpe+f0" | "synth" | "rmvpe" | "f0"
    ) || hex.len() != 16
        || !hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return None;
    }
    match rest {
        "plan" | "rtcache" => Some((stem, false)),
        _ => {
            let tmp = rest
                .strip_prefix("plan.tmp")
                .or_else(|| rest.strip_prefix("rtcache.tmp"))?;
            tmp.bytes()
                .all(|b| b.is_ascii_digit() || b == b'-')
                .then_some((stem, true))
        }
    }
}

struct File {
    path: PathBuf,
    entry: String,
    tmp: bool,
    bytes: u64,
    modified: SystemTime,
}

/// ディレクトリ直下の、命名規則に合う通常ファイル。
fn scan(dir: &Path) -> Vec<File> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return out;
    };
    for e in rd.flatten() {
        let name = e.file_name();
        let Some((entry, tmp)) = name.to_str().and_then(parse_name) else {
            continue;
        };
        // symlink_metadata: リンクはたどらない。通常ファイルだけ
        let Ok(md) = std::fs::symlink_metadata(e.path()) else {
            continue;
        };
        if !md.file_type().is_file() {
            continue;
        }
        out.push(File {
            path: e.path(),
            entry: entry.to_string(),
            tmp,
            bytes: md.len(),
            modified: md.modified().unwrap_or(SystemTime::UNIX_EPOCH),
        });
    }
    out
}

fn load_index(dir: &Path) -> Index {
    std::fs::read(dir.join(INDEX_FILE))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

fn save_index(dir: &Path, index: &Index) {
    if let Ok(text) = serde_json::to_vec(index) {
        let tmp = dir.join(format!("{INDEX_FILE}.tmp{}", std::process::id()));
        if std::fs::write(&tmp, text).is_ok()
            && std::fs::rename(&tmp, dir.join(INDEX_FILE)).is_err()
        {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

fn secs(t: SystemTime) -> u64 {
    t.duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// 組ごとにまとめる (名前順)。
fn entries(dir: &Path, in_use: &HashSet<String>, index: &Index) -> Vec<(CacheEntry, Vec<PathBuf>)> {
    let mut map: BTreeMap<String, (CacheEntry, Vec<PathBuf>)> = BTreeMap::new();
    for f in scan(dir) {
        if f.tmp {
            continue;
        }
        let slot = map.entry(f.entry.clone()).or_insert_with(|| {
            (
                CacheEntry {
                    in_use: in_use.contains(&f.entry),
                    models: index
                        .models
                        .get(&f.entry)
                        .map(|m| m.iter().cloned().collect())
                        .unwrap_or_default(),
                    name: f.entry.clone(),
                    backend: "tensorrt",
                    bytes: 0,
                    last_used: 0,
                },
                Vec::new(),
            )
        });
        slot.0.bytes += f.bytes;
        slot.0.last_used = slot.0.last_used.max(secs(f.modified));
        slot.1.push(f.path);
    }
    map.into_values().collect()
}

fn remove(list: Vec<(CacheEntry, Vec<PathBuf>)>, dir: &Path) -> Removed {
    let mut removed = Removed::default();
    let mut index = load_index(dir);
    for (e, paths) in list {
        for p in paths {
            // 消せなくても (ほかのプロセスが先に消した等) 続ける
            let _ = std::fs::remove_file(p);
        }
        index.models.remove(&e.name);
        removed.bytes += e.bytes;
        removed.entries.push(e.name);
    }
    if !removed.entries.is_empty() {
        save_index(dir, &index);
    }
    removed
}

pub fn info(dir: &Path, max_bytes: u64, in_use: &HashSet<String>) -> CacheInfo {
    let list: Vec<CacheEntry> = entries(dir, in_use, &load_index(dir))
        .into_iter()
        .map(|e| e.0)
        .collect();
    let mut backends: BTreeMap<&'static str, BackendUsage> = BTreeMap::new();
    for e in &list {
        let b = backends.entry(e.backend).or_default();
        b.bytes += e.bytes;
        b.entries += 1;
    }
    CacheInfo {
        dir: dir.to_path_buf(),
        max_bytes,
        total_bytes: list.iter().map(|e| e.bytes).sum(),
        in_use_bytes: list.iter().filter(|e| e.in_use).map(|e| e.bytes).sum(),
        backends,
        entries: list,
    }
}

/// エンジンを作る直前の状態 (ファイル → 更新時刻)。作った直後に [`mark_used`] に渡す。
pub struct Snapshot(std::collections::HashMap<PathBuf, SystemTime>);

pub fn snapshot(dir: &Path) -> Snapshot {
    Snapshot(
        scan(dir)
            .into_iter()
            .map(|f| (f.path, f.modified))
            .collect(),
    )
}

/// `before` のあとで作られた / 更新時刻が変わった (= エンジンが書いた、または読み込んで時刻を更新した) 組を返し、
/// `model` が使ったものとして索引に記録する。時計の比較ではなく前後の差で見る (直前の構築で書かれたものを巻き込まない)。
pub fn mark_used(dir: &Path, before: &Snapshot, model: &str) -> HashSet<String> {
    let used: HashSet<String> = scan(dir)
        .into_iter()
        .filter(|f| !f.tmp && before.0.get(&f.path) != Some(&f.modified))
        .map(|f| f.entry)
        .collect();
    if !used.is_empty() {
        let mut index = load_index(dir);
        let mut changed = false;
        for e in &used {
            changed |= index
                .models
                .entry(e.clone())
                .or_default()
                .insert(model.to_string());
        }
        if changed {
            save_index(dir, &index);
        }
    }
    used
}

/// 上限に収まるまで、使用中でない組を古い順に消す。古い一時ファイルの残骸も消す。
pub fn enforce(dir: &Path, max_bytes: u64, in_use: &HashSet<String>) -> Removed {
    let now = SystemTime::now();
    for f in scan(dir) {
        if f.tmp && now.duration_since(f.modified).is_ok_and(|d| d > STALE_TMP) {
            let _ = std::fs::remove_file(f.path);
        }
    }
    let mut list = entries(dir, in_use, &load_index(dir));
    let mut total: u64 = list.iter().map(|e| e.0.bytes).sum();
    list.sort_by_key(|e| e.0.last_used);
    let mut victims = Vec::new();
    for e in list {
        if total <= max_bytes {
            break;
        }
        if e.0.in_use {
            continue;
        }
        total -= e.0.bytes;
        victims.push(e);
    }
    remove(victims, dir)
}

/// 使用中でない組をすべて消す。
pub fn clear(dir: &Path, in_use: &HashSet<String>) -> Removed {
    let list = entries(dir, in_use, &load_index(dir))
        .into_iter()
        .filter(|e| !e.0.in_use)
        .collect();
    remove(list, dir)
}

/// 初期化用: このディレクトリの直下にある、このプログラムのファイルすべて (命名規則に合う通常ファイルと書きかけ、索引と
/// その書きかけ) と、組の数。使用中かどうかは見ない (呼び出し側が、先にエンジンを放しておく)。
pub fn own_files(dir: &Path) -> (Vec<(PathBuf, u64)>, u64) {
    let scanned = scan(dir);
    let entries: BTreeSet<&str> = scanned
        .iter()
        .filter(|f| !f.tmp)
        .map(|f| f.entry.as_str())
        .collect();
    let count = entries.len() as u64;
    let mut files: Vec<(PathBuf, u64)> =
        scanned.iter().map(|f| (f.path.clone(), f.bytes)).collect();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let own = e.file_name().to_str().is_some_and(|n| {
                n == INDEX_FILE
                    || n.strip_prefix(INDEX_FILE)
                        .and_then(|r| r.strip_prefix(".tmp"))
                        .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
            });
            if own
                && let Ok(md) = std::fs::symlink_metadata(e.path())
                && md.file_type().is_file()
            {
                files.push((e.path(), md.len()));
            }
        }
    }
    files.sort();
    (files, count)
}

/// `model` だけが使っていた組 (索引に、そのモデルだけが記録されているもの) を消す。使用中のものは残す。
/// ほかのモデルも使った組 (共用の `hubert` など) は、索引から `model` を外すだけ。
pub fn remove_model(dir: &Path, model: &str, in_use: &HashSet<String>) -> Removed {
    let mut index = load_index(dir);
    let mut changed = false;
    for users in index.models.values_mut() {
        if users.len() > 1 {
            changed |= users.remove(model);
        }
    }
    if changed {
        save_index(dir, &index);
    }
    let list = entries(dir, in_use, &index)
        .into_iter()
        .filter(|e| !e.0.in_use && e.0.models.len() == 1 && e.0.models[0] == model)
        .collect();
    remove(list, dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        // テストのファイルはプロジェクトの中 (target/tmp) に置く
        let d = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp")
            .join(format!("cache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn put(d: &Path, file: &str, bytes: usize, age_secs: u64) {
        let p = d.join(file);
        std::fs::write(&p, vec![0u8; bytes]).unwrap();
        let t = SystemTime::now() - Duration::from_secs(age_secs);
        std::fs::File::options()
            .write(true)
            .open(&p)
            .unwrap()
            .set_modified(t)
            .unwrap();
    }
    fn names(d: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(d)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n != INDEX_FILE)
            .collect();
        v.sort();
        v
    }

    #[test]
    fn names_follow_the_rule() {
        assert_eq!(
            parse_name("single-0123456789abcdef.plan"),
            Some(("single-0123456789abcdef", false))
        );
        assert_eq!(
            parse_name("rmvpe+f0-0123456789abcdef.rtcache"),
            Some(("rmvpe+f0-0123456789abcdef", false))
        );
        assert_eq!(
            parse_name("rmvpe-0123456789abcdef.plan"),
            Some(("rmvpe-0123456789abcdef", false))
        );
        assert_eq!(
            parse_name("f0-0123456789abcdef.rtcache"),
            Some(("f0-0123456789abcdef", false))
        );
        assert_eq!(
            parse_name("synth-0123456789abcdef.plan.tmp123-4"),
            Some(("synth-0123456789abcdef", true))
        );
        for bad in [
            "single-0123456789abcdef.txt",
            "single-0123.plan",
            "other-0123456789abcdef.plan",
            "single-0123456789abcdeg.plan",
            "notes.plan",
            "cache_index.json",
            "single-0123456789abcdef.plan.tmp../x",
        ] {
            assert_eq!(parse_name(bad), None, "{bad}");
        }
    }

    #[test]
    fn oldest_unused_entries_go_first_and_other_files_stay() {
        let d = dir("lru");
        put(&d, "single-aaaaaaaaaaaaaaaa.plan", 1000, 300); // 最も古い
        put(&d, "single-aaaaaaaaaaaaaaaa.rtcache", 10, 300);
        put(&d, "single-bbbbbbbbbbbbbbbb.plan", 1000, 200); // 使用中
        put(&d, "single-cccccccccccccccc.plan", 1000, 100);
        put(&d, "hubert-dddddddddddddddd.plan", 1000, 10); // 最も新しい
        put(&d, "keep-me.txt", 5000, 900); // 規則に合わないので対象外
        put(&d, "single-eeeeeeeeeeeeeeee.plan.tmp1-0", 7, 7200); // 古い一時ファイル
        put(&d, "single-ffffffffffffffff.plan.tmp1-0", 7, 5); // 書きかけかもしれないので残す
        std::fs::create_dir(d.join("single-1111111111111111.plan")).unwrap(); // ディレクトリは対象外
        let in_use: HashSet<String> = ["single-bbbbbbbbbbbbbbbb".to_string()].into();
        let i = info(&d, 2500, &in_use);
        assert_eq!(
            (i.total_bytes, i.in_use_bytes, i.entries.len()),
            (4010, 1000, 4)
        );
        assert_eq!(
            i.backends["tensorrt"],
            BackendUsage {
                bytes: 4010,
                entries: 4
            }
        );
        // 上限 2500: a (最古) → まだ 3000 → b は使用中なので飛ばして c を消す
        let r = enforce(&d, 2500, &in_use);
        assert_eq!(
            r.entries,
            ["single-aaaaaaaaaaaaaaaa", "single-cccccccccccccccc"]
        );
        assert_eq!(r.bytes, 2010);
        assert_eq!(
            names(&d),
            [
                "hubert-dddddddddddddddd.plan",
                "keep-me.txt",
                "single-1111111111111111.plan",
                "single-bbbbbbbbbbbbbbbb.plan",
                "single-ffffffffffffffff.plan.tmp1-0",
            ]
        );
        // 上限 0 でも使用中は残る。全削除も同じ
        assert_eq!(enforce(&d, 0, &in_use).entries, ["hubert-dddddddddddddddd"]);
        assert!(clear(&d, &in_use).entries.is_empty());
        assert_eq!(
            clear(&d, &HashSet::new()).entries,
            ["single-bbbbbbbbbbbbbbbb"]
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn model_removal_takes_only_what_that_model_alone_used() {
        let d = dir("model");
        let before = snapshot(&d);
        put(&d, "hubert-aaaaaaaaaaaaaaaa.plan", 10, 5);
        put(&d, "synth-bbbbbbbbbbbbbbbb.plan", 10, 5);
        let used = mark_used(&d, &before, "m1");
        assert_eq!(used.len(), 2);
        // m2 は hubert (読み込み = mtime 更新) と自分の synth (新規) を使った。直前に書かれた m1 の synth は巻き込まない
        let before = snapshot(&d);
        put(&d, "hubert-aaaaaaaaaaaaaaaa.plan", 10, 0);
        put(&d, "synth-cccccccccccccccc.plan", 10, 0);
        put(&d, "old-file-is-not-marked", 1, 0);
        let used = mark_used(&d, &before, "m2");
        assert_eq!(
            used,
            [
                "hubert-aaaaaaaaaaaaaaaa".to_string(),
                "synth-cccccccccccccccc".to_string()
            ]
            .into()
        );
        let i = info(&d, 100, &used);
        assert_eq!(i.entries[0].models, ["m1", "m2"]);
        assert!(i.entries[0].in_use && !i.entries[1].in_use);
        // m1 を消す: m1 だけの synth は消え、共用の hubert は残る
        let r = remove_model(&d, "m1", &HashSet::new());
        assert_eq!(r.entries, ["synth-bbbbbbbbbbbbbbbb"]);
        // m2 を消す: 使用中のもの (synth-c) は残り、hubert は m2 だけのものになっていたので消える
        let in_use: HashSet<String> = ["synth-cccccccccccccccc".to_string()].into();
        assert_eq!(
            remove_model(&d, "m2", &in_use).entries,
            ["hubert-aaaaaaaaaaaaaaaa"]
        );
        assert_eq!(
            names(&d),
            ["old-file-is-not-marked", "synth-cccccccccccccccc.plan"]
        );
        std::fs::remove_dir_all(&d).unwrap();
    }
}
