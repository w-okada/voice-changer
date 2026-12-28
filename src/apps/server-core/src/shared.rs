//! 共用モデル (HuBERT と、音高の推定に使う AstraF0 / RMVPE) の用意。データディレクトリに無ければ、公式の配布元から取得する。
//!
//! - 起動時に取得するのは [`hubert_spec`] だけ。[`astraf0_spec`] と [`rmvpe_spec`] は、設定 (`f0_estimator`) で選ばれているほうを
//!   取得する ([`SharedModels::want_f0`])。
//! - ContentVec 以外の特徴抽出モデル ([`embedder_specs`]) は、それで学習された声のモデルを使うときにだけ取得する。
//! - 因果的 HuBERT ([`causal_hubert_specs`]) は、軽量化モード 2 が選ばれたときにだけ取得する。
//! - どれも URL・サイズ・SHA-256 を定数で持ち、**取得後に必ず SHA-256 を照合する** (取得元を差し替えても照合する。外す手段は無い)。
//! - `--hubert` / `--rmvpe` / `--astraf0` / `--causal-hubert` で場所を明示したファイルは、そのまま使う (取得も照合もしない)。
//! - 一時ファイル (`<名前>.part`) に書き、切れたら HTTP Range で続きから取る。照合が通ってから rename する。
//! - HTTPS のみ。リダイレクトは自分でたどり、行き先も HTTPS だけを受ける。証明書は OS の証明書ストアで検証する
//!   (企業のプロキシが差し替える証明書も、OS に登録されていれば通る)。プロキシは環境変数 (HTTPS_PROXY など) に従う。
//! - 送るのは普通の GET だけ。User-Agent は `vcclient/<版>` で、利用者や機器の情報は含めない。
//! - 複数のプロセスが同じ置き場へ同時に取得しないよう、ロックファイル (`.download.lock`) を使う。
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant, SystemTime},
};

/// 取得するファイルの定義。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SharedSpec {
    /// "hubert" / "rmvpe" / "astraf0" など。
    pub name: &'static str,
    pub file: &'static str,
    pub url: String,
    pub bytes: u64,
    /// 16 進 64 文字。
    pub sha256: String,
    pub license: &'static str,
}

/// 配布元: RVC 公式 (RVC-Project) の Hugging Face リポジトリ。モデルカードのライセンス表記は MIT。
/// リビジョン (コミット) を URL に固定しているので、後から内容が変わることはない。
/// サイズと SHA-256 は、配布元が返す `x-linked-size` / `x-linked-etag` と同じ値。
pub const SOURCE_REPOSITORY: &str = "https://huggingface.co/lj1995/VoiceConversionWebUI";
pub const SOURCE_REVISION: &str = "e6d0c1a17da07c33557852f9dfa2bd44cc75737d";
pub const SOURCE_LICENSE: &str = "MIT";

pub fn hubert_spec() -> SharedSpec {
    SharedSpec {
        name: "hubert",
        file: "hubert_base.pt",
        url: format!("{SOURCE_REPOSITORY}/resolve/{SOURCE_REVISION}/hubert_base.pt"),
        bytes: 189_507_909,
        sha256: "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96".into(),
        license: SOURCE_LICENSE,
    }
}

pub fn rmvpe_spec() -> SharedSpec {
    SharedSpec {
        name: "rmvpe",
        file: "rmvpe.pt",
        url: format!("{SOURCE_REPOSITORY}/resolve/{SOURCE_REVISION}/rmvpe.pt"),
        bytes: 181_184_272,
        sha256: "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193".into(),
        license: SOURCE_LICENSE,
    }
}

/// AstraF0 (音高の推定) の配布元: 作者の GitHub リポジトリ (コミット固定)。コードも重みも MIT。
pub const ASTRAF0_REPOSITORY: &str = "https://raw.githubusercontent.com/KdaiP/AstraF0";
pub const ASTRAF0_REVISION: &str = "f1b4d62dc9e71cae825133b83aad1dfa58d81478";

pub fn astraf0_spec() -> SharedSpec {
    SharedSpec {
        name: "astraf0",
        file: "astraf0.pt",
        url: format!("{ASTRAF0_REPOSITORY}/{ASTRAF0_REVISION}/astraf0/astraf0.pt"),
        bytes: 4_335_412,
        sha256: "439ea8a8d2b98ae8b58ac2ea72cbe0ece6b260b7a388293943bd68bd4edbf3c1".into(),
        license: "MIT",
    }
}

/// ContentVec 以外の特徴抽出モデル (HuBERT base の重み) の配布元: Applio の Hugging Face リポジトリ (リビジョン固定)。
/// Applio で学習したモデルの `embedder_model` が指すファイルそのもの。
pub const EMBEDDER_REPOSITORY: &str = "https://huggingface.co/IAHispano/Applio";
pub const EMBEDDER_REVISION: &str = "5cab9acca00deb55a29bc2340acbcfc3568e00b5";

/// ContentVec 以外の特徴抽出モデル。`name` は声のモデル (.pth) の `embedder_model` に書かれる名前。
/// ライセンスは元のモデルのもの (中国語: TencentGameMate/chinese-hubert-base、日本語: rinna/japanese-hubert-base、
/// 韓国語: team-lucid/hubert-base-korean、spin-v2: dr87/spinv2_rvc。この 4 つは元の配布物と SHA-256 が同じ)。
pub fn embedder_specs() -> Vec<SharedSpec> {
    let spec = |name, file, dir: &str, bytes, sha256: &str, license| SharedSpec {
        name,
        file,
        url: format!(
            "{EMBEDDER_REPOSITORY}/resolve/{EMBEDDER_REVISION}/Resources/embedders/{dir}/pytorch_model.bin"
        ),
        bytes,
        sha256: sha256.into(),
        license,
    };
    vec![
        spec(
            "chinese-hubert-base",
            "embedders/chinese-hubert-base.bin",
            "chinese_hubert_base",
            377_552_987,
            "2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8",
            "MIT",
        ),
        spec(
            "japanese-hubert-base",
            "embedders/japanese-hubert-base.bin",
            "japanese_hubert_base",
            377_554_841,
            "6c023ccb71e4c2b5a324c94fc5ebe12403d3081c5f370df229892419996fd113",
            "Apache-2.0",
        ),
        spec(
            "korean-hubert-base",
            "embedders/korean-hubert-base.bin",
            "korean_hubert_base",
            377_554_841,
            "931f6232879f8eadf7dbd9e00e1fa4cac61ad269af89d509b2ed75009b1a02c5",
            "Apache-2.0",
        ),
        spec(
            "spin",
            "embedders/spin.bin",
            "spin",
            378_356_791,
            "057f12bfda54e2d486d86a52a3beb2a07c96a888bc6ac0c382c12ac18dbd500c",
            "MIT",
        ),
        spec(
            "spin-v2",
            "embedders/spin-v2.bin",
            "spin-v2",
            378_356_791,
            "9a9ac0be326057b17607a988be497793817f8274e987cf691a1b61192510f823",
            "MIT",
        ),
    ]
}

/// ContentVec 以外の特徴抽出モデルの置き場 (`<data-dir>/shared/embedders`)。
pub fn embedder_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("shared").join("embedders")
}

/// 因果的 HuBERT (軽量化モード 2 の特徴抽出モデル) の配布元: VCClient のモデルの Hugging Face リポジトリ (リビジョン固定)。
/// ContentVec から蒸留したもので、ライセンスは ContentVec と同じ MIT。
pub const CAUSAL_HUBERT_REPOSITORY: &str = "https://huggingface.co/wok000/vcclient_model";
pub const CAUSAL_HUBERT_REVISION: &str = "4564dfbfe38435c42802b5bfe87ee71b80ac18a1";

/// 因果的 HuBERT。`name` は、それを使う軽量化モードの名前 (`lite_mode` の値)。
pub fn causal_hubert_specs() -> Vec<SharedSpec> {
    let spec = |name, file, bytes, sha256: &str| SharedSpec {
        name,
        file,
        url: format!("{CAUSAL_HUBERT_REPOSITORY}/resolve/{CAUSAL_HUBERT_REVISION}/v3/{file}"),
        bytes,
        sha256: sha256.into(),
        license: "MIT",
    };
    vec![spec(
        "lite2",
        "causal_hubert/contentvec_causal_2a.pt",
        184_167_150,
        "2826e9baee37108e9ef7b96b5e2966d38e325c8caab2c31d04f0bbc531733663",
    )]
}

/// 因果的 HuBERT の置き場 (`<data-dir>/shared/causal_hubert`)。
pub fn causal_hubert_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("shared").join("causal_hubert")
}

/// 共用モデルの扱いの指定。
#[derive(Clone, Debug, Default)]
pub struct SharedOptions {
    /// 不足していたら起動時に自動で取得する。
    pub auto_download: bool,
    /// 場所を明示した (`--hubert` / `--rmvpe` / `--astraf0`)。明示したファイルは取得も照合もしない。
    pub hubert_explicit: bool,
    pub rmvpe_explicit: bool,
    pub astraf0_explicit: bool,
    /// 取得元の差し替え (ミラーや社内配布用)。`<base_url>/hubert_base.pt`、`astraf0.pt`、`rmvpe.pt` を取りに行く。
    /// 差し替えても SHA-256 は照合する。
    pub base_url: Option<String>,
    /// ContentVec 以外の特徴抽出モデルの置き場 (`<ここ>/<名前>.bin`)。None なら扱わない。
    /// 取得元を差し替えているときは `<base_url>/embedders/<名前>.bin` を取りに行く。
    pub embedder_dir: Option<PathBuf>,
    /// 因果的 HuBERT の置き場 (`<ここ>/contentvec_causal_2a.pt`)。None なら扱わない。
    /// 取得元を差し替えているときは `<base_url>/causal_hubert/<ファイル名>` を取りに行く。
    pub causal_hubert_dir: Option<PathBuf>,
    /// 場所を明示した因果的 HuBERT (`--causal-hubert`)。明示したファイルは取得も照合もしない。
    pub causal_hubert_explicit: Option<PathBuf>,
    /// サンプルモデルの取得元の差し替え (`<url>/<配布元でのパス>`)。SHA-256 は同じものを照合する。
    pub sample_base_url: Option<String>,
    /// GPU 用ライブラリ (NVIDIA の wheel) の取得元の差し替え (`<url>/<wheel のファイル名>`)。SHA-256 は同じものを照合する。
    pub gpu_runtime_base_url: Option<String>,
    /// テスト用: GPU 用ライブラリの定義を差し替える。
    #[doc(hidden)]
    pub test_gpu_packages: Option<Vec<crate::gpu_runtime::Package>>,
    /// テスト用: サンプルモデルの定義を差し替える。
    #[doc(hidden)]
    pub test_sample_specs: Option<Vec<crate::samples::SampleSpec>>,
    /// テスト用: 取得するファイルの定義を差し替える (小さなダミーファイル。HuBERT、RMVPE、AstraF0 の順)。
    #[doc(hidden)]
    pub test_specs: Option<Vec<SharedSpec>>,
    /// テスト用: ContentVec 以外の特徴抽出モデルの定義を差し替える。
    #[doc(hidden)]
    pub test_embedder_specs: Option<Vec<SharedSpec>>,
    /// テスト用: 因果的 HuBERT の定義を差し替える。
    #[doc(hidden)]
    pub test_causal_hubert_specs: Option<Vec<SharedSpec>>,
    /// テスト用: http:// の取得元を許す (テスト内のローカルサーバ)。通常は HTTPS だけ。
    #[doc(hidden)]
    pub test_allow_http: bool,
    /// テスト用: 空き容量をこの値とみなす。
    #[doc(hidden)]
    pub test_free_bytes: Option<u64>,
    /// テスト用: 再試行の待ち時間を短くする。
    #[doc(hidden)]
    pub test_fast_retry: bool,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SharedState {
    /// 無い (取得していない / 自動取得が無効 / 場所を明示したがファイルが無い)。
    Missing,
    Downloading,
    /// SHA-256 を照合中。
    Verifying,
    Ready,
    Error,
}

/// `status.shared_models` の 1 ファイル分。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SharedFileStatus {
    pub state: SharedState,
    /// 取得済みのバイト数 (取得中) / ファイルの大きさ (ready)。
    pub bytes: u64,
    pub total: u64,
    pub error: Option<String>,
}

impl SharedFileStatus {
    /// 取得や照合の途中か。
    pub fn busy(&self) -> bool {
        matches!(
            self.state,
            SharedState::Downloading | SharedState::Verifying
        )
    }
}

/// ContentVec 以外の特徴抽出モデルの 1 つ分。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct EmbedderStatus {
    /// 声のモデルの `embedder_model` に書かれる名前。
    pub name: &'static str,
    #[serde(flatten)]
    pub file: SharedFileStatus,
}

/// 因果的 HuBERT の 1 つ分。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CausalHubertStatus {
    /// それを使う軽量化モードの名前 ("lite2")。
    pub name: &'static str,
    #[serde(flatten)]
    pub file: SharedFileStatus,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SharedStatus {
    pub hubert: SharedFileStatus,
    /// 音高の推定 (設定 `f0_estimator` で選ばれているほうを取得する)。
    pub rmvpe: SharedFileStatus,
    pub astraf0: SharedFileStatus,
    /// ContentVec 以外の特徴抽出モデル (使う声のモデルがあるときにだけ取得する)。
    pub embedders: Vec<EmbedderStatus>,
    /// 因果的 HuBERT (それを使う軽量化モードが選ばれたときにだけ取得する)。
    pub causal_huberts: Vec<CausalHubertStatus>,
}

impl SharedStatus {
    /// ContentVec 以外の特徴抽出モデルの状態 (知らない名前は None)。
    pub fn embedder(&self, name: &str) -> Option<&SharedFileStatus> {
        self.embedders
            .iter()
            .find(|e| e.name == name)
            .map(|e| &e.file)
    }

    /// 因果的 HuBERT の状態 (`name` は軽量化モードの名前。知らない名前は None)。
    pub fn causal_hubert(&self, name: &str) -> Option<&SharedFileStatus> {
        self.causal_huberts
            .iter()
            .find(|e| e.name == name)
            .map(|e| &e.file)
    }

    /// 音高の推定に使うファイルの状態 (`name` は設定 `f0_estimator` の値)。
    pub fn f0(&self, name: &str) -> &SharedFileStatus {
        if name == "rmvpe" {
            &self.rmvpe
        } else {
            &self.astraf0
        }
    }

    /// HuBERT か、音高の推定に使うファイルが、取得や照合の途中か。
    pub fn busy(&self) -> bool {
        [&self.hubert, &self.rmvpe, &self.astraf0]
            .iter()
            .any(|f| f.busy())
    }
}

struct Item {
    spec: SharedSpec,
    path: PathBuf,
    explicit: bool,
    /// 頼まれたときにだけ取得する (HuBERT 以外のすべて)。
    optional: bool,
}

/// items の先頭に決まった順で並ぶもの: HuBERT、RMVPE、AstraF0。
const FIXED: usize = 3;

struct Inner {
    items: Vec<Item>,
    /// items のうち、ContentVec 以外の特徴抽出モデルの数 (items[FIXED..] の先頭に並ぶ。そのあとが因果的 HuBERT)。
    embedders: usize,
    /// 項目ごと: 取得を頼まれたか (optional な項目だけが見る)。
    wanted: Vec<AtomicBool>,
    opts: SharedOptions,
    status: Mutex<SharedStatus>,
    /// 状態が変わるたびに呼ぶ (status の revision を進める)。
    notify: Box<dyn Fn(&SharedStatus) + Send + Sync>,
    stop: AtomicBool,
    /// 利用者が明示して取得を求めた (自動取得が無効でも取得する)。
    force: AtomicBool,
    /// 取得スレッドへの合図 (true: 実行を要求)。
    kick: Mutex<bool>,
    /// 取得スレッドが作業中か。
    working: AtomicBool,
    /// 初期化のために、進行中の取得 / 照合を打ち切る (スレッドは終わらせない)。
    abort: AtomicBool,
    kick_cv: Condvar,
}

/// 共用モデルの管理 (状態と、取得用のスレッド)。
pub struct SharedModels {
    inner: Arc<Inner>,
    thread: Option<std::thread::JoinHandle<()>>,
}

fn file_status(state: SharedState, bytes: u64, total: u64) -> SharedFileStatus {
    SharedFileStatus {
        state,
        bytes,
        total,
        error: None,
    }
}

/// 照合済みの印 (`<ファイル>.sha256`): 中身は「ハッシュ サイズ」。次の起動では、サイズとこの印が合えば照合を省く。
fn marker_path(path: &Path) -> PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(".sha256");
    PathBuf::from(p)
}

fn marker_ok(item: &Item) -> bool {
    let size = std::fs::metadata(&item.path).map(|m| m.len()).unwrap_or(0);
    size == item.spec.bytes
        && std::fs::read_to_string(marker_path(&item.path))
            .is_ok_and(|t| t.trim() == format!("{} {}", item.spec.sha256, item.spec.bytes))
}

fn sha256_of(path: &Path, stop: &AtomicBool) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if stop.load(Ordering::Acquire) {
            return Err(std::io::Error::other("stopped"));
        }
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

impl SharedModels {
    /// `hubert` / `rmvpe` / `astraf0` は実際に使う場所 (明示されていなければデータディレクトリの下)。
    /// 自動取得が有効で不足があれば、すぐに取得を始める。
    pub fn new(
        hubert: PathBuf,
        rmvpe: PathBuf,
        astraf0: PathBuf,
        opts: SharedOptions,
        notify: Box<dyn Fn(&SharedStatus) + Send + Sync>,
    ) -> SharedModels {
        let mut specs = opts
            .test_specs
            .clone()
            .unwrap_or_else(|| vec![hubert_spec(), rmvpe_spec(), astraf0_spec()]);
        if let Some(base) = &opts.base_url {
            for s in &mut specs {
                s.url = format!("{}/{}", base.trim_end_matches('/'), s.file);
            }
        }
        let mut specs = specs.into_iter();
        let mut items = vec![
            Item {
                spec: specs.next().expect("hubert spec"),
                path: hubert,
                explicit: opts.hubert_explicit,
                optional: false,
            },
            Item {
                spec: specs.next().expect("rmvpe spec"),
                path: rmvpe,
                explicit: opts.rmvpe_explicit,
                optional: true,
            },
            Item {
                spec: specs.next().expect("astraf0 spec"),
                path: astraf0,
                explicit: opts.astraf0_explicit,
                optional: true,
            },
        ];
        if let Some(dir) = &opts.embedder_dir {
            for mut spec in opts
                .test_embedder_specs
                .clone()
                .unwrap_or_else(embedder_specs)
            {
                if let Some(base) = &opts.base_url {
                    spec.url = format!("{}/{}", base.trim_end_matches('/'), spec.file);
                }
                items.push(Item {
                    path: dir.join(format!("{}.bin", spec.name)),
                    spec,
                    explicit: false,
                    optional: true,
                });
            }
        }
        let embedders = items.len() - FIXED;
        if let Some(dir) = &opts.causal_hubert_dir {
            let specs = opts
                .test_causal_hubert_specs
                .clone()
                .unwrap_or_else(causal_hubert_specs);
            for mut spec in specs {
                if let Some(base) = &opts.base_url {
                    spec.url = format!("{}/{}", base.trim_end_matches('/'), spec.file);
                }
                let explicit = opts.causal_hubert_explicit.clone();
                let name = Path::new(spec.file).file_name().unwrap_or_default();
                items.push(Item {
                    path: explicit.clone().unwrap_or_else(|| dir.join(name)),
                    spec,
                    explicit: explicit.is_some(),
                    optional: true,
                });
            }
        }
        // 起動時の状態: 明示したファイルは「あるか無いか」だけ。既定の場所のファイルは、照合済みの印があれば ready
        let initial = |item: &Item| {
            let size = std::fs::metadata(&item.path).map(|m| m.len()).unwrap_or(0);
            if item.explicit {
                if item.path.is_file() {
                    file_status(SharedState::Ready, size, size)
                } else {
                    file_status(SharedState::Missing, 0, 0)
                }
            } else if marker_ok(item) {
                file_status(SharedState::Ready, size, item.spec.bytes)
            } else {
                file_status(SharedState::Missing, 0, item.spec.bytes)
            }
        };
        let status = SharedStatus {
            hubert: initial(&items[0]),
            rmvpe: initial(&items[1]),
            astraf0: initial(&items[2]),
            embedders: items[FIXED..FIXED + embedders]
                .iter()
                .map(|i| EmbedderStatus {
                    name: i.spec.name,
                    file: initial(i),
                })
                .collect(),
            causal_huberts: items[FIXED + embedders..]
                .iter()
                .map(|i| CausalHubertStatus {
                    name: i.spec.name,
                    file: initial(i),
                })
                .collect(),
        };
        // optional な項目は、ファイルが置いてあるとき (手で置いた) だけ照合に行く
        let needs_work = items.iter().enumerate().any(|(n, i)| {
            !i.explicit
                && status.file(n).state != SharedState::Ready
                && (!i.optional || i.path.is_file())
        });
        let inner = Arc::new(Inner {
            wanted: items.iter().map(|_| AtomicBool::new(false)).collect(),
            items,
            embedders,
            status: Mutex::new(status),
            notify,
            stop: AtomicBool::new(false),
            force: AtomicBool::new(false),
            working: AtomicBool::new(false),
            abort: AtomicBool::new(false),
            // 既定の場所にファイルが置いてあれば (手で置いた場合)、自動取得が無効でも照合だけは行う
            kick: Mutex::new(needs_work),
            kick_cv: Condvar::new(),
            opts,
        });
        let worker = inner.clone();
        let thread = std::thread::Builder::new()
            .name("vc-download".into())
            .spawn(move || worker.run())
            .ok();
        SharedModels { inner, thread }
    }

    pub fn status(&self) -> SharedStatus {
        self.inner.status.lock().unwrap().clone()
    }

    /// 取得元の一覧 (`GET /info` と画面に出す)。
    pub fn sources(&self) -> Vec<SharedSpec> {
        self.inner.items.iter().map(|i| i.spec.clone()).collect()
    }

    /// 実際に使う場所 (手で置く場合の案内に出す)。
    pub fn paths(&self) -> Vec<PathBuf> {
        self.inner.items.iter().map(|i| i.path.clone()).collect()
    }

    /// 取得スレッドが何もしていないか (頼まれた作業をすべて終えた)。
    pub fn is_idle(&self) -> bool {
        let kick = self.inner.kick.lock().unwrap();
        !*kick && !self.inner.working.load(Ordering::Acquire)
    }

    pub fn auto_download(&self) -> bool {
        self.inner.opts.auto_download
    }

    /// 初期化の前後に呼ぶ。`begin_reset`: 進行中の取得 / 照合を打ち切り、取得スレッドが手を止めるまで待つ (止まれば true)。
    /// このあと呼び出し側がファイルを消し、`end_reset` で状態を「無い」に直す。**消したあとに自動で取得は始めない**
    /// (初期化の直後に 190 MB 以上を勝手に取りに行かない。次回の起動時か、`request_download` で取得する)。
    pub fn begin_reset(&self) -> bool {
        self.inner.abort.store(true, Ordering::Release);
        *self.inner.kick.lock().unwrap() = false;
        self.inner.force.store(false, Ordering::Release);
        let deadline = std::time::Instant::now() + Duration::from_secs(45);
        while self.inner.working.load(Ordering::Acquire) {
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        true
    }

    /// 初期化のあと: 既定の場所のファイルの状態を、いまのディスクの状態 (照合済みの印があれば ready、無ければ missing) に直す。
    /// 場所を明示したファイルは変えない。
    pub fn end_reset(&self) {
        for (index, item) in self.inner.items.iter().enumerate() {
            if item.explicit {
                continue;
            }
            let status = if marker_ok(item) {
                file_status(SharedState::Ready, item.spec.bytes, item.spec.bytes)
            } else {
                file_status(SharedState::Missing, 0, item.spec.bytes)
            };
            self.inner.set(index, |s| *s = status);
        }
        *self.inner.kick.lock().unwrap() = false;
        self.inner.abort.store(false, Ordering::Release);
    }

    /// 音高の推定に使うファイルを使えるようにする (`name` は設定 `f0_estimator` の値)。
    /// 扱いは [`want_embedder`](Self::want_embedder) と同じ。場所を明示したファイルには何もしない。
    pub fn want_f0(&self, name: &str) -> bool {
        self.want((1..FIXED).find(|&i| self.inner.items[i].spec.name == name))
    }

    /// ContentVec 以外の特徴抽出モデルを使えるようにする (それで学習された声のモデルが選ばれたときに呼ぶ)。
    /// 自動取得が有効なら取得を始める。無効なら「必要」という印だけ付け、`request_download` で取得する。
    /// 知らない名前なら false。
    pub fn want_embedder(&self, name: &str) -> bool {
        self.want(self.embedder_index(name))
    }

    /// 因果的 HuBERT を使えるようにする (それを使う軽量化モードが選ばれたときに呼ぶ。`name` は軽量化モードの名前)。
    /// 扱いは [`want_embedder`](Self::want_embedder) と同じ。場所を明示したファイルには何もしない。
    pub fn want_causal_hubert(&self, name: &str) -> bool {
        self.want(self.causal_hubert_index(name))
    }

    fn embedder_index(&self, name: &str) -> Option<usize> {
        let n = self.inner.embedders;
        (FIXED..FIXED + n).find(|&i| self.inner.items[i].spec.name == name)
    }

    fn causal_hubert_index(&self, name: &str) -> Option<usize> {
        let first = FIXED + self.inner.embedders;
        (first..self.inner.items.len()).find(|&i| self.inner.items[i].spec.name == name)
    }

    fn want(&self, index: Option<usize>) -> bool {
        let Some(index) = index else {
            return false;
        };
        let first = !self.inner.wanted[index].swap(true, Ordering::AcqRel);
        let ready = self.inner.status.lock().unwrap().file(index).state == SharedState::Ready;
        if first && !ready && !self.inner.items[index].explicit {
            *self.inner.kick.lock().unwrap() = true;
            self.inner.kick_cv.notify_all();
        }
        true
    }

    /// ContentVec 以外の特徴抽出モデルの置き場 (知らない名前は None)。
    pub fn embedder_path(&self, name: &str) -> Option<PathBuf> {
        self.embedder_index(name)
            .map(|i| self.inner.items[i].path.clone())
    }

    /// 因果的 HuBERT の置き場 (`name` は軽量化モードの名前。知らない名前は None)。
    pub fn causal_hubert_path(&self, name: &str) -> Option<PathBuf> {
        self.causal_hubert_index(name)
            .map(|i| self.inner.items[i].path.clone())
    }

    /// 不足しているものの取得を (もう一度) 試す。自動取得が無効でも、利用者が明示して呼んだときは取得する。
    pub fn request_download(&self) {
        // force を先に立てる (逆だと、その間に起きた取得スレッドが「自動取得は無効」とみなして何もしない)
        self.inner.force.store(true, Ordering::Release);
        *self.inner.kick.lock().unwrap() = true;
        self.inner.kick_cv.notify_all();
    }
}

impl Drop for SharedModels {
    fn drop(&mut self) {
        {
            // 取得スレッドが stop を確かめてから待ちに入るまでの間に知らせると、合図を取りこぼして join が終わらない
            let _kick = self.inner.kick.lock().unwrap();
            self.inner.stop.store(true, Ordering::Release);
        }
        self.inner.kick_cv.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

enum Fetch {
    Done,
    /// 続きから再試行できる失敗。
    Retry(String),
    /// 再試行しても無駄な失敗 (404、HTTPS でない行き先など)。
    Fatal(String),
}

impl Inner {
    fn set(&self, index: usize, f: impl FnOnce(&mut SharedFileStatus)) {
        let snapshot = {
            let mut s = self.status.lock().unwrap();
            let embedders = s.embedders.len();
            f(match index {
                0 => &mut s.hubert,
                1 => &mut s.rmvpe,
                2 => &mut s.astraf0,
                n if n - FIXED < embedders => &mut s.embedders[n - FIXED].file,
                n => &mut s.causal_huberts[n - FIXED - embedders].file,
            });
            s.clone()
        };
        (self.notify)(&snapshot);
    }

    /// 作業を打ち切るべきか (終了、または初期化のための中断)。
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire) || self.abort.load(Ordering::Acquire)
    }

    fn quitting(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    fn run(&self) {
        loop {
            {
                let mut kick = self.kick.lock().unwrap();
                self.working.store(false, Ordering::Release);
                while !*kick && !self.quitting() {
                    kick = self.kick_cv.wait(kick).unwrap();
                }
                *kick = false;
                self.working.store(true, Ordering::Release);
            }
            if self.quitting() {
                return;
            }
            let download = self.opts.auto_download || self.force.swap(false, Ordering::AcqRel);
            for index in 0..self.items.len() {
                if self.quitting() {
                    return;
                }
                if self.stopped() {
                    break;
                }
                let item = &self.items[index];
                let wanted = self.wanted[index].load(Ordering::Acquire);
                // optional な項目: 頼まれていなければ取得しない。置いてあれば照合だけはする
                if item.optional && !wanted && !item.path.is_file() {
                    continue;
                }
                self.prepare(index, download && (!item.optional || wanted));
            }
        }
    }

    /// 1 ファイルを使える状態にする: 置いてあれば照合、無ければ (許されていれば) 取得して照合。
    fn prepare(&self, index: usize, download: bool) {
        let item = &self.items[index];
        if item.explicit || self.status.lock().unwrap().file(index).state == SharedState::Ready {
            return;
        }
        let total = item.spec.bytes;
        // 既に置いてある (手で置いた、または以前の取得): 照合して、合えば使う
        if std::fs::metadata(&item.path).is_ok_and(|m| m.len() == total) {
            match self.verify(index, &item.path) {
                Ok(true) => return self.ready(index),
                Ok(false) => {
                    // 中身が違う: 取得し直す (自動取得が無効なら、理由を出して終わり)
                    if !download {
                        return self
                            .fail(index, "the file does not have the expected SHA-256".into());
                    }
                    let _ = std::fs::remove_file(&item.path);
                }
                Err(e) => return self.fail(index, e),
            }
        }
        if !download {
            return self.set(index, |s| *s = file_status(SharedState::Missing, 0, total));
        }
        let t0 = Instant::now();
        crate::log_info!(
            "shared",
            "downloading file={} url={} bytes={}",
            item.spec.file,
            item.spec.url,
            total
        );
        match self.download(index) {
            Ok(()) => crate::log_info!(
                "shared",
                "downloaded and verified file={} bytes={} seconds={:.1}",
                item.spec.file,
                total,
                t0.elapsed().as_secs_f64()
            ),
            Err(e) => self.fail(index, e),
        }
    }

    fn ready(&self, index: usize) {
        let item = &self.items[index];
        let _ = std::fs::write(
            marker_path(&item.path),
            format!("{} {}\n", item.spec.sha256, item.spec.bytes),
        );
        self.set(index, |s| {
            *s = file_status(SharedState::Ready, item.spec.bytes, item.spec.bytes)
        });
    }

    fn fail(&self, index: usize, message: String) {
        if self.stopped() {
            return;
        }
        crate::log_warn!(
            "shared",
            "shared model is not available file={} error={message:?}",
            self.items[index].spec.file
        );
        self.set(index, |s| {
            s.state = SharedState::Error;
            s.error = Some(message);
        });
    }

    fn verify(&self, index: usize, path: &Path) -> Result<bool, String> {
        let total = self.items[index].spec.bytes;
        self.set(index, |s| {
            *s = file_status(SharedState::Verifying, total, total)
        });
        let got = sha256_of(path, &self.stop)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        Ok(got == self.items[index].spec.sha256)
    }

    fn download(&self, index: usize) -> Result<(), String> {
        let item = &self.items[index];
        let spec = &item.spec;
        let dir = item
            .path
            .parent()
            .ok_or_else(|| "no parent directory".to_string())?;
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        let _lock = self.lock(index, dir)?;
        // ロックを待っている間に、ほかのプロセスが取得を終えたかもしれない
        if marker_ok(item) {
            self.ready(index);
            return Ok(());
        }
        let part = {
            let mut p = item.path.as_os_str().to_owned();
            p.push(".part");
            PathBuf::from(p)
        };
        let mut have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if have > spec.bytes {
            let _ = std::fs::remove_file(&part);
            have = 0;
        }
        // 空き容量: 残りの分 + 余裕 16 MiB
        let need = spec.bytes - have + (16 << 20);
        let free = self
            .opts
            .test_free_bytes
            .or_else(|| crate::os::free_bytes(dir));
        if let Some(free) = free
            && free < need
        {
            return Err(format!(
                "not enough free disk space in {}: {} MiB free, {} MiB needed",
                dir.display(),
                free >> 20,
                need >> 20
            ));
        }
        self.set(index, |s| {
            *s = file_status(SharedState::Downloading, have, spec.bytes)
        });
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(15))
            .timeout_read(Duration::from_secs(30))
            .redirects(0) // リダイレクトは自分でたどる (行き先も HTTPS だけにするため)
            .try_proxy_from_env(true)
            .user_agent(concat!("vcclient/", env!("CARGO_PKG_VERSION")))
            .build();
        const ATTEMPTS: u32 = 6;
        let mut attempt = 0;
        loop {
            let before = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
            match self.fetch(index, &agent, &part) {
                Fetch::Done => break,
                Fetch::Fatal(e) => return Err(e),
                Fetch::Retry(e) => {
                    if self.stopped() {
                        return Err("stopped".into());
                    }
                    // 進んでいれば数え直す (長い取得の途中で何度か切れても続ける)
                    let after = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
                    attempt = if after > before { 1 } else { attempt + 1 };
                    if attempt >= ATTEMPTS {
                        return Err(format!(
                            "{e} (gave up after {ATTEMPTS} attempts; the partial file is kept and the next try resumes)"
                        ));
                    }
                    // 指数バックオフ: 1, 2, 4, 8, 16 秒
                    let wait = if self.opts.test_fast_retry {
                        Duration::from_millis(20)
                    } else {
                        Duration::from_secs(1 << (attempt - 1).min(4))
                    };
                    let until = Instant::now() + wait;
                    while Instant::now() < until && !self.stopped() {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                }
            }
        }
        // 照合してから置く。合わなければ捨てる
        match self.verify(index, &part) {
            Ok(true) => {
                std::fs::rename(&part, &item.path)
                    .map_err(|e| format!("cannot move the file into place: {e}"))?;
                self.ready(index);
                Ok(())
            }
            Ok(false) => {
                let _ = std::fs::remove_file(&part);
                Err("the downloaded file does not have the expected SHA-256 (discarded)".into())
            }
            Err(e) => Err(e),
        }
    }

    /// 1 回の接続: 続きから取れるだけ取る。
    fn fetch(&self, index: usize, agent: &ureq::Agent, part: &Path) -> Fetch {
        let spec = &self.items[index].spec;
        let have = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
        if have == spec.bytes {
            return Fetch::Done;
        }
        let mut url = spec.url.clone();
        let mut response = None;
        for _hop in 0..6 {
            let secure = url.starts_with("https://")
                || (self.opts.test_allow_http && url.starts_with("http://"));
            if !secure {
                return Fetch::Fatal(format!(
                    "refusing a non-HTTPS URL: {}",
                    url.split('?').next().unwrap_or("")
                ));
            }
            let mut request = agent.get(&url);
            if have > 0 {
                request = request.set("Range", &format!("bytes={have}-"));
            }
            match request.call() {
                Ok(r) if (300..400).contains(&r.status()) => match r.header("location") {
                    Some(next) => {
                        url = if next.starts_with('/') {
                            // 同じホストの中のリダイレクト
                            let end = url[8..].find('/').map_or(url.len(), |i| i + 8);
                            format!("{}{next}", &url[..end])
                        } else {
                            next.to_string()
                        };
                    }
                    None => return Fetch::Fatal("redirect without a Location header".into()),
                },
                Ok(r) => {
                    response = Some(r);
                    break;
                }
                Err(ureq::Error::Status(code, _)) if code == 416 => {
                    // 続きの位置がおかしい: 最初から取り直す
                    let _ = std::fs::remove_file(part);
                    return Fetch::Retry("the server rejected the resume position".into());
                }
                Err(ureq::Error::Status(code, _))
                    if (400..500).contains(&code) && code != 408 && code != 429 =>
                {
                    return Fetch::Fatal(format!("the server answered HTTP {code}"));
                }
                Err(ureq::Error::Status(code, _)) => {
                    return Fetch::Retry(format!("the server answered HTTP {code}"));
                }
                Err(e) => return Fetch::Retry(format!("connection failed: {e}")),
            }
        }
        let Some(response) = response else {
            return Fetch::Fatal("too many redirects".into());
        };
        // 206: 続きから。200: 最初から (Range を無視された)
        let resumed = response.status() == 206;
        let mut file = match std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(part)
        {
            Ok(f) => f,
            Err(e) => return Fetch::Fatal(format!("cannot write {}: {e}", part.display())),
        };
        let mut done = if resumed { have } else { 0 };
        if file.set_len(done).is_err() || file.seek(SeekFrom::Start(done)).is_err() {
            return Fetch::Fatal("cannot position the partial file".into());
        }
        let mut reader = response.into_reader();
        let mut buf = vec![0u8; 256 << 10];
        let mut last = Instant::now();
        loop {
            if self.stopped() {
                return Fetch::Retry("stopped".into());
            }
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if done + n as u64 > spec.bytes {
                        let _ = std::fs::remove_file(part);
                        return Fetch::Fatal("the server sent more data than expected".into());
                    }
                    if let Err(e) = file.write_all(&buf[..n]) {
                        return Fetch::Fatal(format!("cannot write {}: {e}", part.display()));
                    }
                    done += n as u64;
                    if last.elapsed() > Duration::from_millis(200) {
                        last = Instant::now();
                        self.set(index, |s| s.bytes = done);
                    }
                }
                Err(e) => {
                    let _ = file.flush();
                    self.set(index, |s| s.bytes = done);
                    return Fetch::Retry(format!("the connection was interrupted: {e}"));
                }
            }
        }
        let _ = file.flush();
        self.set(index, |s| s.bytes = done);
        if done == spec.bytes {
            Fetch::Done
        } else {
            Fetch::Retry(format!(
                "the connection ended early ({done} of {} bytes)",
                spec.bytes
            ))
        }
    }

    /// 同じ置き場への同時取得を避けるロック。ほかのプロセスが取得中なら、終わる (か、ロックが古くなる) まで待つ。
    fn lock(&self, index: usize, dir: &Path) -> Result<LockFile, String> {
        let path = dir.join(".download.lock");
        loop {
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut f) => {
                    let _ = writeln!(f, "{}", std::process::id());
                    return Ok(LockFile(path));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    // 作られてから 1 時間以上たったロックは、異常終了したプロセスの残骸とみなす
                    let age = std::fs::metadata(&path)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| SystemTime::now().duration_since(t).ok())
                        .unwrap_or_default();
                    if age > Duration::from_secs(3600) {
                        let _ = std::fs::remove_file(&path);
                        continue;
                    }
                    let total = self.items[index].spec.bytes;
                    self.set(index, |s| {
                        *s = file_status(SharedState::Downloading, 0, total)
                    });
                    for _ in 0..50 {
                        if self.stopped() {
                            return Err("stopped".into());
                        }
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
                Err(e) => return Err(format!("cannot create {}: {e}", path.display())),
            }
        }
    }
}

struct LockFile(PathBuf);
impl Drop for LockFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

impl SharedStatus {
    fn file(&self, index: usize) -> &SharedFileStatus {
        match index {
            0 => &self.hubert,
            1 => &self.rmvpe,
            2 => &self.astraf0,
            n if n - FIXED < self.embedders.len() => &self.embedders[n - FIXED].file,
            n => &self.causal_huberts[n - FIXED - self.embedders.len()].file,
        }
    }
}
