//! サンプルのボイスモデル (利用者がボタンを押したときに取得して、モデルとして登録する)。
//!
//! 定義 (取得元、大きさ、SHA-256、利用規約の URL、クレジット) は定数で持つ。配布元は Hugging Face の
//! `wok000/vcclient_model` で、**リビジョン (コミット) を URL に固定**しているので、後から内容が変わることはない。
//! サンプルは 9 つで、どれも RVC v2 / 40 kHz / F0 あり。
//!
//! 取得は自動では始めない (どちらのモデルにも利用規約があるので、利用者の操作を挟む)。取得したモデルの `meta.json` には、
//! サンプルの ID・規約の URL・クレジットを残す。
use serde::Serialize;

pub const REPOSITORY: &str = "https://huggingface.co/wok000/vcclient_model";
const REVISION: &str = "c46962577db8cf3fba2b3fc3526af98eb6611840";

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SampleFile {
    /// 配布元でのパス (URL の、リビジョンより後ろ)。
    pub path: String,
    pub url: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SampleSpec {
    pub id: String,
    /// 登録するときの表示名。
    pub name: String,
    pub credit: String,
    /// 利用規約 (配布元のテキスト)。
    pub terms_url: String,
    pub sample_rate: u32,
    pub has_f0: bool,
    pub model: SampleFile,
    pub index: Option<SampleFile>,
    pub icon: Option<SampleFile>,
}

impl SampleSpec {
    pub fn files(&self) -> Vec<(&'static str, &SampleFile)> {
        let mut out = vec![("model", &self.model)];
        out.extend(self.index.as_ref().map(|f| ("index", f)));
        out.extend(self.icon.as_ref().map(|f| ("icon", f)));
        out
    }
    pub fn total_bytes(&self) -> u64 {
        self.files().iter().map(|f| f.1.bytes).sum()
    }
}

/// サンプルの一覧。`base_url` を渡すと取得元を差し替える (ミラー用。`<base_url>/<パス>`。SHA-256 は同じものを照合する)。
pub fn specs(base_url: Option<&str>) -> Vec<SampleSpec> {
    let base = base_url
        .map(|b| b.trim_end_matches('/').to_string())
        .unwrap_or_else(|| format!("{REPOSITORY}/resolve/{REVISION}"));
    let file = |path: &str, bytes: u64, sha256: &str| SampleFile {
        path: path.to_string(),
        url: format!("{base}/{path}"),
        bytes,
        sha256: sha256.to_string(),
    };
    // (ID, 名前 = クレジット, 配布元のフォルダ, モデル, index, アイコン)。ファイルは (名前, バイト数, SHA-256)。
    type F = (&'static str, u64, &'static str);
    let rows: [(&str, &str, &str, F, Option<F>, Option<F>); 9] = [
        (
            "tsukuyomi",
            "つくよみちゃん",
            "tsukuyomi",
            (
                "tsukuyomi_20e_1780s_best_epoch.pth",
                55234827,
                "8ccba93d42a8fece65558280115e44466eaddd3ec4c8102e67a6640d30027033",
            ),
            None,
            Some((
                "tsukuyomi-chan.png",
                400077,
                "53bf8d1bac401e78adf7f38d469c8299a95e78fd1c08e9a3acc370f8b5d90aaf",
            )),
        ),
        (
            "amitaro",
            "あみたろ",
            "amitaro",
            (
                "amitaro_73e_2628s_best_epoch.pth",
                55233905,
                "ee96726a7d967b7f2028a8d6b2fc8c4d59d32d9eb10d67afbbaae754d9aaafb0",
            ),
            Some((
                "amitaro.index",
                409658619,
                "c7dfc1575ab6c31693e2ace9d6139e2b7b0baa89ec4142d6451ccd5b7d828390",
            )),
            Some((
                "amitaro.png",
                217737,
                "984179d79b44ae27d6cdd0ce14997425f2fd3b3ef0ef235c237037a7aee92233",
            )),
        ),
        (
            "kikoto_kurage",
            "黄琴海月",
            "kikoto_kurage",
            (
                "kikoto_kurage_v2_40k_e100.pth",
                55231605,
                "396bb9146acf2c0032b91316612d30b6cb3da83360b012c0a98a12e6e7092d28",
            ),
            Some((
                "added_IVF5181_Flat_nprobe_1_v2.index.bin",
                638410219,
                "a44b62c7f5ddbcdea9aa296ec7fa3fe67437af6e6e3f1d29f65cae8d0ed8ba03",
            )),
            Some((
                "kikoto_kurage.png",
                172867,
                "18920b3db8fba7fe718ffc31eb8977c61825971add901c0f620107ca4ce6b2a3",
            )),
        ),
        (
            "kikoto_mahiro",
            "黄琴まひろ",
            "kikoto_mahiro",
            (
                "kikoto_mahiro_v2_40k.pth",
                55229246,
                "410108552e29c87a77971290a40d2d29dd1b0f1657eb5d5d556c31e28ec3763e",
            ),
            Some((
                "added_IVF6881_Flat_nprobe_1_v2.index.bin",
                847834819,
                "3aabaa6fa4743d607c128d7398d4043f9a6b675d5765ec020b507ab48d4e1b92",
            )),
            Some((
                "kikoto_mahiro.png",
                181223,
                "5fd7db057e13421211461c5a92750bcc7b8f06deb7129daee5cc567c2b44438c",
            )),
        ),
        (
            "tokina_shigure",
            "刻鳴時雨",
            "tokina_shigure",
            (
                "tokina_shigure_v2_40k_e100.pth",
                55232064,
                "03ce9e296a143eaf3ed83a2d9b2e9a12aa1653dbfb8163335d3c2c5f43b09ea5",
            ),
            Some((
                "added_IVF2736_Flat_nprobe_1_v2.index.bin",
                337099979,
                "3e3eb18ae6fd292980c17cc68fd2727014024fe6a0c7182322dc3f3bf64a8c3f",
            )),
            Some((
                "tokina_shigure.png",
                172642,
                "cf5455e609d81d94b035fe6edf61daf53aaf6f12c203d1aa1b967d3a21af0757",
            )),
        ),
        (
            "jvnv_f1",
            "JVNV_F1",
            "JVNV_F1",
            (
                "JVNV_F1_20e_920s_best_epoch.pth",
                55233444,
                "b219cc30d6ac86131bd920469a100e6c4b81dc32c02a4ac99c5275d20427e7e5",
            ),
            Some((
                "JVNV_F1.index",
                491515779,
                "aa0f880889d5e957dfb5b4fb37ab2f49f8ff3bda35ccff8ca481300a2ad37a46",
            )),
            Some((
                "F1_2.png",
                400901,
                "5f8a24f2d25ef58e71def9dfd87adddfb2ead9d86e19688ed6c715897cb3febd",
            )),
        ),
        (
            "jvnv_f2",
            "JVNV_F2",
            "JVNV_F2",
            (
                "JVNV_F2_20e_1040s_best_epoch.pth",
                55233905,
                "1bcbdc04b215b3a5237d571588bc391489176a0f6730dcfef14d4b527ef18dd6",
            ),
            Some((
                "JVNV_F2.index",
                611155299,
                "4460422cbcec70a796f98369a35586d5f139e5212b4de11c93ae6e97d4c0cfa3",
            )),
            Some((
                "F2_2.png",
                416130,
                "102737ae4878a51792d5742d6b7f4c835a87f920844cb93d35091bdf718ecb9c",
            )),
        ),
        (
            "jvnv_m1",
            "JVNV_M1",
            "JVNV_M1",
            (
                "JVNV_M1_100e_4600s.pth",
                55229167,
                "f7cbf050ff69c026d7d93694cfedc5a9780e6d3bcd175e910befaf581c5a06ec",
            ),
            Some((
                "JVNV_M1.index",
                460962179,
                "f043a8b1ed2da81b2f71dc0d1f189518929e16bc62084471a9ad511e2d2eb29a",
            )),
            Some((
                "M1_2.png",
                363130,
                "b9ebfef502a6c599dbdd8b1aaf21b2b4b5de8ea72899fec79a71aa3217bf3bc8",
            )),
        ),
        (
            "jvnv_m2",
            "JVNV_M2",
            "JVNV_M2",
            (
                "JVNV_M2_100e_4900s.pth",
                55229167,
                "229eaa0fb07e8ef2fa97477f9c609d25265a9181c6d93c0e23ca0aca4b90ddcf",
            ),
            Some((
                "JVNV_M2.index",
                508923939,
                "4449f495266a5fab3e60d6f440ff3f918a6075e2f15ded2fb6929042afed4af6",
            )),
            Some((
                "M2_2.png",
                394360,
                "5836b339f9c21ee89ce02f37bb622fc36c09ebd5572af514fee67c72875ae955",
            )),
        ),
    ];
    rows.into_iter()
        .map(|(id, name, dir, model, index, icon)| {
            let f = |x: F| file(&format!("v2.1/sample/{dir}/{}", x.0), x.1, x.2);
            SampleSpec {
                id: id.into(),
                name: name.into(),
                credit: name.into(),
                terms_url: format!("{base}/v2.1/sample/{dir}/terms_of_use.txt"),
                sample_rate: 40000,
                has_f0: true,
                model: f(model),
                index: index.map(f),
                icon: icon.map(f),
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SampleState {
    /// まだ取得していない (登録されていない)。
    Available,
    /// 取得の順番を待っている。
    Queued,
    Downloading,
    /// 取得を終えて、検査と登録をしている。
    Installing,
    /// モデルとして登録されている。
    Installed,
    Error,
}

/// 取得の進み具合 (`status.samples` と `GET /samples`)。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SampleProgress {
    pub id: String,
    pub state: SampleState,
    /// 取得済み / 全体 (モデル + index + アイコンの合計)。
    pub bytes: u64,
    pub total: u64,
    /// いま取得しているもの: "model" / "index" / "icon"。
    pub file: Option<&'static str>,
    pub error: Option<String>,
}
