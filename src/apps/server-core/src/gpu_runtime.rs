//! Linux の TensorRT バックエンド (`librvcn_trt.so`) が頼る NVIDIA のライブラリ (TensorRT for RTX と CUDA ランタイム)。
//!
//! アプリには同梱しない。利用者の指示で、NVIDIA が PyPI で配っている wheel (中身は zip) を取得し、SHA-256 を照合して、
//! 中のライブラリを書き換えずに `<data-dir>/runtime/tensorrt/` へ取り出す (許諾の文書も一緒に置く)。
//! 使うときは、バックエンドを読み込む前にこのプロセスへ先に読み込んでおく (同じ soname の依存として使われる)。
//! OS の検索パスにこれらのライブラリがあれば、取得しなくても TensorRT は使える。
//! Linux (x86-64) だけの機能。ほかの OS では [`supported`] が false で、何もしない。
use serde::Serialize;
use std::path::{Path, PathBuf};

/// 取得する wheel 1 つ。
#[derive(Clone, Debug, Serialize)]
pub struct Package {
    /// `tensorrt` / `cuda`
    pub id: String,
    pub name: String,
    pub version: String,
    /// wheel のファイル名 (取得元を差し替えたときは `<url>/<この名前>` を取りに行く)。
    pub wheel: String,
    pub bytes: u64,
    pub sha256: String,
    pub url: String,
    /// 配布元のページ。
    pub page: String,
    pub license: String,
    /// 許諾の文書 (配布元が公開しているもの)。同じ文書が wheel の中にもあり、取り出して一緒に置く。
    pub license_url: String,
    /// (wheel の中のパス、置く名前)。ライブラリは読み込む順。
    #[serde(skip)]
    pub files: Vec<(String, String)>,
}

/// 取得するもの (読み込む順: CUDA ランタイム → TensorRT)。
pub fn packages(base_url: Option<&str>) -> Vec<Package> {
    let mut list = vec![
        Package {
            id: "cuda".into(),
            name: "NVIDIA CUDA runtime".into(),
            version: "12.9.79".into(),
            wheel: "nvidia_cuda_runtime_cu12-12.9.79-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl".into(),
            bytes: 3_493_179,
            sha256: "25bba2dfb01d48a9b59ca474a1ac43c6ebf7011f1b0b8cc44f54eb6ac48a96c3".into(),
            url: "https://files.pythonhosted.org/packages/bc/46/a92db19b8309581092a3add7e6fceb4c301a3fd233969856a8cbf042cd3c/nvidia_cuda_runtime_cu12-12.9.79-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl".into(),
            page: "https://pypi.org/project/nvidia-cuda-runtime-cu12/12.9.79/".into(),
            license: "NVIDIA CUDA Toolkit EULA".into(),
            license_url: "https://docs.nvidia.com/cuda/eula/index.html".into(),
            files: vec![
                (
                    "nvidia/cuda_runtime/lib/libcudart.so.12".into(),
                    "libcudart.so.12".into(),
                ),
                (
                    "nvidia_cuda_runtime_cu12-12.9.79.dist-info/licenses/License.txt".into(),
                    "LICENSE-CUDA.txt".into(),
                ),
            ],
        },
        Package {
            id: "tensorrt".into(),
            name: "NVIDIA TensorRT for RTX".into(),
            version: "1.7.1.116".into(),
            wheel: "tensorrt_rtx_cu12_libs-1.7.1.116-py3-none-manylinux_2_28_x86_64.whl".into(),
            bytes: 89_265_483,
            sha256: "68c2615fef1556e7721235682f460f3d78ab89df320a3f34a416367b144817a8".into(),
            url: "https://files.pythonhosted.org/packages/1b/a3/6837578774740a487e1943066037ebffaf535cc04998004058648d1cbc72/tensorrt_rtx_cu12_libs-1.7.1.116-py3-none-manylinux_2_28_x86_64.whl".into(),
            page: "https://pypi.org/project/tensorrt-rtx-cu12-libs/1.7.1.116/".into(),
            license: "NVIDIA Software License Agreement (TensorRT)".into(),
            license_url: "https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html".into(),
            files: vec![
                (
                    "tensorrt_rtx_libs/libtensorrt_rtx.so.1".into(),
                    "libtensorrt_rtx.so.1".into(),
                ),
                (
                    "tensorrt_rtx_cu12_libs-1.7.1.116.dist-info/licenses/LICENSE.txt".into(),
                    "LICENSE-TensorRT.txt".into(),
                ),
            ],
        },
    ];
    if let Some(base) = base_url {
        let base = base.trim_end_matches('/');
        for p in &mut list {
            p.url = format!("{base}/{}", p.wheel);
        }
    }
    list
}

/// この OS で意味があるか。
pub fn supported() -> bool {
    cfg!(all(target_os = "linux", target_arch = "x86_64"))
}

/// 取り出しが済んだ印 (最後に置く。中身は取り出したものの名前と版)。
const MARK: &str = "installed";

pub fn dir(data_dir: &Path) -> PathBuf {
    data_dir.join("runtime").join("tensorrt")
}

fn is_library(name: &str) -> bool {
    name.contains(".so")
}

pub fn installed(data_dir: &Path, packages: &[Package]) -> bool {
    let dir = dir(data_dir);
    dir.join(MARK).is_file()
        && packages
            .iter()
            .flat_map(|p| &p.files)
            .all(|f| dir.join(&f.1).is_file())
}

/// 取り出してあるものの名前と版 (印の中身)。
pub fn installed_version(data_dir: &Path) -> Option<String> {
    std::fs::read_to_string(dir(data_dir).join(MARK))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// 取り出してあるファイルの合計の大きさ。
pub fn installed_bytes(data_dir: &Path, packages: &[Package]) -> u64 {
    let dir = dir(data_dir);
    packages
        .iter()
        .flat_map(|p| &p.files)
        .filter_map(|f| std::fs::metadata(dir.join(&f.1)).ok())
        .map(|m| m.len())
        .sum()
}

/// 取得した wheel (`wheels` の中) からライブラリと許諾の文書を取り出して置く。
pub fn install(
    wheels: &Path,
    data_dir: &Path,
    packages: &[Package],
    stop: &dyn Fn() -> bool,
) -> Result<(), String> {
    use std::io::{Read, Write};
    let dir = dir(data_dir);
    let _ = std::fs::remove_file(dir.join(MARK));
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    for package in packages {
        let path = wheels.join(&package.wheel);
        let file = std::fs::File::open(&path)
            .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let mut zip = zip::ZipArchive::new(std::io::BufReader::new(file))
            .map_err(|e| format!("{} is not a zip archive: {e}", package.wheel))?;
        for (inside, name) in &package.files {
            let mut entry = zip
                .by_name(inside)
                .map_err(|e| format!("{} has no {inside}: {e}", package.wheel))?;
            let dest = dir.join(name);
            let part = dir.join(format!("{name}.part"));
            let mut out = std::fs::File::create(&part)
                .map_err(|e| format!("cannot write {}: {e}", part.display()))?;
            let mut buf = vec![0u8; 1 << 20];
            loop {
                if stop() {
                    drop(out);
                    let _ = std::fs::remove_file(&part);
                    return Err("stopped".into());
                }
                // 読み切ったところで zip の CRC も照合される
                let n = entry
                    .read(&mut buf)
                    .map_err(|e| format!("cannot unpack {inside}: {e}"))?;
                if n == 0 {
                    break;
                }
                out.write_all(&buf[..n])
                    .map_err(|e| format!("cannot write {}: {e}", part.display()))?;
            }
            out.flush()
                .and_then(|()| std::fs::rename(&part, &dest))
                .map_err(|e| format!("cannot write {}: {e}", dest.display()))?;
        }
    }
    let version = packages
        .iter()
        .map(|p| format!("{} {}", p.name, p.version))
        .collect::<Vec<_>>()
        .join(", ");
    std::fs::write(dir.join(MARK), format!("{version}\n"))
        .map_err(|e| format!("cannot write {}: {e}", dir.display()))
}

/// 取り出してあるライブラリをこのプロセスに読み込む (無ければ何もしない)。
pub fn preload(data_dir: &Path, packages: &[Package]) -> Result<bool, String> {
    if !supported() || !installed(data_dir, packages) {
        return Ok(false);
    }
    let dir = dir(data_dir);
    for (_, name) in packages
        .iter()
        .flat_map(|p| &p.files)
        .filter(|f| is_library(&f.1))
    {
        rvcn::preload_library(&dir.join(name)).map_err(|e| e.to_string())?;
    }
    Ok(true)
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GpuRuntimeState {
    /// 取得していない。
    Missing,
    Downloading,
    /// 取得を終えて、取り出しと読み込みをしている。
    Installing,
    /// データフォルダに取り出してある。
    Installed,
    Error,
}

/// GPU 用ライブラリの状態 (`status.gpu_runtime` と `GET /gpu-runtime`)。
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct GpuRuntimeStatus {
    pub state: GpuRuntimeState,
    /// 取得済み / 全体 (取得する wheel の合計)。
    pub bytes: u64,
    pub total: u64,
    /// いま取得しているもの (`tensorrt` / `cuda`)。
    pub file: Option<String>,
    pub error: Option<String>,
    /// 取り出してあるファイルの合計の大きさと、その名前と版 (無ければ 0 と null)。
    pub installed_bytes: u64,
    pub version: Option<String>,
    /// TensorRT バックエンドがいま使えるか (取得したライブラリか、OS にあるライブラリで)。
    pub backend_available: bool,
    /// NVIDIA のドライバ (`libcuda.so.1`) があるか。無ければ、ライブラリを取得しても TensorRT は使えない。
    pub driver: bool,
}
