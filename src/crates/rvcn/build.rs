//! librvcn (src/engines/rvc の C API) をリンクする。
//!   RVCN_LIB_DIR    … 既にビルド済みの librvcn.a があるディレクトリ。指定があればそれをリンクする (CMake でのビルド結果など)。
//!   RVCN_ENGINE_DIR … src/engines/rvc の場所 (既定: この crate から見た ../../engines/rvc)。
//!   CXX             … C++ コンパイラ (既定: clang++-18 / clang++ のうち、使えるもの。エンジンは clang でのビルドを前提にしている)。
//! RVCN_LIB_DIR が無ければ、cc crate でエンジンの C API (C++20、ヘッダ主体 + src/*.cpp) をその場でビルドする
//! (CMake 不要。Windows は clang / llvm-mingw、macOS は Apple clang を想定)。
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

/// このコンパイラで C++20 の標準ライブラリを使ったコードが通るか。あるだけでは足りない:
/// 古い clang は、新しい GCC の libstdc++ のヘッダを読めないことがある (clang 18 と GCC 16 など)。
fn works(cxx: &str, dir: &Path) -> bool {
    let source = dir.join("probe.cpp");
    let code = "#include <string>\n#include <vector>\nvoid f(std::vector<std::string>& v) { v.push_back(\"x\"); v.resize(9); }\n";
    std::fs::write(&source, code).is_ok()
        && Command::new(cxx)
            .args(["-std=c++20", "-fsyntax-only"])
            .arg(&source)
            .output()
            .is_ok_and(|o| o.status.success())
}

fn main() {
    for name in ["RVCN_LIB_DIR", "RVCN_ENGINE_DIR", "CXX"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let engine = env::var_os("RVCN_ENGINE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest.join("../../engines/rvc"));
    let engine = engine.canonicalize().unwrap_or(engine);
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let env_abi = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let metal = env::var_os("CARGO_FEATURE_METAL").is_some();
    let directml = env::var_os("CARGO_FEATURE_DIRECTML").is_some();
    if metal && os != "macos" {
        panic!("feature `metal` is only available on macOS");
    }
    if directml && os != "windows" {
        panic!("feature `directml` is only available on Windows");
    }
    println!("cargo:rustc-env=RVCN_ENGINE_DIR={}", engine.display());

    if let Some(dir) = env::var_os("RVCN_LIB_DIR") {
        let dir = PathBuf::from(dir);
        let lib = dir.join("librvcn.a");
        assert!(lib.exists(), "RVCN_LIB_DIR: {} not found", lib.display());
        println!("cargo:rerun-if-changed={}", lib.display());
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static=rvcn");
        match os.as_str() {
            "macos" => println!("cargo:rustc-link-lib=dylib=c++"),
            "windows" if env_abi == "msvc" => {}
            _ => println!("cargo:rustc-link-lib=dylib=stdc++"),
        }
    } else {
        for sub in ["include", "src"] {
            println!("cargo:rerun-if-changed={}", engine.join(sub).display());
        }
        let mut build = cc::Build::new();
        build
            .cpp(true)
            .std("c++20")
            .include(engine.join("include"))
            .include(engine.join("src"))
            .file(engine.join("src/rvcn_c.cpp"))
            .file(engine.join("src/rvcn_stream.cpp"))
            .opt_level(3)
            .define("NDEBUG", None)
            .warnings(false)
            .flag("-ffp-contract=off");
        // クロスビルド (例: Linux から x86_64-pc-windows-gnu) では cc crate の規則 (CXX_<target> など) に任せる。
        let native = env::var("HOST").ok() == env::var("TARGET").ok();
        if native && env::var_os("CXX").is_none() {
            // エンジンの速度と正確さは clang で確認している。無ければ cc crate の既定 (g++ など) に任せる。
            let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
            if let Some(cxx) = ["clang++-18", "clang++"]
                .into_iter()
                .find(|c| works(c, &out))
            {
                build.compiler(cxx);
            }
        }
        // ISA: CMakeLists.txt と同じ既定 (x86-64: AVX2+FMA+F16C、Apple シリコン: apple-m1、その他の AArch64: armv8-a)。
        match (arch.as_str(), os.as_str()) {
            ("x86_64", _) => {
                for f in ["-mavx2", "-mfma", "-mf16c"] {
                    build.flag(f);
                }
            }
            ("aarch64", "macos") => {
                build.flag("-mcpu=apple-m1");
            }
            ("aarch64", _) => {
                build.flag("-march=armv8-a");
            }
            _ => panic!("rvc-native supports x86-64 and AArch64 only"),
        }
        if metal {
            build.define("RVCN_WITH_METAL", None);
            build.file(engine.join("src/rvcn_metal_backend.mm"));
            build.flag("-fobjc-arc");
            for fw in [
                "Metal",
                "MetalPerformanceShaders",
                "MetalPerformanceShadersGraph",
                "Foundation",
            ] {
                println!("cargo:rustc-link-lib=framework={fw}");
            }
        }
        if directml {
            build.define("RVCN_WITH_DIRECTML", None);
            build.file(engine.join("src/rvcn_directml_backend.cpp"));
            // DirectML.h / d3d12.h は同梱の DirectX-Headers (MIT) を使う。DirectML.dll は Windows 同梱版を実行時に LoadLibrary する
            // ので、リンクするのは D3D12 / DXGI と GUID 定義、タイマー (winmm) だけ。
            build.include(engine.join("third_party/DirectX-Headers/include"));
            for lib in ["d3d12", "dxgi", "dxguid", "winmm"] {
                println!("cargo:rustc-link-lib=dylib={lib}");
            }
        }
        build.compile("rvcn");
    }
    if os == "linux" {
        // TensorRT バックエンドの実行時ロード (dlopen / dladdr)。実行ファイル自身のアドレスを dladdr で引けるようにする。
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=pthread");
    }
}
