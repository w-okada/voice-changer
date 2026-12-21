//! Windows 向けのとき、exe にマニフェスト (windows.manifest) とバージョン情報を埋める。
//! マニフェストの activeCodePage は ANSI の文字コードを UTF-8 にする。エンジン (C++) は fopen などへ UTF-8 のパスを渡すので、
//! これが無いと ASCII 以外の文字を含むパス (ユーザー名が日本語のホームフォルダなど) のファイルを開けない。
//! リソースのコンパイルには windres を使う (既定: PATH の `x86_64-w64-mingw32-windres`。`WINDRES=<path>` で変更)。

use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=windows.manifest");
    println!("cargo:rerun-if-env-changed=WINDRES");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let manifest =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("windows.manifest");
    let num = |name: &str| env::var(name).unwrap().parse::<u16>().unwrap();
    let (major, minor, patch) = (
        num("CARGO_PKG_VERSION_MAJOR"),
        num("CARGO_PKG_VERSION_MINOR"),
        num("CARGO_PKG_VERSION_PATCH"),
    );
    let version = env::var("CARGO_PKG_VERSION").unwrap();
    // 1 24: CREATEPROCESS_MANIFEST_RESOURCE_ID と RT_MANIFEST。040904b0: 英語 (米国)、Unicode。
    let rc = format!(
        r#"1 24 "{manifest}"
1 VERSIONINFO
FILEVERSION {major},{minor},{patch},0
PRODUCTVERSION {major},{minor},{patch},0
FILEOS 0x40004
FILETYPE 0x1
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904b0"
    BEGIN
      VALUE "ProductName", "VCClient"
      VALUE "FileDescription", "VCClient server"
      VALUE "CompanyName", "w-okada"
      VALUE "LegalCopyright", "Copyright (c) 2026 w-okada"
      VALUE "OriginalFilename", "vcclient-server.exe"
      VALUE "InternalName", "vcclient-server"
      VALUE "FileVersion", "{version}"
      VALUE "ProductVersion", "{version}"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x409, 1200
  END
END
"#,
        manifest = manifest.display().to_string().replace('\\', "/"),
    );
    let rc_path = out.join("vcclient-server.rc");
    let obj = out.join("vcclient-server-res.o");
    fs::write(&rc_path, rc).unwrap();
    let windres = env::var("WINDRES").unwrap_or_else(|_| "x86_64-w64-mingw32-windres".into());
    let status = Command::new(&windres)
        .arg("-O")
        .arg("coff")
        .arg("-i")
        .arg(&rc_path)
        .arg("-o")
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("cannot run {windres}: {e}"));
    assert!(status.success(), "{windres} failed");
    println!("cargo:rustc-link-arg-bins={}", obj.display());
}
