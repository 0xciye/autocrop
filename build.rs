use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=ui/app.slint");
    println!("cargo:rerun-if-changed=ui/theme.slint");
    println!("cargo:rerun-if-changed=assets/autocrop.png");
    println!("cargo:rerun-if-changed=assets/autocrop.ico");
    println!("cargo:rerun-if-changed=assets/app.rc");

    slint_build::compile("ui/app.slint").expect("Failed to compile Slint UI");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_windows_icon_resource();
    }
}

fn embed_windows_icon_resource() {
    let rc_path = Path::new("assets/app.rc");
    if !rc_path.is_file() {
        return;
    }

    let Some(rc_exe) = find_rc_exe() else {
        println!("cargo:warning=Windows SDK rc.exe not found; skipping .exe icon embedding");
        return;
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let res_path = out_dir.join("autocrop_app.res");

    let status = Command::new(&rc_exe)
        .arg("/nologo")
        .arg("/fo")
        .arg(&res_path)
        .arg(rc_path)
        .status()
        .expect("Failed to invoke Windows SDK rc.exe");

    assert!(status.success(), "rc.exe failed to compile assets/app.rc");

    // Link the compiled .res directly into both desktop GUI executables.
    println!("cargo:rustc-link-arg-bin=autocrop={}", res_path.display());
    println!(
        "cargo:rustc-link-arg-bin=autocrop-capture={}",
        res_path.display()
    );
}

fn find_rc_exe() -> Option<PathBuf> {
    if Command::new("rc.exe").arg("/?").output().is_ok() {
        return Some(PathBuf::from("rc.exe"));
    }

    let kits_bin = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let entries = std::fs::read_dir(kits_bin).ok()?;
    let mut candidates: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path().join("x64").join("rc.exe"))
        .filter(|p| p.is_file())
        .collect();
    candidates.sort();
    candidates.pop()
}
