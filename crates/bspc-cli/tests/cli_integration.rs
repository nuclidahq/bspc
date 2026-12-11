//! Integration tests exercising the `bspc-cli` binary entry point.

use std::path::PathBuf;
use std::process::Command;

#[test]
fn cli_binary_version_compute_and_error_exit() {
    let bin = env!("CARGO_BIN_EXE_bspc-cli");

    let out_ver = Command::new(bin)
        .arg("version")
        .output()
        .expect("failed to execute bspc-cli binary");
    assert!(out_ver.status.success());
    let stdout = String::from_utf8(out_ver.stdout).expect("stdout must be valid utf-8");
    assert!(stdout.trim().starts_with("bspc "));

    let p32 = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("golden")
        .join("ensdf")
        .join("P-32.ens");
    let out_cmp = Command::new(bin)
        .args([
            "compute",
            p32.to_str().expect("utf8"),
            "--preset",
            "analytical",
            "--points",
            "40",
        ])
        .output()
        .expect("compute");
    assert!(out_cmp.status.success());
    let cmp_stdout = String::from_utf8(out_cmp.stdout).expect("utf8");
    assert!(cmp_stdout.contains("<E_beta>:"));

    let out_err = Command::new(bin)
        .args(["compute", "/nonexistent/file.ens"])
        .output()
        .expect("error exit");
    assert!(!out_err.status.success());
}
