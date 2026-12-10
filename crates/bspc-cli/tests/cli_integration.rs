//! Integration tests exercising the `bspc-cli` binary entry point.

use std::process::Command;

#[test]
fn cli_binary_version_subcommand() {
    let bin = env!("CARGO_BIN_EXE_bspc-cli");
    let output = Command::new(bin)
        .arg("version")
        .output()
        .expect("failed to execute bspc-cli binary");
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).expect("stdout must be valid utf-8");
    assert!(stdout.trim().starts_with("bspc "));
}
