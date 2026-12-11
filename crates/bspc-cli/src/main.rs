//! Binary entry point for `bspc-cli`.

use std::process::ExitCode;

use clap::Parser;

fn main() -> ExitCode {
    let cli = bspc_cli::Cli::parse();
    match bspc_cli::execute(&cli) {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
