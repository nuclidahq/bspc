//! Binary entry point for `bspc-cli`.

use clap::Parser;

fn main() {
    let cli = bspc_cli::Cli::parse();
    println!("{}", bspc_cli::execute(&cli));
}
