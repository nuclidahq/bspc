//! Command-line interface library for `bspc`.

use clap::{Parser, Subcommand};

/// `bspc` command-line interface.
#[derive(Debug, Parser)]
#[command(
    name = "bspc",
    version,
    about = "ENSDF beta-decay and electron-capture spectrum calculator"
)]
pub struct Cli {
    /// Subcommand to execute.
    #[command(subcommand)]
    pub command: Command,
}

/// Available `bspc` subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Print engine version information.
    Version,
}

/// Execute the parsed CLI command and return the output text.
pub fn execute(cli: &Cli) -> String {
    match cli.command {
        Command::Version => format!("bspc {}", bspc_engine::VERSION),
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::{Cli, execute};

    #[test]
    fn version_command_prints_version() {
        let cli = Cli::parse_from(["bspc", "version"]);
        let out = execute(&cli);
        assert!(out.starts_with("bspc "));
    }
}
