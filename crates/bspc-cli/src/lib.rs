//! Command-line interface library for `bspc`.

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use bspc_engine::{
    DecayResult, PhysicsConfig, SpectrumEngine, propagate_uncertainty_linear,
    propagate_uncertainty_mc,
};
use bspc_ensdf::{ReferenceTable, parse_ensdf};
use bspc_types::EnergyGrid;
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;

/// Physics preset selectable via `--preset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PresetArg {
    /// Fast analytical Fermi + finite size + Rose screening + Sirlin radiative + recoil.
    Analytical,
    /// Numerical radial Dirac + Molière screening + Mougeot exchange + higher-order radiative.
    StandardDirac,
    /// Numerical radial Dirac (Fermi-2p) + Löwdin exchange + higher-order radiative.
    HighPrecision,
    /// Self-consistent relativistic DHFS SCF + Löwdin exchange + higher-order radiative.
    Dhfs,
    /// Bare point-nucleus Fermi preset.
    BareFermi,
}

impl PresetArg {
    const fn to_config(self) -> PhysicsConfig {
        match self {
            Self::Analytical => PhysicsConfig::analytical(),
            Self::StandardDirac => PhysicsConfig::standard_dirac(),
            Self::HighPrecision => PhysicsConfig::high_precision(),
            Self::Dhfs => PhysicsConfig::dhfs(),
            Self::BareFermi => PhysicsConfig::bare_fermi(),
        }
    }
}

/// Output format selectable via `--format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    /// Human-readable summary table.
    Text,
    /// Structured JSON report with observables and spectrum arrays.
    Json,
    /// Comma-separated `(energy_kev, beta_pdf, neutrino_pdf)` table.
    Csv,
}

/// Optional uncertainty propagation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum UncertaintyArg {
    /// Central finite-difference linear sensitivity propagation.
    Linear,
    /// Gaussian Monte Carlo propagation (10 samples); see `--seed`.
    Mc,
}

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
    /// Compute beta-decay and/or electron-capture spectra from an ENSDF file.
    Compute {
        /// Path to an ENSDF decay file.
        ensdf_file: PathBuf,
        /// Physics preset.
        #[arg(long, value_enum, default_value_t = PresetArg::StandardDirac)]
        preset: PresetArg,
        /// Number of uniform energy grid points.
        #[arg(long, default_value_t = 200)]
        points: usize,
        /// Output format (`text`, `json`, or `csv`).
        #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
        format: OutputFormat,
        /// Optional path to AME2020 / Angeli-Marinova ground-state CSV for experimental charge radii.
        #[arg(long)]
        reference_csv: Option<PathBuf>,
        /// Optional uncertainty propagation mode (`linear` or `mc`).
        #[arg(long, value_enum)]
        uncertainty: Option<UncertaintyArg>,
        /// Seed for `--uncertainty mc` (random when not given). The seed used is printed in
        /// text output and as `mc_seed` in JSON output, so a run can be reproduced.
        #[arg(long)]
        seed: Option<u64>,
    },
}

#[derive(Serialize)]
struct JsonReport {
    dsid: String,
    parent: String,
    daughter: String,
    mean_energy_kev: f64,
    mean_energy_sigma_kev: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mc_seed: Option<u64>,
    neutrino_mean_energy_kev: f64,
    total_beta_intensity_percent: f64,
    beta_branches: usize,
    ec_branches: usize,
    energy_kev: Vec<f64>,
    total_beta_pdf: Vec<f64>,
    total_neutrino_pdf: Vec<f64>,
}

fn format_output(
    res: &DecayResult,
    sigma_mean: Option<f64>,
    mc_seed: Option<u64>,
    format: OutputFormat,
) -> String {
    match format {
        OutputFormat::Text => {
            let mut out = String::new();
            let _ = writeln!(out, "Dataset: {}", res.dsid);
            let _ = writeln!(out, "Decay:   {} -> {}", res.parent, res.daughter);
            if let Some(seed) = mc_seed {
                let _ = writeln!(out, "MC seed: {seed}");
            }
            if !res.branches.is_empty() {
                if let Some(sig) = sigma_mean {
                    let _ = writeln!(
                        out,
                        "<E_beta>: {:.4} +/- {:.4} keV ({} beta branches)",
                        res.mean_energy_kev,
                        sig,
                        res.branches.len()
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "<E_beta>: {:.4} keV ({} beta branches)",
                        res.mean_energy_kev,
                        res.branches.len()
                    );
                }
                let _ = writeln!(out, "<E_nu>:   {:.4} keV", res.neutrino_mean_energy_kev);
            }
            for ec in &res.ec_branches {
                let _ = writeln!(
                    out,
                    "EC (Q*={:.2} keV, I={:.3}%): P_K={:.4}, P_L={:.4}, P_M={:.4}",
                    ec.q_ec_star_kev,
                    ec.intensity_percent,
                    ec.capture.p_k,
                    ec.capture.p_l,
                    ec.capture.p_m
                );
            }
            out.trim_end().to_string()
        }
        OutputFormat::Json => {
            let report = JsonReport {
                dsid: res.dsid.clone(),
                parent: res.parent.to_string(),
                daughter: res.daughter.to_string(),
                mean_energy_kev: res.mean_energy_kev,
                mean_energy_sigma_kev: sigma_mean,
                mc_seed,
                neutrino_mean_energy_kev: res.neutrino_mean_energy_kev,
                total_beta_intensity_percent: res.total_beta_intensity_percent,
                beta_branches: res.branches.len(),
                ec_branches: res.ec_branches.len(),
                energy_kev: res.energy_kev.clone(),
                total_beta_pdf: res.total_beta_pdf.clone(),
                total_neutrino_pdf: res.total_neutrino_pdf.clone(),
            };
            serde_json::to_string_pretty(&report).expect("JsonReport serializes")
        }
        OutputFormat::Csv => {
            let mut out = String::from("energy_kev,beta_pdf_per_kev,neutrino_pdf_per_kev\n");
            for i in 0..res.energy_kev.len() {
                let _ = writeln!(
                    out,
                    "{:.6},{:.8e},{:.8e}",
                    res.energy_kev[i], res.total_beta_pdf[i], res.total_neutrino_pdf[i]
                );
            }
            out.trim_end().to_string()
        }
    }
}

/// Execute the parsed CLI command and return the formatted output or an error.
pub fn execute(cli: &Cli) -> Result<String, Box<dyn Error>> {
    match &cli.command {
        Command::Version => Ok(format!("bspc {}", bspc_engine::VERSION)),
        Command::Compute {
            ensdf_file,
            preset,
            points,
            format,
            reference_csv,
            uncertainty,
            seed,
        } => {
            if seed.is_some() && *uncertainty != Some(UncertaintyArg::Mc) {
                return Err("--seed requires --uncertainty mc".into());
            }
            let text = fs::read_to_string(ensdf_file)?;
            let datasets = parse_ensdf(&text)?;
            let ds = datasets
                .first()
                .ok_or("no decay datasets found in ENSDF file")?;

            let mut engine = SpectrumEngine::new(preset.to_config());
            if let Some(ref_path) = reference_csv {
                let csv = fs::read_to_string(ref_path)?;
                let tbl = ReferenceTable::from_livechart_csv(&csv)?;
                engine = engine.with_reference_table(Arc::new(tbl));
            }

            let max_ep = ds
                .branches
                .iter()
                .filter_map(|b| b.endpoint_kev.map(|u| u.value))
                .fold(0.0_f64, f64::max)
                .max(10.0);
            let grid = EnergyGrid::linear_kev(0.0, max_ep * 1.02, *points)?;

            let (res, sigma_mean, mc_seed) = match uncertainty {
                None => (engine.compute_dataset(ds, &grid)?, None, None),
                Some(UncertaintyArg::Linear) => {
                    let u = propagate_uncertainty_linear(&engine, ds, &grid)?;
                    (u.nominal, u.mean_energy_kev.sigma(), None)
                }
                Some(UncertaintyArg::Mc) => {
                    let u = propagate_uncertainty_mc(&engine, ds, &grid, 10, *seed)?;
                    (u.nominal, u.mean_energy_kev.sigma(), u.seed)
                }
            };

            Ok(format_output(&res, sigma_mean, mc_seed, *format))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use clap::Parser;

    use super::{Cli, PresetArg, execute};

    fn golden_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("benchmarks")
            .join("golden")
    }

    #[test]
    fn cli_version_compute_formats_presets_and_errors() {
        let ver = Cli::parse_from(["bspc", "version"]);
        assert!(execute(&ver).expect("version").starts_with("bspc "));

        let dir = golden_dir();
        let p32 = dir.join("ensdf").join("P-32.ens");
        let fe55 = dir.join("ensdf").join("Fe-55.ens");
        let ref_csv = dir.join("ground_states_ame_am2013.csv");

        // Text with analytical + reference CSV + linear uncertainty
        let c_txt = Cli::parse_from([
            "bspc",
            "compute",
            p32.to_str().expect("utf8"),
            "--preset",
            "analytical",
            "--points",
            "50",
            "--reference-csv",
            ref_csv.to_str().expect("utf8"),
            "--uncertainty",
            "linear",
        ]);
        let out_txt = execute(&c_txt).expect("text");
        assert!(out_txt.contains("<E_beta>:"));
        assert!(out_txt.contains("+/-"));

        // Text without uncertainty on P-32
        let c_plain = Cli::parse_from([
            "bspc",
            "compute",
            p32.to_str().expect("utf8"),
            "--preset",
            "analytical",
            "--points",
            "30",
        ]);
        assert!(execute(&c_plain).expect("plain").contains("<E_beta>:"));

        // JSON with standard-dirac + MC uncertainty
        let c_json = Cli::parse_from([
            "bspc",
            "compute",
            p32.to_str().expect("utf8"),
            "--preset",
            "standard-dirac",
            "--points",
            "40",
            "--format",
            "json",
            "--uncertainty",
            "mc",
            "--seed",
            "1729",
        ]);
        let out_json = execute(&c_json).expect("json");
        assert!(out_json.contains("\"mean_energy_kev\""));
        assert!(out_json.contains("\"mc_seed\": 1729"));
        assert_eq!(out_json, execute(&c_json).expect("json again"));

        // CSV with bare-fermi
        let c_csv = Cli::parse_from([
            "bspc",
            "compute",
            p32.to_str().expect("utf8"),
            "--preset",
            "bare-fermi",
            "--points",
            "20",
            "--format",
            "csv",
        ]);
        let out_csv = execute(&c_csv).expect("csv");
        assert!(out_csv.starts_with("energy_kev,beta_pdf_per_kev"));

        // Pure-EC dataset (Fe-55) text formatting
        let c_ec = Cli::parse_from([
            "bspc",
            "compute",
            fe55.to_str().expect("utf8"),
            "--preset",
            "analytical",
            "--points",
            "20",
        ]);
        let out_ec = execute(&c_ec).expect("fe55");
        assert!(out_ec.contains("EC (Q*="));

        // Cover all PresetArg::to_config variants
        let _ = PresetArg::HighPrecision.to_config();
        let _ = PresetArg::Dhfs.to_config();
    }

    #[test]
    fn cli_mc_seed_is_reported_replayable_and_validated() {
        let p32 = golden_dir().join("ensdf").join("P-32.ens");

        // Text MC without --seed prints the random seed used; passing it back replays the run
        let mc_args = |seed: Option<&str>| {
            let mut args = vec![
                "bspc",
                "compute",
                p32.to_str().expect("utf8"),
                "--preset",
                "analytical",
                "--points",
                "30",
                "--uncertainty",
                "mc",
            ];
            if let Some(s) = seed {
                args.extend(["--seed", s]);
            }
            Cli::parse_from(args)
        };
        let out_rand = execute(&mc_args(None)).expect("mc text");
        let used = out_rand
            .lines()
            .find_map(|l| l.strip_prefix("MC seed: "))
            .expect("seed printed")
            .to_string();
        assert_eq!(out_rand, execute(&mc_args(Some(&used))).expect("mc replay"));
        let linear = Cli::parse_from([
            "bspc",
            "compute",
            p32.to_str().expect("utf8"),
            "--uncertainty",
            "linear",
        ]);
        assert!(!execute(&linear).expect("linear").contains("MC seed:"));

        // --seed without --uncertainty mc is rejected rather than ignored
        for extra in [&[][..], &["--uncertainty", "linear"][..]] {
            let mut args = vec![
                "bspc",
                "compute",
                p32.to_str().expect("utf8"),
                "--seed",
                "1729",
            ];
            args.extend_from_slice(extra);
            let err = execute(&Cli::parse_from(args)).expect_err("seed without mc");
            assert!(err.to_string().contains("--uncertainty mc"));
        }
    }

    #[test]
    fn cli_error_paths() {
        let p32 = golden_dir().join("ensdf").join("P-32.ens");
        // Error branches: missing file, bad grid points, missing ref CSV, bad ENSDF, empty ENSDF, bad CSV, no-branch dataset
        assert!(
            execute(&Cli::parse_from([
                "bspc",
                "compute",
                "/nonexistent/file.ens"
            ]))
            .is_err()
        );
        assert!(
            execute(&Cli::parse_from([
                "bspc",
                "compute",
                p32.to_str().expect("utf8"),
                "--points",
                "1",
            ]))
            .is_err()
        );
        assert!(
            execute(&Cli::parse_from([
                "bspc",
                "compute",
                p32.to_str().expect("utf8"),
                "--reference-csv",
                "/nonexistent/ref.csv",
            ]))
            .is_err()
        );

        let tmp = std::env::temp_dir();
        let bad_ens = tmp.join("bspc_bad.ens");
        fs::write(&bad_ens, "BADID   CORRUPT\n").expect("write");
        assert!(
            execute(&Cli::parse_from([
                "bspc",
                "compute",
                bad_ens.to_str().expect("utf8")
            ]))
            .is_err()
        );

        let empty_ens = tmp.join("bspc_empty.ens");
        fs::write(&empty_ens, " 22NE    ADOPTED LEVELS\n").expect("write");
        assert!(
            execute(&Cli::parse_from([
                "bspc",
                "compute",
                empty_ens.to_str().expect("utf8")
            ]))
            .is_err()
        );

        let bad_csv = tmp.join("bspc_bad.csv");
        fs::write(&bad_csv, "not,a,valid,header\n").expect("write");
        assert!(
            execute(&Cli::parse_from([
                "bspc",
                "compute",
                p32.to_str().expect("utf8"),
                "--reference-csv",
                bad_csv.to_str().expect("utf8"),
            ]))
            .is_err()
        );

        let nobr_ens = tmp.join("bspc_nobr.ens");
        fs::write(
            &nobr_ens,
            concat!(
                " 55MN    55FE EC DECAY\n",
                " 55FE  P 0.0         3/2-              2.75614 Y 41                             \n",
                " 55MN  N 1.0         1.0       1         1.0                                    \n",
                " 55MN  L 0           5/2-               STABLE                                  \n",
                " 55MN  E                       100       5.988                                  \n",
            ),
        )
        .expect("write");
        for args in [
            vec!["bspc", "compute", nobr_ens.to_str().expect("utf8")],
            vec![
                "bspc",
                "compute",
                nobr_ens.to_str().expect("utf8"),
                "--uncertainty",
                "linear",
            ],
            vec![
                "bspc",
                "compute",
                nobr_ens.to_str().expect("utf8"),
                "--uncertainty",
                "mc",
            ],
        ] {
            assert!(execute(&Cli::parse_from(args)).is_err());
        }
    }
}
