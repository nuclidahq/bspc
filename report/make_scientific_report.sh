#!/usr/bin/env bash
# Create report/scientific_report.pdf: calculate the data, draw the figures, and run LaTeX.
#
# Needs the benchmark data (tools/harvest_benchmarks.py), the Python module (maturin develop),
# matplotlib, scipy, and a TeX installation with latexmk.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p report/build
cargo run --release -p bspc-engine --example report_data -- report/build/report_data.json
python report/tools/scientific/build.py
cd report
latexmk -pdf -emulate-aux-dir -auxdir=build/tex -interaction=nonstopmode -halt-on-error scientific_report.tex
