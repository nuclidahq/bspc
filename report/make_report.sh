#!/bin/bash
# Build the complete bspc scientific benchmark report (benchmarks + figures + LaTeX tables + PDF).
#
# Usage:
#   ./report/make_report.sh          # Full reproducible run: Rust benchmarks -> plots/tables -> PDF
#   ./report/make_report.sh --tex    # Rebuild LaTeX PDF only (reusing existing build/ artifacts)
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"

if [ -x "$ROOT/.venv/bin/python" ]; then
    PY="$ROOT/.venv/bin/python"
else
    PY="python3"
fi

B="report/build"
mkdir -p "$B/tables" "$B/figures"

if [ "${1:-}" != "--tex" ]; then
    "$PY" tools/harvest_benchmarks.py

    echo "=== [1/3] Running release Rust validation & performance benchmark suite ==="
    cargo run --release -p bspc-engine --example validation_report -- --write > /dev/null

    echo "=== [2/3] Generating publication figures and LaTeX tables ==="
    "$PY" report/tools/generate_artifacts.py
fi

date +"%-d %B %Y" > "$B/date.tex"

echo "=== [3/3] Compiling report/benchmark_report.pdf with latexmk ==="
cd "$ROOT/report"
latexmk -g -pdf -interaction=nonstopmode -halt-on-error benchmark_report.tex > build/latex.log 2>&1 || {
    grep -E "^!" -A5 build/latex.log || tail -n 30 build/latex.log
    exit 1
}

if command -v pdfinfo >/dev/null 2>&1; then
    echo "report/benchmark_report.pdf: $(pdfinfo benchmark_report.pdf | grep Pages)"
else
    echo "report/benchmark_report.pdf built successfully."
fi
