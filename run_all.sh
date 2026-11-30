#!/usr/bin/env bash
# Usage: bash run_all.sh [path/to/original.xlsx]
# With the minimal CSV already in data/, run without arguments. With the original workbook, pass its path to build the CSV first.
set -euo pipefail
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ $# -ge 1 ] && python scripts/00_prepare_data.py "$1"
[ -f "${NAFLD_DATA:-data/NAFLD_cohort_data.csv}" ] || { echo "Data file missing: place NAFLD_cohort_data.csv (supplied via the journal) in data/ - see data/README.md"; exit 1; }
python scripts/01_staging_and_cohort.py
python scripts/02_benchmark.py
python scripts/03_audit_and_secondary.py
python scripts/04_deep_learning.py
python scripts/05_make_figures.py
python scripts/06_verify_manuscript.py      # fails loudly if any manuscript number differs from the regenerated output
