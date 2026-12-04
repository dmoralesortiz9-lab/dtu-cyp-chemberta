#!/usr/bin/env bash
set -euo pipefail
# E4A: one CPU job exports the ten archived single-conformer reference scores.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p outputs
bsub -q hpc -J e4a_reference -n 1 -W 00:30 -R 'rusage[mem=4GB]' \
    -o outputs/e4a_%J.out -e outputs/e4a_%J.err <<'JOB'
#!/bin/bash
set -euo pipefail
cd "${LS_SUBCWD:?}"
module load python3/3.12.4
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
python -u part3/evaluate_e4b.py --export-a "part3/analysis/e4/job_${LSB_JOBID}/a_per_seed.csv"
JOB
