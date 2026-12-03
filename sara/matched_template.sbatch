#!/bin/bash
#SBATCH --job-name=matched_template
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
exec "${PYTHON:-python}" sara/matched_template.py "${1:?pass the model HDF5 path}" "${2:?pass a fresh output directory}"
