#!/bin/bash
# Prior and delta fit on the 16 dev models, then evaluation on held-out and dev, then figures.
# Usage (from NYU_Poster/code):  sbatch run.sbatch            # or STEPS="evaluate figures" sbatch run.sbatch
#   version 2:  VERSION=v2 STEPS="prior fit evaluate tables" sbatch run.sbatch
#SBATCH --job-name=sn_method
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_347_courant
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/ql2221/Claude/Supernova/logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
PY=${PY:-/scratch/ql2221/envs/supernova/bin/python}
STEPS=${STEPS:-"prior fit evaluate figures"}
VERSION=${VERSION:-v1}
for step in $STEPS; do
  echo "=== $step $(date)"
  case $step in
    prior)    $PY prior.py --version $VERSION ;;
    fit)      $PY fit.py --version $VERSION ${FIT_ARGS:-} ;;
    evaluate) $PY evaluate.py --version $VERSION --split heldout && $PY evaluate.py --version $VERSION --split dev ;;
    tables)   $PY tables.py --version $VERSION ;;
    figures)  $PY figures.py ;;
  esac
done
echo "=== done $(date)"
