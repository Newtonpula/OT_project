#!/bin/bash
# Method 2 (brightness-constrained WFR) on the 258 Figure 3 held-out triplets.
# Usage: sbatch wfr/constrained.sbatch OUTPUT_DIR
#SBATCH --job-name=wfr_constr
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_347_courant
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ql2221/Claude/OT_project/wfr_constrained/%j.out
cd /home/ql2221/Claude/OT_project/wfr
/scratch/ql2221/envs/ot_wlf/bin/python constrained_test.py \
    /scratch/ql2221/CodeX/SuperNova/outputs/figure3-25002397-LXnIm2/data/processed/model_spectra_ot.h5 \
    results/figure3-paired results/brightness-test "$1"
