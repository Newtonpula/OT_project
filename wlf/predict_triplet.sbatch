#!/bin/bash
# WLF prediction for the poster's real SN Ia triplet. Usage: sbatch wlf/predict_triplet.sbatch OUTPUT_DIR
#SBATCH --job-name=wlf_triplet
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_347_courant
#SBATCH --cpus-per-task=4
#SBATCH --mem=3G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ql2221/Claude/OT_project/wlf/logs/triplet_%j.out
cd /home/ql2221/Claude/OT_project/wlf
/scratch/ql2221/envs/ot_wlf/bin/python predict_triplet.py "$1" --model DDC15 --hidden 4.19 --delta 15 \
    --offset 0 --beta 1e-4 --length 30 --iters 400
