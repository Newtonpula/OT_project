#!/bin/bash
# Trajectory benchmark: one array task per (model, delta). Usage: sbatch wlf/submit.sbatch OUTPUT_DIR
#SBATCH --job-name=wlf_traj
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_347_courant
#SBATCH --cpus-per-task=4
#SBATCH --mem=3G
#SBATCH --time=04:00:00
#SBATCH --array=0-87
#SBATCH --output=/scratch/ql2221/Claude/OT_project/wlf/logs/%A_%a.out
MODELS=(DDC0 DDC10 DDC10_M4 DDC15 DDC17 DDC20 DDC22 DDC25 DDC6 PDDEL1 PDDEL11 PDDEL12 PDDEL3 PDDEL4 PDDEL7 PDDEL9 m15mlt1 m15mlt3 m15z2m2 m15z2m3 m15z4m2 m15z8m3)
DELTAS=(5 10 20 30)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 4))]}
DELTA=${DELTAS[$((SLURM_ARRAY_TASK_ID % 4))]}
cd /home/ql2221/Claude/OT_project/wlf
/scratch/ql2221/envs/ot_wlf/bin/python run.py "$MODEL" "$1" --deltas "$DELTA" --offsets 0 1 2 \
    --betas 1e-4 1e-3 1e-2 --iters 400
