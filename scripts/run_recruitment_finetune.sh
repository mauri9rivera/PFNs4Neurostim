#!/bin/bash
# Step 7 (b): finetune TabPFN-2.5 on the synthetic shards, ONE JOB PER LEARNING RATE (array task i = RECRUITMENT_LRS[i] in
# scripts/_recruitment_step7.sh: 3.0e-7, 1.0e-6, 1.0e-5). Run tag lr_<lr>; the run dir
# <output_root>/<generator_id>/lr_<lr>/ holds train_log.csv, validation_log.csv, best.ckpt, final.ckpt and the resolved
# config.yaml.
#
# Resource estimate (one RTX-class GPU, measured ~0.3 s per training task = 2 estimators, forward + backward, 16-task
# accumulation): 100,000 tasks / 16 = 6,250 steps; at most 100,000 x 0.3 s = 30,000 s = 8.3 h (tasks flagged flat, about
# 10-19 % of the prior, are skipped, so the real figure is lower). Validation every 500 steps on 1,000 tasks, plus the
# step-0 and the final pass: 14 passes x 1,000 tasks x ~0.15 s (no backward; unmeasured) = 0.6 h. Total <= 8.9 h;
# requested 12:00:00 (1.35x). The loop has no resume, so there is no --requeue and no --signal: a job that hits the limit
# loses the run, which is why the margin is generous. best.ckpt is rewritten at every validation improvement, so a killed
# run still leaves the best checkpoint so far. Host memory 6 GB (one TabPFN process peaked 1.4-2.3 GB RSS in earlier jobs;
# this loop streams the tasks; unmeasured for this job), 4 CPUs (the per-task preprocessing is CPU work). GPU memory is
# small (a 10 M-parameter model, one task per forward pass).
# Narval compute nodes are offline: pre-download the base checkpoint on the login node first
# (bash scripts/narval_setup.sh weights main).
#
# Usage (the USER runs sbatch; scripts/submit_recruitment_step7.sh adds the dependency on the generate job):
#   sbatch $(bash scripts/cluster.sh flags gpu) --array=0-2 --dependency=afterok:<generate job id> scripts/run_recruitment_finetune.sh
#   sbatch $(bash scripts/cluster.sh flags gpu) --array=1 scripts/run_recruitment_finetune.sh
# The second line runs the middle learning rate only. A finished run is never overwritten; OVERWRITE=1 replaces it.
#SBATCH --job-name=rcft-finetune
#SBATCH --output=logs/rcft_finetune_%A_%a.out
#SBATCH --error=logs/rcft_finetune_%A_%a.err
# Partition/account/GPU type are cluster-specific and come from the command line (scripts/cluster.sh flags gpu).
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=6G
#SBATCH --time=12:00:00
set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${REPO_DIR}"
# shellcheck disable=SC1091
source "${REPO_DIR}/scripts/_job_common.sh"
# shellcheck disable=SC1091
source "${REPO_DIR}/scripts/_recruitment_step7.sh"

LR="$(recruitment_lr)"
echo "[rcft_finetune] node=$(hostname) job=${SLURM_JOB_ID:-none} array_task=${SLURM_ARRAY_TASK_ID} learning_rate=${LR} config=${RECRUITMENT_CONFIG}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
recruitment_prepare
job_activate
FLAGS=()
if [ "${OVERWRITE:-0}" = "1" ]; then FLAGS+=(--overwrite); fi
srun python -m pfns4neurostim finetune_recruitment finetune --config "${RECRUITMENT_CONFIG}" --set "finetune.learning_rate=${LR}" "tag=lr_${LR}" ${FLAGS[@]+"${FLAGS[@]}"}
echo "[rcft_finetune] done: lr_${LR}"
